// Network inference on the Apple GPU with MPSGraph, in half precision.
// The graph mirrors aoi/model.py after its batch norms were folded into the
// weights; tests/test_model.py compares the two.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <pthread.h>

typedef struct {
  int planes, rows, cols, flat;  // inputs
  int channels, blocks, squeeze, width, layers;  // network shape
  int hex_out, global_out, value_out;  // outputs
  int moves, nums;  // legal actions and numbers for each, see acts.rs
  int acts, pool, gate;  // width of the layers for them, 0: none
  int seats, seat_layers;  // width and number of the layers for each player, 0: none
  int players, per, per_x, first;  // flat inputs: `per` for each player at 0, `per_x` at `first`
  int own_rows;  // 1: the network of aoi/model3.py, see `rows`
} NetShape;
enum { OWN = 128 };  // width of the last layer before a player's own values
// Planes that a player sees the map by (aoi/model3.py): empty home land of the one who decides, land
// one spade away from it, the same two for each of the others, buildings, neutral ones, hexes in reach
enum { HOME = 4, NEAR = 5, OTHERS = 8, BUILT = 16, NEUTRAL = 28, REACH = 31, MASKS = 4, LEFT = 23 };

static size_t inputs(NetShape s) { return (size_t)s.planes * s.rows * s.cols + s.flat + (s.acts ? s.moves * s.nums : 0); }
static size_t outputs(NetShape s) {
  return (size_t)s.hex_out * s.rows * s.cols + s.global_out + s.value_out + (s.acts ? s.moves : 0);
}

@interface AoiGpu : NSObject {
 @public
  NetShape s;
  int batch, lanes;
  int sizes;  // the graph is compiled for batch, batch/2, batch/4, ..
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  dispatch_queue_t hand;  // hands batches to the GPU
  NSArray<MPSGraphExecutable*>* exe;  // one per size
  NSMutableArray<id<MTLBuffer>>*inBuf, *outBuf;
  NSMutableArray<NSArray<MPSGraphTensorData*>*>*inData, *outData;  // [lane * sizes + size]
  NSMutableArray<dispatch_semaphore_t>* done;
  pthread_mutex_t lock;
}
@end
@implementation AoiGpu
@end

typedef struct {
  MPSGraph* g;
  const float* w;
  size_t at;
} Build;

static MPSGraphTensor* weight(Build* b, NSArray<NSNumber*>* shape) {
  size_t n = 1;
  for (NSNumber* k in shape) n *= k.unsignedIntegerValue;
  NSMutableData* d = [NSMutableData dataWithLength:n * 2];
  __fp16* p = d.mutableBytes;
  for (size_t i = 0; i < n; i++) p[i] = (__fp16)b->w[b->at + i];
  b->at += n;
  return [b->g constantWithData:d shape:shape dataType:MPSDataTypeFloat16];
}

// y = x W + c, weights stored as [in, out]
static MPSGraphTensor* dense(Build* b, MPSGraphTensor* x, int in, int out) {
  MPSGraphTensor* w = weight(b, @[ @(in), @(out) ]);
  MPSGraphTensor* c = weight(b, @[ @1, @(out) ]);
  return [b->g additionWithPrimaryTensor:[b->g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:w name:nil]
                         secondaryTensor:c
                                    name:nil];
}

static MPSGraphTensor* conv(Build* b, MPSGraphTensor* x, int in, int out, int k) {
  MPSGraphConvolution2DOpDescriptor* d =
      [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                       strideInY:1
                                                 dilationRateInX:1
                                                 dilationRateInY:1
                                                          groups:1
                                                    paddingStyle:MPSGraphPaddingStyleTF_SAME
                                                      dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                   weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
  MPSGraphTensor* w = weight(b, @[ @(out), @(in), @(k), @(k) ]);
  MPSGraphTensor* c = weight(b, @[ @1, @(out), @1, @1 ]);
  return [b->g additionWithPrimaryTensor:[b->g convolution2DWithSourceTensor:x weightsTensor:w descriptor:d name:nil]
                         secondaryTensor:c
                                    name:nil];
}

// 1x1 convolution, with or without something added to each channel
static MPSGraphTensor* conv1(Build* b, MPSGraphTensor* x, int in, int out, int more) {
  if (more) return conv(b, x, in, out, 1);
  MPSGraphConvolution2DOpDescriptor* d =
      [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                       strideInY:1
                                                 dilationRateInX:1
                                                 dilationRateInY:1
                                                          groups:1
                                                    paddingStyle:MPSGraphPaddingStyleTF_VALID
                                                      dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                   weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
  return [b->g convolution2DWithSourceTensor:x weightsTensor:weight(b, @[ @(out), @(in), @1, @1 ]) descriptor:d name:nil];
}

// y = x W, weights stored as [in, out]
static MPSGraphTensor* times(Build* b, MPSGraphTensor* x, int in, int out) {
  return [b->g matrixMultiplicationWithPrimaryTensor:x secondaryTensor:weight(b, @[ @(in), @(out) ]) name:nil];
}

static MPSGraphTensor* add(Build* b, MPSGraphTensor* x, MPSGraphTensor* y) {
  return [b->g additionWithPrimaryTensor:x secondaryTensor:y name:nil];
}

static MPSGraphTensor* shaped(Build* b, MPSGraphTensor* x, NSArray<NSNumber*>* shape) {
  return [b->g reshapeTensor:x withShape:shape name:nil];
}

// The same layers for every player, who also see the sum over all of them.
// Returns [batch * players, seats].
static MPSGraphTensor* players(Build* b, NetShape s, MPSGraphTensor* flat, int B) {
  MPSGraph* g = b->g;
  int P = s.players, E = s.seats, all = B * P, shared = s.first - P * s.per;
  NSArray *each = @[ @(B), @(P), @(2 * E) ], *rows = @[ @(all), @(2 * E) ], *one = @[ @(B), @1, @(2 * E) ];
  MPSGraphTensor* x = shaped(b, [g sliceTensor:flat dimension:1 start:0 length:P * s.per name:nil], @[ @(B), @(P), @(s.per) ]);
  MPSGraphTensor* y = shaped(b, [g sliceTensor:flat dimension:1 start:s.first length:P * s.per_x name:nil], @[ @(B), @(P), @(s.per_x) ]);
  x = shaped(b, [g concatTensor:x withTensor:y dimension:2 name:nil], @[ @(all), @(s.per + s.per_x) ]);
  x = shaped(b, times(b, x, s.per + s.per_x, 2 * E), each);
  y = times(b, [g sliceTensor:flat dimension:1 start:P * s.per length:shared name:nil], shared, 2 * E);
  x = add(b, add(b, x, shaped(b, y, one)), weight(b, @[ @1, @(P), @(2 * E) ]));
  x = [g reLUWithTensor:shaped(b, x, rows) name:nil];
  x = [g reLUWithTensor:dense(b, x, 2 * E, E) name:nil];
  for (int k = 0; k < s.seat_layers; k++) {
    y = shaped(b, times(b, x, E, 2 * E), each);
    MPSGraphTensor* sum = [g reductionSumWithTensor:shaped(b, x, @[ @(B), @(P), @(E) ]) axis:1 name:nil];
    y = add(b, y, shaped(b, dense(b, shaped(b, sum, @[ @(B), @(E) ]), E, 2 * E), one));
    x = add(b, x, dense(b, [g reLUWithTensor:shaped(b, y, rows) name:nil], 2 * E, E));
  }
  return x;
}

static MPSGraphTensor* mul(Build* b, MPSGraphTensor* x, MPSGraphTensor* y) {
  return [b->g multiplicationWithPrimaryTensor:x secondaryTensor:y name:nil];
}

static MPSGraphTensor* number(Build* b, double v) { return [b->g constantWithScalar:v dataType:MPSDataTypeFloat16]; }

static MPSGraphTensor* part(Build* b, MPSGraphTensor* x, int dim, int at, int n) {
  return [b->g sliceTensor:x dimension:dim start:at length:n name:nil];
}

// The map as each player sees it: sums of the planes, of what the tower found and of what is
// beside a hex, over four parts of the map. [B, P, MASKS * (planes + C) + MASKS * 3 + MASKS], as in
// `View` of aoi/model3.py.
static MPSGraphTensor* view(Build* b, NetShape s, MPSGraphTensor* hex, MPSGraphTensor* x, int B) {
  MPSGraph* g = b->g;
  int P = s.players, C = s.channels, cells = s.rows * s.cols, N = s.planes + C;
  MPSGraphTensor *built = part(b, hex, 1, BUILT, P), *reach = part(b, hex, 1, REACH, P), *one = number(b, 1);
  MPSGraphTensor* taken = add(b, [g reductionSumWithTensor:built axis:1 name:nil], part(b, hex, 1, NEUTRAL, 1));
  MPSGraphTensor* empty = [g subtractionWithPrimaryTensor:one secondaryTensor:[g minimumWithPrimaryTensor:taken secondaryTensor:one name:nil] name:nil];
  NSMutableArray *home = [@[ mul(b, part(b, hex, 1, HOME, 1), empty) ] mutableCopy], *near = [@[ mul(b, part(b, hex, 1, NEAR, 1), empty) ] mutableCopy];
  for (int i = 0; i < P - 1; i++) {
    [home addObject:part(b, hex, 1, OTHERS + 2 * i, 1)];
    [near addObject:part(b, hex, 1, OTHERS + 2 * i + 1, 1)];
  }
  MPSGraphTensor *h = [g concatTensors:home dimension:1 name:nil], *n = [g concatTensors:near dimension:1 name:nil];
  MPSGraphTensor* rivals = [g subtractionWithPrimaryTensor:[g reductionSumWithTensor:reach axis:1 name:nil] secondaryTensor:reach name:nil];
  MPSGraphTensor* also = [g minimumWithPrimaryTensor:rivals secondaryTensor:one name:nil];
  // own buildings on the six neighbours of a hex
  static const __fp16 ring[9] = {0, 1, 1, 1, 0, 1, 1, 1, 0};
  MPSGraphConvolution2DOpDescriptor* d =
      [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                       strideInY:1
                                                 dilationRateInX:1
                                                 dilationRateInY:1
                                                          groups:1
                                                    paddingStyle:MPSGraphPaddingStyleTF_SAME
                                                      dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                   weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
  MPSGraphTensor* six = [g constantWithData:[NSData dataWithBytes:ring length:sizeof(ring)] shape:@[ @1, @1, @3, @3 ] dataType:MPSDataTypeFloat16];
  MPSGraphTensor* beside = [g convolution2DWithSourceTensor:shaped(b, built, @[ @(B * P), @1, @(s.rows), @(s.cols) ]) weightsTensor:six descriptor:d name:nil];
  beside = shaped(b, beside, @[ @(B), @(P), @(s.rows), @(s.cols) ]);
  MPSGraphTensor* others = [g subtractionWithPrimaryTensor:[g reductionSumWithTensor:beside axis:1 name:nil] secondaryTensor:beside name:nil];
  MPSGraphTensor *rh = mul(b, reach, h), *rn = mul(b, reach, n);
  // [B, P, 1, cells] each, together [B, P, MASKS, cells]
  NSArray* line = @[ @(B), @(P), @1, @(cells) ];
  NSArray* four = @[ shaped(b, mul(b, built, number(b, 0.2)), line), shaped(b, mul(b, reach, number(b, 0.1)), line),
                     shaped(b, mul(b, rh, number(b, 0.3)), line), shaped(b, mul(b, mul(b, h, also), number(b, 0.3)), line) ];
  MPSGraphTensor* masks = [g concatTensors:four dimension:2 name:nil];
  MPSGraphTensor* all = shaped(b, [g concatTensor:hex withTensor:x dimension:1 name:nil], @[ @(B), @(N), @(cells) ]);
  MPSGraphTensor* sums = [g matrixMultiplicationWithPrimaryTensor:shaped(b, masks, @[ @(B), @(P * MASKS), @(cells) ])
                                                  secondaryTensor:[g transposeTensor:all dimension:1 withDimension:2 name:nil]
                                                             name:nil];
  MPSGraphTensor* his = [g concatTensors:@[ shaped(b, beside, line), shaped(b, others, line), shaped(b, rivals, line) ] dimension:2 name:nil];
  his = [g matrixMultiplicationWithPrimaryTensor:masks secondaryTensor:[g transposeTensor:his dimension:2 withDimension:3 name:nil] name:nil];
  NSArray* counted = @[ shaped(b, rh, line), shaped(b, rn, line), shaped(b, mul(b, rh, also), line), shaped(b, mul(b, rn, also), line) ];
  MPSGraphTensor* count = mul(b, [g reductionSumWithTensor:[g concatTensors:counted dimension:2 name:nil] axis:3 name:nil], number(b, 0.2));
  return [g concatTensors:@[ shaped(b, sums, @[ @(B), @(P), @(MASKS * N) ]), shaped(b, his, @[ @(B), @(P), @(MASKS * 3) ]), shaped(b, count, @[ @(B), @(P), @(MASKS) ]) ]
                dimension:2
                     name:nil];
}

// The network of aoi/model3.py behind the hex tower: a row for each player, the same layers for all of
// them. x: what the tower found, cells: a few channels of it as numbers. Returns the answers.
static MPSGraphTensor* rows(Build* b, NetShape s, MPSGraphTensor* in, MPSGraphTensor* hex, MPSGraphTensor* flat, MPSGraphTensor* x, MPSGraphTensor* cells, int B) {
  MPSGraph* g = b->g;
  int P = s.players, D = s.acts, W = s.width, C = s.channels, all = B * P, space = s.rows * s.cols, own_n = s.per + s.per_x;
  int shared = s.first - P * s.per, legal = s.flat - s.first - P * s.per_x, told = s.value_out / P, seen = MASKS * (s.planes + 3 + C + 1);
  NSArray *each = @[ @(B), @(P), @(W) ], *flatly = @[ @(all), @(W) ], *one = @[ @(B), @1, @(W) ];
  MPSGraphTensor* own = [g concatTensor:shaped(b, part(b, flat, 1, 0, P * s.per), @[ @(B), @(P), @(s.per) ])
                             withTensor:shaped(b, part(b, flat, 1, s.first, P * s.per_x), @[ @(B), @(P), @(s.per_x) ])
                              dimension:2
                                   name:nil];
  MPSGraphTensor *there = shaped(b, part(b, own, 2, 0, 1), @[ @(all), @1 ]), *table = part(b, flat, 1, P * s.per, shared);
  // the legal actions, side by side as in `compile`
  MPSGraphTensor* e = part(b, in, 1, s.planes * space + s.flat, s.moves * (s.nums - 2));
  e = conv1(b, shaped(b, e, @[ @(B), @(s.nums - 2), @1, @(s.moves) ]), s.nums - 2, D, 0);
  MPSGraphTensor* r = [g reLUWithTensor:e name:nil];
  r = [g concatTensor:shaped(b, [g reductionMaximumWithTensor:r axis:3 name:nil], @[ @(B), @(D) ])
           withTensor:mul(b, shaped(b, [g reductionSumWithTensor:r axis:3 name:nil], @[ @(B), @(D) ]), number(b, 0.05))
            dimension:1
                 name:nil];
  MPSGraphTensor* now = times(b, r, 2 * D, W);
  now = add(b, now, times(b, [g concatTensor:part(b, flat, 1, s.first + P * s.per_x, legal) withTensor:cells dimension:1 name:nil], legal + s.squeeze * space, W));
  // only the row of the player who decides
  NSMutableData* first = [NSMutableData dataWithLength:P * 2];
  *(__fp16*)first.mutableBytes = 1;
  now = mul(b, shaped(b, now, one), [g constantWithData:first shape:@[ @1, @(P), @1 ] dataType:MPSDataTypeFloat16]);
  MPSGraphTensor* t = shaped(b, times(b, shaped(b, own, @[ @(all), @(own_n) ]), own_n, W), each);
  t = add(b, add(b, t, shaped(b, times(b, table, shared, W), one)), now);
  MPSGraphTensor* v = [g reLUWithTensor:dense(b, shaped(b, view(b, s, hex, x, B), @[ @(all), @(seen) ]), seen, s.seats) name:nil];
  t = add(b, t, shaped(b, times(b, v, s.seats, W), each));
  t = add(b, t, weight(b, @[ @1, @(P), @(W) ]));
  t = mul(b, [g reLUWithTensor:shaped(b, t, flatly) name:nil], there);
  for (int k = 0; k < s.layers; k++) {
    MPSGraphTensor *u = shaped(b, times(b, t, W, W), each), *a = shaped(b, t, each);
    a = [g concatTensor:[g reductionSumWithTensor:a axis:1 name:nil] withTensor:[g reductionMaximumWithTensor:a axis:1 name:nil] dimension:2 name:nil];
    u = add(b, u, shaped(b, dense(b, shaped(b, a, @[ @(B), @(2 * W) ]), 2 * W, W), one));
    t = add(b, t, mul(b, [g reLUWithTensor:shaped(b, u, flatly) name:nil], there));
  }
  // moves from the row of the player who decides, the forecast of a player from his own
  MPSGraphTensor* me = shaped(b, part(b, shaped(b, t, each), 1, 0, 1), @[ @(B), @(W) ]);
  MPSGraphTensor* ph = add(b, x, shaped(b, dense(b, me, W, C), @[ @(B), @(C), @1, @1 ]));
  ph = shaped(b, conv(b, [g reLUWithTensor:ph name:nil], C, s.hex_out, 1), @[ @(B), @(s.hex_out * space) ]);
  MPSGraphTensor* pg = dense(b, me, W, s.global_out);
  MPSGraphTensor* f = dense(b, [g reLUWithTensor:dense(b, t, W, s.seat_layers) name:nil], s.seat_layers, told);
  MPSGraphTensor* later = mul(b, own, shaped(b, part(b, table, 1, LEFT, 1), @[ @(B), @1, @1 ]));
  f = add(b, f, dense(b, shaped(b, [g concatTensor:own withTensor:later dimension:2 name:nil], @[ @(all), @(2 * own_n) ]), 2 * own_n, told));
  f = shaped(b, [g transposeTensor:shaped(b, f, @[ @(B), @(P), @(told) ]) dimension:1 withDimension:2 name:nil], @[ @(B), @(s.value_out) ]);
  MPSGraphTensor* h = [g reLUWithTensor:add(b, e, shaped(b, dense(b, me, W, D), @[ @(B), @(D), @1, @1 ])) name:nil];
  h = add(b, h, [g reLUWithTensor:conv1(b, h, D, D, 1) name:nil]);
  h = shaped(b, conv1(b, h, D, 1, 1), @[ @(B), @(s.moves) ]);
  return [g concatTensors:@[ ph, pg, f, h ] dimension:1 name:nil];
}

static int size_of(AoiGpu* g, int k) {
  int b = g->batch >> k;
  return b > 0 ? b : 1;
}

void* gpu_new(const int* shape, int batch, int lanes, int sizes) {
  @autoreleasepool {
    AoiGpu* g = [AoiGpu new];
    memcpy(&g->s, shape, sizeof(NetShape));
    g->batch = batch;
    g->lanes = lanes;
    g->sizes = sizes;
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) return NULL;
    g->queue = [g->dev newCommandQueue];
    g->hand = dispatch_queue_create("aoi.gpu", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
    pthread_mutex_init(&g->lock, NULL);
    g->inBuf = [NSMutableArray new];
    g->outBuf = [NSMutableArray new];
    g->inData = [NSMutableArray new];
    g->outData = [NSMutableArray new];
    g->done = [NSMutableArray new];
    NetShape s = g->s;
    size_t nin = inputs(s), nout = outputs(s);
    for (int i = 0; i < lanes; i++) {
      id<MTLBuffer> a = [g->dev newBufferWithLength:batch * nin * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b = [g->dev newBufferWithLength:batch * nout * 2 options:MTLResourceStorageModeShared];
      [g->inBuf addObject:a];
      [g->outBuf addObject:b];
      for (int k = 0; k < sizes; k++) {
        NSNumber* n = @(size_of(g, k));
        [g->inData addObject:@[ [[MPSGraphTensorData alloc] initWithMTLBuffer:a shape:@[ n, @(nin) ] dataType:MPSDataTypeFloat16] ]];
        [g->outData addObject:@[ [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:@[ n, @(nout) ] dataType:MPSDataTypeFloat16] ]];
      }
      [g->done addObject:dispatch_semaphore_create(0)];
    }
    return (void*)CFBridgingRetain(g);
  }
}

static MPSGraphExecutable* finished(AoiGpu* a, MPSGraph* g, MPSGraphTensor* in, MPSGraphTensor* out) {
  MPSGraphShapedType* type = [[MPSGraphShapedType alloc] initWithShape:in.shape dataType:MPSDataTypeFloat16];
  // everything on the GPU: by default the compiler also looks at the Neural
  // Engine, and complains about rows longer than that can take
  MPSGraphCompilationDescriptor* how = [MPSGraphCompilationDescriptor new];
  how.optimizationLevel = MPSGraphOptimizationLevel0;
  return [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:a->dev]
                        feeds:@{in : type}
                targetTensors:@[ out ]
             targetOperations:nil
        compilationDescriptor:how];
}

static MPSGraphExecutable* compile(AoiGpu* a, const float* w, int B) {
  @autoreleasepool {
    NetShape s = a->s;
    int C = s.channels, W = s.width;
    int cells = s.rows * s.cols, nin = (int)inputs(s), D = s.acts;
    MPSGraph* g = [MPSGraph new];
    Build b = {g, w, 0};
    MPSGraphTensor* in = [g placeholderWithShape:@[ @(B), @(nin) ] dataType:MPSDataTypeFloat16 name:nil];
    MPSGraphTensor* hex = [g reshapeTensor:[g sliceTensor:in dimension:1 start:0 length:s.planes * cells name:nil]
                                 withShape:@[ @(B), @(s.planes), @(s.rows), @(s.cols) ]
                                      name:nil];
    MPSGraphTensor* flat = [g sliceTensor:in dimension:1 start:s.planes * cells length:s.flat name:nil];
    NSArray* perChannel = @[ @(B), @(C), @1, @1 ];
    MPSGraphTensor* x = conv(&b, hex, s.planes, C, 3);
    x = [g additionWithPrimaryTensor:x
                     secondaryTensor:[g reshapeTensor:dense(&b, flat, s.flat, C) withShape:perChannel name:nil]
                                name:nil];
    x = [g reLUWithTensor:x name:nil];
    for (int k = 0; k < s.blocks; k++) {
      MPSGraphTensor* y = [g reLUWithTensor:conv(&b, x, C, C, 3) name:nil];
      y = conv(&b, y, C, C, 3);
      x = [g reLUWithTensor:[g additionWithPrimaryTensor:x secondaryTensor:y name:nil] name:nil];
    }
    MPSGraphTensor* m = [g reLUWithTensor:conv(&b, x, C, s.squeeze, 1) name:nil];
    m = [g reshapeTensor:m withShape:@[ @(B), @(s.squeeze * cells) ] name:nil];
    if (s.own_rows) return finished(a, g, in, rows(&b, s, in, hex, flat, x, m, B));
    MPSGraphTensor* t = [g concatTensor:flat withTensor:m dimension:1 name:nil];
    t = dense(&b, t, s.flat + s.squeeze * cells, W);
    MPSGraphTensor* e = nil;
    if (D) {
      // the same weights for every legal action: they stand side by side in
      // an image of one line, with their numbers as channels; the last two
      // only name them
      e = [g sliceTensor:in dimension:1 start:s.planes * cells + s.flat length:s.moves * (s.nums - 2) name:nil];
      e = [g reshapeTensor:e withShape:@[ @(B), @(s.nums - 2), @1, @(s.moves) ] name:nil];
      e = conv1(&b, e, s.nums - 2, D, 0);
      if (s.pool) {
        MPSGraphTensor* r = [g reLUWithTensor:e name:nil];
        MPSGraphTensor* most = [g reductionMaximumWithTensor:r axis:3 name:nil];
        MPSGraphTensor* sum = [g reductionSumWithTensor:r axis:3 name:nil];
        sum = [g multiplicationWithPrimaryTensor:sum secondaryTensor:[g constantWithScalar:0.05 dataType:MPSDataTypeFloat16] name:nil];
        r = [g concatTensor:[g reshapeTensor:most withShape:@[ @(B), @(D) ] name:nil]
                 withTensor:[g reshapeTensor:sum withShape:@[ @(B), @(D) ] name:nil]
                  dimension:1
                       name:nil];
        r = [g matrixMultiplicationWithPrimaryTensor:r secondaryTensor:weight(&b, @[ @(2 * D), @(W) ]) name:nil];
        t = [g additionWithPrimaryTensor:t secondaryTensor:r name:nil];
      }
    }
    MPSGraphTensor* each = nil;
    if (s.seats) {
      each = players(&b, s, flat, B);
      t = add(&b, t, times(&b, shaped(&b, each, @[ @(B), @(s.players * s.seats) ]), s.players * s.seats, W));
    }
    t = [g reLUWithTensor:t name:nil];
    for (int k = 0; k < s.layers; k++)
      t = [g additionWithPrimaryTensor:t secondaryTensor:[g reLUWithTensor:dense(&b, t, W, W) name:nil] name:nil];
    MPSGraphTensor* ctx = [g reshapeTensor:dense(&b, t, W, C) withShape:perChannel name:nil];
    MPSGraphTensor* ph = [g reLUWithTensor:[g additionWithPrimaryTensor:x secondaryTensor:ctx name:nil] name:nil];
    ph = [g reshapeTensor:conv(&b, ph, C, s.hex_out, 1) withShape:@[ @(B), @(s.hex_out * cells) ] name:nil];
    MPSGraphTensor* pg = dense(&b, t, W, s.global_out);
    MPSGraphTensor* v = dense(&b, [g reLUWithTensor:dense(&b, t, W, 256) name:nil], 256, s.value_out);
    MPSGraphTensor* moves = nil;
    if (D) {
      MPSGraphTensor* c = [g reshapeTensor:dense(&b, t, W, D) withShape:@[ @(B), @(D), @1, @1 ] name:nil];
      MPSGraphTensor* h = [g reLUWithTensor:[g additionWithPrimaryTensor:e secondaryTensor:c name:nil] name:nil];
      if (s.gate) h = [g multiplicationWithPrimaryTensor:h secondaryTensor:shaped(&b, dense(&b, t, W, D), @[ @(B), @(D), @1, @1 ]) name:nil];
      h = [g additionWithPrimaryTensor:h secondaryTensor:[g reLUWithTensor:conv1(&b, h, D, D, 1) name:nil] name:nil];
      moves = [g reshapeTensor:conv1(&b, h, D, 1, 1) withShape:@[ @(B), @(s.moves) ] name:nil];
    }
    if (s.seats) {
      int P = s.players, all = B * P;
      MPSGraphTensor* h = shaped(&b, dense(&b, t, W, OWN), @[ @(B), @1, @(OWN) ]);
      h = add(&b, h, shaped(&b, dense(&b, each, s.seats, OWN), @[ @(B), @(P), @(OWN) ]));
      h = dense(&b, [g reLUWithTensor:shaped(&b, h, @[ @(all), @(OWN) ]) name:nil], OWN, s.value_out / P);
      h = [g transposeTensor:shaped(&b, h, @[ @(B), @(P), @(s.value_out / P) ]) dimension:1 withDimension:2 name:nil];
      v = add(&b, v, shaped(&b, h, @[ @(B), @(s.value_out) ]));
    }
    return finished(a, g, in, [g concatTensors:D ? @[ ph, pg, v, moves ] : @[ ph, pg, v ] dimension:1 name:nil]);
  }
}

// Weights of the layers for the legal actions and for each player
static size_t more_weights(NetShape s) {
  size_t D = s.acts, E = s.seats, W = s.width, P = s.players, need = 0;
  if (D) need += (s.nums - 2) * D + (s.pool ? 2 * D * W : 0) + (s.gate ? 2 : 1) * (W * D + D) + D * D + D + D + 1;
  if (E) {
    need += (s.per + s.per_x + s.first - P * s.per + P) * 2 * E + 2 * E * E + E;
    need += s.seat_layers * (2 * E * E + 2 * E * E + 2 * E + 2 * E * E + E);
    need += P * E * W + W * OWN + OWN + E * OWN + OWN + OWN * (s.value_out / P) + s.value_out / P;
  }
  return need;
}

// Weights of the network of aoi/model3.py behind the hex tower
static size_t row_weights(NetShape s) {
  size_t D = s.acts, W = s.width, C = s.channels, P = s.players, own = s.per + s.per_x, need = 0;
  size_t shared = s.first - P * s.per, legal = s.flat - s.first - P * s.per_x, seen = MASKS * (s.planes + 3 + C + 1), told = s.value_out / P;
  need += (s.nums - 2) * D + 2 * D * W + (legal + s.squeeze * s.rows * s.cols + own + shared) * W;
  need += seen * s.seats + s.seats + s.seats * W + P * W + s.layers * (W * W + 2 * W * W + W);
  need += W * C + C + C * s.hex_out + s.hex_out + W * s.global_out + s.global_out;
  need += W * s.seat_layers + s.seat_layers + s.seat_layers * told + told + 2 * own * told + told;
  return need + W * D + D + D * D + D + D + 1;
}

// Build the network from `count` floats. Returns the number of weights the
// shape needs; nothing is loaded if that differs from `count`.
size_t gpu_load(void* h, const float* w, size_t count) {
  @autoreleasepool {
    AoiGpu* a = (__bridge AoiGpu*)h;
    NetShape s = a->s;
    int C = s.channels, W = s.width, cells = s.rows * s.cols;
    size_t need = 0;
    need += (size_t)s.planes * C * 9 + C + (size_t)s.flat * C + C;
    need += s.blocks * 2 * ((size_t)C * C * 9 + C);
    need += (size_t)C * s.squeeze + s.squeeze;
    if (s.own_rows) {
      need += row_weights(s);
    } else {
      need += (size_t)(s.flat + s.squeeze * cells) * W + W + s.layers * ((size_t)W * W + W);
      need += (size_t)W * C + C + (size_t)C * s.hex_out + s.hex_out;
      need += (size_t)W * s.global_out + s.global_out + (size_t)W * 256 + 256 + 256 * s.value_out + s.value_out;
      need += more_weights(s);
    }
    if (need != count) return need;
    NSMutableArray* all = [NSMutableArray new];
    for (int k = 0; k < a->sizes; k++) [all addObject:compile(a, w, size_of(a, k))];
    pthread_mutex_lock(&a->lock);
    a->exe = all;
    pthread_mutex_unlock(&a->lock);
    return need;
  }
}

uint16_t* gpu_row(void* h, int lane, int i) {
  AoiGpu* a = (__bridge AoiGpu*)h;
  return (uint16_t*)a->inBuf[lane].contents + i * inputs(a->s);
}
uint16_t* gpu_output(void* h, int lane) { return ((__bridge AoiGpu*)h)->outBuf[lane].contents; }

// Run the first `rows` rows of a lane, in the smallest size that holds them.
void gpu_submit(void* h, int lane, int rows) {
  @autoreleasepool {
    AoiGpu* a = (__bridge AoiGpu*)h;
    int k = a->sizes - 1;
    while (k > 0 && size_of(a, k) < rows) k--;
    dispatch_semaphore_t sem = a->done[lane];
    pthread_mutex_lock(&a->lock);
    // the block holds on to this array: if the network is replaced while the
    // GPU still works on the batch, its weights must not be freed yet
    NSArray<MPSGraphExecutable*>* exe = a->exe;
    pthread_mutex_unlock(&a->lock);
    // putting the work together takes the CPU a while, too: not the caller's time
    dispatch_async(a->hand, ^{ @autoreleasepool {
    MPSGraphExecutableExecutionDescriptor* d = [MPSGraphExecutableExecutionDescriptor new];
    d.completionHandler = ^(NSArray<MPSGraphTensorData*>* r, NSError* err) {
      if (exe.count == 0) abort();
      if (err) {
        // the output still holds an older batch: better to stop than to use it
        NSLog(@"GPU error: %@", err);
        abort();
      }
      dispatch_semaphore_signal(sem);
    };
    pthread_mutex_lock(&a->lock);
    [exe[k] runAsyncWithMTLCommandQueue:a->queue
                               inputsArray:a->inData[lane * a->sizes + k]
                              resultsArray:a->outData[lane * a->sizes + k]
                       executionDescriptor:d];
    pthread_mutex_unlock(&a->lock);
    }});
  }
}

void gpu_wait(void* h, int lane) {
  dispatch_semaphore_wait(((__bridge AoiGpu*)h)->done[lane], DISPATCH_TIME_FOREVER);
}

void gpu_free(void* h) { CFBridgingRelease(h); }
