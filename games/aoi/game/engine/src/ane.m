// Network inference on the Apple Neural Engine with Core ML, in half precision.
// The counterpart of gpu.m: same weights, same input and output rows, so a lane
// can be evaluated by either of them.
//
// The Neural Engine is fast at convolutions over large images and slow at
// moving data around, which decides the layout:
//   * the boards of a batch stand side by side in one image, 9 rows high and
//     18 columns per board; the spare column is cleared after every 3x3
//     convolution, so it acts as the zero padding between boards;
//   * dense layers are 1x1 convolutions over an image with one pixel per
//     position; the boards enter them through three strided convolutions that
//     move the cells of a board into channels (3x3, 3x3, 1x2);
//   * the legal actions of a position are one line of an image, their numbers
//     its channels, so their layers are 1x1 convolutions as well;
//   * the rearranging of input and output rows is done here, on the CPU (4 to 7
//     microseconds per position with everything else). The tensors are large and
//     lie in main memory, so rows are taken over in blocks of 8 while they are
//     still in the cache, and written by whole lines without reading them first.
// Core ML only takes model files, so ane_load writes one ("ML Program" in a
// .mlpackage: a protobuf and a file of weights), compiles and loads it. All of
// it is public API and documented format.
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <arm_neon.h>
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
// Planes that a player sees the map by, as in gpu.m
enum { HOME = 4, NEAR = 5, OTHERS = 8, BUILT = 16, NEUTRAL = 28, REACH = 31, MASKS = 4, LEFT = 23 };

// Buffers of one lane: rows as the engine sees them, tensors as the model does.
@interface AoiLane : NSObject {
 @public
  uint16_t* in;  // 8 rows on their way to the tensors
  uint16_t* wide;  // flat inputs of 32 positions, one line of 64 bytes per input
  uint16_t* out;  // all output rows
  CVPixelBufferRef hex, flat, acts, policy, rest, moves;
  uint16_t *hexAt, *flatAt, *actsAt;  // open while rows come in
  size_t hexStep, flatStep, actsStep;
  id<MLFeatureProvider> feed;
  MLPredictionOptions* options;
  dispatch_semaphore_t done;
  int rows;
  int blocks;  // the rows came in blocks and are where they belong
  // a thread and a copy of the model of its own
  dispatch_queue_t queue;
  MLModel* model;
}
@end
@implementation AoiLane
- (void)dealloc {
  free(in);
  free(wide);
  free(out);
  CVPixelBufferRelease(hex);
  CVPixelBufferRelease(flat);
  CVPixelBufferRelease(acts);
  CVPixelBufferRelease(policy);
  CVPixelBufferRelease(rest);
  CVPixelBufferRelease(moves);
}
@end

@interface AoiAne : NSObject {
 @public
  NetShape s;
  int batch, lanes;
  size_t nin, nout;
  NSURL* files;  // the compiled model in use
  NSMutableArray<AoiLane*>* lane;  // the last one is for trying out new networks
  pthread_mutex_t lock;
}
@end
@implementation AoiAne
- (void)dealloc {
  if (files) [NSFileManager.defaultManager removeItemAtURL:files error:nil];
  pthread_mutex_destroy(&lock);
}
@end

// ---- protobuf --------------------------------------------------------------

typedef NSMutableData Msg;

static void varint(Msg* m, uint64_t v) {
  uint8_t b[10];
  int n = 0;
  do {
    b[n++] = (v & 127) | (v > 127 ? 128 : 0);
    v >>= 7;
  } while (v);
  [m appendBytes:b length:n];
}

static void num(Msg* m, int field, uint64_t v) {
  varint(m, (uint64_t)field << 3);
  varint(m, v);
}

static void sub(Msg* m, int field, NSData* d) {
  varint(m, (uint64_t)field << 3 | 2);
  varint(m, d.length);
  [m appendData:d];
}

static void str(Msg* m, int field, NSString* s) { sub(m, field, [s dataUsingEncoding:NSUTF8StringEncoding]); }

// a message with a single field that holds another message
static Msg* wrap(int field, NSData* d) {
  Msg* m = [Msg new];
  sub(m, field, d);
  return m;
}

static void entry(Msg* m, int field, NSString* key, NSData* value) {
  Msg* e = [Msg new];
  str(e, 1, key);
  sub(e, 2, value);
  sub(m, field, e);
}

// ---- the program: MIL.proto ------------------------------------------------

enum { BOOLEAN = 1, STRING = 2, HALF = 10, INT = 23 };  // MILSpec.DataType

// A value of the program. Tensors have four dimensions: batch (always 1),
// channels, height, width.
typedef struct {
  __unsafe_unretained NSString* name;
  int c, h, w;
} Val;

typedef struct {
  __unsafe_unretained NSMutableArray* names;  // keeps the names alive
  __unsafe_unretained Msg* ops;
  __unsafe_unretained NSMutableData* blob;  // weight file
  int blobs;
} Prog;

static NSString* fresh(Prog* p, NSString* base) {
  NSString* n = [NSString stringWithFormat:@"%@_%lu", base, (unsigned long)p->names.count];
  [p->names addObject:n];
  return n;
}

static Msg* type(int dt, int rank, const int* dims) {
  Msg* t = [Msg new];
  num(t, 1, dt);
  num(t, 2, rank);
  for (int i = 0; i < rank; i++) {
    Msg* d = [Msg new];
    num(d, 1, dims[i]);
    sub(t, 3, wrap(1, d));
  }
  return wrap(1, t);
}

static Msg* named(NSString* name, int dt, int rank, const int* dims) {
  Msg* m = [Msg new];
  str(m, 1, name);
  sub(m, 2, type(dt, rank, dims));
  return m;
}

static Msg* tensor(Val v) {
  int d[4] = {1, v.c, v.h, v.w};
  return named(v.name, HALF, 4, d);
}

// Value message with the data in place. kind: 2 = ints, 3 = bools, 4 = strings.
static Msg* inplace(int dt, int rank, const int* dims, int kind, NSData* data) {
  Msg* v = [Msg new];
  sub(v, 2, type(dt, rank, dims));
  sub(v, 3, wrap(1, wrap(kind, wrap(1, data))));
  return v;
}

static Msg* text(NSString* s) { return inplace(STRING, 0, NULL, 4, [s dataUsingEncoding:NSUTF8StringEncoding]); }

static NSString* constant(Prog* p, Msg* value, int dt, int rank, const int* dims) {
  NSString* n = fresh(p, @"c");
  Msg* op = [Msg new];
  str(op, 1, @"const");
  sub(op, 3, named(n, dt, rank, dims));
  entry(op, 5, @"name", text(n));
  entry(op, 5, @"val", value);
  sub(p->ops, 3, op);
  return n;
}

static NSString* ints(Prog* p, int n, const int* v) {  // n = 0: a scalar
  Msg* d = [Msg new];
  for (int i = 0; i < (n ? n : 1); i++) varint(d, v[i]);
  return constant(p, inplace(INT, n ? 1 : 0, &n, 2, d), INT, n ? 1 : 0, &n);
}

static NSString* boolean(Prog* p, int v) {
  Msg* d = [Msg new];
  varint(d, v);
  return constant(p, inplace(BOOLEAN, 0, NULL, 3, d), BOOLEAN, 0, NULL);
}

// Constant in the weight file. Every blob has a header of 64 bytes: magic,
// type (1 = half precision), size and place of the data.
static __fp16* half_blob(Prog* p, int rank, const int* dims, NSString** name) {
  size_t n = 1, at = p->blob.length;
  for (int i = 0; i < rank; i++) n *= dims[i];
  size_t bytes = n * 2;
  [p->blob increaseLengthBy:64 + (bytes + 63) / 64 * 64];
  uint8_t* b = p->blob.mutableBytes;
  uint32_t* h = (uint32_t*)(b + at);
  h[0] = 0xDEADBEEF;
  h[1] = 1;
  uint64_t place[2] = {bytes, at + 64};
  memcpy(b + at + 8, place, 16);
  p->blobs++;
  Msg* file = [Msg new];
  str(file, 1, @"@model_path/weights/weight.bin");
  num(file, 2, at);
  Msg* v = [Msg new];
  sub(v, 2, type(HALF, rank, dims));
  sub(v, 5, file);
  *name = constant(p, v, HALF, rank, dims);
  return (__fp16*)(b + at + 64);  // valid until the next blob
}

static void arg(Msg* op, NSString* key, NSArray<NSString*>* names) {
  Msg* a = [Msg new];
  for (NSString* n in names) {
    Msg* bind = [Msg new];
    str(bind, 1, n);
    sub(a, 1, bind);
  }
  entry(op, 2, key, a);
}

// Add an operation; its result is called `out`, or gets a fresh name.
static Val emit(Prog* p, NSString* kind, NSDictionary<NSString*, NSArray<NSString*>*>* args, int c, int h, int w,
                NSString* out) {
  Val v = {out ? out : fresh(p, kind), c, h, w};
  Msg* op = [Msg new];
  str(op, 1, kind);
  for (NSString* k in [args.allKeys sortedArrayUsingSelector:@selector(compare:)]) arg(op, k, args[k]);
  sub(op, 3, tensor(v));
  entry(op, 5, @"name", text(v.name));
  sub(p->ops, 3, op);
  return v;
}

static Val relu(Prog* p, Val x) { return emit(p, @"relu", @{@"x" : @[ x.name ]}, x.c, x.h, x.w, nil); }

static Val binary(Prog* p, NSString* kind, Val x, NSString* y) {
  return emit(p, kind, @{@"x" : @[ x.name ], @"y" : @[ y ]}, x.c, x.h, x.w, nil);
}

static Val concat(Prog* p, Val x, Val y, NSString* out) {
  int axis = 1;
  return emit(p, @"concat",
              @{@"values" : @[ x.name, y.name ], @"axis" : @[ ints(p, 0, &axis) ], @"interleave" : @[ boolean(p, 0) ]},
              x.c + y.c, x.h, x.w, out);
}

// Convolution with weights [out, x.c, kh, kw] already in the file. pad = 1
// keeps the size of a 3x3 convolution, otherwise there is none.
static Val conv(Prog* p, Val x, NSString* w, NSString* bias, int out, int kh, int kw, int pad, int sh, int sw, NSString* name) {
  int st[2] = {sh, sw}, pd[4] = {pad, pad, pad, pad}, one[2] = {1, 1};
  NSMutableDictionary* a = [@{
    @"x" : @[ x.name ],
    @"weight" : @[ w ],
    @"strides" : @[ ints(p, 2, st) ],
    @"pad_type" : @[ constant(p, text(pad ? @"custom" : @"valid"), STRING, 0, NULL) ],
    @"pad" : @[ ints(p, 4, pd) ],
    @"dilations" : @[ ints(p, 2, one) ],
    @"groups" : @[ ints(p, 0, one) ],
  } mutableCopy];
  if (bias) a[@"bias"] = @[ bias ];
  return emit(p, @"conv", a, out, (x.h + 2 * pad - kh) / sh + 1, (x.w + 2 * pad - kw) / sw + 1, name);
}

// ---- layers, reading the weights in the order of gpu.m ----------------------

typedef struct {
  const float* w;
  size_t at;
} Src;

static NSString* bias(Prog* p, Src* s, int n) {
  NSString* name;
  __fp16* b = half_blob(p, 1, &n, &name);
  for (int i = 0; i < n; i++) b[i] = (__fp16)s->w[s->at + i];
  s->at += n;
  return name;
}

static Val conv3(Prog* p, Src* s, Val x, int out) {
  int d[4] = {out, x.c, 3, 3};
  NSString* name;
  size_t n = (size_t)out * x.c * 9;
  __fp16* w = half_blob(p, 4, d, &name);
  for (size_t i = 0; i < n; i++) w[i] = (__fp16)s->w[s->at + i];
  s->at += n;
  return conv(p, x, name, bias(p, s, out), out, 3, 3, 1, 1, 1, nil);
}

// y = x W + c with W stored as [in, out]: a 1x1 convolution. `from` tells
// which stored input feeds channel i of x (-1: none); NULL = the same.
static Val dense(Prog* p, Src* s, Val x, int in, int out, const int* from) {
  int d[4] = {out, x.c, 1, 1};
  NSString* name;
  __fp16* w = half_blob(p, 4, d, &name);
  const float* src = s->w + s->at;
  for (int i = 0; i < x.c; i++) {
    int k = from ? from[i] : i;
    if (k < 0) continue;  // the file is made of zeros
    for (int o = 0; o < out; o++) w[(size_t)o * x.c + i] = (__fp16)src[(size_t)k * out + o];
  }
  s->at += (size_t)in * out;
  return conv(p, x, name, bias(p, s, out), out, 1, 1, 0, 1, 1, nil);
}

// 1x1 convolution with weights [out, in]
static Val conv1(Prog* p, Src* s, Val x, int out, NSString* out_name) {
  int d[4] = {out, x.c, 1, 1};
  NSString* name;
  size_t n = (size_t)out * x.c;
  __fp16* w = half_blob(p, 4, d, &name);
  for (size_t i = 0; i < n; i++) w[i] = (__fp16)s->w[s->at + i];
  s->at += n;
  return conv(p, x, name, bias(p, s, out), out, 1, 1, 0, 1, 1, out_name);
}

// The same without a bias; `turned`: weights are stored as [in, out].
static Val plain(Prog* p, Src* s, Val x, int out, int turned) {
  int d[4] = {out, x.c, 1, 1};
  NSString* name;
  __fp16* w = half_blob(p, 4, d, &name);
  for (int o = 0; o < out; o++)
    for (int i = 0; i < x.c; i++)
      w[(size_t)o * x.c + i] = (__fp16)s->w[s->at + (turned ? (size_t)i * out + o : (size_t)o * x.c + i)];
  s->at += (size_t)out * x.c;
  return conv(p, x, name, nil, out, 1, 1, 0, 1, 1, nil);
}

static Val reshape(Prog* p, Val x, int c, int h, int w) {
  int d[4] = {1, c, h, w};
  return emit(p, @"reshape", @{@"x" : @[ x.name ], @"shape" : @[ ints(p, 4, d) ]}, c, h, w, nil);
}

// The largest value or the sum of each line
static Val along(Prog* p, NSString* kind, Val x) {
  int axis = 3;
  return emit(p, kind, @{@"x" : @[ x.name ], @"axes" : @[ ints(p, 1, &axis) ], @"keep_dims" : @[ boolean(p, 1) ]}, x.c, x.h, 1, nil);
}

static Val join(Prog* p, NSArray<NSString*>* parts, int axis, int c, int h, int w) {
  return emit(p, @"concat", @{@"values" : parts, @"axis" : @[ ints(p, 0, &axis) ], @"interleave" : @[ boolean(p, 0) ]}, c, h, w, nil);
}

// Channels at .. at + n
static Val channels(Prog* p, Val x, int at, int n) {
  int from[4] = {0, at, 0, 0}, to[4] = {1, at + n, x.h, x.w};
  return emit(p, @"slice_by_index", @{@"x" : @[ x.name ], @"begin" : @[ ints(p, 4, from) ], @"end" : @[ ints(p, 4, to) ]}, n, x.h, x.w, nil);
}

// The same layers for every player, who also see the sum over all of them: the
// players of a position stand below each other.
static Val players(Prog* p, Src* s, NetShape n, Val flat) {
  int P = n.players, E = n.seats, B = flat.w, shared = n.first - P * n.per, high = 2;
  NSMutableArray *a = [NSMutableArray new], *b = [NSMutableArray new];
  for (int i = 0; i < P; i++) {
    [a addObject:channels(p, flat, i * n.per, n.per).name];
    [b addObject:channels(p, flat, n.first + i * n.per_x, n.per_x).name];
  }
  Val x = concat(p, join(p, a, 2, n.per, P, B), join(p, b, 2, n.per_x, P, B), nil);
  x = plain(p, s, x, 2 * E, 1);
  Val y = plain(p, s, channels(p, flat, P * n.per, shared), 2 * E, 1);
  int d[4] = {1, 2 * E, P, 1};
  NSString* c;
  __fp16* w = half_blob(p, 4, d, &c);
  for (int i = 0; i < P; i++)
    for (int k = 0; k < 2 * E; k++) w[k * P + i] = (__fp16)s->w[s->at + i * 2 * E + k];
  s->at += P * 2 * E;
  x = relu(p, binary(p, @"add", binary(p, @"add", x, y.name), c));
  x = relu(p, dense(p, s, x, 2 * E, E, NULL));
  for (int k = 0; k < n.seat_layers; k++) {
    y = plain(p, s, x, 2 * E, 1);
    Val sum = emit(p, @"reduce_sum", @{@"x" : @[ x.name ], @"axes" : @[ ints(p, 1, &high) ], @"keep_dims" : @[ boolean(p, 1) ]}, E, 1, B, nil);
    y = relu(p, binary(p, @"add", y, dense(p, s, sum, E, 2 * E, NULL).name));
    x = binary(p, @"add", x, dense(p, s, y, 2 * E, E, NULL).name);
  }
  return x;
}

// Cells of sh x sw blocks become channels: channel (c, i, j) = cell (i, j) of c.
static Val shuffle(Prog* p, Val x, int sh, int sw) {
  int out = x.c * sh * sw, d[4] = {out, x.c, sh, sw};
  NSString* name;
  __fp16* w = half_blob(p, 4, d, &name);
  for (int c = 0; c < x.c; c++)
    for (int k = 0; k < sh * sw; k++) w[((size_t)(c * sh * sw + k) * x.c + c) * sh * sw + k] = 1;
  return conv(p, x, name, nil, out, sh, sw, 0, sh, sw, nil);
}

// One value per position to one per column of its board
static Val spread(Prog* p, Val x, int tile) {
  int one = 1;
  return emit(p, @"upsample_nearest_neighbor",
              @{@"x" : @[ x.name ],
                @"scale_factor_height" : @[ ints(p, 0, &one) ],
                @"scale_factor_width" : @[ ints(p, 0, &tile) ]},
              x.c, x.h, x.w * tile, nil);
}

// ---- the network of aoi/model3.py: a row for each player ---------------------
//
// The players of a position stand below each other, the positions of a batch
// side by side. What is summed over the players goes through pooling: the sum
// and the maximum of a tensor are several times slower here.

// Result as large as the larger of the two in every direction
static Val broad(Prog* p, NSString* kind, Val x, Val y) {
  return emit(p, kind, @{@"x" : @[ x.name ], @"y" : @[ y.name ]}, x.c > y.c ? x.c : y.c, x.h > y.h ? x.h : y.h, x.w > y.w ? x.w : y.w, nil);
}

static Val number(Prog* p, float v) {
  int one[4] = {1, 1, 1, 1};
  NSString* n;
  *half_blob(p, 4, one, &n) = (__fp16)v;
  return (Val){n, 1, 1, 1};
}

// Mean or largest value of blocks of h x w that do not overlap
static Val pooled(Prog* p, NSString* kind, Val x, int h, int w) {
  int size[2] = {h, w}, none[4] = {0};
  NSMutableDictionary* a = [@{
    @"x" : @[ x.name ],
    @"kernel_sizes" : @[ ints(p, 2, size) ],
    @"strides" : @[ ints(p, 2, size) ],
    @"pad_type" : @[ constant(p, text(@"valid"), STRING, 0, NULL) ],
    @"pad" : @[ ints(p, 4, none) ],
    @"ceil_mode" : @[ boolean(p, 0) ],
  } mutableCopy];
  if ([kind isEqualToString:@"avg_pool"]) a[@"exclude_padding_from_average"] = @[ boolean(p, 0) ];
  return emit(p, kind, a, x.c, x.h / h, x.w / w, nil);
}

static Val total(Prog* p, Val x) {  // over the channels
  int axis = 1;
  return emit(p, @"reduce_sum", @{@"x" : @[ x.name ], @"axes" : @[ ints(p, 1, &axis) ], @"keep_dims" : @[ boolean(p, 1) ]}, 1, x.h, x.w, nil);
}

// An operation on tensors of any four sizes, and its name
static NSString* free_form(Prog* p, NSString* kind, NSDictionary<NSString*, NSArray<NSString*>*>* args, int a, int b, int c, int d) {
  int dims[4] = {a, b, c, d};
  NSString* n = fresh(p, kind);
  Msg* op = [Msg new];
  str(op, 1, kind);
  for (NSString* k in [args.allKeys sortedArrayUsingSelector:@selector(compare:)]) arg(op, k, args[k]);
  sub(op, 3, named(n, HALF, 4, dims));
  entry(op, 5, @"name", text(n));
  sub(p->ops, 3, op);
  return n;
}

static NSString* sized(Prog* p, NSString* x, int a, int b, int c, int d) {
  int dims[4] = {a, b, c, d};
  return free_form(p, @"reshape", @{@"x" : @[ x ], @"shape" : @[ ints(p, 4, dims) ]}, a, b, c, d);
}

// Boards side by side, [1, C, 9, 18 B], to one line for each channel of a board: [B, 1, C, 162]
static NSString* boards(Prog* p, Val x, int B) {
  int tile = x.w / B, order[4] = {2, 0, 1, 3};
  NSString* n = sized(p, x.name, x.c, x.h, B, tile);
  n = free_form(p, @"transpose", @{@"x" : @[ n ], @"perm" : @[ ints(p, 4, order) ]}, B, x.c, x.h, tile);
  return sized(p, n, B, 1, x.c, x.h * tile);
}

// A 1x1 convolution with weights stored as [in, out]: channel i of x is input from[i], times[i] times
// as large as in the network that was taught (-1: nothing).
static Val scaled(Prog* p, Src* s, Val x, int in, int out, const int* from, const float* times, int biased) {
  int d[4] = {out, x.c, 1, 1};
  NSString* name;
  __fp16* w = half_blob(p, 4, d, &name);
  const float* src = s->w + s->at;
  for (int i = 0; i < x.c; i++)
    if (from[i] >= 0)
      for (int o = 0; o < out; o++) w[(size_t)o * x.c + i] = (__fp16)(src[(size_t)from[i] * out + o] * times[i]);
  s->at += (size_t)in * out;
  return conv(p, x, name, biased ? bias(p, s, out) : nil, out, 1, 1, 0, 1, 1, nil);
}

// The map as each player sees it, read by the layer `eye`: sums over four parts of the map (his
// buildings, the hexes in his reach, his free home land there, his free home land others reach) of the
// planes, of what the tower found and of what is beside a hex. x: the tower, without the spare columns.
static Val view(Prog* p, Src* q, NetShape s, Val hex, Val x, Val board, int B) {
  int P = s.players, C = s.channels, N = s.planes + C, all = N + 3 * P, high = hex.h, wide = hex.w;
  Val built = channels(p, hex, BUILT, P), reach = channels(p, hex, REACH, P), one = number(p, 1);
  Val taken = binary(p, @"add", total(p, built), channels(p, hex, NEUTRAL, 1).name);
  Val empty = broad(p, @"sub", board, binary(p, @"minimum", taken, one.name));
  NSMutableArray *home = [@[ binary(p, @"mul", channels(p, hex, HOME, 1), empty.name).name ] mutableCopy];
  NSMutableArray *near = [@[ binary(p, @"mul", channels(p, hex, NEAR, 1), empty.name).name ] mutableCopy];
  for (int i = 0; i < P - 1; i++) {
    [home addObject:channels(p, hex, OTHERS + 2 * i, 1).name];
    [near addObject:channels(p, hex, OTHERS + 2 * i + 1, 1).name];
  }
  Val h = join(p, home, 1, P, high, wide), n = join(p, near, 1, P, high, wide);
  Val rivals = broad(p, @"sub", total(p, reach), reach), also = binary(p, @"minimum", rivals, one.name);
  // own buildings on the six neighbours of a hex; the spare column is the edge between the boards
  int d[4] = {P, P, 3, 3};
  NSString* ring;
  __fp16* w = half_blob(p, 4, d, &ring);
  for (int i = 0; i < P; i++)
    for (int k = 0; k < 9; k++) w[(i * P + i) * 9 + k] = k == 0 || k == 4 || k == 8 ? 0 : 1;
  Val beside = conv(p, built, ring, nil, P, 3, 3, 1, 1, 1, nil), others = broad(p, @"sub", total(p, beside), beside);
  Val rh = binary(p, @"mul", reach, h.name), rn = binary(p, @"mul", reach, n.name);
  Val masks = join(p, @[ built.name, reach.name, rh.name, binary(p, @"mul", h, also.name).name ], 1, MASKS * P, high, wide);
  Val what = join(p, @[ hex.name, x.name, beside.name, others.name, rivals.name ], 1, all, high, wide);
  NSString* sums = free_form(p, @"matmul", @{@"x" : @[ boards(p, masks, B) ], @"y" : @[ boards(p, what, B) ], @"transpose_x" : @[ boolean(p, 0) ], @"transpose_y" : @[ boolean(p, 1) ]},
                             B, 1, MASKS * P, all);
  // [B, 1, mask * P + player, channel] to [1, mask * all + channel, player, B]
  int order[4] = {1, 3, 2, 0};
  sums = free_form(p, @"transpose", @{@"x" : @[ sized(p, sums, B, MASKS, P, all) ], @"perm" : @[ ints(p, 4, order) ]}, MASKS, all, P, B);
  Val seen = {sized(p, sums, 1, MASKS * all, P, B), MASKS * all, P, B};
  // of what is beside a hex a player only gets his own
  int e[4] = {1, seen.c, P, 1};
  NSString* mine;
  w = half_blob(p, 4, e, &mine);
  for (int c = 0; c < seen.c; c++)
    for (int i = 0; i < P; i++) w[c * P + i] = c % all < N || (c % all - N) % P == i;
  seen = binary(p, @"mul", seen, mine);
  Val counts = join(p, @[ rh.name, rn.name, binary(p, @"mul", rh, also.name).name, binary(p, @"mul", rn, also.name).name ], 1, MASKS * P, high, wide);
  counts = reshape(p, pooled(p, @"avg_pool", counts, high, wide / B), MASKS, P, B);
  seen = concat(p, seen, counts, nil);
  // the numbers of the view in the order they were taught in, and how large
  static const float part[MASKS] = {0.2, 0.1, 0.3, 0.3};
  int* from = malloc(sizeof(int) * seen.c);
  float* times = malloc(sizeof(float) * seen.c);
  for (int c = 0; c < MASKS * all; c++) {
    int k = c / all, i = c % all;
    from[c] = i < N ? k * N + i : MASKS * N + k * 3 + (i - N) / P;
    times[c] = part[k];
  }
  for (int k = 0; k < MASKS; k++) {
    from[MASKS * all + k] = MASKS * N + MASKS * 3 + k;
    times[MASKS * all + k] = 0.2 * high * wide / B;
  }
  Val r = relu(p, scaled(p, q, seen, MASKS * (N + 4), s.seats, from, times, 1));
  free(from);
  free(times);
  return r;
}

// Everything behind the hex tower. t: the cells of the board as channels, from[c]: which one channel c is
// (-1: none). Writes the names of the answers: scores of the actions and the rest.
static void rows(Prog* p, Src* q, NetShape s, Val hex, Val flat, Val acts, Val x, Val t, const int* cell, Val board, int B, Val out[3]) {
  int P = s.players, D = s.acts, W = s.width, C = s.channels, space = s.rows * s.cols, own_n = s.per + s.per_x, told = s.value_out / P;
  int shared = s.first - P * s.per, legal_at = s.first + P * s.per_x, legal = s.flat - legal_at;
  Val e = plain(p, q, acts, D, 0);
  Val r = relu(p, e);
  r = concat(p, along(p, @"reduce_max", r), binary(p, @"mul", along(p, @"reduce_sum", r), number(p, 0.05).name), nil);
  Val now = reshape(p, plain(p, q, r, W, 1), W, 1, B);
  int* from = malloc(sizeof(int) * (legal + t.c));
  float* times = malloc(sizeof(float) * (legal + t.c));
  for (int i = 0; i < legal + t.c; i++) from[i] = i < legal ? i : cell[i - legal] < 0 ? -1 : legal + cell[i - legal], times[i] = 1;
  now = binary(p, @"add", now, scaled(p, q, concat(p, channels(p, flat, legal_at, legal), t, nil), legal + s.squeeze * space, W, from, times, 0).name);
  free(from);
  free(times);
  int d[4] = {1, 1, P, 1};
  NSString* decider;
  *half_blob(p, 4, d, &decider) = 1;
  now = broad(p, @"mul", now, (Val){decider, 1, P, 1});
  NSMutableArray *a = [NSMutableArray new], *b = [NSMutableArray new];
  for (int i = 0; i < P; i++) {
    [a addObject:channels(p, flat, i * s.per, s.per).name];
    [b addObject:channels(p, flat, s.first + i * s.per_x, s.per_x).name];
  }
  Val own = concat(p, join(p, a, 2, s.per, P, B), join(p, b, 2, s.per_x, P, B), nil), there = channels(p, own, 0, 1);
  Val table = channels(p, flat, P * s.per, shared);
  t = plain(p, q, own, W, 1);
  t = broad(p, @"add", t, plain(p, q, table, W, 1));
  t = binary(p, @"add", t, now.name);
  Val v = view(p, q, s, hex, x, board, B);
  t = binary(p, @"add", t, plain(p, q, v, W, 1).name);
  int f[4] = {1, W, P, 1};
  NSString* seat;
  __fp16* w = half_blob(p, 4, f, &seat);
  for (int i = 0; i < P; i++)
    for (int k = 0; k < W; k++) w[k * P + i] = (__fp16)q->w[q->at + i * W + k];
  q->at += P * W;
  t = binary(p, @"mul", relu(p, binary(p, @"add", t, seat)), there.name);
  int* same = malloc(sizeof(int) * 2 * W);
  float* fives = malloc(sizeof(float) * 2 * W);  // a mean over the players stands for their sum
  for (int i = 0; i < 2 * W; i++) same[i] = i, fives[i] = i < W ? P : 1;
  for (int k = 0; k < s.layers; k++) {
    Val u = plain(p, q, t, W, 1);
    Val g = scaled(p, q, concat(p, pooled(p, @"avg_pool", t, P, 1), pooled(p, @"max_pool", t, P, 1), nil), 2 * W, W, same, fives, 1);
    t = binary(p, @"add", t, binary(p, @"mul", relu(p, broad(p, @"add", u, g)), there.name).name);
  }
  free(same);
  free(fives);
  // moves from the row of the player who decides, the forecast of a player from his own
  int first[4] = {0, 0, 0, 0}, last[4] = {1, W, 1, B};
  Val me = emit(p, @"slice_by_index", @{@"x" : @[ t.name ], @"begin" : @[ ints(p, 4, first) ], @"end" : @[ ints(p, 4, last) ]}, W, 1, B, nil);
  Val c = spread(p, dense(p, q, me, W, C, NULL), x.w / B);
  out[0] = conv1(p, q, relu(p, binary(p, @"add", x, c.name)), s.hex_out, @"policy");
  Val global = dense(p, q, me, W, s.global_out, NULL);
  v = dense(p, q, relu(p, dense(p, q, t, W, s.seat_layers, NULL)), s.seat_layers, told, NULL);
  Val later = binary(p, @"mul", own, channels(p, table, LEFT, 1).name);
  v = binary(p, @"add", v, dense(p, q, concat(p, own, later, nil), 2 * own_n, told, NULL).name);
  c = reshape(p, dense(p, q, me, W, D, NULL), D, B, 1);
  Val h = relu(p, binary(p, @"add", e, c.name));
  h = binary(p, @"add", h, relu(p, conv1(p, q, h, D, nil)).name);
  out[2] = conv1(p, q, h, 1, @"moves");
  out[1] = concat(p, global, reshape(p, v, s.value_out, 1, B), @"rest");
}

static Msg* feature(NSString* name, Val v) {
  Msg* dims = [Msg new];
  int d[4] = {1, v.c, v.h, v.w};
  for (int i = 0; i < 4; i++) varint(dims, d[i]);
  Msg* a = [Msg new];
  sub(a, 1, dims);
  num(a, 2, MLMultiArrayDataTypeFloat16);
  Msg* f = [Msg new];
  str(f, 1, name);
  sub(f, 3, wrap(5, a));
  return f;
}

// The model file around the operations of a program; `moves` only counts if there are layers for the actions.
static NSData* packed(Prog* p, Msg* ops, NSMutableData* blob, Val hex, Val flat, Val acts, Val ph, Val rest, Val moves) {
  int acts_in = moves.name != nil;
  uint32_t head[2] = {(uint32_t)p->blobs, 2};  // number of blobs, format version
  [blob replaceBytesInRange:NSMakeRange(0, 8) withBytes:head];

  Msg* block = [Msg new];
  str(block, 2, ph.name);
  str(block, 2, rest.name);
  if (acts_in) str(block, 2, moves.name);
  [block appendData:ops];
  Msg* func = [Msg new];
  sub(func, 1, tensor(hex));
  sub(func, 1, tensor(flat));
  if (acts_in) sub(func, 1, tensor(acts));
  str(func, 2, @"CoreML6");  // operation set of macOS 13
  entry(func, 3, @"CoreML6", block);
  Msg* prg = [Msg new];
  num(prg, 1, 1);
  entry(prg, 2, @"main", func);
  Msg* desc = [Msg new];
  sub(desc, 1, feature(hex.name, hex));
  sub(desc, 1, feature(flat.name, flat));
  if (acts_in) sub(desc, 1, feature(acts.name, acts));
  sub(desc, 10, feature(ph.name, ph));
  sub(desc, 10, feature(rest.name, rest));
  if (acts_in) sub(desc, 10, feature(moves.name, moves));
  Msg* model = [Msg new];
  num(model, 1, 7);  // specification version of macOS 13: half precision inputs and outputs
  sub(model, 2, desc);
  sub(model, 502, prg);
  return model;
}

// The whole model file; the weights go to `blob`.
static NSData* program(AoiAne* a, const float* weights, NSMutableData* blob) {
  NetShape s = a->s;
  int B = a->batch, C = s.channels, W = s.width, cells = s.rows * s.cols, tile = s.cols + 1;
  NSMutableArray* names = [NSMutableArray new];
  Msg* ops = [Msg new];
  [blob setLength:64];
  Prog prog = {names, ops, blob, 0}, *p = &prog;
  Src src = {weights, 0}, *q = &src;
  Val hex = {@"hex", s.planes, s.rows, tile * B}, flat = {@"flat", s.flat, 1, B};

  // 1 on the boards, 0 on the columns between them
  int md[4] = {1, 1, 1, tile * B};
  NSString* mask;
  __fp16* m = half_blob(p, 4, md, &mask);
  for (int i = 0; i < tile * B; i++) m[i] = i % tile < s.cols;

  Val x = conv3(p, q, hex, C);
  Val y = spread(p, dense(p, q, flat, s.flat, C, NULL), tile);
  x = binary(p, @"mul", relu(p, binary(p, @"add", x, y.name)), mask);
  for (int k = 0; k < s.blocks; k++) {
    y = binary(p, @"mul", relu(p, conv3(p, q, x, C)), mask);
    x = relu(p, binary(p, @"add", conv3(p, q, y, C), x.name));
    // after the last block only 1x1 layers follow, which never mix columns,
    // or sums over whole boards
    if (k + 1 < s.blocks || s.own_rows) x = binary(p, @"mul", x, mask);
  }

  // squeeze and the first move of cells to channels in one step
  int sq = s.squeeze, fd[4] = {sq * 9, C, 3, 3}, fb = sq * 9;
  NSString *fw, *fc;
  __fp16* w = half_blob(p, 4, fd, &fw);
  for (int z = 0; z < sq; z++)
    for (int k = 0; k < 9; k++)
      for (int c = 0; c < C; c++) w[((size_t)(z * 9 + k) * C + c) * 9 + k] = (__fp16)src.w[src.at + (size_t)z * C + c];
  src.at += (size_t)sq * C;
  w = half_blob(p, 1, &fb, &fc);
  for (int k = 0; k < fb; k++) w[k] = (__fp16)src.w[src.at + k / 9];
  src.at += sq;
  Val t = relu(p, conv(p, x, fw, fc, sq * 9, 3, 3, 0, 3, 3, nil));
  t = shuffle(p, shuffle(p, t, 3, 3), 1, 2);
  // where each cell has got to
  int* from = malloc(sizeof(int) * (s.flat + t.c));
  for (int i = 0; i < s.flat; i++) from[i] = i;
  for (int z = 0; z < sq; z++)
    for (int r = 0; r < s.rows; r++)
      for (int k = 0; k < tile; k++) {
        int c = z * 9 + r % 3 * 3 + k % 3;
        c = c * 9 + r / 3 % 3 * 3 + k / 3 % 3;
        from[s.flat + c * 2 + k / 9] = k < s.cols ? s.flat + z * cells + r * s.cols + k : -1;
      }
  int D = s.acts;
  Val acts = {@"acts", s.nums - 2, B, s.moves}, e = {nil, 0, 0, 0}, moves = {nil, 0, 0, 0};
  if (s.own_rows) {
    Val out[3];
    for (int i = 0; i < t.c; i++) from[i] = from[s.flat + i] < 0 ? -1 : from[s.flat + i] - s.flat;
    rows(p, q, s, hex, flat, acts, x, t, from, (Val){mask, 1, 1, tile * B}, B, out);
    free(from);
    return packed(p, ops, blob, hex, flat, acts, out[0], out[1], out[2]);
  }
  t = dense(p, q, concat(p, flat, t, nil), s.flat + sq * cells, W, from);
  free(from);
  if (D) {
    e = plain(p, q, acts, D, 0);
    if (s.pool) {
      int one[4] = {1, 1, 1, 1};
      NSString* part;
      *half_blob(p, 4, one, &part) = (__fp16)0.05;
      Val r = relu(p, e);
      r = concat(p, along(p, @"reduce_max", r), binary(p, @"mul", along(p, @"reduce_sum", r), part), nil);
      t = binary(p, @"add", t, reshape(p, plain(p, q, r, W, 1), W, 1, B).name);
    }
  }
  Val each = {nil, 0, 0, 0};
  int P = s.players, E = s.seats;
  if (E) {
    each = players(p, q, s, flat);
    int* place = malloc(sizeof(int) * P * E);  // channel k of player i is at k * P + i
    for (int i = 0; i < P * E; i++) place[i] = i % P * E + i / P;
    int d[4] = {W, P * E, 1, 1};
    NSString* name;
    __fp16* to = half_blob(p, 4, d, &name);
    for (int i = 0; i < P * E; i++)
      for (int o = 0; o < W; o++) to[(size_t)o * P * E + i] = (__fp16)q->w[q->at + (size_t)place[i] * W + o];
    q->at += (size_t)P * E * W;
    free(place);
    t = binary(p, @"add", t, conv(p, reshape(p, each, P * E, 1, B), name, nil, W, 1, 1, 0, 1, 1, nil).name);
  }
  t = relu(p, t);
  for (int k = 0; k < s.layers; k++) t = binary(p, @"add", t, relu(p, dense(p, q, t, W, W, NULL)).name);
  Val ctx = spread(p, dense(p, q, t, W, C, NULL), tile);
  Val ph = conv1(p, q, relu(p, binary(p, @"add", x, ctx.name)), s.hex_out, @"policy");
  Val pg = dense(p, q, t, W, s.global_out, NULL);
  Val v = dense(p, q, relu(p, dense(p, q, t, W, 256, NULL)), 256, s.value_out, NULL);
  if (D) {
    Val c = reshape(p, dense(p, q, t, W, D, NULL), D, B, 1);
    Val h = relu(p, binary(p, @"add", e, c.name));
    if (s.gate) h = binary(p, @"mul", h, reshape(p, dense(p, q, t, W, D, NULL), D, B, 1).name);
    h = binary(p, @"add", h, relu(p, conv1(p, q, h, D, nil)).name);
    moves = conv1(p, q, h, 1, @"moves");
  }
  if (E) {
    Val c = dense(p, q, t, W, OWN, NULL);
    Val h = relu(p, binary(p, @"add", dense(p, q, each, E, OWN, NULL), c.name));
    h = dense(p, q, h, OWN, s.value_out / P, NULL);
    v = binary(p, @"add", v, reshape(p, h, s.value_out, 1, B).name);
  }
  return packed(p, ops, blob, hex, flat, acts, ph, concat(p, pg, v, @"rest"), moves);
}
// ---- between rows and tensors ----------------------------------------------

// n rows of x (stride xs) become columns of y (stride ys): y[c][i] = x[i][c].
// n is rounded up to a multiple of 8.
static void transpose(const uint16_t* x, size_t xs, uint16_t* y, size_t ys, int n, int cols) {
  for (int i = 0; i < n; i += 8) {
    const uint16_t* a = x + i * xs;
    uint16_t* b = y + i;
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
      uint16x8_t r[8], u[8];
      for (int k = 0; k < 8; k++) r[k] = vld1q_u16(a + k * xs + c);
      for (int k = 0; k < 8; k += 2) {
        u[k] = vtrn1q_u16(r[k], r[k + 1]);
        u[k + 1] = vtrn2q_u16(r[k], r[k + 1]);
      }
#define T32(op, p, q) vreinterpretq_u16_u32(op(vreinterpretq_u32_u16(p), vreinterpretq_u32_u16(q)))
#define T64(op, p, q) vreinterpretq_u16_u64(op(vreinterpretq_u64_u16(p), vreinterpretq_u64_u16(q)))
      for (int k = 0; k < 8; k += 4) {
        r[k] = T32(vtrn1q_u32, u[k], u[k + 2]);
        r[k + 1] = T32(vtrn1q_u32, u[k + 1], u[k + 3]);
        r[k + 2] = T32(vtrn2q_u32, u[k], u[k + 2]);
        r[k + 3] = T32(vtrn2q_u32, u[k + 1], u[k + 3]);
      }
      for (int k = 0; k < 4; k++) {
        vst1q_u16(b + (c + k) * ys, T64(vtrn1q_u64, r[k], r[k + 4]));
        vst1q_u16(b + (c + k + 4) * ys, T64(vtrn2q_u64, r[k], r[k + 4]));
      }
    }
    for (; c < cols; c++)
      for (int k = 0; k < 8; k++) b[c * ys + k] = a[k * xs + c];
  }
}

// `lines` lines of 17 values per position, to or from an image with 18 columns
// per position
static inline void line17(const uint16_t* a, uint16_t* b) {
  vst1q_u16(b, vld1q_u16(a));
  vst1q_u16(b + 8, vld1q_u16(a + 8));
  b[16] = a[16];
}

static uint16_t* open_buffer(CVPixelBufferRef b, CVPixelBufferLockFlags how, size_t* stride) {
  CVPixelBufferLockBaseAddress(b, how);
  *stride = CVPixelBufferGetBytesPerRow(b) / 2;
  return CVPixelBufferGetBaseAddress(b);
}

// Copy n values (a multiple of 16) from the cache to main memory. The pairs of
// registers go out without the lines being read in first, which makes this
// several times faster than plain stores.
static inline void stream(uint16_t* to, const uint16_t* from, int n) {
  for (int i = 0; i < n; i += 16)
    __asm__("ldp q0, q1, [%0]\n stnp q0, q1, [%1]" ::"r"(from + i), "r"(to + i) : "v0", "v1", "memory");
}

// Move the 8 rows in `in` to positions at .. at + 7 of the tensors, the flat
// inputs only as far as `wide`.
static void block_in(AoiAne* a, AoiLane* l, const uint16_t* in, uint16_t* wide, int at) {
  int lines = a->s.planes * a->s.rows, flat = a->s.flat;
  uint16_t line[8 * 18] __attribute__((aligned(64))) = {0};
  for (int k = 0; k < lines; k++) {
    for (int j = 0; j < 8; j++) line17(in + j * a->nin + k * 17, line + j * 18);
    stream(l->hexAt + k * l->hexStep + at * 18, line, 8 * 18);
  }
  transpose(in + lines * 17, a->nin, wide + at % 32, 32, 8, flat);
  if (!a->s.acts) return;
  // number c of all actions of a position is one line
  int moves = a->s.moves;
  for (int c = 0; c < a->s.nums - 2; c++)
    for (int j = 0; j < 8; j++)
      stream(l->actsAt + ((size_t)c * a->batch + at + j) * l->actsStep, in + j * a->nin + lines * 17 + flat + c * moves, moves);
}

static void flat_in(AoiAne* a, AoiLane* l, const uint16_t* wide, int at) {
  for (int c = 0; c < a->s.flat; c++) stream(l->flatAt + c * l->flatStep + at, wide + c * 32, 32);
}

static void rows_out(AoiAne* a, AoiLane* l) {
  NetShape s = a->s;
  size_t xs, ys;
  uint16_t* x = open_buffer(l->policy, kCVPixelBufferLock_ReadOnly, &xs);
  uint16_t* y = open_buffer(l->rest, kCVPixelBufferLock_ReadOnly, &ys);
  int lines = s.hex_out * s.rows, n = l->rows, cols = s.global_out + s.value_out;
  for (int i = 0; i < n; i += 32) {
    int m = n - i < 32 ? n - i : 32;
    uint16_t* o = l->out + i * a->nout;
    for (int k = 0; k < lines; k++)
      for (int j = 0; j < m; j++) line17(x + k * xs + (i + j) * 18, o + j * a->nout + k * 17);
    o += lines * 17;
    for (int c = 0; c + 8 <= cols; c += 8) transpose(y + c * ys + i, ys, o + c, a->nout, 8, m);
    for (int c = cols / 8 * 8; c < cols; c++)
      for (int j = 0; j < m; j++) o[j * a->nout + c] = y[c * ys + i + j];
  }
  CVPixelBufferUnlockBaseAddress(l->policy, kCVPixelBufferLock_ReadOnly);
  CVPixelBufferUnlockBaseAddress(l->rest, kCVPixelBufferLock_ReadOnly);
  if (!s.acts) return;
  size_t zs;
  uint16_t* z = open_buffer(l->moves, kCVPixelBufferLock_ReadOnly, &zs);
  for (int i = 0; i < n; i++) memcpy(l->out + (i + 1) * a->nout - s.moves, z + i * zs, s.moves * 2);
  CVPixelBufferUnlockBaseAddress(l->moves, kCVPixelBufferLock_ReadOnly);
}

// ---- the interface -----------------------------------------------------------

static MLMultiArray* surface(int c, int h, int w, CVPixelBufferRef* b) {
  // shared memory of the kind the Neural Engine reads and writes in place
  NSDictionary* at = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
  if (CVPixelBufferCreate(NULL, w, (size_t)c * h, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)at, b))
    return nil;
  CVPixelBufferLockBaseAddress(*b, 0);
  memset(CVPixelBufferGetBaseAddress(*b), 0, CVPixelBufferGetBytesPerRow(*b) * c * h);
  CVPixelBufferUnlockBaseAddress(*b, 0);
  return [[MLMultiArray alloc] initWithPixelBuffer:*b shape:@[ @1, @(c), @(h), @(w) ]];
}

// batch: a multiple of 32 (256 or 512 are good). NULL if this Mac has no Neural
// Engine or the network does not fit the layout.
void* ane_new(const int* shape, int batch, int lanes) {
  @autoreleasepool {
    int found = 0;
    for (id d in MLAllComputeDevices()) found |= [d isKindOfClass:MLNeuralEngineComputeDevice.class];
    AoiAne* a = [AoiAne new];
    memcpy(&a->s, shape, sizeof(NetShape));
    NetShape s = a->s;
    if (!found || s.rows != 9 || s.cols != 17 || batch % 32 || 18 * batch > 16384) return NULL;
    a->batch = batch;
    a->lanes = lanes;
    a->nin = s.planes * 153 + s.flat + (s.acts ? s.moves * s.nums : 0);
    a->nout = s.hex_out * 153 + s.global_out + s.value_out + (s.acts ? s.moves : 0);
    pthread_mutex_init(&a->lock, NULL);
    a->lane = [NSMutableArray new];
    dispatch_queue_attr_t how = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
    for (int i = 0; i <= lanes; i++) {
      AoiLane* l = [AoiLane new];
      l->in = calloc(8 * a->nin, 2);
      l->wide = aligned_alloc(64, (size_t)s.flat * 64);
      l->out = calloc(batch * a->nout, 2);
      MLMultiArray* x = surface(s.planes, 9, 18 * batch, &l->hex);
      MLMultiArray* f = surface(s.flat, 1, batch, &l->flat);
      MLMultiArray* p = surface(s.hex_out, 9, 18 * batch, &l->policy);
      MLMultiArray* r = surface(s.global_out + s.value_out, 1, batch, &l->rest);
      if (!l->in || !l->wide || !l->out || !x || !f || !p || !r) return NULL;
      NSMutableDictionary *feed = [@{@"hex" : x, @"flat" : f} mutableCopy], *back = [@{@"policy" : p, @"rest" : r} mutableCopy];
      if (s.acts) {
        feed[@"acts"] = surface(s.nums - 2, batch, s.moves, &l->acts);
        back[@"moves"] = surface(1, batch, s.moves, &l->moves);
        if (feed.count != 3 || back.count != 3) return NULL;
      }
      l->feed = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:nil];
      l->options = [MLPredictionOptions new];
      l->options.outputBackings = back;
      l->done = dispatch_semaphore_create(0);
      l->queue = dispatch_queue_create("aoi.lane", how);
      [a->lane addObject:l];
    }
    return (void*)CFBridgingRetain(a);
  }
}

static int complete(id<MLFeatureProvider> r, MLPredictionOptions* o) {
  int ok = r != nil;
  for (NSString* k in o.outputBackings) ok = ok && [r featureValueForName:k].multiArrayValue == o.outputBackings[k];
  return ok;
}

static MLModel* open_model(NSURL* files, MLComputeUnits where, NSError** err) {
  MLModelConfiguration* c = [MLModelConfiguration new];
  c.computeUnits = where;
  return [MLModel modelWithContentsOfURL:files configuration:c error:err];
}

// Evaluate a lane on its own thread. Core ML's asynchronous call is not used:
// when a batch fails there, which happens if several programs share the Neural
// Engine, it brings the whole program down (macOS 14.1). This one reports an
// error, and if that goes on the GPU takes over until the next network.
static void start(AoiAne* a, AoiLane* l) {
  dispatch_async(l->queue, ^{
    @autoreleasepool {
      NSError* err = nil;
      for (int k = 0; k < 6; k++) {
        if (complete([l->model predictionFromFeatures:l->feed options:l->options error:&err], l->options)) {
          dispatch_semaphore_signal(l->done);
          return;
        }
        NSLog(@"Neural Engine error: %@", err);
        if (k < 2) {
          usleep(100000);
          continue;
        }
        pthread_mutex_lock(&a->lock);
        MLModel* m = open_model(a->files, k < 4 ? MLComputeUnitsCPUAndGPU : MLComputeUnitsCPUOnly, &err);
        pthread_mutex_unlock(&a->lock);
        if (m) l->model = m;
      }
      // the output still holds an older batch: better to stop than to use it
      abort();
    }
  });
}

static MLModel* build(AoiAne* a, const float* w, NSURL** files, NSError** err) {
  NSFileManager* fm = NSFileManager.defaultManager;
  NSURL* dir = [[NSURL fileURLWithPath:NSTemporaryDirectory()]
      URLByAppendingPathComponent:[NSString stringWithFormat:@"aoi-%@.mlpackage", NSUUID.UUID.UUIDString]];
  NSURL* data = [dir URLByAppendingPathComponent:@"Data/com.apple.CoreML"];
  NSMutableData* blob = [NSMutableData new];
  NSData* spec = program(a, w, blob);
  NSDictionary* (^item)(NSString*, NSString*) = ^(NSString* name, NSString* what) {
    return @{@"author" : @"com.apple.CoreML", @"description" : what, @"name" : name, @"path" : [@"com.apple.CoreML/" stringByAppendingString:name]};
  };
  NSString *id1 = NSUUID.UUID.UUIDString, *id2 = NSUUID.UUID.UUIDString;
  NSDictionary* manifest = @{
    @"fileFormatVersion" : @"1.0.0",
    @"itemInfoEntries" : @{id1 : item(@"model.mlmodel", @"CoreML Model Specification"), id2 : item(@"weights", @"CoreML Model Weights")},
    @"rootModelIdentifier" : id1,
  };
  MLModel* m = nil;
  if ([fm createDirectoryAtURL:[data URLByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:err] &&
      [spec writeToURL:[data URLByAppendingPathComponent:@"model.mlmodel"] options:0 error:err] &&
      [blob writeToURL:[data URLByAppendingPathComponent:@"weights/weight.bin"] options:0 error:err] &&
      [[NSJSONSerialization dataWithJSONObject:manifest options:0 error:err] writeToURL:[dir URLByAppendingPathComponent:@"Manifest.json"]
                                                                                options:0
                                                                                  error:err]) {
    blob = nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    *files = [MLModel compileModelAtURL:dir error:err];
#pragma clang diagnostic pop
    if (*files) m = open_model(*files, MLComputeUnitsCPUAndNeuralEngine, err);
  }
  [fm removeItemAtURL:dir error:nil];
  return m;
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

static size_t weights_needed(NetShape s) {
  size_t C = s.channels, W = s.width, cells = s.rows * s.cols, need = 0;
  need += s.planes * C * 9 + C + s.flat * C + C;
  need += s.blocks * 2 * (C * C * 9 + C);
  need += C * s.squeeze + s.squeeze;
  if (s.own_rows) return need + row_weights(s);
  need += (s.flat + s.squeeze * cells) * W + W + s.layers * (W * W + W);
  need += W * C + C + C * s.hex_out + s.hex_out;
  need += W * s.global_out + s.global_out + W * 256 + 256 + 256 * s.value_out + s.value_out;
  return need + more_weights(s);
}

// Replace the network; takes 2 to 5 seconds, during which batches run on with
// the old one. Call it from one thread at a time, and not from one of low
// priority: the system's compiler inherits that and may take a minute. Returns
// the number of weights the shape needs, and 0 if Core ML did not put the
// network on the Neural Engine; the old one then stays. The system keeps about
// 16 MB on disk for every network until its own daily clean-up.
size_t ane_load(void* h, const float* w, size_t count) {
  @autoreleasepool {
    AoiAne* a = (__bridge AoiAne*)h;
    size_t need = weights_needed(a->s);
    if (need != count) return need;
    NSError* err = nil;
    NSURL* files = nil;
    MLModel* m = build(a, w, &files, &err);
    double took = 0, own = 1;
    if (m) {
      // The first run is slow, so it is done here. If the Neural Engine cannot
      // take a program, Core ML silently runs it on the CPU. The time of a batch
      // does not tell: here it queues behind those of other lanes and programs.
      // But on the CPU this thread does the work itself (7 ms for 64 positions,
      // 50 for 256), and for the Neural Engine it only waits (.1 to .5 ms).
      AoiLane* l = a->lane[a->lanes];
      for (int i = 0; i < 10 && own > fmax(1e-3, 0.3 * took); i++) {
        uint64_t t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW), c = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        if (complete([m predictionFromFeatures:l->feed options:l->options error:&err], l->options)) {
          took = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t) * 1e-9;
          own = (clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - c) * 1e-9;
        } else {
          usleep(200000);
        }
      }
    }
    if (own > fmax(1e-3, 0.3 * took)) {
      NSLog(@"network not on the Neural Engine: %@, %.1f of %.1f ms per batch are work of the processor", err, own * 1e3, took * 1e3);
      if (files) [NSFileManager.defaultManager removeItemAtURL:files error:nil];
      return 0;
    }
    NSMutableArray<MLModel*>* copies = [NSMutableArray new];
    for (int i = 0; i < a->lanes; i++) {
      MLModel* copy = open_model(files, MLComputeUnitsCPUAndNeuralEngine, &err);
      if (!copy) {
        NSLog(@"cannot open the network once more: %@", err);
        [NSFileManager.defaultManager removeItemAtURL:files error:nil];
        return 0;
      }
      [copies addObject:copy];
    }
    pthread_mutex_lock(&a->lock);
    NSURL* old = a->files;
    a->files = files;
    pthread_mutex_unlock(&a->lock);
    for (int i = 0; i < a->lanes; i++) {
      AoiLane* l = a->lane[i];
      dispatch_sync(l->queue, ^{ l->model = copies[i]; });  // after the batch under way
    }
    if (old) [NSFileManager.defaultManager removeItemAtURL:old error:nil];
    return need;
  }
}

// Begin a batch. With `rows` it will come in blocks, see ane_block.
void ane_open(void* h, int lane, int rows) {
  AoiAne* a = (__bridge AoiAne*)h;
  AoiLane* l = a->lane[lane];
  l->hexAt = open_buffer(l->hex, 0, &l->hexStep);
  l->flatAt = open_buffer(l->flat, 0, &l->flatStep);
  if (a->s.acts) l->actsAt = open_buffer(l->acts, 0, &l->actsStep);
  l->rows = rows;
  l->blocks = rows > 0;
}

// Positions at .. at + n - 1 of a batch, from rows one after the other: at is a
// multiple of 32, n at most 32, and there is room for a multiple of 8 rows in x.
// `wide`: room for 32 times the flat inputs. Several threads may bring blocks.
void ane_block(void* h, int lane, int at, int n, const uint16_t* x, uint16_t* wide) {
  AoiAne* a = (__bridge AoiAne*)h;
  AoiLane* l = a->lane[lane];
  for (int i = 0; i < n; i += 8) block_in(a, l, x + i * a->nin, wide, at + i);
  flat_in(a, l, wide, at);
  __asm__("dmb ish" ::: "memory");  // streamed lines are weakly ordered
}

// Where to write the inputs of position i of a lane. Positions come in order,
// 0, 1, 2, ..; a row may only be touched until the next one is asked for.
uint16_t* ane_row(void* h, int lane, int i) {
  AoiAne* a = (__bridge AoiAne*)h;
  AoiLane* l = a->lane[lane];
  if (i == 0) {
    ane_open(h, lane, 0);
  } else if (i != l->rows) {
    NSLog(@"row %d after row %d", i, l->rows - 1);
    abort();
  } else if (i % 8 == 0) {
    block_in(a, l, l->in, l->wide, i - 8);
    if (i % 32 == 0) flat_in(a, l, l->wide, i - 32);
  }
  l->rows = i + 1;
  return l->in + i % 8 * a->nin;
}

// Output rows, valid between ane_wait and the next ane_wait of the lane.
uint16_t* ane_output(void* h, int lane) { return ((__bridge AoiAne*)h)->lane[lane]->out; }

// Evaluate the rows written since ane_row(.., 0). The time is that of a full
// batch, whatever their number.
void ane_submit(void* h, int lane, int rows) {
  @autoreleasepool {
    AoiAne* a = (__bridge AoiAne*)h;
    AoiLane* l = a->lane[lane];
    if (rows != l->rows || !rows) {
      NSLog(@"%d rows submitted, %d written", rows, l->rows);
      abort();
    }
    if (!l->blocks) {
      block_in(a, l, l->in, l->wide, (rows - 1) / 8 * 8);
      flat_in(a, l, l->wide, (rows - 1) / 32 * 32);
      __asm__("dmb ish" ::: "memory");
    }
    CVPixelBufferUnlockBaseAddress(l->hex, 0);
    CVPixelBufferUnlockBaseAddress(l->flat, 0);
    if (a->s.acts) CVPixelBufferUnlockBaseAddress(l->acts, 0);
    start(a, l);
  }
}

void ane_wait(void* h, int lane) {
  @autoreleasepool {
    AoiAne* a = (__bridge AoiAne*)h;
    AoiLane* l = a->lane[lane];
    dispatch_semaphore_wait(l->done, DISPATCH_TIME_FOREVER);
    rows_out(a, l);
  }
}

void ane_free(void* h) { CFBridgingRelease(h); }
