// The network of aoi/model3.py on the GPU with the kernels of rows.metal; the calls are those of gpu.m,
// which runs all other networks. MPSGraph needs the CPU for 1.8 ms to put a batch of 256 rows together
// and the GPU for 3; here it is .1 and 1.5 ms.
//
// A batch that finds the GPU busy waits, and all that wait go together in one run of up to 1,024 rows:
// where one stage ends and the next begins the GPU is not full, and a run has 16 of them whatever its
// size. A quarter of the 2.2 ms that 256 rows took by themselves went that way.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>

enum { TALL = 9, BROAD = 17, HEXES = TALL * BROAD };
/// The map with empty places around it, as in rows.metal: length of a line, hex 0, all places.
enum { LINE = 18, FIRST = 19, SPACE = 200 };
enum { MOST_LAYERS = 16, MOST_PLANES = 96 };
/// Room for a hex in the list of its numbers, in halves.
enum { LIST = 2 * 96 };
/// Rows that go together at most, and how many runs are on their way: one that works and one that waits.
enum { TOGETHER = 1024, AFOOT = 2 };
enum { FEWEST = 2, MOST = 5 };  // players of a table

/// The kernels, in the order they run. Those from VIEW on come for 2, 3, 4 and 5 players.
typedef enum { OPEN_MAP, OPEN_FLAT, PRESENT, ACT, TINT, STEM, POOL, CONV1, CONV2, SQUEEZE, ME, ON_HEXES, OTHERS, MOVES, VIEW, MEET, EYE, JOIN, LAYER, FAR, FATE, KERNELS } Kernel;
static NSString* const NAMES[KERNELS] = {@"open_map", @"open_flat", @"present", @"act", @"tint", @"stem", @"pool", @"conv1", @"conv2", @"cells", @"me", @"hexes",
                                         @"others", @"moves", @"view", @"meet", @"eye", @"join", @"layer", @"far", @"fate"};

/// `Arch::shape` in net.rs.
typedef struct {
  int planes, rows, cols, flat, channels, blocks, squeeze, width, layers, hex_out, global_out, value_out, moves, nums, acts, pool, gate, eye, far, players, per,
      per_x, first, own_rows;
} RowShape;

/// Where the weights of every kernel are in the one buffer, in halves.
typedef struct {
  size_t count, land, tint, stem, stem_c, conv[MOST_LAYERS], conv_c[MOST_LAYERS], cells, act, meet, seat, eye, eye_c, join, layer[MOST_LAYERS], layer_c[MOST_LAYERS], me,
      me_c, far, far_c, fate, hexes, moves, end;
} Places;

/// A batch that was handed in.
typedef struct {
  int lane, rows;
} Batch;

/// The tables of a run: `rows` of them, sorted by how many play, and in groups of 8 from first[n] on with up to n players.
typedef struct {
  int rows, first[MOST + 1], groups[MOST + 1];
} Run;

@interface RowNet : NSObject {
 @public
  RowShape s;
  int shared, legal, told;  // flat numbers of the table, of what is legal; answers for each player
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> run[KERNELS][MOST + 1];
  int batch, most;            // rows of a lane, and of a run at most
  id<MTLBuffer> in, out;      // all lanes one after the other, and a row that belongs to nobody
  id<MTLBuffer> from[AFOOT];  // which rows the tables of a run are
  NSMutableArray<dispatch_semaphore_t>* done;
  // between the kernels: runs use the same memory, one after the other
  id<MTLBuffer> map, flat, tower[2], tint, met, there, moves, found, cells, view, eye, rows[2], over[2], me, far;
  pthread_mutex_t lock;  // for all that follows
  id<MTLBuffer> weights;
  Places at;
  Batch* waiting;
  int many;          // that wait
  int busy[AFOOT];   // which of `from` are in use
}
@end
@implementation RowNet
- (void)dealloc {
  free(waiting);
}
@end

static int up(int n, int by) { return (n + by - 1) / by * by; }
static size_t row_length(RowShape s) { return (size_t)s.planes * HEXES + s.flat + s.moves * s.nums; }
static size_t answer_length(RowShape s) { return (size_t)s.hex_out * HEXES + s.global_out + s.value_out + s.moves; }
/// The flat numbers in tiles.
static int tiled(RowNet* a) { return a->s.players * (up(a->s.per, 8) + up(a->s.per_x, 8)) + up(a->shared, 8) + up(a->legal, 8); }

static size_t weights_of(RowNet* a) {
  RowShape s = a->s;
  size_t C = s.channels, W = s.width, D = s.acts, E = s.eye, V = s.far, own = s.per + s.per_x, cells = s.squeeze * HEXES;
  return s.planes * C * 9 + C + (s.flat + 1) * C + 2 * s.blocks * (C * C * 9 + C) + (C + 1) * s.squeeze + (s.nums - 2) * D + 2 * D * W +
         (a->legal + cells + own + a->shared) * W + (4 * (s.planes + 3 + C + 1) + 1) * E + E * W + s.players * W + s.layers * (3 * W + 1) * W + (W + 1) * C +
         (C + 1) * s.hex_out + (W + 1) * s.global_out + (W + 1) * V + (V + 1) * a->told + (2 * own + 1) * a->told + (W + 1) * D + (D + 1) * D + D + 1;
}

/// Some inputs of a matrix: from `k` numbers to `n`, stored as [k, n], or [n, k] if `turned`.
typedef struct {
  const float* w;
  int k, n, turned;
} Part;

/// Weights in blocks of 8 x 8: for every 32 outputs the inputs of all parts, 8 at a time.
static __fp16* pack(__fp16* to, const Part* parts, int count) {
  int n = parts[0].n;
  for (int b = 0; b < n; b += 32)
    for (int p = 0; p < count; p++) {
      Part x = parts[p];
      for (int i = 0; i < x.k; i += 8)
        for (int j = b; j < b + 32; j += 8)
          for (int r = i; r < i + 8; r++)
            for (int c = j; c < j + 8; c++) *to++ = r >= x.k || c >= n ? 0 : x.turned ? x.w[c * x.k + r] : x.w[r * n + c];
    }
  return to;
}

/// `n` numbers and zeros up to `full`.
static __fp16* plain(__fp16* to, const float* w, int n, int full) {
  for (int i = 0; i < full; i++) *to++ = i < n ? w[i] : 0;
  return to;
}

/// A convolution of 3 x 3, [out, in, 3, 3], place after place.
static __fp16* around(__fp16* to, const float* w, int in, int out) {
  int full = up(in, 32);
  float* part = calloc((size_t)full * out, 4);
  for (int k = 0; k < 9; k++) {
    for (int i = 0; i < in; i++)
      for (int o = 0; o < out; o++) part[i * out + o] = w[(o * in + i) * 9 + k];
    to = pack(to, &(Part){part, full, out, 0}, 1);
  }
  free(part);
  return to;
}

/// The first convolution, [out, in, 3, 3]: for each of the 9 places and each plane a row with the numbers of all channels.
static __fp16* listed(__fp16* to, const float* w, int in, int out) {
  for (int k = 0; k < 9; k++)
    for (int i = 0; i < MOST_PLANES; i++)
      for (int o = 0; o < out; o++) *to++ = i < in ? w[(o * in + i) * 9 + k] : 0;
  return to;
}

/// For every output its weights, [out, in], and in a place for four what is added.
static __fp16* small(__fp16* to, const float* w, const float* c, int in, int out) {
  for (int o = 0; o < out; o++) to = plain(plain(to, w + o * in, in, in), c + o, 1, 4);
  return to;
}

/// A block of 8 x 8 from row `i` on for the up to 8 answers about a player.
static __fp16* block(__fp16* to, const float* w, int i, int k, int n) {
  for (int r = i; r < i + 8; r++) to = plain(to, w + (r < k ? r * n : 0), r < k ? n : 0, 8);
  return to;
}

/// All weights as the kernels want them. The order they come in is that of `Net3.folded` in aoi/model3.py.
static id<MTLBuffer> packed(RowNet* a, const float* w, size_t count, Places* at) {
  RowShape s = a->s;
  int C = s.channels, W = s.width, D = s.acts, E = s.eye, V = s.far, own = s.per + s.per_x, cells = s.squeeze * HEXES, told = a->told;
  id<MTLBuffer> buf = [a->dev newBufferWithLength:count * 2 + (1 << 20) options:MTLResourceStorageModeShared];
  __fp16 *const start = buf.contents, *to = start;
  const float* const end = w + count;
#define PUT(name) to = start + up((int)(to - start), 128), at->name = to - start
#define TAKE(n) (w += (n), w - (n))
  PUT(count);
  for (int i = 0; i < 64; i++) *to++ = i;
  PUT(land);
  for (int i = 0; i < SPACE; i++) *to++ = i >= FIRST && (i - FIRST) / LINE < TALL && (i - FIRST) % LINE < BROAD;
  const float *stem = TAKE((size_t)s.planes * C * 9), *stem_c = TAKE(C), *flat = TAKE((size_t)s.flat * C);
  w += C;  // nothing is added here
  PUT(stem), to = listed(to, stem, s.planes, C);
  PUT(stem_c), to = plain(to, stem_c, C, C);
  int more = s.first, legal = more + s.players * s.per_x;
  Part tint[4] = {{flat, s.per, C}, {flat + (size_t)more * C, s.per_x, C}, {flat + (size_t)(more - a->shared) * C, a->shared, C}, {flat + (size_t)legal * C, a->legal, C}};
  PUT(tint), to = pack(to, tint, 4);
  for (int k = 0; k < 2 * s.blocks; k++) {
    const float *m = TAKE((size_t)C * C * 9), *c = TAKE(C);
    PUT(conv[k]), to = around(to, m, C, C);
    PUT(conv_c[k]), to = plain(to, c, C, C);
  }
  const float *few = TAKE((size_t)C * s.squeeze), *few_c = TAKE(s.squeeze);
  PUT(cells), to = small(to, few, few_c, C, s.squeeze);
  const float* act = TAKE((size_t)(s.nums - 2) * D);
  PUT(act), to = pack(to, &(Part){act, s.nums - 2, D, 1}, 1);
  const float *pool = TAKE((size_t)2 * D * W), *now = TAKE((size_t)(a->legal + cells) * W), *enter = TAKE((size_t)own * W), *shared = TAKE((size_t)a->shared * W);
  Part meet[3] = {{enter, s.per, W}, {enter + (size_t)s.per * W, s.per_x, W}, {shared, a->shared, W}};
  PUT(meet), to = pack(to, meet, 3);
  // the view in the order of its kernel: for each part of the map the planes, what is beside a hex, how many there are, and the tower
  int by = s.planes + C, wide = MOST_PLANES + C;
  const float *eye = TAKE((size_t)4 * (by + 4) * E), *eye_c = TAKE(E);
  float* turned = calloc((size_t)4 * wide * E, 4);
  for (int k = 0; k < 4; k++)
    for (int i = 0; i < wide; i++) {
      int x = i - s.planes;  // number among the free places
      int from = x < 0 ? k * by + i : i >= MOST_PLANES ? k * by + s.planes + i - MOST_PLANES : x < 3 ? 4 * by + 3 * k + x : x == 3 ? 4 * (by + 3) + k : -1;
      if (from >= 0) memcpy(turned + (size_t)(k * wide + i) * E, eye + (size_t)from * E, E * 4);
    }
  PUT(eye), to = pack(to, &(Part){turned, 4 * wide, E}, 1);
  free(turned);
  PUT(eye_c), to = plain(to, eye_c, E, E);
  const float *see = TAKE((size_t)E * W), *seat = TAKE((size_t)s.players * W);
  Part join[4] = {{see, E, W}, {now, a->legal, W}, {now + (size_t)a->legal * W, cells, W}, {pool, 2 * D, W}};
  PUT(join), to = pack(to, join, 4);
  PUT(seat), to = plain(to, seat, s.players * W, s.players * W);
  for (int k = 0; k < s.layers; k++) {
    const float *m = TAKE((size_t)W * W), *table = TAKE((size_t)2 * W * W), *c = TAKE(W);
    PUT(layer[k]), to = pack(to, (Part[]){{m, W, W}, {table, 2 * W, W}}, 2);
    PUT(layer_c[k]), to = plain(to, c, W, W);
  }
  const float *context = TAKE((size_t)W * C), *context_c = TAKE(C), *hex = TAKE((size_t)C * s.hex_out), *hex_c = TAKE(s.hex_out);
  const float *global = TAKE((size_t)W * s.global_out), *global_c = TAKE(s.global_out);
  const float *far = TAKE((size_t)W * V), *far_c = TAKE(V), *fate = TAKE((size_t)V * told), *fate_c = TAKE(told);
  const float *line = TAKE((size_t)2 * own * told), *line_c = TAKE(told);
  const float *ctx = TAKE((size_t)W * D), *ctx_c = TAKE(D), *mid = TAKE((size_t)D * D), *mid_c = TAKE(D), *score = TAKE(D), *score_c = TAKE(1);
  // three layers from the same row, side by side
  int G = C + D + s.global_out;
  float *all = calloc((size_t)W * G, 4), *all_c = calloc(G, 4);
  for (int i = 0; i <= W; i++) {
    float* y = i < W ? all + (size_t)i * G : all_c;
    memcpy(y, i < W ? context + (size_t)i * C : context_c, C * 4);
    memcpy(y + C, i < W ? ctx + (size_t)i * D : ctx_c, D * 4);
    memcpy(y + C + D, i < W ? global + (size_t)i * s.global_out : global_c, s.global_out * 4);
  }
  PUT(me), to = pack(to, &(Part){all, W, G}, 1);
  PUT(me_c), to = plain(to, all_c, G, up(G, 32));
  free(all), free(all_c);
  PUT(far), to = pack(to, &(Part){far, W, V}, 1);
  PUT(far_c), to = plain(to, far_c, V, V);
  PUT(hexes), to = small(to, hex, hex_c, C, s.hex_out);
  PUT(fate);
  for (int i = 0; i < V; i += 8) to = block(to, fate, i, V, told);
  const float* later = line + (size_t)own * told;
  for (int i = 0; i < s.per; i += 8) to = block(block(to, line, i, s.per, told), later, i, s.per, told);
  for (int i = 0; i < s.per_x; i += 8) to = block(block(to, line + s.per * told, i, s.per_x, told), later + s.per * told, i, s.per_x, told);
  for (int c = 0; c < 8; c++) *to++ = c < told ? fate_c[c] + line_c[c] : 0;
  for (int i = 0; i < 64; i++) *to++ = i / 8 == 23 % 8;  // picks the rounds left, see `fate` in rows.metal
  for (int c = 0; c < 8; c++) {  // an empty seat: all its numbers are 0
    double y = c < told ? fate_c[c] + line_c[c] : 0;
    for (int i = 0; i < V && c < told; i++) y += fmax(far_c[i], 0) * fate[i * told + c];
    *to++ = y;
  }
  PUT(moves), to = pack(to, &(Part){mid, D, D, 1}, 1);
  to = plain(to, mid_c, D, D);
  for (int k = 0; k < D; k += 8) to = block(to, score, k, D, 1);
  *to++ = score_c[0];
  PUT(end);
  if (w != end || at->end * 2 > buf.length) abort();
  return buf;
}

/// `source`: rows.metal. NULL if it is not made for this network, or if there is no GPU.
void* rows_new(const int* shape, const char* source, int batch, int lanes) {
  @autoreleasepool {
    RowNet* a = [RowNet new];
    RowShape s = a->s = *(const RowShape*)shape;
    a->shared = s.first - s.players * s.per, a->legal = s.flat - s.first - s.players * s.per_x, a->told = s.value_out / s.players;
    int known = s.own_rows == 1 && s.rows == TALL && s.cols == BROAD && up(s.planes + 4, 32) == MOST_PLANES && s.players == MOST && s.channels == 32 && a->told <= 8;
    if (!known || s.width % 32 || s.acts % 32 || s.eye % 32 || s.far % 32 || s.moves % 16 || 2 * s.blocks > MOST_LAYERS || s.layers > MOST_LAYERS) return NULL;
    a->dev = MTLCreateSystemDefaultDevice();
    if (!a->dev) return NULL;
    pthread_mutex_init(&a->lock, NULL);
    MTLCompileOptions* how = [MTLCompileOptions new];
    how.preprocessorMacros = @{
      @"PL" : @(s.planes), @"CH" : @(s.channels), @"FL" : @(s.flat), @"NU" : @(s.nums), @"MV" : @(s.moves), @"SH" : @(a->shared), @"LG" : @(a->legal),
      @"P1" : @(s.per), @"P2" : @(s.per_x), @"W" : @(s.width), @"D" : @(s.acts), @"E" : @(s.eye), @"V" : @(s.far), @"SQ" : @(s.squeeze),
      @"HX" : @(s.hex_out), @"GL" : @(s.global_out), @"TO" : @(a->told)
    };
    NSError* err = nil;
    id<MTLLibrary> lib = [a->dev newLibraryWithSource:@(source) options:how error:&err];
    for (int k = 0; k < KERNELS && lib; k++)
      for (int p = k < VIEW ? 0 : FEWEST; p <= (k < VIEW ? 0 : MOST) && lib; p++) {
        NSString* name = k < VIEW ? NAMES[k] : [NSString stringWithFormat:@"%@%d", NAMES[k], p];
        a->run[k][p] = [a->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
        if (!a->run[k][p]) lib = nil;
      }
    if (!lib) {
      NSLog(@"rows.metal: %@", err);
      return NULL;
    }
    a->queue = [a->dev newCommandQueue];
    a->batch = batch, a->most = MAX(batch, MIN(batch * lanes, TOGETHER));
    int n = up(a->most, 8), C = s.channels, W = s.width, D = s.acts;
    id<MTLBuffer> (^room)(size_t) = ^(size_t numbers) { return [a->dev newBufferWithLength:numbers * 2 options:MTLResourceStorageModeShared]; };
    // blocks at the end of a map reach into the next one, so there is one more. New memory is 0, and places without a
    // hex stay so.
    a->map = room((size_t)(n + 1) * SPACE * LIST);
    for (int k = 0; k < 2; k++) {
      a->tower[k] = room((size_t)(n + 1) * SPACE * C);
      a->rows[k] = room((size_t)n * s.players * W);
      a->over[k] = room((size_t)n * 2 * W);
    }
    a->flat = room((size_t)n * tiled(a));
    a->tint = room((size_t)n * C);
    a->met = room((size_t)n * s.players * W);
    a->there = room((size_t)n * s.players);
    a->moves = room((size_t)n * s.moves * D);
    a->found = room((size_t)n * 2 * D);
    a->cells = room((size_t)n * up(s.squeeze * HEXES, 8));
    a->view = room((size_t)n * 24 * (MOST_PLANES + C));
    a->eye = room((size_t)n * s.players * s.eye);
    a->me = room((size_t)n * up(C + D + s.global_out, 32));
    a->far = room((size_t)n * s.players * s.far);
    a->in = room(((size_t)batch * lanes + 1) * row_length(s));
    a->out = room(((size_t)batch * lanes + 1) * answer_length(s));
    for (int i = 0; i < AFOOT; i++) a->from[i] = room((size_t)n * 2);
    a->done = [NSMutableArray new];
    for (int i = 0; i < lanes; i++) [a->done addObject:dispatch_semaphore_create(0)];
    a->waiting = calloc(lanes, sizeof(Batch));
    return (void*)CFBridgingRetain(a);
  }
}

/// Replace the weights. Returns the number needed; if it differs from `count` nothing was loaded.
size_t rows_load(void* h, const float* w, size_t count) {
  @autoreleasepool {
    RowNet* a = (__bridge RowNet*)h;
    if (count != weights_of(a)) return weights_of(a);
    Places at;
    id<MTLBuffer> buf = packed(a, w, count, &at);
    // runs that are on their way keep the old ones alive
    pthread_mutex_lock(&a->lock);
    a->weights = buf, a->at = at;
    pthread_mutex_unlock(&a->lock);
    return count;
  }
}

uint16_t* rows_row(void* h, int lane, int i) {
  RowNet* a = (__bridge RowNet*)h;
  return (uint16_t*)a->in.contents + ((size_t)lane * a->batch + i) * row_length(a->s);
}
uint16_t* rows_output(void* h, int lane) {
  RowNet* a = (__bridge RowNet*)h;
  return (uint16_t*)a->out.contents + (size_t)lane * a->batch * answer_length(a->s);
}

typedef struct {
  id<MTLBuffer> buf;
  size_t at;  // in halves
} Arg;

/// All kernels for a run. Those of a stage work side by side, the next one waits for them.
/// `stage`: only this one, to measure it; -1 for all. Returns how many there are.
static int encode(RowNet* a, id<MTLComputeCommandEncoder> c, id<MTLBuffer> from, id<MTLBuffer> w, Places at, const Run* r, int stage) {
  RowShape s = a->s;
  id<MTLBuffer> in = a->in, out = a->out;
  int rows = r->rows, n = up(rows, 8), W = s.width, D = s.acts, now = 0;
  void (^run)(Kernel, MTLSize, int, const Arg*, int) = ^(Kernel k, MTLSize size, int each, const Arg* args, int count) {
    for (int i = 0; i < count; i++) [c setBuffer:args[i].buf offset:args[i].at * 2 atIndex:i];
    [c setBuffer:from offset:0 atIndex:count + 1];
    for (int p = k < VIEW ? 0 : MOST; p >= (k < VIEW ? 0 : FEWEST); p--) {
      if (p) size.width = r->groups[p] * (k == VIEW ? 8 : 1);
      if (!size.width) continue;
      struct { int tables, first; } about = {n, p ? r->first[p] : 0};
      [c setComputePipelineState:a->run[k][p]];
      [c setBytes:&about length:sizeof about atIndex:count];
      // `each` 0: a thread for each item, else that many for each group
      if (each)
        [c dispatchThreadgroups:size threadsPerThreadgroup:MTLSizeMake(each, 1, 1)];
      else
        [c dispatchThreads:size threadsPerThreadgroup:MTLSizeMake(MIN(size.width, 512), size.width > 64 ? 1 : 8, 1)];
    }
  };
#define RUN(k, x, y, z, each, ...) \
  if (stage < 0 || stage == now) run(k, MTLSizeMake(x, y, z), each, (Arg[]){__VA_ARGS__}, sizeof((Arg[]){__VA_ARGS__}) / sizeof(Arg))
#define NEXT \
  if (stage < 0) [c memoryBarrierWithScope:MTLBarrierScopeBuffers]; \
  now++
  RUN(OPEN_MAP, HEXES, rows, 1, 0, {in}, {a->map});
  RUN(OPEN_FLAT, tiled(a) / 8, n, 1, 0, {in}, {a->flat});
  RUN(PRESENT, s.players, n, 1, 0, {in}, {a->there});
  RUN(ACT, D / 32, rows, 1, 32, {in}, {a->moves}, {w, at.act});
  NEXT;
  // side by side are groups of tables, so that those at work together read the same weights
  RUN(TINT, n / 8, 1, 1, 32, {a->flat}, {a->tint}, {w, at.tint});
  RUN(MEET, 0, W / 32, 1, 32, {a->flat}, {a->met}, {w, at.meet}, {w, at.seat});
  RUN(POOL, D / 4, rows, 1, 0, {in}, {a->moves}, {a->found});
  NEXT;
  RUN(STEM, HEXES, rows, 1, 0, {a->map}, {a->tower[0]}, {w, at.stem}, {w, at.stem_c}, {a->tint});
  NEXT;
  for (int k = 0; k < 2 * s.blocks; k += 2) {
    RUN(CONV1, 3, rows, 1, 32, {a->tower[0]}, {a->tower[1]}, {w, at.conv[k]}, {w, at.conv_c[k]}, {w, at.land}, {a->tower[0]});
    NEXT;
    // this one writes over what it adds to: every place is read only by who writes it
    RUN(CONV2, 3, rows, 1, 32, {a->tower[1]}, {a->tower[0]}, {w, at.conv[k + 1]}, {w, at.conv_c[k + 1]}, {w, at.land}, {a->tower[0]});
    NEXT;
  }
  RUN(SQUEEZE, HEXES, rows, 1, 0, {a->tower[0]}, {a->cells}, {w, at.cells});
  RUN(VIEW, 0, 1, 1, 128, {in}, {a->tower[0]}, {a->view}, {w, at.count});
  NEXT;
  RUN(EYE, 0, s.eye / 32, 1, 32, {a->view}, {a->eye}, {w, at.eye}, {w, at.eye_c});
  NEXT;
  RUN(JOIN, 0, W / 32, 1, 32, {a->met}, {a->flat}, {a->eye}, {a->cells}, {a->found}, {a->there}, {a->rows[0]}, {a->over[0]}, {w, at.join});
  NEXT;
  int o = 0;
  for (int k = 0; k < s.layers; k++, o ^= 1) {
    RUN(LAYER, 0, W / 32, 1, 32, {a->rows[o]}, {a->over[o]}, {a->there}, {a->rows[!o]}, {a->over[!o]}, {w, at.layer[k]}, {w, at.layer_c[k]});
    NEXT;
  }
  RUN(ME, n / 8, up(s.channels + D + s.global_out, 32) / 32, 1, 32, {a->rows[o]}, {a->me}, {w, at.me}, {w, at.me_c});
  RUN(FAR, 0, s.far / 32, 1, 32, {a->rows[o]}, {a->far}, {w, at.far}, {w, at.far_c});
  NEXT;
  RUN(FATE, 0, 1, 1, 32, {a->far}, {a->flat}, {out}, {w, at.fate});
  RUN(ON_HEXES, HEXES, rows, 1, 0, {a->tower[0]}, {a->me}, {out}, {w, at.hexes});
  RUN(OTHERS, s.global_out, rows, 1, 0, {a->me}, {out});
  RUN(MOVES, rows, 1, 1, 32, {in}, {a->moves}, {a->me}, {out}, {w, at.moves});
  return now + 1;
}

/// The tables of these batches, those with most players first. Places that are left over in the last group of 8 get the
/// row that belongs to nobody.
static Run sorted(RowNet* a, const Batch* these, int count, uint32_t* from) {
  size_t length = row_length(a->s);
  const uint16_t* flat = (const uint16_t*)a->in.contents + (size_t)a->s.planes * HEXES;
  Run r = {0};
  int with[MOST + 1] = {0}, at[MOST + 1];
  uint8_t play[a->most];
  for (int b = 0, i = 0; b < count; b++)
    for (int k = 0; k < these[b].rows; k++, i++) {
      const uint16_t* x = flat + ((size_t)these[b].lane * a->batch + k) * length;
      int p = FEWEST;
      while (p < MOST && x[p * a->s.per]) p++;
      with[play[i] = p]++;
    }
  for (int p = MOST; p >= FEWEST; p--) {
    at[p] = r.rows, r.rows += with[p];
    // a group belongs to those of its first table
    r.first[p] = up(at[p], 8) / 8, r.groups[p] = up(r.rows, 8) / 8 - r.first[p];
  }
  for (int b = 0, i = 0; b < count; b++)
    for (int k = 0; k < these[b].rows; k++, i++) from[at[play[i]]++] = these[b].lane * a->batch + k;
  for (int i = r.rows; i < up(r.rows, 8); i++) from[i] = a->batch * (int)a->done.count;
  return r;
}

/// Send what waits, as long as fewer than AFOOT runs are on their way. Called with the lock.
static void send_on(RowNet* a) {
  for (int slot = 0; slot < AFOOT && a->many; slot++) {
    if (a->busy[slot]) continue;
    int count = 0, rows = 0;
    while (count < a->many && (!count || rows + a->waiting[count].rows <= a->most)) rows += a->waiting[count++].rows;
    NSData* these = [NSData dataWithBytes:a->waiting length:count * sizeof(Batch)];
    a->many -= count;
    memmove(a->waiting, a->waiting + count, a->many * sizeof(Batch));
    a->busy[slot] = 1;
    Run r = sorted(a, these.bytes, count, a->from[slot].contents);
    id<MTLCommandBuffer> b = [a->queue commandBuffer];
    id<MTLComputeCommandEncoder> c = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    encode(a, c, a->from[slot], a->weights, a->at, &r, -1);
    [c endEncoding];
    [b addCompletedHandler:^(id<MTLCommandBuffer> x) {
      @autoreleasepool {
        if (x.error) {
          // the output still holds an older batch: better to stop than to use it
          NSLog(@"GPU error: %@", x.error);
          abort();
        }
        const Batch* done = these.bytes;
        for (int i = 0; i < count; i++) dispatch_semaphore_signal(a->done[done[i].lane]);
        pthread_mutex_lock(&a->lock);
        a->busy[slot] = 0;
        send_on(a);
        pthread_mutex_unlock(&a->lock);
      }
    }];
    [b commit];
  }
}

/// Run the first `rows` rows of a lane.
void rows_submit(void* h, int lane, int rows) {
  @autoreleasepool {
    RowNet* a = (__bridge RowNet*)h;
    if (rows == 0) {
      dispatch_semaphore_signal(a->done[lane]);
      return;
    }
    pthread_mutex_lock(&a->lock);
    a->waiting[a->many++] = (Batch){lane, rows};
    send_on(a);
    pthread_mutex_unlock(&a->lock);
  }
}

void rows_wait(void* h, int lane) { dispatch_semaphore_wait(((__bridge RowNet*)h)->done[lane], DISPATCH_TIME_FOREVER); }
void rows_free(void* h) { CFBridgingRelease(h); }
