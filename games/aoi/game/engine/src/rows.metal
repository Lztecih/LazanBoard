// The network of aoi/model3.py with kernels of its own, see rows.m. The sums are those of `rows` in
// gpu.m, but what belongs together is done in one go: a layer of the players with what it needs of the
// table, and right after it the sum and the most over the players for the next one.
//
// The tables of a run come from several batches, `from` says from which rows. They are sorted by how many
// play: kernels for the players come for 2, 3, 4 and 5 of them, empty seats are not worked out.
//
// Matrices are multiplied in blocks of 8 x 8. Numbers are halves, sums are kept in single precision.
// A block has 8 tables of one player, or 8 hexes of one table. Rows of numbers lie in tiles,
// [table / 8][number / 8][table % 8][number % 8]: a block is then one line of the cache. With whole rows
// one after the other the layers of the players took five times as long.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// PL planes, CH channels, FL flat numbers, NU numbers of an action, MV places for actions, SH shared
// numbers, LG of what is legal, P1 + P2 of a player, W width, D for actions, E for the view, V before
// the forecast, SQ channels handed on, HX, GL and TO: answers for hexes, others, and each player
#define P 5
#define ROWS 9
#define COLS 17
#define CELLS (ROWS * COLS)
#define LINE 18     // a line of the padded map: the hexes and one empty place
#define FIRST 19    // hex 0 in it: one line and one place before
#define SPACE 200   // places of a padded map
#define BLOCKS 21   // blocks of 8 places from FIRST on that hold all hexes
#define PLX 96      // planes, rounded up: the free places at the end are used by `view`
#define SHARE 7     // of them for a group of threads: a block of weights is read once for all of these
#define LIST 96     // room for a hex in the list of its numbers: how many, then all that are not 0
#define UP8(n) (((n) + 7) / 8 * 8)
#define UP32(n) (((n) + 31) / 32 * 32)
#define ROW (PL * CELLS + FL + MV * NU)
#define AT_FLAT (PL * CELLS)
#define AT_TABLE (AT_FLAT + P * P1)
#define AT_MORE (AT_TABLE + SH)
#define AT_LEGAL (AT_MORE + P * P2)
#define AT_MOVES (AT_FLAT + FL)
#define SEEN 128    // numbers of the view for each part of the map
#define PARTS 4
// the flat numbers in tiles: those of each player, then of the table, then what is legal
#define OWN (UP8(P1) + UP8(P2))
#define F_TABLE (P * OWN)
#define F_LEGAL (F_TABLE + UP8(SH))
#define FLATS (F_LEGAL + UP8(LG))
#define ANSWERS (HX * CELLS + GL + P * TO + MV)

// blocks must stay in registers: in a loop that is not unrolled they would go to memory and back
#define EVERY _Pragma("clang loop unroll(full)") for
typedef simdgroup_matrix<half, 8, 8> H;
typedef simdgroup_matrix<float, 8, 8> F;
// the two numbers of a block that a lane holds; blocks loaded in the same way have the same ones
inline thread half2& of(thread H& m) { return reinterpret_cast<thread half2&>(m.thread_elements()); }
inline thread float2& of(thread F& m) { return reinterpret_cast<thread float2&>(m.thread_elements()); }

inline F nothing() {
  F m;
  of(m) = 0;
  return m;
}
/// 8 equal rows: one number for every column
inline H across(device const half* x) {
  H m;
  simdgroup_load(m, x, 0);
  return m;
}
/// 8 equal columns: one number for every row
inline H down(device const half* x) {
  H m;
  simdgroup_load(m, x, 0, ulong2(0), true);
  return m;
}
inline H halves(F a) {
  H m;
  of(m) = half2(of(a));
  return m;
}

/// sum[r] += (tiles at x[r]) x w for `k` numbers. Weights are packed: for every 8 inputs 4 blocks of 8 x 8,
/// for 32 outputs.
template <int R>
inline void times(thread F (&sum)[R][4], device const half* thread (&x)[R], int k, device const half* w) {
  for (int i = 0; i < k; i += 8, w += 256) {
    H b[4];
    EVERY (int j = 0; j < 4; j++) simdgroup_load(b[j], w + 64 * j);
    EVERY (int r = 0; r < R; r++) {
      H a;
      simdgroup_load(a, x[r] + 8 * i);
      EVERY (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(sum[r][j], a, b[j], sum[r][j]);
    }
  }
}

/// The same for one row of blocks, of which many are 0.
inline void times_few(thread F (&sum)[1][4], device const half* x, int k, device const half* w) {
  for (int i = 0; i < k; i += 8, w += 256) {
    H a;
    simdgroup_load(a, x + 8 * i);
    if (!simd_any(any(of(a) != 0))) continue;
    EVERY (int j = 0; j < 4; j++) {
      H b;
      simdgroup_load(b, w + 64 * j);
      simdgroup_multiply_accumulate(sum[0][j], a, b, sum[0][j]);
    }
  }
}

template <int R>
inline void clear(thread F (&sum)[R][4]) {
  EVERY (int r = 0; r < R; r++)
    EVERY (int j = 0; j < 4; j++) sum[r][j] = nothing();
}

struct Size {
  int tables;  // places for tables in the memory between the kernels, a multiple of 8
  int first;   // the group of 8 tables this run begins with
};

/// Where hex number `at` of the padded map is on the board, y * COLS + x, or -1.
inline int hex(int at) {
  int k = at - FIRST, y = k / LINE, x = k - y * LINE;
  return k >= 0 && y < ROWS && x < COLS ? y * COLS + x : -1;
}

// ---- the map: [table][place][numbers], empty places around it are 0

/// For every hex those numbers of its planes that are not 0, plane << 16 | number, the first with how many there are
/// << 24: of 89 planes there are 4 on average. The last four of them are filled up with 0.
kernel void open_map(device const half* in [[buffer(0)]], device uint* out [[buffer(1)]], constant Size& size [[buffer(2)]], constant uint* from [[buffer(3)]],
                     uint2 at [[thread_position_in_grid]]) {
  int y = at.x / COLS, place = FIRST + y * LINE + at.x - y * COLS, n = 0;
  in += from[at.y] * ROW + at.x;
  out += (at.y * SPACE + place) * LIST;
  uint first = 0;
  for (int k = 0; k < PL; k++) {
    half v = in[k * CELLS];
    if (v == 0) continue;
    uint e = uint(k) << 16 | as_type<ushort>(v);
    if (n) out[n] = e;
    else first = e;
    n++;
  }
  out[0] = first | uint(n) << 24;
  for (int i = max(n, 1); i & 3; i++) out[i] = 0;
}

/// The flat numbers in tiles.
kernel void open_flat(device const half* in [[buffer(0)]], device half* out [[buffer(1)]], constant Size& size [[buffer(2)]], constant uint* from [[buffer(3)]],
                      uint2 at [[thread_position_in_grid]]) {
  in += from[at.y] * ROW;
  out += (at.y / 8 * FLATS + at.x * 8) * 8 + at.y % 8 * 8;
  // where these 8 begin in the row, and how many of them there are
  int n = at.x * 8, first, count;
  if (n < F_TABLE) {
    int q = n / OWN, k = n - q * OWN;
    if (k < UP8(P1)) first = AT_FLAT + q * P1 + k, count = P1 - k;
    else k -= UP8(P1), first = AT_MORE + q * P2 + k, count = P2 - k;
  } else if (n < F_LEGAL) {
    n -= F_TABLE, first = AT_TABLE + n, count = SH - n;
  } else {
    n -= F_LEGAL, first = AT_LEGAL + n, count = LG - n;
  }
  in += first;
  half4 a(in[0], in[1], in[2], in[3]), b(in[4], in[5], in[6], in[7]);
  if (count < 8) {
    a = select(half4(0), a, int4(0, 1, 2, 3) < count);
    b = select(half4(0), b, int4(4, 5, 6, 7) < count);
  }
  device half4* to = (device half4*)out;
  to[0] = a, to[1] = b;
}

/// What the numbers of the table add to every hex: those of the player who decides, the shared ones
/// and what is legal.
kernel void tint(device const half* x [[buffer(0)]], device half* out [[buffer(1)]], device const half* w [[buffer(2)]], uint at [[threadgroup_position_in_grid]]) {
  F sum[1][4];
  clear(sum);
  device const half* a[1] = {x + at * FLATS * 8};
  times_few(sum, a[0], OWN, w);
  times_few(sum, a[0] + F_TABLE * 8, UP8(SH) + UP8(LG), w + OWN * 32);
  EVERY (int j = 0; j < 4; j++) simdgroup_store(halves(sum[0][j]), out + at * 8 * CH + 8 * j, CH);
}

constant int AROUND[9] = {-LINE - 1, -LINE, -LINE + 1, -1, 0, 1, LINE - 1, LINE, LINE + 1};

/// The first convolution, a thread for each hex: the rows of the weights for all that is not 0 around it. w: [place around][plane][CH]
kernel void stem(device const uint* x [[buffer(0)]], device half4* out [[buffer(1)]], device const half4* w [[buffer(2)]], device const half4* bias [[buffer(3)]],
                 device const half4* more [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  int y = at.x / COLS, place = at.y * SPACE + FIRST + y * LINE + at.x - y * COLS;
  float4 sum[CH / 4];
  more += at.y * (CH / 4);
  EVERY (int j = 0; j < CH / 4; j++) sum[j] = float4(bias[j]) + float4(more[j]);
  for (int k = 0; k < 9; k++, w += PLX * (CH / 4)) {
    device const uint4* e = (device const uint4*)(x + (place + AROUND[k]) * LIST);
    uint4 v = *e;
    for (int left = v.x >> 24; left > 0; left -= 4) {
      EVERY (int i = 0; i < 4; i++) {
        if (i < left) {
          device const half4* m = w + (v[i] >> 16 & 127) * (CH / 4);
          float h = as_type<half2>(v[i]).x;
          EVERY (int j = 0; j < CH / 4; j++) sum[j] += h * float4(m[j]);
        }
      }
      if (left > 4) v = *++e;
    }
  }
  out += place * (CH / 4);
  EVERY (int j = 0; j < CH / 4; j++) out[j] = half4(max(sum[j], 0.0f));
}

/// A convolution of 3 x 3 for 8 R places, the first (KIND 1) and the second (KIND 2) of a block.
template <int R, int KIND>
inline void around(device const half* x, device half* out, device const half* w, device const half* bias, device const half* land,
                   device const half* more, uint2 at) {
  F sum[R][4];
  clear(sum);
  int place = FIRST + at.x * 8 * R;
  x += (at.y * SPACE + place) * CH;
  for (int k = 0; k < 9; k++) {
    device const half* a = x + AROUND[k] * CH;
    for (int i = 0; i < CH; i += 8, w += 256) {
      H c[4];
      EVERY (int j = 0; j < 4; j++) simdgroup_load(c[j], w + 64 * j);
      EVERY (int r = 0; r < R; r++) {
        H b;
        simdgroup_load(b, a + 8 * r * CH + i, CH);
        EVERY (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(sum[r][j], b, c[j], sum[r][j]);
      }
    }
  }
  out += (at.y * SPACE + place) * CH;
  EVERY (int r = 0; r < R; r++) {
    H m = down(land + place + 8 * r);
    EVERY (int j = 0; j < 4; j++) {
      H old, y, b = across(bias + 8 * j);
      float2 v = of(sum[r][j]) + float2(of(b));
      if (KIND == 2) {
        simdgroup_load(old, more + (at.y * SPACE + place + 8 * r) * CH + 8 * j, CH);
        v += float2(of(old));
      }
      of(y) = half2(max(v, 0.0f)) * of(m);
      simdgroup_store(y, out + 8 * r * CH + 8 * j, CH);
    }
  }
}

kernel void conv1(device const half* x [[buffer(0)]], device half* out [[buffer(1)]], device const half* w [[buffer(2)]], device const half* bias [[buffer(3)]],
                  device const half* land [[buffer(4)]], device const half* more [[buffer(5)]], uint2 at [[threadgroup_position_in_grid]]) {
  around<SHARE, 1>(x, out, w, bias, land, more, at);
}
kernel void conv2(device const half* x [[buffer(0)]], device half* out [[buffer(1)]], device const half* w [[buffer(2)]], device const half* bias [[buffer(3)]],
                  device const half* land [[buffer(4)]], device const half* more [[buffer(5)]], uint2 at [[threadgroup_position_in_grid]]) {
  around<SHARE, 2>(x, out, w, bias, land, more, at);
}

/// A few channels of the map as numbers, in tiles: channel * CELLS + hex. w: [channel][CH + 4], the last 4 for what is added.
kernel void cells(device const half4* x [[buffer(0)]], device half* out [[buffer(1)]], device const half4* w [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  int y = at.x / COLS, place = FIRST + y * LINE + at.x - y * COLS;
  x += (at.y * SPACE + place) * (CH / 4);
  for (int k = 0; k < SQ; k++, w += CH / 4 + 1) {
    float v = w[CH / 4][0];
    for (int i = 0; i < CH / 4; i++) v += dot(float4(x[i]), float4(w[i]));
    int n = k * CELLS + at.x;
    out[(at.y / 8 * UP8(SQ * CELLS) + n / 8 * 8) * 8 + at.y % 8 * 8 + n % 8] = max(v, 0.0f);
  }
}

/// A kernel for the players, for 2 to 5 of them.
#define FOR_PLAYERS(name) \
  template [[host_name(#name "2")]] [[kernel]] decltype(name<2>) name<2>; \
  template [[host_name(#name "3")]] [[kernel]] decltype(name<3>) name<3>; \
  template [[host_name(#name "4")]] [[kernel]] decltype(name<4>) name<4>; \
  template [[host_name(#name "5")]] [[kernel]] decltype(name<5>) name<5>;

/// The map as each player sees it, in tiles, player * PARTS * SEEN + part * SEEN + number: over four parts of
/// the map the sums of the planes (PL numbers), of what is beside a hex, how many hexes there are, and the sums of what the tower found (the last CH). As `View` of aoi/model3.py.
template <int N>
[[kernel]] void view(device const half* in [[buffer(0)]], device const half* tower [[buffer(1)]], device half* out [[buffer(2)]], device const half* count [[buffer(3)]],
                     constant Size& size [[buffer(4)]], constant uint* from [[buffer(5)]], uint at [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]], uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  enum { HOME = 4, NEAR = 5, OTHERS = 8, BUILT = 16, NEUTRAL = 28, REACH = 31, R = (N * PARTS + 7) / 8, ALL = UP8(CELLS) };
  threadgroup half part[8 * R][ALL];
  threadgroup half4 told[N][ALL];
  threadgroup half built_on[N][SPACE];
  threadgroup float4 told_by[4][32];
  uint table = size.first * 8 + at;
  in += from[table] * ROW;
  tower += table * SPACE * CH;
  for (int i = t; i < SPACE; i += 128) {
    int cell = hex(i);
    EVERY (int q = 0; q < N; q++) built_on[q][i] = cell < 0 ? 0 : in[(BUILT + q) * CELLS + cell];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = t; i < ALL; i += 128) {
    int y = i / COLS, c = i - y * COLS;
    device const half* x = in + i;
    for (int k = N * PARTS; k < 8 * R; k++) part[k][i] = 0;
    if (i >= CELLS) {
      for (int k = 0; k < N * PARTS; k++) part[k][i] = 0;
      EVERY (int q = 0; q < N; q++) told[q][i] = 0;
      continue;
    }
    half built[N], reach[N], beside[N], all = 0, near_all = 0, taken = x[NEUTRAL * CELLS];
    EVERY (int q = 0; q < N; q++) {
      threadgroup const half* b = &built_on[q][FIRST + y * LINE + c];
      built[q] = b[0];
      reach[q] = x[(REACH + q) * CELLS];
      beside[q] = b[-LINE] + b[-LINE + 1] + b[-1] + b[1] + b[LINE - 1] + b[LINE];
      taken += built[q];
      all += reach[q];
      near_all += beside[q];
    }
    half free = 1 - min(taken, 1.0h);
    EVERY (int q = 0; q < N; q++) {
      half home = q ? x[(OTHERS + 2 * q - 2) * CELLS] : x[HOME * CELLS] * free, near = q ? x[(OTHERS + 2 * q - 1) * CELLS] : x[NEAR * CELLS] * free;
      half rivals = all - reach[q], also = min(rivals, 1.0h);
      part[4 * q][i] = built[q] * 0.2h;
      part[4 * q + 1][i] = reach[q] * 0.1h;
      part[4 * q + 2][i] = reach[q] * home * 0.3h;
      part[4 * q + 3][i] = home * also * 0.3h;
      told[q][i] = half4(beside[q], near_all - beside[q], rivals, reach[q] * near);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // what is beside his hexes, and how many there are: each group of threads has a quarter of the hexes
  if (lane < N * PARTS) {
    int q = lane / PARTS, k = lane % PARTS;
    float4 his = 0;
    for (int i = ALL / 4 * group; i < int(ALL / 4 * (group + 1)); i++) {
      half4 v = told[q][i];
      float land = k & 1 ? float(v.w) : float(part[4 * q + 2][i]) / float(0.3h);
      his += float4(float3(v.xyz) * float(part[lane][i]), k & 2 ? land * min(float(v.z), 1.0f) : land);
    }
    told_by[group][lane] = his;
  }
  // [parts, hexes] x [hexes, numbers]. In the padded map the hexes of a block may lie apart: every thread gets the two
  // numbers it holds by itself, `count` (0, 1, 2 .. 63) tells which ones these are
  H which;
  simdgroup_load(which, count);
  int2 own = int2(of(which)), line = own / 8, column = own % 8;
  F sum[R][4];
  clear(sum);
  bool map = group < PLX / 32;
  device const half* planes = in + 32 * group * CELLS;
  for (int i = 0; i < ALL; i += 8) {
    H a[R];
    bool any_of = false;
    EVERY (int r = 0; r < R; r++) {
      simdgroup_load(a[r], &part[8 * r][i], ALL);
      any_of |= any(of(a[r]) != 0);
    }
    if (!simd_any(any_of)) continue;
    int2 cell = i + line, y = cell / COLS, found = (FIRST + y * LINE + cell - y * COLS) * CH + column;
    EVERY (int j = 0; j < 4; j++) {
      H b;
      if (map) simdgroup_load(b, planes + 8 * j * CELLS + i, CELLS, ulong2(0), true);
      else of(b) = half2(tower[found.x + 8 * j], tower[found.y + 8 * j]);
      EVERY (int r = 0; r < R; r++) simdgroup_multiply_accumulate(sum[r][j], a[r], b, sum[r][j]);
    }
  }
  out += table / 8 * 24 * SEEN * 8 + table % 8 * 8;
  EVERY (int j = 0; j < 4; j++)
    EVERY (int r = 0; r < R; r++) simdgroup_store(halves(sum[r][j]), out + (8 * r * SEEN + 32 * group + 8 * j) * 8, SEEN * 8);
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (t < N * PARTS) {
    float4 his = told_by[0][t] + told_by[1][t] + told_by[2][t] + told_by[3][t];
    his.w *= 0.2f;
    // the planes end at PL, up to PLX there is nothing
    for (int i = PL; i < PLX; i++) out[(t * SEEN + i / 8 * 8) * 8 + i % 8] = i < PL + 4 ? his[i - PL] : 0;
  }
}
FOR_PLAYERS(view)

// ---- the actions

/// 32 numbers of every action of a table: [table][place][D], 16 places at a time as long as there are actions.
kernel void act(device const half* in [[buffer(0)]], device half* out [[buffer(1)]], device const half* w [[buffer(2)]], constant Size& size [[buffer(3)]],
                constant uint* from [[buffer(4)]], uint2 at [[threadgroup_position_in_grid]]) {
  device const half *x = in + from[at.y] * ROW + AT_MOVES, *name = x + (NU - 2) * MV;
  w += at.x * UP8(NU - 2) * 32;
  out += at.y * MV * D + 32 * at.x;
  for (int n = 0; n < MV && name[n] != 0; n += 16) {
    F sum[2][4];
    clear(sum);
    for (int i = 0; i < NU - 2; i += 8) {
      H a[2];
      EVERY (int r = 0; r < 2; r++) simdgroup_load(a[r], x + i * MV + n + 8 * r, MV, ulong2(0), true);
      if (!simd_any(any(of(a[0]) != 0) || any(of(a[1]) != 0))) continue;
      EVERY (int j = 0; j < 4; j++) {
        H b;
        simdgroup_load(b, w + 32 * i + 64 * j);
        EVERY (int r = 0; r < 2; r++) simdgroup_multiply_accumulate(sum[r][j], a[r], b, sum[r][j]);
      }
    }
    EVERY (int r = 0; r < 2; r++)
      EVERY (int j = 0; j < 4; j++) simdgroup_store(halves(sum[r][j]), out + (n + 8 * r) * D + 8 * j, D);
  }
}

/// The most and the sum over all actions, in tiles: 2 D numbers.
kernel void pool(device const half* in [[buffer(0)]], device const half4* e [[buffer(1)]], device half4* out [[buffer(2)]], constant Size& size [[buffer(3)]],
                 constant uint* from [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  device const half* name = in + from[at.y] * ROW + AT_MOVES + (NU - 2) * MV;
  e += at.y * MV * (D / 4) + at.x;
  half4 most = 0;
  float4 sum = 0;
  for (int i = 0; i < MV && name[i] != 0; i++) {
    half4 v = max(e[i * (D / 4)], 0.0h);
    most = max(most, v);
    sum += float4(v);
  }
  out += (at.y / 8 * 2 * D + at.x / 2 * 8) * 2 + at.y % 8 * 2 + at.x % 2;
  out[0] = most;
  out[2 * D] = half4(0.05f * sum);
}

/// A number for every action, 16 places at a time; places without one get 0. w: D x D, then what is added, the D weights
/// of the last layer and one more number.
kernel void moves(device const half* in [[buffer(0)]], device const half* e [[buffer(1)]], device const half* me [[buffer(2)]], device half* out [[buffer(3)]],
                  device const half* w [[buffer(4)]], constant Size& size [[buffer(5)]], constant uint* from [[buffer(6)]], uint at [[threadgroup_position_in_grid]],
                  uint t [[thread_index_in_simdgroup]]) {
  threadgroup half told[16][8];
  device const half* name = in + from[at] * ROW + AT_MOVES + (NU - 2) * MV;
  out += from[at] * ANSWERS + HX * CELLS + GL + P * TO;
  e += at * MV * D;
  me += at * UP32(CH + D + GL) + CH;
  device const half *bias = w + D * D, *last = bias + D;
  H c[D / 8];
  EVERY (int j = 0; j < D / 8; j++) c[j] = across(me + 8 * j);
  int n = 0;
  for (; n < MV && name[n] != 0; n += 16) {
    H h[2][D / 8];
    EVERY (int j = 0; j < D / 8; j++)
      EVERY (int r = 0; r < 2; r++) {
        simdgroup_load(h[r][j], e + (n + 8 * r) * D + 8 * j, D);
        of(h[r][j]) = max(of(h[r][j]) + of(c[j]), 0.0h);
      }
    F sum[2] = {nothing(), nothing()};
    for (int k = 0; k < D; k += 8) {
      H b = across(bias + k), l;
      F y[2] = {nothing(), nothing()};
      EVERY (int i = 0; i < D / 8; i++) {
        H a;
        simdgroup_load(a, w + (k / 32 * UP8(D) + 8 * i) * 32 + 64 * (k / 8 % 4));
        EVERY (int r = 0; r < 2; r++) simdgroup_multiply_accumulate(y[r], h[r][i], a, y[r]);
      }
      simdgroup_load(l, last + 8 * k);
      EVERY (int r = 0; r < 2; r++) {
        H z;
        of(z) = half2(max(of(y[r]) + float2(of(b)), 0.0f)) + of(h[r][k / 8]);
        simdgroup_multiply_accumulate(sum[r], z, l, sum[r]);
      }
    }
    EVERY (int r = 0; r < 2; r++) simdgroup_store(halves(sum[r]), &told[8 * r][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 16) out[n + t] = told[t][0] + last[8 * D];
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (n += t; n < MV; n += 32) out[n] = 0;
}

// ---- the players, in tiles, one player after the other; `tables` is a multiple of 8

/// The tile of numbers n .. n + 7 of a player for a group of tables, of rows of `row` numbers.
template <typename T>
inline T tile(T x, int player, int group, constant Size& size, int row, int n) {
  return x + (player * size.tables + group * 8) * row + n * 8;
}

/// What a player has and what is the same for all.
template <int N>
[[kernel]] void meet(device const half* x [[buffer(0)]], device half* out [[buffer(1)]], device const half* w [[buffer(2)]], device const half* seat [[buffer(3)]],
                 constant Size& size [[buffer(4)]], uint2 where [[threadgroup_position_in_grid]]) {
  uint2 at = where + uint2(size.first, 0);
  F sum[N][4], all[1][4];
  clear(sum);
  clear(all);
  x += at.x * FLATS * 8;
  w += at.y * (OWN + UP8(SH)) * 32;
  device const half *a[N], *b[1] = {x + F_TABLE * 8};
  EVERY (int q = 0; q < N; q++) a[q] = x + q * OWN * 8;
  times(sum, a, OWN, w);
  times_few(all, b[0], UP8(SH), w + OWN * 32);
  EVERY (int q = 0; q < N; q++)
    EVERY (int j = 0; j < 4; j++) {
      H y, s = across(seat + q * W + 32 * at.y + 8 * j);
      of(y) = half2(of(sum[q][j]) + of(all[0][j]) + float2(of(s)));
      simdgroup_store(y, tile(out, q, at.x, size, W, 32 * at.y + 8 * j));
    }
}
FOR_PLAYERS(meet)

/// How each player sees the map, in fewer numbers.
template <int N>
[[kernel]] void eye(device const half* x [[buffer(0)]], device half* out [[buffer(1)]], device const half* w [[buffer(2)]], device const half* bias [[buffer(3)]],
                constant Size& size [[buffer(4)]], uint2 where [[threadgroup_position_in_grid]]) {
  uint2 at = where + uint2(size.first, 0);
  F sum[N][4];
  clear(sum);
  device const half* a[N];
  EVERY (int q = 0; q < N; q++) a[q] = x + (at.x * 24 + q * PARTS) * SEEN * 8;
  times(sum, a, PARTS * SEEN, w + at.y * PARTS * SEEN * 32);
  EVERY (int j = 0; j < 4; j++) {
    H b = across(bias + 32 * at.y + 8 * j);
    EVERY (int q = 0; q < N; q++) {
      H y;
      of(y) = half2(max(of(sum[q][j]) + float2(of(b)), 0.0f));
      simdgroup_store(y, tile(out, q, at.x, size, E, 32 * at.y + 8 * j));
    }
  }
}
FOR_PLAYERS(eye)

/// The rows of the players for the next layer, and their sum and the most of them, 2 W numbers.
template <int N>
inline void leave(thread H (&t)[N][4], device half* out, device half* over, constant Size& size, uint2 at) {
  EVERY (int j = 0; j < 4; j++) {
    H sum, most;
    float2 s = 0;
    half2 m = of(t[0][j]);
    EVERY (int q = 0; q < N; q++) {
      s += float2(of(t[q][j]));
      m = max(m, of(t[q][j]));
      simdgroup_store(t[q][j], tile(out, q, at.x, size, W, 32 * at.y + 8 * j));
    }
    of(sum) = half2(s);
    of(most) = m;
    simdgroup_store(sum, tile(over, 0, at.x, size, 2 * W, 32 * at.y + 8 * j));
    simdgroup_store(most, tile(over, 0, at.x, size, 2 * W, W + 32 * at.y + 8 * j));
  }
}

/// Everything about a player together. Only the one who decides hears of what is legal, of the cells and of
/// the actions. there: [player][table].
template <int N>
[[kernel]] void join(device const half* met [[buffer(0)]], device const half* x [[buffer(1)]], device const half* eye [[buffer(2)]],
                 device const half* cells [[buffer(3)]], device const half* found [[buffer(4)]], device const half* there [[buffer(5)]],
                 device half* out [[buffer(6)]], device half* over [[buffer(7)]], device const half* w [[buffer(8)]],
                 constant Size& size [[buffer(9)]], uint2 where [[threadgroup_position_in_grid]]) {
  uint2 at = where + uint2(size.first, 0);
  F sum[N][4], now[1][4];
  clear(sum);
  clear(now);
  int first = at.x * 8;
  w += at.y * (UP8(E) + UP8(LG) + UP8(SQ * CELLS) + 2 * D) * 32;
  device const half *a[N], *b[1] = {x + (at.x * FLATS + F_LEGAL) * 8};
  EVERY (int q = 0; q < N; q++) a[q] = tile(eye, q, at.x, size, E, 0);
  times(sum, a, E, w);
  w += UP8(E) * 32;
  times_few(now, b[0], UP8(LG), w);
  w += UP8(LG) * 32;
  b[0] = cells + first * UP8(SQ * CELLS);
  times(now, b, UP8(SQ * CELLS), w);
  w += UP8(SQ * CELLS) * 32;
  b[0] = found + first * 2 * D;
  times(now, b, 2 * D, w);
  H t[N][4];
  EVERY (int q = 0; q < N; q++) {
    H m = down(there + q * size.tables + first);
    EVERY (int j = 0; j < 4; j++) {
      H u;
      simdgroup_load(u, tile(met, q, at.x, size, W, 32 * at.y + 8 * j));
      float2 v = of(sum[q][j]) + float2(of(u));
      if (q == 0) v += of(now[0][j]);
      of(t[q][j]) = half2(max(v, 0.0f)) * of(m);
    }
  }
  leave(t, out, over, size, at);
}
FOR_PLAYERS(join)

/// One layer: t + relu(t A + (sum, most) S + bias) for the players who are there.
template <int N>
[[kernel]] void layer(device const half* t [[buffer(0)]], device const half* over [[buffer(1)]], device const half* there [[buffer(2)]],
                  device half* out [[buffer(3)]], device half* next [[buffer(4)]], device const half* w [[buffer(5)]], device const half* bias [[buffer(6)]],
                  constant Size& size [[buffer(7)]], uint2 where [[threadgroup_position_in_grid]]) {
  uint2 at = where + uint2(size.first, 0);
  F sum[N][4], all[1][4];
  clear(sum);
  clear(all);
  int first = at.x * 8;
  w += at.y * 3 * W * 32;
  device const half *a[N], *b[1] = {over + first * 2 * W};
  EVERY (int q = 0; q < N; q++) a[q] = tile(t, q, at.x, size, W, 0);
  times(sum, a, W, w);
  times(all, b, 2 * W, w + W * 32);
  H y[N][4], c[4];
  EVERY (int j = 0; j < 4; j++) c[j] = across(bias + 32 * at.y + 8 * j);
  EVERY (int q = 0; q < N; q++) {
    H m = down(there + q * size.tables + first);
    EVERY (int j = 0; j < 4; j++) {
      H old;
      simdgroup_load(old, a[q] + (32 * at.y + 8 * j) * 8);
      float2 v = of(sum[q][j]) + of(all[0][j]) + float2(of(c[j]));
      of(y[q][j]) = of(old) + half2(max(v, 0.0f)) * of(m);
    }
  }
  leave(y, out, next, size, at);
}
FOR_PLAYERS(layer)

/// Who is there, [player][table].
kernel void present(device const half* in [[buffer(0)]], device half* out [[buffer(1)]], constant Size& size [[buffer(2)]], constant uint* from [[buffer(3)]],
                    uint2 at [[thread_position_in_grid]]) {
  out[at.x * size.tables + at.y] = in[from[at.y] * ROW + AT_FLAT + at.x * P1];
}

// ---- the answers

/// From the row of the player who decides: something for every hex channel, for every number of an action, and
/// the answers that are not about a hex. [table][UP32(CH + D + GL)]
kernel void me(device const half* t [[buffer(0)]], device half* out [[buffer(1)]], device const half* w [[buffer(2)]], device const half* bias [[buffer(3)]],
               uint2 at [[threadgroup_position_in_grid]]) {
  F sum[1][4];
  clear(sum);
  device const half* a[1] = {t + at.x * 8 * W};
  times(sum, a, W, w + at.y * W * 32);
  EVERY (int j = 0; j < 4; j++) {
    H y, b = across(bias + 32 * at.y + 8 * j);
    of(y) = half2(of(sum[0][j]) + float2(of(b)));
    simdgroup_store(y, out + at.x * 8 * UP32(CH + D + GL) + 32 * at.y + 8 * j, UP32(CH + D + GL));
  }
}

template <int N>
[[kernel]] void far(device const half* t [[buffer(0)]], device half* out [[buffer(1)]], device const half* w [[buffer(2)]], device const half* bias [[buffer(3)]],
                constant Size& size [[buffer(4)]], uint2 where [[threadgroup_position_in_grid]]) {
  uint2 at = where + uint2(size.first, 0);
  F sum[N][4];
  clear(sum);
  device const half* a[N];
  EVERY (int q = 0; q < N; q++) a[q] = tile(t, q, at.x, size, W, 0);
  times(sum, a, W, w + at.y * W * 32);
  EVERY (int j = 0; j < 4; j++) {
    H b = across(bias + 32 * at.y + 8 * j);
    EVERY (int q = 0; q < N; q++) {
      H y;
      of(y) = half2(max(of(sum[q][j]) + float2(of(b)), 0.0f));
      simdgroup_store(y, tile(out, q, at.x, size, V, 32 * at.y + 8 * j));
    }
  }
}
FOR_PLAYERS(far)

/// The forecast for a player: from `far`, and a straight line from his own numbers, plain and times the rounds left.
/// w: blocks of 8 x 8 for V inputs, then two each for the numbers of a player, then what is added, a block that picks the
/// rounds left, and what is said about an empty seat.
template <int N>
[[kernel]] void fate(device const half* far [[buffer(0)]], device const half* x [[buffer(1)]], device half* out [[buffer(2)]], device const half* w [[buffer(3)]],
                 constant Size& size [[buffer(4)]], constant uint* from [[buffer(5)]], uint2 where [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]]) {
  uint at = size.first + where.x;
  threadgroup half told[N][8][8];
  enum { LEFT = 23 };
  x += at * FLATS * 8;
  device const half* bias = w + (V + 2 * OWN) * 8;
  F sum[N], later[N];
  EVERY (int q = 0; q < N; q++) sum[q] = nothing(), later[q] = nothing();
  for (int i = 0; i < V; i += 8, w += 64) {
    H b;
    simdgroup_load(b, w);
    EVERY (int q = 0; q < N; q++) {
      H a;
      simdgroup_load(a, tile(far, q, at, size, V, i));
      simdgroup_multiply_accumulate(sum[q], a, b, sum[q]);
    }
  }
  for (int i = 0; i < OWN; i += 8, w += 128) {
    H b, c;
    simdgroup_load(b, w);
    simdgroup_load(c, w + 64);
    EVERY (int q = 0; q < N; q++) {
      H a;
      simdgroup_load(a, x + (q * OWN + i) * 8);
      simdgroup_multiply_accumulate(sum[q], a, b, sum[q]);
      simdgroup_multiply_accumulate(later[q], a, c, later[q]);
    }
  }
  // the rounds left are one column of a tile, a block of 8 such columns is wanted
  H l, one, b = across(bias);
  simdgroup_load(l, x + (F_TABLE + LEFT / 8 * 8) * 8);
  simdgroup_load(one, bias + 8);
  simdgroup_multiply(l, l, one);
  EVERY (int q = 0; q < N; q++) {
    H y;
    of(y) = half2(of(sum[q]) + of(later[q]) * float2(of(l)) + float2(of(b)));
    simdgroup_store(y, &told[q][0][0], 8);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  // told[player][table][number] -> [table][number][player]; for an empty seat it is always the same
  for (uint k = t; k < 8 * TO * P; k += 32) {
    int q = k % P, i = k / P % TO, table = k / (P * TO);
    out[from[at * 8 + table] * ANSWERS + HX * CELLS + GL + i * P + q] = q < N ? told[q][table][i] : bias[72 + i];
  }
}
FOR_PLAYERS(fate)

/// The answers for every hex, [table][answer][hex]. w: [answer][CH + 4]
kernel void hexes(device const half4* x [[buffer(0)]], device const half4* me [[buffer(1)]], device half* out [[buffer(2)]], device const half4* w [[buffer(3)]],
                  constant Size& size [[buffer(4)]], constant uint* from [[buffer(5)]], uint2 at [[thread_position_in_grid]]) {
  int y = at.x / COLS, place = FIRST + y * LINE + at.x - y * COLS;
  x += (at.y * SPACE + place) * (CH / 4);
  me += at.y * (UP32(CH + D + GL) / 4);
  float4 h[CH / 4];
  for (int i = 0; i < CH / 4; i++) h[i] = float4(max(x[i] + me[i], 0.0h));
  for (int k = 0; k < HX; k++, w += CH / 4 + 1) {
    float v = w[CH / 4][0];
    for (int i = 0; i < CH / 4; i++) v += dot(h[i], float4(w[i]));
    out[from[at.y] * ANSWERS + k * CELLS + at.x] = v;
  }
}

kernel void others(device const half* me [[buffer(0)]], device half* out [[buffer(1)]], constant Size& size [[buffer(2)]], constant uint* from [[buffer(3)]],
                   uint2 at [[thread_position_in_grid]]) {
  out[from[at.y] * ANSWERS + HX * CELLS + at.x] = me[at.y * UP32(CH + D + GL) + CH + D + at.x];
}
