"""Steps of the training that PyTorch does in many passes over the memory, done in one or two each on Apple's chip.

`Bend` is a layer's end (norm over the players who are there, relu, and what was there before added), `Crowd` the sum
and the most over the players, `Acts` the legal actions of all tables without the empty places between them, `Adam` the
whole optimizer with the clipping of the gradient and the average of the weights. `Tower` is the map from the planes to the last convolution, `Sight` the map as each player sees it,
`Owners` who will own a hex, `Lesson` how far the choice is from the lesson. The numbers are the same as without them but for
the rounding; tests/test_metal.py compares them.

With all of them a step of 2,048 rows takes 87 ms instead of 163 with the last four pieces of PyTorch, both without waiting
for anything else (2026-12-31).
"""

import torch

SOURCE = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Sums over some of the rows for every number of a row: x and x^2 of the players who are there, x = a + s - usual. s is the same for all
// of a table. `usual` is the mean of the last batches: without it a small variance around a large mean would drown in the rounding.
kernel void bend_sums(device const float4* a, device const float4* s, device const float* there, device const float4* usual, device float4* out,
                      constant long& tables, constant long& seats, constant long& d, constant long& slices, uint2 at [[thread_position_in_grid]]) {
  long first = at.y * tables / slices, last = (at.y + 1) * tables / slices;
  float4 one = 0, two = 0, u = usual[at.x];
  for (long n = first; n < last; n++) {
    float4 y = s[n * d + at.x] - u;
    for (long q = 0; q < seats; q++) {
      float w = there[n * seats + q];
      float4 x = a[(n * seats + q) * d + at.x] + y;
      one += w * x;
      two += w * x * x;
    }
  }
  out[2 * at.y * d + at.x] = one;
  out[(2 * at.y + 1) * d + at.x] = two;
}

// Mean and variance from them, and what is kept of both for playing.
kernel void bend_mean(device const float4* part, device const float* count, device float4* mean, device float4* var, device float4* kept_mean,
                      device float4* kept_var, constant float& momentum, constant long& d, constant long& slices, uint at [[thread_position_in_grid]]) {
  float4 one = 0, two = 0;
  for (long k = 0; k < slices; k++) {
    one += part[2 * k * d + at];
    two += part[(2 * k + 1) * d + at];
  }
  float4 m = one / count[0], v = max(two / count[0] - m * m, 0.0f);
  mean[at] = m + kept_mean[at];
  var[at] = v;
  kept_mean[at] += momentum * m;
  kept_var[at] += momentum * (v - kept_var[at]);
}

kernel void bend(device const float4* a, device const float4* s, device const float* there, device const float4* before, device const float4* mean,
                 device const float4* var, device const float4* weight, device const float4* bias, device float4* out, constant float& eps,
                 constant long& seats, constant long& d, uint2 at [[thread_position_in_grid]]) {
  long i = at.y * d + at.x;
  float4 x = a[i] + s[at.y / seats * d + at.x];
  float4 y = (x - mean[at.x]) * weight[at.x] * rsqrt(var[at.x] + eps) + bias[at.x];
  out[i] = before[i] + max(y, 0.0f) * there[at.y];
}

// The way back: sums of what comes in, plain and times x - mean ..
kernel void bend_back_sums(device const float4* a, device const float4* s, device const float* there, device const float4* mean, device const float4* var,
                           device const float4* weight, device const float4* bias, device const float4* grad, device float4* out, constant float& eps,
                           constant long& tables, constant long& seats, constant long& d, constant long& slices, uint2 at [[thread_position_in_grid]]) {
  long first = at.y * tables / slices, last = (at.y + 1) * tables / slices;
  float4 one = 0, two = 0, m = mean[at.x], k = weight[at.x] * rsqrt(var[at.x] + eps), b = bias[at.x];
  for (long n = first; n < last; n++) {
    float4 y = s[n * d + at.x] - m;
    for (long q = 0; q < seats; q++) {
      long i = (n * seats + q) * d + at.x;
      float4 x = a[i] + y;
      float4 g = select(float4(0), grad[i] * there[n * seats + q], x * k + b > 0);
      one += g;
      two += g * x;
    }
  }
  out[2 * at.y * d + at.x] = one;
  out[(2 * at.y + 1) * d + at.x] = two;
}

kernel void bend_back_join(device const float4* part, device const float4* var, device float4* to_weight, device float4* to_bias, constant float& eps,
                           constant long& d, constant long& slices, uint at [[thread_position_in_grid]]) {
  float4 one = 0, two = 0;
  for (long k = 0; k < slices; k++) {
    one += part[2 * k * d + at];
    two += part[(2 * k + 1) * d + at];
  }
  to_bias[at] = one;
  to_weight[at] = two * rsqrt(var[at] + eps);
}

// .. and the gradients of a and of s.
kernel void bend_back(device const float4* a, device const float4* s, device const float* there, device const float* count, device const float4* mean,
                      device const float4* var, device const float4* weight, device const float4* bias, device const float4* grad,
                      device const float4* to_weight, device const float4* to_bias, device float4* to_a, device float4* to_s, constant float& eps,
                      constant long& seats, constant long& d, uint2 at [[thread_position_in_grid]]) {
  float4 r = rsqrt(var[at.x] + eps), k = weight[at.x] * r, b = bias[at.x], sum = 0;
  float4 one = to_bias[at.x] / count[0], two = to_weight[at.x] * r / count[0];
  float4 y = s[at.y * d + at.x] - mean[at.x];
  for (long q = 0; q < seats; q++) {
    long i = (at.y * seats + q) * d + at.x;
    float w = there[at.y * seats + q];
    float4 x = a[i] + y;
    float4 g = k * w * (select(float4(0), grad[i], x * k + b > 0) - one - x * two);
    to_a[i] = g;
    sum += g;
  }
  to_s[at.y * d + at.x] = sum;
}

// The sum and the most over the seats.
kernel void crowd(device const float4* t, device float4* out, constant long& seats, constant long& d, uint2 at [[thread_position_in_grid]]) {
  float4 sum = 0, most = -INFINITY;
  for (long q = 0; q < seats; q++) {
    float4 v = t[(at.y * seats + q) * d + at.x];
    sum += v;
    most = max(most, v);
  }
  out[2 * at.y * d + at.x] = sum;
  out[(2 * at.y + 1) * d + at.x] = most;
}

// Seats that share the most share what comes back.
kernel void crowd_back(device const float4* t, device const float4* out, device const float4* grad, device float4* to_t, constant long& seats,
                       constant long& d, uint2 at [[thread_position_in_grid]]) {
  float4 most = out[(2 * at.y + 1) * d + at.x], a = grad[2 * at.y * d + at.x], b = grad[(2 * at.y + 1) * d + at.x], as_many = 0;
  for (long q = 0; q < seats; q++) as_many += float4(t[(at.y * seats + q) * d + at.x] == most);
  b /= as_many;
  for (long q = 0; q < seats; q++) {
    long i = (at.y * seats + q) * d + at.x;
    to_t[i] = a + select(float4(0), b, t[i] == most);
  }
}

// ---- the actions: those of table n are number range[n].x and the range[n].y - 1 after it

/// Their numbers, stored in x as [number][place], and where they stand in the policy.
kernel void act_gather(device const half* x, device const int2* range, device float* out, device int* index, constant long& row, constant long& first,
                       constant long& numbers, constant long& places, uint2 at [[thread_position_in_grid]]) {
  int2 r = range[at.y];
  if (int(at.x) >= r.y) return;
  device const half* a = x + at.y * row + first + at.x;
  out += (r.x + at.x) * (numbers - 2);
  for (int i = 0; i < numbers - 2; i++) out[i] = a[i * places];
  index[r.x + at.x] = (int(a[(numbers - 2) * places]) - 1) * 64 + int(a[(numbers - 1) * places]);
}

/// The most and the sum over the actions of a table, of what is above 0.
kernel void act_pool(device const float4* e, device const int2* range, device float4* out, constant float& part, constant long& d,
                     uint2 at [[thread_position_in_grid]]) {
  int2 r = range[at.y];
  float4 most = 0, sum = 0;
  for (int i = r.x; i < r.x + r.y; i++) {
    float4 v = max(e[i * d + at.x], 0.0f);
    most = max(most, v);
    sum += v;
  }
  out[2 * at.y * d + at.x] = most;
  out[(2 * at.y + 1) * d + at.x] = sum * part;
}

kernel void act_pool_back(device const float4* e, device const int2* range, device const float4* out, device const float4* grad, device float4* to_e,
                          constant float& part, constant long& d, uint2 at [[thread_position_in_grid]]) {
  int2 r = range[at.y];
  float4 most = out[2 * at.y * d + at.x], a = grad[2 * at.y * d + at.x], b = grad[(2 * at.y + 1) * d + at.x] * part, as_many = 0;
  for (int i = r.x; i < r.x + r.y; i++) as_many += float4(e[i * d + at.x] == most);
  a /= max(as_many, 1.0f);
  for (int i = r.x; i < r.x + r.y; i++) {
    float4 v = e[i * d + at.x];
    to_e[i * d + at.x] = select(float4(0), b + select(float4(0), a, v == most), v > 0);
  }
}

/// relu(e + c), c is the same for all actions of a table.
kernel void act_lift(device const float4* e, device const float4* c, device const int2* range, device float4* out, constant long& d,
                     uint2 at [[thread_position_in_grid]]) {
  int2 r = range[at.y];
  float4 more = c[at.y * d + at.x];
  for (int i = r.x; i < r.x + r.y; i++) out[i * d + at.x] = max(e[i * d + at.x] + more, 0.0f);
}

kernel void act_lift_back(device const float4* out, device const int2* range, device const float4* grad, device float4* to_e, device float4* to_c,
                          constant long& d, uint2 at [[thread_position_in_grid]]) {
  int2 r = range[at.y];
  float4 sum = 0;
  for (int i = r.x; i < r.x + r.y; i++) {
    float4 g = select(float4(0), grad[i * d + at.x], out[i * d + at.x] > 0);
    to_e[i * d + at.x] = g;
    sum += g;
  }
  to_c[at.y * d + at.x] = sum;
}

/// A number for every action goes to its place in the policy.
kernel void act_spread(device float* policy, device const float* s, device const int* index, device const int2* range, constant long& width,
                       uint n [[thread_position_in_grid]]) {
  for (int i = range[n].x; i < range[n].x + range[n].y; i++) policy[n * width + index[i]] += s[i];
}

kernel void act_spread_back(device const float* grad, device const int* index, device const int2* range, device float* to_s, constant long& width,
                            uint n [[thread_position_in_grid]]) {
  for (int i = range[n].x; i < range[n].x + range[n].y; i++) to_s[i] = grad[n * width + index[i]];
}

// ---- the map, see `Tower`, `Sight` and `Owners`. x: rows of half precision that begin with the planes, [plane][hex]. Between the
// kernels of the tower a map lies as [place][channel] with empty places around it, so that no kernel has to ask where it ends.
#define ROWS 9
#define COLS 17
#define CELLS (ROWS * COLS)
#define LINE 18    // a line of such a map: the hexes and one empty place
#define FIRST 19   // hex 0 in it
#define SPACE 200  // places of a map
#define LIST 96    // room for the numbers of a hex that are not 0
#define CH 32      // channels
#define V (CH / 4)
#define EVERY _Pragma("clang loop unroll(full)") for
constant int AROUND[9] = {-LINE - 1, -LINE, -LINE + 1, -1, 0, 1, LINE - 1, LINE, LINE + 1};
typedef simdgroup_matrix<float, 8, 8> F;
typedef simdgroup_matrix<half, 8, 8> H;
// the two numbers of a block that a thread holds; blocks loaded in the same way have the same ones
inline thread float2& of(thread F& m) { return reinterpret_cast<thread float2&>(m.thread_elements()); }
inline thread half2& of(thread H& m) { return reinterpret_cast<thread half2&>(m.thread_elements()); }
inline F nothing() {
  F m;
  of(m) = 0;
  return m;
}
/// Which two these are, row and column; `count` holds 0, 1, 2 .. 63.
struct Own {
  int2 row, column;
};
inline Own own_of(device const float* count) {
  F m;
  simdgroup_load(m, count, 8);
  int2 k = int2(of(m));
  return {k / 8, k % 8};
}
inline int place_of(int cell) {
  int y = cell / COLS;
  return FIRST + y * LINE + cell - y * COLS;
}

/// The weights of a convolution, [out][in][9], in blocks: [place around][in / 8][out / 8][in % 8][out % 8]. For the way back
/// in and out change sides, and so do the places.
kernel void conv_pack(device const float* w, device float* to, constant long& back, uint3 at [[thread_position_in_grid]]) {
  int a = at.x, b = at.y, k = at.z;
  to[k * CH * CH + (a / 8 * (CH / 8) + b / 8) * 64 + a % 8 * 8 + b % 8] = back ? w[(a * CH + b) * 9 + 8 - k] : w[(b * CH + a) * 9 + k];
}
/// Those of the first one, [channel][plane][9], as [place around][plane][channel].
kernel void stem_pack(device const float* w, device float* to, constant long& planes, uint3 at [[thread_position_in_grid]]) {
  to[(at.z * LIST + at.y) * CH + at.x] = w[(at.x * planes + at.y) * 9 + at.z];
}

/// For every hex its numbers that are not 0: plane << 16 | number, in the first one also how many there are << 24.
kernel void map_open(device const half* x, device uint* out, constant long& row, constant long& planes, uint2 at [[thread_position_in_grid]]) {
  int n = 0;
  x += at.y * row + at.x;
  out += (at.y * SPACE + place_of(at.x)) * LIST;
  uint first = 0;
  for (int k = 0; k < planes; k++) {
    half v = x[k * CELLS];
    if (v == 0) continue;
    uint e = uint(k) << 16 | as_type<ushort>(v);
    if (n) out[n] = e;
    else first = e;
    n++;
  }
  out[0] = first | uint(n) << 24;
}

kernel void map_stem(device const uint* list, device const float4* w, device const float4* more, device float4* out, uint2 at [[thread_position_in_grid]]) {
  int place = at.y * SPACE + place_of(at.x);
  float4 sum[V];
  EVERY (int j = 0; j < V; j++) sum[j] = more[at.y * V + j];
  for (int k = 0; k < 9; k++, w += LIST * V) {
    device const uint* e = list + (place + AROUND[k]) * LIST;
    uint v = e[0];
    int n = v >> 24;
    for (int i = 0; i < n;) {
      device const float4* m = w + (v >> 16 & 127) * V;
      float h = as_type<half2>(v).x;
      EVERY (int j = 0; j < V; j++) sum[j] += h * m[j];
      v = e[++i];
    }
  }
  EVERY (int j = 0; j < V; j++) out[place * V + j] = sum[j];
}

/// Sums for mean and variance of every channel, around `usual`; see bend_sums.
kernel void norm_sums(device const float4* y, device const float4* usual, device float4* out, constant long& tables, constant long& slices,
                      uint2 at [[thread_position_in_grid]]) {
  int first = at.y * tables / slices, last = (at.y + 1) * tables / slices;
  float4 one = 0, two = 0, u = usual[at.x];
  for (int n = first; n < last; n++)
    for (int r = 0; r < ROWS; r++) {
      device const float4* a = y + (n * SPACE + FIRST + r * LINE) * V + at.x;
      for (int c = 0; c < COLS; c++) {
        float4 v = a[c * V] - u;
        one += v;
        two += v * v;
      }
    }
  out[2 * at.y * V + at.x] = one;
  out[(2 * at.y + 1) * V + at.x] = two;
}

kernel void norm_mean(device const float4* part, device float4* mean, device float4* var, device float4* kept_mean, device float4* kept_var,
                      constant float& count, constant float& momentum, constant long& slices, uint at [[thread_position_in_grid]]) {
  float4 one = 0, two = 0;
  for (int k = 0; k < slices; k++) {
    one += part[2 * k * V + at];
    two += part[(2 * k + 1) * V + at];
  }
  float4 m = one / count, v = max(two / count - m * m, 0.0f);
  mean[at] = m + kept_mean[at];
  var[at] = v;
  kept_mean[at] += momentum * m;
  kept_var[at] += momentum * (v * (count / (count - 1)) - kept_var[at]);
}

/// relu(before + norm(y)); `with` 0: nothing was there before.
kernel void norm(device const float4* y, device const float4* before, device const float4* mean, device const float4* var, device const float4* weight,
                 device const float4* bias, device float4* out, constant float& eps, constant long& with, uint2 at [[thread_position_in_grid]]) {
  int i = (at.y * SPACE + place_of(at.x)) * V;
  EVERY (int j = 0; j < V; j++) {
    float4 v = (y[i + j] - mean[j]) * weight[j] * rsqrt(var[j] + eps) + bias[j];
    if (with) v += before[i + j];
    out[i + j] = max(v, 0.0f);
  }
}

/// A convolution, for 7 blocks of 8 places of a map at a time; `with`: `before` is added. land: 1 where a place is a hex.
kernel void conv(device const float* x, device const float* w, device const float* land, device const float* before, device float* out,
                 constant long& with, uint2 at [[threadgroup_position_in_grid]]) {
  enum { R = 7 };
  F sum[R][CH / 8];
  EVERY (int r = 0; r < R; r++)
    EVERY (int j = 0; j < CH / 8; j++) sum[r][j] = nothing();
  int place = FIRST + at.x * 8 * R, begin = (at.y * SPACE + place) * CH;
  for (int k = 0; k < 9; k++) {
    device const float* a = x + begin + AROUND[k] * CH;
    for (int i = 0; i < CH; i += 8, w += 8 * CH) {
      F c[CH / 8];
      EVERY (int j = 0; j < CH / 8; j++) simdgroup_load(c[j], w + 64 * j);
      EVERY (int r = 0; r < R; r++) {
        F b;
        simdgroup_load(b, a + 8 * r * CH + i, CH);
        EVERY (int j = 0; j < CH / 8; j++) simdgroup_multiply_accumulate(sum[r][j], b, c[j], sum[r][j]);
      }
    }
  }
  EVERY (int r = 0; r < R; r++) {
    F m;
    simdgroup_load(m, land + place + 8 * r, 0, ulong2(0), true);
    EVERY (int j = 0; j < CH / 8; j++) {
      int i = begin + 8 * r * CH + 8 * j;
      F y;  // the sums themselves must not be written to in this way: they would lie in memory all the time, 15 times slower
      of(y) = of(sum[r][j]);
      if (with) {
        F b;
        simdgroup_load(b, before + i, CH);
        of(y) += of(b);
      }
      of(y) *= of(m);
      simdgroup_store(y, out + i, CH);
    }
  }
}

/// From the order of the tower to [table][channel][hex], and back.
kernel void map_close(device const float* h, device float* out, uint2 at [[thread_position_in_grid]]) {
  int i = (at.y * SPACE + place_of(at.x)) * CH;
  EVERY (int j = 0; j < CH; j++) out[(at.y * CH + j) * CELLS + at.x] = h[i + j];
}
kernel void map_back(device const float* g, device float* out, uint2 at [[thread_position_in_grid]]) {
  int i = (at.y * SPACE + place_of(at.x)) * CH;
  EVERY (int j = 0; j < CH; j++) out[i + j] = g[(at.y * CH + j) * CELLS + at.x];
}

/// The way back through a norm, first the sums (then bend_back_join). h: what came out.
kernel void norm_back_sums(device const float4* y, device const float4* h, device const float4* grad, device const float4* mean, device float4* out,
                           constant long& tables, constant long& slices, uint2 at [[thread_position_in_grid]]) {
  int first = at.y * tables / slices, last = (at.y + 1) * tables / slices;
  float4 one = 0, two = 0, m = mean[at.x];
  for (int n = first; n < last; n++)
    for (int r = 0; r < ROWS; r++) {
      int i = (n * SPACE + FIRST + r * LINE) * V + at.x;
      for (int c = 0; c < COLS; c++, i += V) {
        float4 g = select(float4(0), grad[i], h[i] > 0);
        one += g;
        two += g * (y[i] - m);
      }
    }
  out[2 * at.y * V + at.x] = one;
  out[(2 * at.y + 1) * V + at.x] = two;
}

/// The gradient of y, and in the place of `grad` that of what was there before.
kernel void norm_back(device const float4* y, device const float4* h, device float4* grad, device const float4* mean, device const float4* var,
                      device const float4* weight, device const float4* to_weight, device const float4* to_bias, device float4* to_y, constant float& eps,
                      constant float& count, uint2 at [[thread_position_in_grid]]) {
  int i = (at.y * SPACE + place_of(at.x)) * V;
  EVERY (int j = 0; j < V; j++) {
    float4 r = rsqrt(var[j] + eps), g = select(float4(0), grad[i + j], h[i + j] > 0);
    grad[i + j] = g;
    to_y[i + j] = weight[j] * r * (g - to_bias[j] / count - (y[i + j] - mean[j]) * to_weight[j] * r / count);
  }
}

/// What the weights of a convolution get: for a place around, x there times g here, over the tables of a slice.
kernel void conv_grad(device const float* x, device const float* g, device float* out, constant long& tables, constant long& slices,
                      uint2 at [[threadgroup_position_in_grid]]) {
  F sum[CH / 8][CH / 8];
  EVERY (int i = 0; i < CH / 8; i++)
    EVERY (int j = 0; j < CH / 8; j++) sum[i][j] = nothing();
  int first = at.y * tables / slices, last = (at.y + 1) * tables / slices;
  x += AROUND[at.x] * CH;
  for (int n = first; n < last; n++)
    for (int place = FIRST; place < FIRST + 168; place += 8) {
      int k = (n * SPACE + place) * CH;
      F a[CH / 8], b[CH / 8];
      EVERY (int i = 0; i < CH / 8; i++) simdgroup_load(a[i], x + k + 8 * i, CH, ulong2(0), true);
      EVERY (int j = 0; j < CH / 8; j++) simdgroup_load(b[j], g + k + 8 * j, CH);
      EVERY (int i = 0; i < CH / 8; i++)
        EVERY (int j = 0; j < CH / 8; j++) simdgroup_multiply_accumulate(sum[i][j], a[i], b[j], sum[i][j]);
    }
  out += (at.y * 9 + at.x) * CH * CH;
  EVERY (int i = 0; i < CH / 8; i++)
    EVERY (int j = 0; j < CH / 8; j++) simdgroup_store(sum[i][j], out + (i * (CH / 8) + j) * 64, 8);
}
kernel void conv_grad_join(device const float* part, device float* out, constant long& slices, uint3 at [[thread_position_in_grid]]) {
  int i = at.x, o = at.y, k = at.z;
  float sum = 0;
  part += k * CH * CH + (i / 8 * (CH / 8) + o / 8) * 64 + i % 8 * 8 + o % 8;
  for (int s = 0; s < slices; s++) sum += part[s * 9 * CH * CH];
  out[(o * CH + i) * 9 + k] = sum;
}

/// The same for the first one: 32 planes in a group. Of the blocks of the planes many are 0.
kernel void stem_grad(device const half* x, device const float* g, device float* out, device const float* count, constant long& row, constant long& tables,
                      constant long& slices, uint2 at [[threadgroup_position_in_grid]]) {
  F sum[4][CH / 8];
  EVERY (int i = 0; i < 4; i++)
    EVERY (int j = 0; j < CH / 8; j++) sum[i][j] = nothing();
  Own own = own_of(count);
  int first = at.y * tables / slices, last = (at.y + 1) * tables / slices, k = at.x % 9;
  x += at.x / 9 * 32 * CELLS;
  for (int n = first; n < last; n++)
    for (int i = 0; i < CELLS; i += 8) {
      F a[4];
      bool any_of[4];
      EVERY (int j = 0; j < 4; j++) {
        H m;
        simdgroup_load(m, x + n * row + 8 * j * CELLS + i, CELLS);
        of(a[j]) = float2(of(m));
        any_of[j] = simd_any(any(of(m) != 0));
      }
      if (!(any_of[0] || any_of[1] || any_of[2] || any_of[3])) continue;
      int2 cell = i + own.row;
      bool2 real = cell < CELLS;
      int2 from = (n * SPACE + FIRST + cell / COLS * LINE + cell % COLS - AROUND[k]) * CH + own.column;
      F b[CH / 8];
      EVERY (int j = 0; j < CH / 8; j++) of(b[j]) = float2(real.x ? g[from.x + 8 * j] : 0, real.y ? g[from.y + 8 * j] : 0);
      EVERY (int l = 0; l < 4; l++)
        if (any_of[l]) {
          EVERY (int j = 0; j < CH / 8; j++) simdgroup_multiply_accumulate(sum[l][j], a[l], b[j], sum[l][j]);
        }
    }
  out += (at.y * 27 + at.x) * 32 * CH;
  EVERY (int i = 0; i < 4; i++)
    EVERY (int j = 0; j < CH / 8; j++) simdgroup_store(sum[i][j], out + (i * (CH / 8) + j) * 64, 8);
}
kernel void stem_grad_join(device const float* part, device float* out, constant long& planes, constant long& slices, uint3 at [[thread_position_in_grid]]) {
  int i = at.x, o = at.y, k = at.z;
  float sum = 0;
  part += (i / 32 * 9 + k) * 32 * CH + (i % 32 / 8 * (CH / 8) + o / 8) * 64 + i % 8 * 8 + o % 8;
  for (int s = 0; s < slices; s++) sum += part[s * 27 * 32 * CH];
  out[(o * planes + i) * 9 + k] = sum;
}

/// Over all hexes of a table.
kernel void map_sum(device const float4* g, device float4* out, uint2 at [[thread_position_in_grid]]) {
  float4 sum = 0;
  for (int c = 0; c < CELLS; c++) sum += g[(at.y * SPACE + place_of(c)) * V + at.x];
  out[at.y * V + at.x] = sum;
}

// ---- the map as each player sees it: `View` in model3.py
#define SEATS 5
constant int HOME = 4, NEAR = 5, OTHERS = 8, BUILT = 16, NEUTRAL = 28, REACH = 31, BEAMS = 83, PLANES = 89;
#define MASKS (4 * SEATS)
#define WIDE 160  // hexes, rounded up
#define EACH (4 * (PLANES + CH) + 16)  // numbers for a player

inline float2 homes(device const half* x, int q) {  // his free home land and what is next to it
  if (q) return float2(x[(OTHERS + 2 * q - 2) * CELLS], x[(OTHERS + 2 * q - 1) * CELLS]);
  float taken = x[NEUTRAL * CELLS];
  for (int k = 0; k < SEATS; k++) taken += x[(BUILT + k) * CELLS];
  return float2(x[HOME * CELLS], x[NEAR * CELLS]) * (1 - min(taken, 1.0f));
}

/// For every hex the masks of all players, [player][4], and what else is summed under them: number 88 of the planes, how many
/// houses are around it, whose reach it is in, and the houses of each player around it.
kernel void sight_masks(device const half* x, device float* masks, device float* more, constant long& row, uint2 at [[thread_position_in_grid]]) {
  int c = at.x;
  masks += (at.y * (MASKS + 4)) * WIDE + c;
  more += at.y * 8 * WIDE + c;
  if (c >= CELLS) {
    for (int k = 0; k < MASKS + 4; k++) masks[k * WIDE] = 0;
    for (int k = 0; k < 8; k++) more[k * WIDE] = 0;
    return;
  }
  x += at.y * row + c;
  int r = c / COLS, s = c % COLS;
  float built[SEATS], reach[SEATS], beside[SEATS], in_reach = 0, houses = 0;
  EVERY (int q = 0; q < SEATS; q++) {
    device const half* b = x + (BUILT + q) * CELLS;
    built[q] = b[0], reach[q] = x[(REACH + q) * CELLS];
    float n = 0;
    if (r > 0) n += b[-COLS] + (s < COLS - 1 ? b[1 - COLS] : 0);
    if (s > 0) n += b[-1];
    if (s < COLS - 1) n += b[1];
    if (r < ROWS - 1) n += b[COLS] + (s > 0 ? b[COLS - 1] : 0);
    beside[q] = n, houses += n, in_reach += reach[q];
  }
  EVERY (int q = 0; q < SEATS; q++) {
    float home = homes(x, q).x, also = min(in_reach - reach[q], 1.0f);
    masks[4 * q * WIDE] = built[q] * 0.2f;
    masks[(4 * q + 1) * WIDE] = reach[q] * 0.1f;
    masks[(4 * q + 2) * WIDE] = reach[q] * home * 0.3f;
    masks[(4 * q + 3) * WIDE] = home * also * 0.3f;
    more[(3 + q) * WIDE] = beside[q];
  }
  EVERY (int k = 0; k < 4; k++) masks[(MASKS + k) * WIDE] = 0;
  more[0] = x[88 * CELLS], more[WIDE] = houses, more[2 * WIDE] = in_reach;
}

/// [masks][hexes] x [hexes][numbers]: 88 planes, 32 channels, and the 8 of `more`; 32 of them in a group.
kernel void sight_sums(device const half* x, device const float* h, device const float* masks, device const float* more, device float* out,
                       device float* rest, device const float* count, constant long& row, uint2 at [[threadgroup_position_in_grid]]) {
  Own own = own_of(count);
  F sum[3][4];
  EVERY (int r = 0; r < 3; r++)
    EVERY (int j = 0; j < 4; j++) sum[r][j] = nothing();
  x += at.y * row;
  h += at.y * CH * CELLS;
  masks += at.y * (MASKS + 4) * WIDE;
  more += at.y * 8 * WIDE;
  for (int i = 0; i < WIDE; i += 8) {
    F a[3];
    bool any_of = false;
    EVERY (int r = 0; r < 3; r++) {
      simdgroup_load(a[r], masks + 8 * r * WIDE + i, WIDE);
      any_of |= any(of(a[r]) != 0);
    }
    if (!simd_any(any_of)) continue;
    EVERY (int j = 0; j < 4; j++) {
      int k = 4 * at.x + j;
      F b;
      if (k < 11) {
        H m;
        simdgroup_load(m, x + 8 * k * CELLS + i, CELLS, ulong2(0), true);
        of(b) = float2(of(m));
      } else if (k < 15) {
        if (i + 8 <= CELLS) simdgroup_load(b, h + 8 * (k - 11) * CELLS + i, CELLS, ulong2(0), true);
        else of(b) = select(float2(0), float2(h[(8 * (k - 11) + own.column.x) * CELLS + min(i + own.row.x, CELLS - 1)], h[(8 * (k - 11) + own.column.y) * CELLS + min(i + own.row.y, CELLS - 1)]), i + own.row < CELLS);
      } else {
        simdgroup_load(b, more + i, WIDE, ulong2(0), true);
      }
      EVERY (int r = 0; r < 3; r++) simdgroup_multiply_accumulate(sum[r][j], a[r], b, sum[r][j]);
    }
  }
  out += at.y * SEATS * EACH;
  rest += at.y * MASKS * 8;
  EVERY (int r = 0; r < 3; r++) {
    int m = 8 * r + own.row.x;
    if (m >= MASKS) continue;
    int begin = m / 4 * EACH + m % 4 * (PLANES + CH);
    EVERY (int j = 0; j < 4; j++) {
      int n = 8 * (4 * at.x + j) + own.column.x;
      float2 v = of(sum[r][j]);
      if (n < 120) {
        if (n >= 88) n++;  // the last plane comes before the channels
        out[begin + n] = v.x, out[begin + n + 1] = v.y;
      } else {
        rest[m * 8 + n - 120] = v.x, rest[m * 8 + n - 119] = v.y;
        if (n == 120) out[begin + 88] = v.x;
      }
    }
  }
}

/// The rest of a player's numbers.
kernel void sight_rest(device const half* x, device const float* rest, device float* out, constant long& row, uint2 at [[thread_position_in_grid]]) {
  int q = at.x;
  x += at.y * row;
  rest += (at.y * SEATS + q) * 32;
  out += (at.y * SEATS + q) * EACH;
  EVERY (int k = 0; k < 4; k++) {
    float his = rest[8 * k + 3 + q];
    out[4 * (PLANES + CH) + 3 * k] = his;
    out[4 * (PLANES + CH) + 3 * k + 1] = rest[8 * k + 1] - his;
    out[4 * (PLANES + CH) + 3 * k + 2] = rest[8 * k + 2] - out[k * (PLANES + CH) + REACH + q];
  }
  float4 sum = 0;
  for (int c = 0; c < CELLS; c++) {
    float reach = x[(REACH + q) * CELLS + c];
    if (reach == 0) continue;
    float others = -reach;
    for (int k = 0; k < SEATS; k++) others += x[(REACH + k) * CELLS + c];
    float2 v = reach * homes(x + c, q);
    sum += float4(v, v * min(others, 1.0f));
  }
  for (int k = 0; k < 4; k++) out[4 * (PLANES + CH) + 12 + k] = sum[k] * 0.2f;
}

/// What the channels of the map get.
kernel void sight_back(device const float* masks, device const float* grad, device float* to_h, device const float* count,
                       uint n [[threadgroup_position_in_grid]]) {
  Own own = own_of(count);
  masks += n * (MASKS + 4) * WIDE;
  grad += n * SEATS * EACH;
  to_h += n * CH * CELLS;
  F g[3][CH / 8];
  EVERY (int r = 0; r < 3; r++) {
    int2 m = 8 * r + own.column, begin = m / 4 * EACH + m % 4 * (PLANES + CH) + PLANES + own.row;
    EVERY (int j = 0; j < CH / 8; j++) of(g[r][j]) = select(float2(0), float2(grad[m.x < MASKS ? begin.x + 8 * j : 0], grad[m.y < MASKS ? begin.y + 8 * j : 0]), m < MASKS);
  }
  for (int i = 0; i < CELLS; i += 8) {
    F a[3];
    EVERY (int r = 0; r < 3; r++) simdgroup_load(a[r], masks + 8 * r * WIDE + i, WIDE);
    EVERY (int j = 0; j < CH / 8; j++) {
      F sum = nothing();
      EVERY (int r = 0; r < 3; r++) simdgroup_multiply_accumulate(sum, g[r][j], a[r], sum);
      if (i + 8 <= CELLS) simdgroup_store(sum, to_h + 8 * j * CELLS + i, CELLS);
      else {
        if (i + own.column.x < CELLS) to_h[(8 * j + own.row.x) * CELLS + i + own.column.x] = of(sum).x;
        if (i + own.column.y < CELLS) to_h[(8 * j + own.row.y) * CELLS + i + own.column.y] = of(sum).y;
      }
    }
  }
}

// ---- who will own a hex, for every `every`th table: relu(a + b[player] + marks of the player there x m) x w + c
#define OWNER 12  // times 4 numbers
inline void marks_of(device const half* x, int q, thread float (&mark)[5]) {
  float2 home = homes(x, q);
  mark[0] = x[(BUILT + q) * CELLS], mark[1] = x[(REACH + q) * CELLS], mark[2] = home.x, mark[3] = home.y, mark[4] = x[(BEAMS + q) * CELLS] * 0.25f;
}
inline float4 four(device const float* w, int at, int step) { return float4(w[at], w[at + step], w[at + 2 * step], w[at + 3 * step]); }

/// a [table][number][hex], b [table][player][number], m [number][5], w [number]
kernel void owners(device const half* x, device const float* a, device const float4* b, device const float* m, device const float4* w, device const float* c,
                   device float* out, constant long& row, constant long& every, uint3 at [[thread_position_in_grid]]) {
  int cell = at.x, q = at.y, n = at.z;
  x += n * every * row + cell;
  float mark[5], sum = c[0], land = x[0];
  marks_of(x, q, mark);
  a += n * 4 * OWNER * CELLS + cell;
  b += (n * SEATS + q) * OWNER;
  EVERY (int k = 0; k < OWNER; k++) {
    float4 v = four(a, 4 * k * CELLS, CELLS) + b[k];
    EVERY (int j = 0; j < 5; j++) v += mark[j] * four(m, 20 * k + j, 5);
    sum += dot(max(v, 0.0f), w[k]);
  }
  out[(n * SEATS + q) * CELLS + cell] = sum * land - 9 * (1 - land);
}

/// 4 of the numbers, some tables. sums: for m, for w, and for c.
kernel void owners_back(device const half* x, device const float* a, device const float4* b, device const float* m, device const float4* w,
                        device const float* grad, device float* to_a, device float4* to_b, device float4* sums, constant long& row, constant long& every,
                        constant long& tables, constant long& slices, uint2 at [[thread_position_in_grid]]) {
  int k = at.x, first = at.y * tables / slices, last = (at.y + 1) * tables / slices;
  float4 to_m[5] = {0, 0, 0, 0, 0}, to_w = 0, by = w[k], ws[5];
  float to_c = 0;
  EVERY (int j = 0; j < 5; j++) ws[j] = four(m, 20 * k + j, 5);
  for (int n = first; n < last; n++) {
    float4 rows[SEATS], own[SEATS];
    EVERY (int q = 0; q < SEATS; q++) rows[q] = b[(n * SEATS + q) * OWNER + k], own[q] = 0;
    for (int c = 0; c < CELLS; c++) {
      device const half* y = x + n * every * row + c;
      device const float* h = a + (n * OWNER + k) * 4 * CELLS + c;
      float4 u = four(h, 0, CELLS), back = 0;
      float land = y[0];
      if (land != 0)
        for (int q = 0; q < SEATS; q++) {
          float mark[5], g = grad[(n * SEATS + q) * CELLS + c] * land;
          marks_of(y, q, mark);
          float4 v = u + rows[q];
          EVERY (int j = 0; j < 5; j++) v += mark[j] * ws[j];
          float4 d = select(float4(0), g * by, v > 0);
          EVERY (int j = 0; j < 5; j++) to_m[j] += mark[j] * d;
          to_w += g * max(v, 0.0f);
          to_c += g;
          own[q] += d;
          back += d;
        }
      device float* t = to_a + (n * OWNER + k) * 4 * CELLS + c;
      t[0] = back.x, t[CELLS] = back.y, t[2 * CELLS] = back.z, t[3 * CELLS] = back.w;
    }
    EVERY (int q = 0; q < SEATS; q++) to_b[(n * SEATS + q) * OWNER + k] = own[q];
  }
  sums += (at.y * OWNER + k) * 7;
  EVERY (int j = 0; j < 5; j++) sums[j] = to_m[j];
  sums[5] = to_w;
  sums[6] = to_c;
}
kernel void owners_join(device const float4* sums, device float* to_m, device float4* to_w, device float* to_c, constant long& slices,
                        uint k [[thread_position_in_grid]]) {
  float4 all[7] = {0, 0, 0, 0, 0, 0, 0};
  for (int s = 0; s < slices; s++)
    EVERY (int j = 0; j < 7; j++) all[j] += sums[(s * OWNER + k) * 7 + j];
  EVERY (int j = 0; j < 5; j++)
    EVERY (int i = 0; i < 4; i++) to_m[(4 * k + i) * 5 + j] = all[j][i];
  to_w[k] = all[5];
  if (k == 0) to_c[0] = all[6].x;
}

// ---- how far the choice is from the lesson

/// For a table: cross entropy minus the entropy of the lesson, the mean of the legal numbers, and whether both like the same
/// one best. keep: the most, the log of the sum, how much the lesson adds up to, how many are legal.
kernel void lesson(device const float* z, device const uchar* legal, device const half* p, device float2* out, device float* hit, device float4* keep,
                   constant long& width, uint n [[thread_position_in_grid]]) {
  z += n * width, legal += n * width, p += n * width;
  float most = -INFINITY, best = 0, total = 0, sum = 0, many = 0;
  int first = 0, second = 0;
  for (int i = 0; i < width; i++) {
    if (p[i] > best) best = p[i], second = i;
    if (!legal[i]) continue;
    if (z[i] > most) most = z[i], first = i;
    sum += z[i], many += 1;
  }
  for (int i = 0; i < width; i++)
    if (legal[i]) total += exp(z[i] - most);
  float all = log(total), cost = 0, of = 0;
  for (int i = 0; i < width; i++) {
    float v = p[i];
    if (v == 0) continue;
    if (legal[i]) cost -= v * (z[i] - most - all);
    cost += v * log(v + 1e-9f);
    of += legal[i] ? v : 0;
  }
  out[n] = float2(cost, sum / many);
  hit[n] = first == second;
  keep[n] = float4(most, all, of, many);
}
kernel void lesson_back(device const float* z, device const uchar* legal, device const half* p, device const float2* grad, device const float4* keep,
                        device float* out, constant long& width, uint2 at [[thread_position_in_grid]]) {
  long i = at.y * width + at.x;
  float4 k = keep[at.y];
  float2 g = grad[at.y];
  out[i] = legal[i] ? g.x * (k.z * exp(z[i] - k.x - k.y) - p[i]) + g.y / k.w : 0;
}

// One step of AdamW for `n` numbers with the same settings, and the average of the weights.
kernel void adam(device float* p, device const float* g, device float* m, device float* v, device float* e, device const float* clip, constant float& lr,
                 constant float& decay, constant float& b1, constant float& b2, constant float& c1, constant float& c2, constant float& eps,
                 constant float& keep, uint i [[thread_position_in_grid]]) {
  float x = g[i] * clip[0];
  float a = m[i] + (x - m[i]) * (1 - b1), s = v[i] * b2 + x * x * (1 - b2);
  float w = p[i] * (1 - lr * decay) - lr / c1 * a / (sqrt(s) / c2 + eps);
  m[i] = a;
  v[i] = s;
  p[i] = w;
  e[i] += (w - e[i]) * (1 - keep);
}
"""
SLICES = 64
_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = torch.mps.compile_shader(SOURCE)
    return _lib


class Bend(torch.autograd.Function):
    """before + relu(norm(a + s)) for the players who are there. a, before [tables, seats, numbers], s [tables, numbers],
    there [tables, seats, 1], count how many are there in all."""

    @staticmethod
    def forward(ctx, a, s, before, there, count, weight, bias, kept_mean, kept_var, momentum, eps):
        n, q, d = a.shape
        a, s, before, there = a.contiguous(), s.contiguous(), before.contiguous(), there.contiguous()
        k = lib()
        part, mean, var, out = a.new_empty(2 * SLICES, d), a.new_empty(d), a.new_empty(d), torch.empty_like(a)
        k.bend_sums(a, s, there, kept_mean, part, n, q, d // 4, SLICES, threads=(d // 4, SLICES))
        k.bend_mean(part, count, mean, var, kept_mean, kept_var, momentum, d // 4, SLICES, threads=(d // 4,))
        k.bend(a, s, there, before, mean, var, weight, bias, out, eps, q, d // 4, threads=(d // 4, n * q))
        ctx.save_for_backward(a, s, there, count, weight, bias, mean, var)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad):
        a, s, there, count, weight, bias, mean, var = ctx.saved_tensors
        n, q, d = a.shape
        k, grad = lib(), grad.contiguous()
        part, to_weight, to_bias, to_a, to_s = a.new_empty(2 * SLICES, d), a.new_empty(d), a.new_empty(d), torch.empty_like(a), torch.empty_like(s)
        k.bend_back_sums(a, s, there, mean, var, weight, bias, grad, part, ctx.eps, n, q, d // 4, SLICES, threads=(d // 4, SLICES))
        k.bend_back_join(part, var, to_weight, to_bias, ctx.eps, d // 4, SLICES, threads=(d // 4,))
        k.bend_back(a, s, there, count, mean, var, weight, bias, grad, to_weight, to_bias, to_a, to_s, ctx.eps, q, d // 4, threads=(d // 4, n))
        return to_a, to_s, grad, None, None, to_weight, to_bias, None, None, None, None


class Crowd(torch.autograd.Function):
    """torch.cat([t.sum(1), t.amax(1)], 1) of [tables, seats, numbers]."""

    @staticmethod
    def forward(ctx, t):
        n, q, d = t.shape
        t, out = t.contiguous(), t.new_empty(n, 2 * d)
        lib().crowd(t, out, q, d // 4, threads=(d // 4, n))
        ctx.save_for_backward(t, out)
        return out

    @staticmethod
    def backward(ctx, grad):
        t, out = ctx.saved_tensors
        n, q, d = t.shape
        back = torch.empty_like(t)
        lib().crowd_back(t, out, grad.contiguous(), back, q, d // 4, threads=(d // 4, n))
        return back


class Acts:
    """The legal actions of all tables of a batch one after the other: of 128 places for them 37 are in use. `range` says for
    every table which is its first and how many there are; `all` how many in all. The tensors have some rows more, so that
    there are only a few sizes: PyTorch writes a program for each."""

    STEP = 8192

    @staticmethod
    def count(names, dev):
        """From the names of the actions, [tables, places] with 0 where there is none: `range` and `all`. Nothing if they do
        not stand side by side. Done before the step begins, because it would have to wait for all that is under way."""
        there = names > 0
        if (there[:, 1:] & ~there[:, :-1]).any():
            return None
        many = there.sum(1)
        return torch.stack([many.cumsum(0) - many, many], 1).int().to(dev), int(many.sum())

    def __init__(self, x, first, numbers, places, count):
        """x: rows of half precision in which the actions begin at `first`, as [numbers][places]."""
        self.range, self.all = count
        room = (self.all + self.STEP - 1) // self.STEP * self.STEP
        self.numbers, self.index = x.new_zeros(room, numbers - 2, dtype=torch.float32), torch.empty(room, dtype=torch.int32, device=x.device)
        lib().act_gather(x, self.range, self.numbers, self.index, x.shape[1], first, numbers, places, threads=(places, len(x)))

    def pool(self, e, part):
        """[tables, 2 * numbers]: the most of relu(e) over the actions of a table, and `part` of the sum."""
        return Pool.apply(e, self.range, part)

    def lift(self, e, c):
        """relu(e + c), c [tables, numbers]."""
        return Lift.apply(e, c, self.range)

    def spread(self, policy, s):
        """Adds a number for every action to its place in the policy, in place."""
        return Spread.apply(policy, s, self.index, self.range)


class Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, range, part):
        n, d = len(range), e.shape[1]
        e, out = e.contiguous(), e.new_empty(n, 2 * d)
        lib().act_pool(e, range, out, part, d // 4, threads=(d // 4, n))
        ctx.save_for_backward(e, range, out)
        ctx.part = part
        return out

    @staticmethod
    def backward(ctx, grad):
        e, range, out = ctx.saved_tensors
        back = torch.zeros_like(e)
        lib().act_pool_back(e, range, out, grad.contiguous(), back, ctx.part, e.shape[1] // 4, threads=(e.shape[1] // 4, len(range)))
        return back, None, None


class Lift(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e, c, range):
        d, out = e.shape[1] // 4, torch.zeros_like(e)
        lib().act_lift(e.contiguous(), c.contiguous(), range, out, d, threads=(d, len(range)))
        ctx.save_for_backward(out, range)
        return out

    @staticmethod
    def backward(ctx, grad):
        out, range = ctx.saved_tensors
        d, to_e, to_c = out.shape[1] // 4, torch.zeros_like(out), out.new_empty(len(range), out.shape[1])
        lib().act_lift_back(out, range, grad.contiguous(), to_e, to_c, d, threads=(d, len(range)))
        return to_e, to_c, None


class Spread(torch.autograd.Function):
    @staticmethod
    def forward(ctx, policy, s, index, range):
        ctx.mark_dirty(policy)
        lib().act_spread(policy, s.contiguous(), index, range, policy.shape[1], threads=(len(range),))
        ctx.save_for_backward(index, range)
        return policy

    @staticmethod
    def backward(ctx, grad):
        index, range = ctx.saved_tensors
        grad = grad.contiguous()
        back = grad.new_zeros(len(index))
        lib().act_spread_back(grad, index, range, back, grad.shape[1], threads=(len(range),))
        return grad, back, None, None


class Room:
    """Memory for the maps of `n` tables, used again and again: places without a hex are 0 from the start and stay so."""

    free = []
    SPACE, MORE = 200, 40  # places of a map; behind the last one, where kernels may read

    @classmethod
    def take(cls, n):
        for i, r in enumerate(cls.free):
            if r.n >= n:
                return cls.free.pop(i)
        cls.free.clear()  # too small for what is asked for now
        return cls(n)

    def give(self):
        self.free.append(self)

    def __init__(self, n):
        zeros = lambda *s: torch.zeros(*s, device="mps")
        self.n, places = n, n * self.SPACE + self.MORE
        self.list = torch.zeros(places, 96, dtype=torch.int32, device="mps")
        self.y, self.h = [zeros(places, 32) for _ in range(5)], [zeros(places, 32) for _ in range(5)]
        self.g = [zeros(places, 32) for _ in range(3)]
        self.mean, self.var = zeros(5, 32), zeros(5, 32)
        self.stem, self.there, self.back = zeros(9, 96, 32), zeros(4, 9 * 32 * 32), zeros(4, 9 * 32 * 32)


PARTS = 256  # of the tables, for sums over a map
_land = None


def constants():
    """1 for the places of a map that are hexes, and 0, 1, 2 .. 63."""
    global _land
    if _land is None:
        land = torch.zeros(Room.SPACE + 8)
        for y in range(9):
            land[19 + 18 * y : 19 + 18 * y + 17] = 1
        _land = land.to("mps"), torch.arange(64.0, device="mps")
    return _land


class Tower(torch.autograd.Function):
    """The map: the first convolution of the planes and `more`, which is the same for all hexes of a table, then two blocks
    h = relu(h + norm(conv(relu(norm(conv(h)))))). x: rows of half precision that begin with the planes, more [tables, 32],
    kept: mean and variance of the five norms, changed in place, or used as they are if `learn` is not set. back: whether the way
    back will be asked for (then `learn` must be set too).
    w: weights of the first convolution, weight and bias of its norm, then those of the other four."""

    @staticmethod
    def forward(ctx, x, more, kept, learn, back, momentum, eps, *w):
        n, k, r = len(x), lib(), Room.take(len(x))
        land, _ = constants()
        planes, hexes, count = w[0].shape[1], (153, n), float(n * 153)
        x, more = x.contiguous(), more.contiguous()
        k.stem_pack(w[0], r.stem, planes, threads=(32, planes, 9))
        for i in range(4):
            k.conv_pack(w[3 + 3 * i], r.there[i], 0, threads=(32, 32, 9))
        part = more.new_empty(2 * PARTS, 32)

        def bend(i, before):
            mean, var = kept[i]
            if learn:
                k.norm_sums(r.y[i], mean, part, n, PARTS, threads=(8, PARTS))
                k.norm_mean(part, r.mean[i], r.var[i], mean, var, count, momentum, PARTS, threads=(8,))
                mean, var = r.mean[i], r.var[i]
            k.norm(r.y[i], r.y[i] if before is None else before, mean, var, w[3 * i + 1], w[3 * i + 2], r.h[i], eps, int(before is not None), threads=hexes)

        k.map_open(x, r.list, x.shape[1], planes, threads=hexes)
        k.map_stem(r.list, r.stem, more, r.y[0], threads=hexes)
        bend(0, None)
        for i in range(1, 5):
            k.conv(r.h[i - 1], r.there[i - 1], land, r.h[0], r.y[i], 0, threads=(96, n), group_size=(32, 1))
            bend(i, None if i % 2 else r.h[i - 2])
        out = more.new_empty(n, 32, 9, 17)
        k.map_close(r.h[4], out, threads=hexes)
        if learn and back:
            ctx.save_for_backward(x, *w)
            ctx.room, ctx.eps = r, eps
        else:
            r.give()
        return out

    @staticmethod
    def backward(ctx, grad):
        (x, *w), r, eps, k = ctx.saved_tensors, ctx.room, ctx.eps, lib()
        n, (land, number) = len(x), constants()
        planes, hexes, count = w[0].shape[1], (153, n), float(n * 153)
        to, part, wide = [None] * len(w), grad.new_empty(2 * PARTS, 32), grad.new_empty(SLICES, 9 * 32 * 32)
        g, y, c = r.g  # what comes in, that of y, and that of what comes out of the first convolution of a block
        k.map_back(grad.contiguous(), g, threads=hexes)

        def bend(i, g):
            to[3 * i + 1], to[3 * i + 2] = grad.new_empty(32), grad.new_empty(32)
            k.norm_back_sums(r.y[i], r.h[i], g, r.mean[i], part, n, PARTS, threads=(8, PARTS))
            k.bend_back_join(part, r.var[i], to[3 * i + 1], to[3 * i + 2], eps, 8, PARTS, threads=(8,))
            k.norm_back(r.y[i], r.h[i], g, r.mean[i], r.var[i], w[3 * i + 1], to[3 * i + 1], to[3 * i + 2], y, eps, count, threads=hexes)

        def conv(i, before, out):
            to[3 * i] = torch.empty_like(w[3 * i])
            k.conv_grad(r.h[i - 1], y, wide, n, SLICES, threads=(32 * 9, SLICES), group_size=(32, 1))
            k.conv_grad_join(wide, to[3 * i], SLICES, threads=(32, 32, 9))
            k.conv_pack(w[3 * i], r.back[i - 1], 1, threads=(32, 32, 9))
            k.conv(y, r.back[i - 1], land, g, out, int(before), threads=(96, n), group_size=(32, 1))

        for i in (4, 2):
            bend(i, g)
            conv(i, False, c)
            bend(i - 1, c)
            conv(i - 1, True, g)
        bend(0, g)
        to[0], wide, more = torch.empty_like(w[0]), grad.new_empty(SLICES, 27 * 32 * 32), grad.new_empty(n, 32)
        k.stem_grad(x, y, wide, number, x.shape[1], n, SLICES, threads=(32 * 27, SLICES), group_size=(32, 1))
        k.stem_grad_join(wide, to[0], planes, SLICES, threads=(planes, 32, 9))
        k.map_sum(y, more, threads=(8, n))
        r.give()
        ctx.room = None
        return None, more, None, None, None, None, None, *to


class Sight(torch.autograd.Function):
    """`View` of model3.py from the rows x, which begin with the planes, and the 32 channels h of the map."""

    @staticmethod
    def forward(ctx, x, h):
        n, k, (_, number) = len(x), lib(), constants()
        x, h = x.contiguous(), h.contiguous()
        masks, more, out, rest = h.new_empty(n, 24, 160), h.new_empty(n, 8, 160), h.new_empty(n, 5, 500), h.new_empty(n, 20, 8)
        k.sight_masks(x, masks, more, x.shape[1], threads=(160, n))
        k.sight_sums(x, h, masks, more, out, rest, number, x.shape[1], threads=(128, n), group_size=(32, 1))
        k.sight_rest(x, rest, out, x.shape[1], threads=(5, n))
        ctx.save_for_backward(masks)
        ctx.shape = h.shape
        return out

    @staticmethod
    def backward(ctx, grad):
        (masks,), out = ctx.saved_tensors, grad.new_empty(ctx.shape)
        lib().sight_back(masks, grad.contiguous(), out, constants()[1], threads=(32 * len(masks),), group_size=(32,))
        return None, out


class Owners(torch.autograd.Function):
    """Who will own a hex, for every `every`th row of x: a [tables, 48, hexes], b [tables, players, 48], m [48, 5] for the
    marks of a player on a hex, w [1, 48], c [1]. Returns [tables, players, 9, 17]."""

    @staticmethod
    def forward(ctx, x, every, a, b, m, w, c):
        n = len(a)
        x, a, b = x.contiguous(), a.contiguous(), b.contiguous()
        out = a.new_empty(n, 5, 9, 17)
        lib().owners(x, a, b, m, w, c, out, x.shape[1], every, threads=(153, 5, n))
        ctx.save_for_backward(x, a, b, m, w)
        ctx.every = every
        return out

    @staticmethod
    def backward(ctx, grad):
        x, a, b, m, w = ctx.saved_tensors
        n, slices, k = len(a), min(PARTS, len(a)), lib()
        to_a, to_b, to_m, to_w, to_c = torch.empty_like(a), torch.empty_like(b), torch.empty_like(m), torch.empty_like(w), grad.new_empty(1)
        sums = grad.new_empty(slices, 7, 48)
        k.owners_back(x, a, b, m, w, grad.contiguous(), to_a, to_b, sums, x.shape[1], ctx.every, n, slices, threads=(12, slices))
        k.owners_join(sums, to_m, to_w, to_c, slices, threads=(12,))
        return None, None, to_a, to_b, to_m, to_w, to_c


class Lesson(torch.autograd.Function):
    """For every row of a choice z: [cross entropy with the lesson p minus the entropy of p, mean of the legal numbers], and
    whether both have the same one first. z single, legal bytes, p half precision."""

    @staticmethod
    def forward(ctx, z, legal, p):
        n, z = len(z), z.contiguous()
        out, hit, keep = z.new_empty(n, 2), z.new_empty(n), z.new_empty(n, 4)
        lib().lesson(z, legal, p, out, hit, keep, z.shape[1], threads=(n,))
        ctx.save_for_backward(z, legal, p, keep)
        ctx.mark_non_differentiable(hit)
        return out, hit

    @staticmethod
    def backward(ctx, grad, _):
        z, legal, p, keep = ctx.saved_tensors
        out = torch.empty_like(z)
        lib().lesson_back(z, legal, p, grad.contiguous(), keep, out, z.shape[1], threads=(z.shape[1], len(z)))
        return out, None, None


def fits(t):
    return t.device.type == "mps" and t.dtype == torch.float32 and t.shape[-1] % 4 == 0


class Adam:
    """Moves the weights of a network, their average and the state of a torch.optim.AdamW into rows of numbers without
    gaps, and does its steps in one pass over them. The optimizer keeps its groups and its state, so nothing else changes."""

    def __init__(self, net, average, opt):
        self.opt, own, other = opt, dict(net.named_parameters()), dict(average.named_parameters())
        name = {p: k for k, p in own.items()}
        order = [p for g in opt.param_groups for p in g["params"]]
        assert len(order) == len(own) and len({float(opt.state[p]["step"]) for p in order if p in opt.state}) < 2
        n = sum(p.numel() for p in order)
        self.w, self.g, self.m, self.v, self.e = (torch.zeros(n, device="mps") for _ in range(5))
        self.steps, self.cuts, at = 0.0, [], 0
        with torch.no_grad():
            for g in opt.param_groups:
                first = at
                for p in g["params"]:
                    q, s, cut = other[name[p]], opt.state.get(p, {}), slice(at, at + p.numel())
                    at = cut.stop
                    self.steps = float(s.get("step", 0.0))
                    for all, x in ((self.w, p), (self.e, q), (self.m, s.get("exp_avg")), (self.v, s.get("exp_avg_sq"))):
                        if x is not None:
                            all[cut] = x.flatten()
                    p.data, q.data, p.grad = self.w[cut].view(p.shape), self.e[cut].view(p.shape), self.g[cut].view(p.shape)
                    opt.state[p] = {"step": torch.tensor(self.steps), "exp_avg": self.m[cut].view(p.shape), "exp_avg_sq": self.v[cut].view(p.shape)}
                self.cuts.append(slice(first, at))
            pairs = [(e, n) for e, n in zip(average.buffers(), net.buffers())]
            self.kept = [list(x) for x in zip(*[x for x in pairs if x[0].dtype == torch.float32])]  # by the norms
            self.other = [x for x in pairs if x[0].dtype != torch.float32]

    def zero(self):
        self.g.zero_()

    @torch.no_grad()
    def step(self, limit, keep):
        """`limit`: the longest gradient there may be; `keep`: how much of the average stays. Returns how long it was."""
        self.steps += 1
        norm = torch.linalg.vector_norm(self.g)
        clip = (limit / (norm + 1e-6)).clamp(max=1.0)
        for g, cut in zip(self.opt.param_groups, self.cuts):
            (b1, b2), t = g["betas"], self.steps
            lib().adam(self.w[cut], self.g[cut], self.m[cut], self.v[cut], self.e[cut], clip, g["lr"], g["weight_decay"], b1, b2, 1 - b1**t, (1 - b2**t) ** 0.5, g["eps"], keep,
                       threads=(cut.stop - cut.start,))
            for p in g["params"]:
                self.opt.state[p]["step"].fill_(t)
        torch._foreach_lerp_(*self.kept, 1 - keep)
        for e, n in self.other:
            e.copy_(n)
        return norm
