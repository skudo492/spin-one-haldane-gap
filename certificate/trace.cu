// GPU and portable scalar evaluation of the same dyadic Chebyshev certificate.
#include "spin.hpp"
#include <chrono>
#include <type_traits>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BOTH __host__ __device__ __forceinline__
#else
#define BOTH inline
#endif
struct Pair {
  u64 lo, hi;
};
BOTH Pair add(Pair x, Pair y) {
  u64 v = x.lo + y.lo;
  return {v, x.hi + y.hi + (v < x.lo)};
}
BOTH Pair square(i64 x) {
  u64 a = x < 0 ? u64(-x) : u64(x);
#ifdef __CUDA_ARCH__
  return {a * a, __umul64hi(a, a)};
#else
  const u64 b = a >> 32, c = a & 0xffffffffULL;
  u64 ab = b * c, t = (c * c >> 32) + (ab & 0xffffffffULL) * 2;
  return {a * a, b * b + 2 * (ab >> 32) + (t >> 32)};
#endif
}
struct alignas(16) Two {
  i64 x, y;
};
template <int W> using Vec = typename std::conditional<(W < 2), i64, Two>::type;
BOTH i64 nearest(i64 x) { return (x + 16) >> 5; }

template <int T> BOTH Pair norm2(Vec<T> z) {
  // Twice the complex norm squared, including for Eisenstein coordinates.
  if constexpr (T < 2)
    return add(square(z), square(z));
  else {
    Pair v = add(square(z.x), square(z.y));
    if constexpr (T == 2)
      return add(v, square(z.x - z.y));
    else
      return add(v, v);
  }
}
template <int T, int WIDTH>
BOTH Vec<T> apply(const Row &r, const Vec<T> *x, Vec<T> old, int lane, int i,
                  int A, int B, i64 src, int last) {
  const int pos = i * WIDTH + lane;
  int diag = B - A * r.diag;
  if constexpr (T < 2) {
    i64 s = 0;
    for (int j = 0; j < r.degree; ++j)
      s += x[r.to[j] * WIDTH + lane];
    if (r.left >= 0)
      s += (T == 0 ? 1 : -1) * x[r.left * WIDTH + lane];
    if (r.right >= 0)
      s += (T == 0 ? 1 : -1) * x[r.right * WIDTH + lane];
    const i64 a = nearest(diag * x[pos] - A * s);
    return last ? a - 2 * old + 2 * src : a - old + src;
  } else {
    i64 s = 0, t = 0;
    for (int j = 0; j < r.degree; ++j) {
      Two v = x[r.to[j] * WIDTH + lane];
      s += v.x;
      t += v.y;
    }
    if (r.left >= 0) {
      Two v = x[r.left * WIDTH + lane];
      s -= v.y;
      t += v.x;
      if constexpr (T == 2)
        t -= v.y;
    }
    if (r.right >= 0) {
      Two v = x[r.right * WIDTH + lane];
      s += v.y;
      t -= v.x;
      if constexpr (T == 2)
        s -= v.x;
    }
    Two v = x[pos];
    i64 a = nearest(diag * v.x - A * s), b = nearest(diag * v.y - A * t);
    if (last)
      return {a - 2 * old.x + 2 * src, b - 2 * old.y};
    else
      return {a - old.x + src, b - old.y};
  }
}
#ifdef __CUDACC__
inline void ck(cudaError_t r) {
  if (r != cudaSuccess)
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(r));
}
template <typename V> struct Device {
  V *p = nullptr;
  size_t n;
  Device(size_t len) : n(len) { ck(cudaMalloc(&p, n * sizeof(V))); }
  ~Device() { cudaFree(p); }
  void upload(const V *a) {
    ck(cudaMemcpy(p, a, n * sizeof(V), cudaMemcpyHostToDevice));
  }
  void clear() { ck(cudaMemset(p, 0, n * sizeof(V))); }
};
template <int T, int WIDTH>
__global__ void iteration(const Row *__restrict__ rows, int d,
                          const Vec<T> *__restrict__ x, Vec<T> *__restrict__ y,
                          int A, int B, const int *__restrict__ sources,
                          i64 coefficient, int last) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= d * WIDTH)
    return;
  int i = p / WIDTH, w = p % WIDTH;
  i64 src = sources[w] == i ? coefficient : 0;
  y[p] = apply<T, WIDTH>(rows[i], x, y[p], w, i, A, B, src, last);
}
template <int T, int WIDTH>
__global__ void squares(const Vec<T> *__restrict__ x, int d,
                        Pair *__restrict__ result, int groups) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= groups * WIDTH)
    return;
  Pair z{0, 0};
  for (int i = p; i < d * WIDTH; i += groups * WIDTH)
    z = add(z, norm2<T>(x[i]));
  result[p] = z;
}
#endif

template <int T, int WIDTH>
void run(const SpinBlock &S, const Scale &c, int first, int end) {
  static_assert((-33LL >> 5) == -2LL && ((-1LL) >> 5) == -1LL,
                "signed floor required");
  using V = Vec<T>;
  int d = S.dimension;
  std::vector<int> src(WIDTH, -1);
  const size_t m = size_t(d) * WIDTH;
#ifdef __CUDACC__
  Device<Row> rows(d);
  rows.upload(S.rows.data());
  Device<V> lhs(m), rhs(m);
  Device<int> cols(WIDTH);
  const int groups = std::min(512, d);
  Device<Pair> result(size_t(groups) * WIDTH);
  std::vector<Pair> out(result.n);
#else
  std::vector<V> lhs(m), rhs(m);
#endif
  for (int start = first; start < end; start += WIDTH) {
    int lanes = std::min(WIDTH, end - start);
    for (int w = 0; w < WIDTH; ++w)
      src[w] = w < lanes ? S.representative[start + w] : -1;
    std::vector<Pair> sums(WIDTH, Pair{0, 0});
#ifdef __CUDACC__
    cols.upload(src.data());
    lhs.clear();
    rhs.clear();
    V *x = lhs.p;
    V *y = rhs.p;
    for (int j = int(c.c.size()) - 1; j >= 0; --j) {
      iteration<T, WIDTH><<<(m + 127) / 128, 128>>>(
          rows.p, d, x, y, c.a, c.b, cols.p, c.c[j], int(j == 0));
      ck(cudaPeekAtLastError());
      std::swap(x, y);
    }
    squares<T, WIDTH><<<(result.n + 127) / 128, 128>>>(x, d, result.p, groups);
    ck(cudaPeekAtLastError());
    ck(cudaMemcpy(out.data(), result.p, out.size() * sizeof(Pair),
                  cudaMemcpyDeviceToHost));
    for (int i = 0; i < int(out.size()); ++i)
      sums[i % WIDTH] = add(sums[i % WIDTH], out[i]);
#else
    std::fill(lhs.begin(), lhs.end(), V{});
    std::fill(rhs.begin(), rhs.end(), V{});
    V *x = lhs.data();
    V *y = rhs.data();
    for (int j = int(c.c.size()) - 1; j >= 0; --j) {
      for (int i = 0; i < d; ++i)
        for (int w = 0; w < WIDTH; ++w) {
          const int p = i * WIDTH + w;
          y[p] = apply<T, WIDTH>(S.rows[i], x, y[p], w, i, c.a, c.b,
                                 src[w] == i ? c.c[j] : 0, int(j == 0));
        }
      std::swap(x, y);
    }
    for (size_t p = 0; p < m; ++p)
      sums[p % WIDTH] = add(sums[p % WIDTH], norm2<T>(x[p]));
#endif
    Pair z{0, 0};
    int mass = 0;
    for (int w = 0; w < WIDTH; ++w) {
      require(sums[w].hi < (1ULL << 46), "norm overflow");
      if (w >= lanes)
        require(sums[w].hi == 0 && sums[w].lo == 0, "padding error");
      else {
        int mult = S.multiplicity[start + w];
        mass += mult;
        for (int k = 0; k < mult; ++k)
          z = add(z, sums[w]);
      }
    }
    std::cout << c.n << " " << S.m << " " << T << " " << S.dimension << " "
              << S.representative.size() << " " << start << " " << lanes << " "
              << mass << " " << z.hi << " " << z.lo << "\n"
              << std::flush;
    require(bool(std::cout), "output error");
  }
}
#ifndef COLS
#ifdef __CUDACC__
#define COLS 32
#else
#define COLS 4
#endif
#endif
static_assert(COLS >= 1 && COLS <= 128);
int main(int argc, char **argv) {
  try {
    if (argc < 4)
      throw std::runtime_error(
          "usage: trace n magnetization twist [start [count]]");
    int n = std::stoi(argv[1]), m = std::stoi(argv[2]), t = std::stoi(argv[3]);
    int first = argc > 4 ? std::stoi(argv[4]) : 0;
    int count = argc > 5 ? std::stoi(argv[5]) : 10000000;
    require(first >= 0 && first < 10000000 && count > 0 && count <= 10000000,
            "range");
#ifdef __CUDACC__
    ck(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
#endif
    Scale c(n);
    SpinBlock S(n, m);
    auto begin = std::chrono::steady_clock::now();
    int end = std::min(int(S.representative.size()), first + count);
    require(first < end, "no columns requested");
    switch (t) {
    case 0:
      run<0, COLS>(S, c, first, end);
      break;
    case 1:
      run<1, COLS>(S, c, first, end);
      break;
    case 2:
      run<2, COLS>(S, c, first, end);
      break;
    case 3:
      run<3, COLS>(S, c, first, end);
      break;
    case 4:
      run<0, COLS>(S, c, first, end);
      run<1, COLS>(S, c, first, end);
      run<2, COLS>(S, c, first, end);
      run<3, COLS>(S, c, first, end);
      break;
    default:
      throw std::runtime_error("twist");
    }
    auto sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
            .count();
    std::cerr << n << " " << m << " " << t << " " << first << ".." << end
              << " in " << sec << "s\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
