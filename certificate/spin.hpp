// Finite periodic spin-one chain, S^z word basis. Computations use exact
// integers.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using i64 = long long;
using u64 = unsigned long long;
static_assert(sizeof(i64) == 8 && sizeof(int) == 4);
inline void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
struct Scale {
  int n, a, b;
  std::vector<i64> c;
  explicit Scale(int N) : n(N) {
    require(n >= 4 && n <= 14, "length");
    std::ifstream is("input/c" + std::to_string(N) + ".txt");
    int nn = 0, t = 0;
    require(bool(is >> nn >> a >> b >> t) && nn == n && t > 0 && t <= 130 &&
                a >= 3 && a <= 4 && b >= -10 && b <= 45,
            "coefficient header");
    c.resize(t);
    for (auto &v : c)
      require(bool(is >> v) && v >= 0 && v <= (1LL << 53), "coefficient");
    std::string x;
    require(!(is >> x), "trailing input");
  }
};

struct Row {
  int diag, degree, left, right;
  int to[28];
};
static_assert(sizeof(Row) == 128);

struct SpinBlock {
  int n, m, dimension;
  std::vector<Row> rows;
  std::vector<int> representative, multiplicity;
  // Each index specifies one S^z word. A digit 0,1,2 represents -1,0,+1.
  SpinBlock(int N, int M) : n(N), m(M) {
    require(4 <= n && n <= 14 && 0 <= m && m <= n, "spin block indices");
    int pw[15] = {1};
    for (int j = 1; j <= n; ++j)
      pw[j] = 3 * pw[j - 1];
    int size = pw[n];
    std::vector<int> lut(size, -1), word;
    auto rec = [&](auto &&self, int i, int sum, int x) -> void {
      if (i < 0) {
        require(sum == m, "magnetization");
        lut[x] = int(word.size());
        word.push_back(x);
        return;
      }
      for (int digit = 0; digit <= 2; ++digit) {
        int s = sum + digit - 1;
        if (s - i <= m && m <= s + i)
          self(self, i - 1, s, x + pw[i] * digit);
      }
    };
    rec(rec, n - 1, 0, 0);
    dimension = int(word.size());
    require(dimension >= 1, "block empty");
    std::vector<int> orbit(dimension, -1);
    rows.resize(dimension);
    for (int i = 0; i < dimension; ++i) {
      int w = word[i], v = w, d[14], rev = 0;
      for (int j = 0; j < n; ++j) {
        d[j] = v % 3 - 1;
        v /= 3;
        rev = rev * 3 + d[j] + 1;
      }
      if (orbit[i] < 0) {
        int id = int(representative.size());
        representative.push_back(i);
        multiplicity.push_back(0);
        for (int mirror = 0; mirror < 2; ++mirror) {
          int t = mirror ? rev : w;
          for (int b = 0; b < n; b++) {
            for (int flip = 0; flip <= (m == 0 ? 1 : 0); ++flip) {
              int y = flip ? size - 1 - t : t;
              int pos = lut[y];
              require(0 <= pos && pos < dimension, "orbit labels");
              if (orbit[pos] == -1) {
                orbit[pos] = id;
                multiplicity[id] += (m == 0 ? 1 : 2);
              } else
                require(orbit[pos] == id, "orbit conflict");
            }
            t = t / 3 + (t % 3) * pw[n - 1];
          }
        }
      }
      Row &r = rows[i];
      r.diag = 0;
      r.degree = 0;
      r.left = r.right = -1;
      for (int j = 0; j < n; ++j) {
        int k = (j + 1) % n;
        r.diag += d[j] * d[k];
        for (int e : {-1, 1}) {
          if (d[j] + e > 1 || d[j] + e < -1 || d[k] - e > 1 || d[k] - e < -1)
            continue;
          int y = lut[w + (pw[j] - pw[k]) * e];
          require(y >= 0 && y < dimension, "exchange");
          if (k == 0)
            (e == 1 ? r.left : r.right) = y;
          else
            r.to[r.degree++] = y;
        }
      }
      require(r.degree <= 2 * n - 2 && -n <= r.diag && r.diag <= n, "bad row");
    }
    int mass = 0;
    for (auto count : multiplicity) {
      require(count > 0 && count <= 4 * n, "orbit mass");
      mass += count;
    }
    require(mass == dimension * (1 + (m > 0)), "block coverage");
  }
};

// For any twist, H is bounded below in quadratic form by the comparison
// matrix with off-diagonal entries -1 acting on coordinate moduli.
inline void check_floor(const Scale &scale, const SpinBlock &B) {
  const int d = int(B.representative.size()), n = B.n;
  std::vector<int> cert(B.dimension, -1);
  // Rebuild the quotient rows by retaining the orbit IDs during generation
  // for the Perron test. This test is independent of traces.
  int size = 1;
  for (int i = 0; i < n; ++i)
    size *= 3;
  std::vector<int> lut(size, -1), word;
  for (int x = 0; x < size; ++x) {
    int w = x, s = -n;
    for (int i = 0; i < n; ++i) {
      s += w % 3;
      w /= 3;
    }
    if (s == B.m) {
      lut[x] = int(word.size());
      word.push_back(x);
    }
  }
  require(int(word.size()) == B.dimension, "word count");
  for (int q = 0; q < d; ++q) {
    int w = word[B.representative[q]], rev = 0;
    for (int y = w, i = 0; i < n; ++i, y /= 3)
      rev = rev * 3 + y % 3;
    int mass = 0;
    for (int y : {w, rev})
      for (int i = 0; i < n; ++i) {
        for (int f = 0; f <= (B.m == 0 ? 1 : 0); ++f) {
          int loc = lut[f ? size - 1 - y : y];
          require(loc >= 0, "bad certificate word");
          if (cert[loc] < 0) {
            cert[loc] = q;
            mass += 1 + (B.m != 0);
          } else
            require(cert[loc] == q, "bad certificate orbit");
        }
        y = (y % 3) * (size / 3) + y / 3;
      }
    require(mass == B.multiplicity[q], "orbit mismatch");
  }
  std::vector<Row> g(d);
  for (int q = 0; q < d; ++q) {
    Row y = B.rows[B.representative[q]];
    if (y.left >= 0)
      y.to[y.degree++] = y.left;
    if (y.right >= 0)
      y.to[y.degree++] = y.right;
    for (int k = 0; k < y.degree; ++k) {
      y.to[k] = cert[y.to[k]];
      require(y.to[k] >= 0, "Perron orbit");
    }
    g[q] = y;
  }
  std::vector<u64> z(d, 1), zz(d);
  auto rhs = [&](const Row &y, const std::vector<u64> &psi) -> u64 {
    u64 v = 0;
    for (int k = 0; k < y.degree; ++k)
      v += psi[y.to[k]];
    return v * scale.a;
  };
  auto lhs = [&](const Row &y) -> u64 {
    int k = 64 - scale.b + scale.a * y.diag;
    require(k > 0 && k <= 256, "Perron diagonal");
    return k;
  };
  int iter = 0;
  u64 bound = 1;
  for (;;) {
    bool changed = false;
    require(iter <= 50000 && bound < (u64(1) << 55), "Perron limit");
    for (int q = 0; q < d; ++q) {
      const Row &y = g[q];
      u64 b = lhs(y), a = rhs(y, z);
      zz[q] = std::max(z[q], (a + b - 1) / b);
      bound = std::max(bound, zz[q]);
      changed |= zz[q] > z[q];
    }
    ++iter;
    if (!changed)
      break;
    z.swap(zz);
  }
  // Verify the final inequality on every word, not only the representatives.
  std::vector<u64> lifted(B.dimension);
  for (int i = 0; i < B.dimension; ++i) {
    require(cert[i] >= 0 && cert[i] < d, "missing lift");
    lifted[i] = z[cert[i]];
  }
  for (int i = 0; i < B.dimension; ++i) {
    const Row &r = B.rows[i];
    u64 rhs0 = rhs(r, lifted);
    if (r.left >= 0)
      rhs0 += scale.a * lifted[r.left];
    if (r.right >= 0)
      rhs0 += scale.a * lifted[r.right];
    require(lifted[i] > 0 && rhs0 <= lhs(r) * lifted[i], "collatz certificate");
  }
  require(n * scale.a - scale.b <= 64, "upper edge");
  std::cout << n << " " << B.m << " " << B.dimension << " " << d << " " << iter
            << " " << bound << "\n"
            << std::flush;
}
