// r0-gen fft SIZES -o FILE: transform plans and twiddle tables for the
// guest's mixed-radix FFT (guest/lib/math/fft.mlir), evaluated on the host
// (spec 37.5: a plan is generated code/data, not a runtime planner).
//
// SIZES is a comma-separated list of even complex transform lengths
// N = 2^a 3^b 5^c.  Each N is factored into radix-4 stages (as many as a allows), one
// radix-2 stage when a is odd, then radix-3 and radix-5 stages; that order
// keeps the first stage's stride 1 and every later stride a multiple of 4,
// so all stages but the first run four complex lanes (vector<8xf32>) per
// step.  The guest runs the stages as a self-sorting Stockham transform
// (T. G. Stockham, "High-speed convolution and correlation", AFIPS 1966;
// mixed-radix form after C. Temperton, "Self-sorting mixed-radix fast
// Fourier transforms", J. Comput. Phys. 52, 1983): stage (p, s, m), with
// n = p m the current sub-transform length and s the product of the earlier
// radices, maps x to y by
//   y[k + s (p q + t)] = w_n^{q t} sum_{r<p} x[k + s (q + r m)] w_p^{r t}
// for q < m, k < s, t < p (decimation in frequency, Cooley and Tukey, Math.
// Comp. 19, 1965), so no bit-reversal permutation is needed: the static
// permutation is folded into the stage indexing.
//
// Emitted (all external constants):
//   @fft_plan_count : i64         number of plans
//   @fft_plans : [count x 36] i64 one record per size, ascending N:
//       N, stages, real-split twiddle offset, 0, then 8 stage slots
//       {p, s, m, twiddle offset} (unused slots 0)
//   @fft_tw : f32 pairs (re, im)  twiddle offsets count complex entries:
//       stage (p, s, m) holds w_n^{q t} = exp(-2 pi i q t / n) at
//       offset + q (p - 1) + t - 1 for q < m, 1 <= t < p (read in that
//       order, so a stage streams its table once); the real-input split
//       for real length 2N holds exp(-i pi k / N) for k = 0 .. N/2.
// Angles are reduced exactly in integers ((q t) mod n), quarter turns are
// exact and the rest is evaluated in long double, so every entry is the
// correctly rounded f32 of the exact value except in rare ties.  Twiddles
// are stored, not recomputed: a stage reads m (p - 1) complex values
// against the n reads and writes of its data, so the table costs at most
// one extra stream per stage.
//
// Time O(sum N) at build time; space 8 (3N/2 + 2) bytes of f32 table per
// size (sum over stages of m (p - 1) < N, plus N/2 + 1), 288 bytes of plan.

#include "Fft.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace mlir;

namespace {

constexpr int64_t kRecord = 36;
constexpr size_t kMaxStages = 8;
static_assert(kRecord == 4 + 4 * static_cast<int64_t>(kMaxStages));

struct Stage {
  int64_t p, s, m, tw;
};

/// Radices of n in stage order, or empty when n has a prime factor > 5.
std::vector<int64_t> radices(int64_t n) {
  std::vector<int64_t> r;
  int64_t twos = 0;
  while (n % 2 == 0) {
    n /= 2;
    ++twos;
  }
  for (int64_t i = 0; i < twos / 2; ++i)
    r.push_back(4);
  if (twos % 2)
    r.push_back(2);
  for (int64_t f : {3, 5})
    while (n % f == 0) {
      n /= f;
      r.push_back(f);
    }
  if (n != 1)
    r.clear();
  return r;
}

/// Appends exp(-2 pi i num / den) to `tw`, num reduced mod den; multiples
/// of a quarter turn are exact.
void twiddle(std::vector<float> &tw, int64_t num, int64_t den) {
  const long double pi = 3.141592653589793238462643383279502884L;
  num %= den;
  if ((4 * num) % den == 0) {
    static const float re[4] = {1, 0, -1, 0}, im[4] = {0, -1, 0, 1};
    int64_t quarter = 4 * num / den;
    tw.push_back(re[quarter]);
    tw.push_back(im[quarter]);
    return;
  }
  long double a = -2.0L * pi * static_cast<long double>(num) /
                  static_cast<long double>(den);
  tw.push_back(static_cast<float>(std::cos(a)));
  tw.push_back(static_cast<float>(std::sin(a)));
}

} // namespace

int ring0::gen::genFft(llvm::StringRef sizes, OpBuilder &b, Location loc,
                       std::string &comment) {
  std::vector<int64_t> ns;
  llvm::SmallVector<llvm::StringRef> parts;
  sizes.split(parts, ',', -1, /*KeepEmpty=*/false);
  for (llvm::StringRef part : parts) {
    int64_t n;
    if (part.trim().getAsInteger(10, n) || n < 2 || n > (int64_t(1) << 20)) {
      llvm::errs() << "r0-gen fft: bad size '" << part << "'\n";
      return 1;
    }
    ns.push_back(n);
  }
  std::sort(ns.begin(), ns.end());
  if (ns.empty() || std::adjacent_find(ns.begin(), ns.end()) != ns.end()) {
    llvm::errs() << "r0-gen fft: sizes must be a non-empty list of distinct "
                    "lengths\n";
    return 1;
  }
  std::vector<int64_t> plans;
  std::vector<float> tw;
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "// Generated by r0-gen fft " << sizes << ".\n";
  for (int64_t n : ns) {
    std::vector<int64_t> r = radices(n);
    if (r.empty() || r.size() > kMaxStages || n % 2) {
      llvm::errs() << "r0-gen fft: " << n
                   << " is not an even 2^a 3^b 5^c length with at most "
                   << kMaxStages << " stages\n";
      return 1;
    }
    std::vector<Stage> st;
    int64_t s = 1;
    os << "//   N = " << n << ": radix";
    for (int64_t p : r) {
      int64_t m = n / (s * p), cur = m * p;
      Stage g{p, s, m, static_cast<int64_t>(tw.size() / 2)};
      for (int64_t q = 0; q < m; ++q)
        for (int64_t t = 1; t < p; ++t)
          twiddle(tw, q * t, cur);
      st.push_back(g);
      s *= p;
      os << " " << p;
    }
    os << "\n";
    int64_t rtw = static_cast<int64_t>(tw.size() / 2);
    for (int64_t k = 0; k <= n / 2; ++k)
      twiddle(tw, k, 2 * n);
    plans.insert(plans.end(), {n, static_cast<int64_t>(st.size()), rtw, 0});
    for (size_t i = 0; i < kMaxStages; ++i) {
      Stage g = i < st.size() ? st[i] : Stage{0, 0, 0, 0};
      plans.insert(plans.end(), {g.p, g.s, g.m, g.tw});
    }
  }
  comment += text;

  Type i64 = b.getI64Type(), f32 = b.getF32Type();
  auto global = [&](llvm::StringRef name, Type type, Attribute value) {
    LLVM::GlobalOp::create(b, loc, type, /*isConstant=*/true,
                           LLVM::Linkage::External, name, value,
                           /*alignment=*/32);
  };
  global("fft_plan_count", i64,
         b.getI64IntegerAttr(static_cast<int64_t>(ns.size())));
  auto pt = RankedTensorType::get({static_cast<int64_t>(plans.size())}, i64);
  global("fft_plans", LLVM::LLVMArrayType::get(i64, plans.size()),
         DenseElementsAttr::get(pt, llvm::ArrayRef<int64_t>(plans)));
  auto tt = RankedTensorType::get({static_cast<int64_t>(tw.size())}, f32);
  global("fft_tw", LLVM::LLVMArrayType::get(f32, tw.size()),
         DenseElementsAttr::get(tt, llvm::ArrayRef<float>(tw)));
  return 0;
}
