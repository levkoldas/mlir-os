// ring0-lower-math: libm-free lowering of math dialect elementary functions.
//
// The guest links no libm, so every math op whose LLVM intrinsic would become
// a libm call on the baseline x86-64 target is rewritten here into arith ops:
//
//  * scalar f64 exp, exp2, log, log2, sin, cos, tanh: range reduction plus
//    polynomial or rational approximation, special values (NaN, +-inf, +-0,
//    subnormals, overflow, underflow) handled with selects.
//      exp, exp2   fdlibm e_exp.c: k = round(x/ln2), r = x - k*ln2 in two
//                  parts, Remez rational for exp(r), result scaled by 2^k in
//                  two steps so subnormal results round once.  < 1 ulp.
//      log, log2   fdlibm e_log.c / FreeBSD e_log2.c: x = 2^k (1+f) with
//                  sqrt(2)/2 < 1+f < sqrt(2), s = f/(2+f), Remez polynomial
//                  in s^2.  log2 of a power of two is exact.  < 1 ulp.
//      sin, cos    |x| <= pi/4 goes straight to the fdlibm k_sin/k_cos
//                  kernels.  Larger arguments are reduced exactly (Payne and
//                  Hanek): x = m * 2^(e-52) is multiplied by a 192-bit window
//                  of 2/pi taken at bit e+10 of a 1280-bit table, which
//                  discards the multiples of 4 and keeps 128 fraction bits;
//                  the fraction times pi/2 becomes a double-double argument.
//                  Since no double lies closer than 2^-61 to a multiple of
//                  pi/2, at least 66 significant bits survive.  < 1 ulp.
//      tanh        Cephes tanh.c: x + x^3 P(x^2)/Q(x^2) for |x| < 0.625,
//                  else 1 - 2/(exp(2|x|) + 1) with the sign of x.  ~1 ulp.
//  * f32/f16/bf16 functions: the upstream MLIR polynomial approximations.
//  * tan, sinh, cosh, asinh, acosh, atanh, exp2 (f32), powf, fpowi, ceil,
//    round, roundeven, clampf: the upstream algebraic expansions onto the
//    functions above (their error is that of the expansion, e.g. tan = sin/cos
//    is within 2 ulp, powf = exp(y log x) loses accuracy for large results).
//  * floor and trunc on f32/f64: conversion through the same-width integer
//    for |x| < 2^mantissa, identity above (baseline x86-64 has no roundsd).
//  * math.fma becomes llvm.intr.fmuladd: fused when the target has FMA
//    (baseline x86-64 has not), never a libm `fma` call.
//
//  * 1-D vectors of f64: exp, exp2, log, log2 and tanh expand elementwise
//    with the same code and coefficients as the scalar form (the Emit
//    builder is type-generic), so a vector lane equals the scalar result
//    bit for bit; sin and cos expand lane by lane (the Payne-Hanek reduction
//    indexes the 2/pi table per element).
//  * `fastmath<afn>` on f64 exp, exp2, log, log2 (scalar or vector) selects
//    the division-free approximations below (stated error bounds) instead
//    of the < 1 ulp expansions: the program names the approximation it
//    accepts per operation; nothing is approximated by default.
//
// approx dialect ops (f32 scalar or vector, compiler/include/ring0/Approx)
// carry an accuracy contract in ulp; each becomes the shortest polynomial of
// ApproxTables.inc (minimax for relative error with f32 coefficients:
// Remez exchange, then Brisebarre-Muller-Tisserand greedy coefficient
// rounding; compiler/tools/minimax.py) whose measured error, including the
// f32 evaluation emitted here, meets the contract:
//      sin, cos    |bound| <= pi/4: the kernel on x.  Otherwise x is reduced
//                  in f64 as musl __rem_pio2f does (n = rint(x 2/pi) by the
//                  2^52 + 2^51 shift, whose low bits are n mod 4; r = x -
//                  n pio2_1 - n pio2_1t, pio2_1 of 33 bits; exact for
//                  |x| < 2^28 pi/2) and rounded to f32, which adds at most
//                  1 ulp (the generator checks it), so the kernels must meet
//                  ulp - 1.  sin r + r^3 P(r^2), cos 1 + r^2 Q(r^2); the
//                  quadrant selects between them.
//      log2        x = 2^k (1+f) from the bits with sqrt(1/2) <= 1+f <
//                  sqrt(2) (musl logf), subnormals scaled by 2^23 first;
//                  k + f P(f).  NaN, negative: NaN; +-0: -inf; +inf: +inf.
// Evaluation is plain multiply and add (no contraction), so results are the
// same on every x86-64 level; with t terms it costs t multiply-adds.
//
// Every expansion is O(1) time and space (O(lanes) for vector sin/cos);
// sin/cos read 4 words of a 20-word constant table.  Any math op left that
// would lower to a libm call is reported as an error.
#include "ring0/Dialects.h"
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;

namespace ring0 {
#define GEN_PASS_DEF_LOWERMATH
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

/// 2/pi in binary, preceded by 64 zero bits: word i holds bits
/// [64*(i-1), 64*i) of the fraction 0.101000101111100110... (most significant
/// bit first).  Computed from pi by Machin's formula in exact integer
/// arithmetic; matches fdlibm's ipio2 table.
constexpr uint64_t kTwoOverPi[20] = {
    0x0000000000000000ULL, 0xa2f9836e4e441529ULL, 0xfc2757d1f534ddc0ULL,
    0xdb6295993c439041ULL, 0xfe5163abdebbc561ULL, 0xb7246e3a424dd2e0ULL,
    0x06492eea09d1921cULL, 0xfe1deb1cb129a73eULL, 0xe88235f52ebb4484ULL,
    0xe99c7026b45f7e41ULL, 0x3991d639835339f4ULL, 0x9c845f8bbdf9283bULL,
    0x1ff897ffde05980fULL, 0xef2f118b5a0a6d1fULL, 0x6d367ecf27cb09b7ULL,
    0x4f463f669e5fea2dULL, 0x7527bac7ebe5f17bULL, 0x3d0739f78a5292eaULL,
    0x6bfb5fb11f8d5d08ULL, 0x56033046fc7b6babULL};
constexpr StringLiteral kTableName = "__ring0_two_over_pi";

/// f64 / i64 arithmetic emitter over scalars or, elementwise, vectors of
/// f64 / i64 (`ft` is f64 or vector<N x f64>, `it` the matching integer
/// type): one expansion, one coefficient table, for both.
struct Emit {
  ImplicitLocOpBuilder &b;
  Type ft, it;

  Emit(ImplicitLocOpBuilder &b, Type ft) : b(b), ft(ft) {
    it = b.getI64Type();
    if (auto v = dyn_cast<VectorType>(ft))
      it = v.clone(it);
  }

  Type f64() { return ft; }
  Type i64() { return it; }
  Value f(double v) {
    TypedAttr a = b.getF64FloatAttr(v);
    if (auto vt = dyn_cast<VectorType>(ft))
      a = DenseElementsAttr::get(vt, a);
    return arith::ConstantOp::create(b, a);
  }
  Value i(int64_t v) {
    TypedAttr a = b.getI64IntegerAttr(v);
    if (auto vt = dyn_cast<VectorType>(it))
      a = DenseElementsAttr::get(vt, a);
    return arith::ConstantOp::create(b, a);
  }
  Value u(uint64_t v) { return i(static_cast<int64_t>(v)); }

  Value fadd(Value x, Value y) { return arith::AddFOp::create(b, x, y); }
  Value fsub(Value x, Value y) { return arith::SubFOp::create(b, x, y); }
  Value fmul(Value x, Value y) { return arith::MulFOp::create(b, x, y); }
  Value fdiv(Value x, Value y) { return arith::DivFOp::create(b, x, y); }
  Value fneg(Value x) { return arith::NegFOp::create(b, x); }
  Value fabs(Value x) { return math::AbsFOp::create(b, x); }
  Value iadd(Value x, Value y) { return arith::AddIOp::create(b, x, y); }
  Value isub(Value x, Value y) { return arith::SubIOp::create(b, x, y); }
  Value band(Value x, Value y) { return arith::AndIOp::create(b, x, y); }
  Value bor(Value x, Value y) { return arith::OrIOp::create(b, x, y); }
  Value bxor(Value x, Value y) { return arith::XOrIOp::create(b, x, y); }
  Value shl(Value x, Value y) { return arith::ShLIOp::create(b, x, y); }
  Value lshr(Value x, Value y) { return arith::ShRUIOp::create(b, x, y); }
  Value ashr(Value x, Value y) { return arith::ShRSIOp::create(b, x, y); }
  Value shl(Value x, int64_t s) { return shl(x, i(s)); }
  Value lshr(Value x, int64_t s) { return lshr(x, i(s)); }

  Value cmpf(arith::CmpFPredicate p, Value x, Value y) {
    return arith::CmpFOp::create(b, p, x, y);
  }
  Value cmpi(arith::CmpIPredicate p, Value x, Value y) {
    return arith::CmpIOp::create(b, p, x, y);
  }
  Value sel(Value c, Value x, Value y) {
    return arith::SelectOp::create(b, c, x, y);
  }
  Value bits(Value x) { return arith::BitcastOp::create(b, it, x); }
  Value fromBits(Value x) { return arith::BitcastOp::create(b, ft, x); }
  Value toI64(Value x) { return arith::FPToSIOp::create(b, i64(), x); }
  Value sToF(Value x) { return arith::SIToFPOp::create(b, f64(), x); }
  Value uToF(Value x) { return arith::UIToFPOp::create(b, f64(), x); }

  /// c[0] + z*(c[1] + z*(c[2] + ...)).
  Value horner(Value z, ArrayRef<double> c) {
    Value acc = f(c.back());
    for (double k : llvm::reverse(c.drop_back()))
      acc = fadd(f(k), fmul(z, acc));
    return acc;
  }
  /// 2^e for an i64 e in the normal exponent range.
  Value pow2(Value e) { return fromBits(shl(iadd(e, i(1023)), 52)); }
};

// fdlibm e_exp.c constants.
constexpr double kLn2Hi = 6.93147180369123816490e-01;
constexpr double kLn2Lo = 1.90821492927058770002e-10;
constexpr double kInvLn2 = 1.44269504088896338700e+00;
constexpr double kExpP[] = {1.66666666666666019037e-01,
                            -2.77777777770155933842e-03,
                            6.61375632143793436117e-05,
                            -1.65339022054652515390e-06,
                            4.13813679705723846039e-08};

/// exp(hi - lo) * 2^k for |hi - lo| <= 0.5*ln2 (fdlibm e_exp.c kernel).
Value expKernel(Emit &e, Value hi, Value lo, Value k) {
  Value r = e.fsub(hi, lo);
  Value t = e.fmul(r, r);
  Value c = e.fsub(r, e.fmul(t, e.horner(t, kExpP)));
  Value q = e.fdiv(e.fmul(r, c), e.fsub(e.f(2.0), c));
  Value y = e.fsub(e.f(1.0), e.fsub(e.fsub(lo, q), hi));
  Value k1 = e.ashr(k, e.i(1));
  Value k2 = e.isub(k, k1);
  return e.fmul(e.fmul(y, e.pow2(k1)), e.pow2(k2));
}

/// Clamps x into [lo, hi]; NaN becomes hi so later integer conversions stay
/// defined (the NaN result is selected separately).
Value clampNaNHigh(Emit &e, Value x, double lo, double hi) {
  Value c = e.sel(e.cmpf(arith::CmpFPredicate::OLT, x, e.f(lo)), e.f(lo), x);
  return e.sel(e.cmpf(arith::CmpFPredicate::UGT, c, e.f(hi)), e.f(hi), c);
}

/// Round half away from zero to i64.
Value roundToI64(Emit &e, Value x) {
  Value half = e.sel(e.cmpf(arith::CmpFPredicate::OLT, x, e.f(0.0)),
                     e.f(-0.5), e.f(0.5));
  return e.toI64(e.fadd(x, half));
}

Value nanPassThrough(Emit &e, Value x, Value res) {
  return e.sel(e.cmpf(arith::CmpFPredicate::UNO, x, x), e.fadd(x, x), res);
}

Value lowerExp(Emit &e, Value x) {
  Value xc = clampNaNHigh(e, x, -746.0, 710.0);
  Value k = roundToI64(e, e.fmul(xc, e.f(kInvLn2)));
  Value kf = e.sToF(k);
  Value hi = e.fsub(xc, e.fmul(kf, e.f(kLn2Hi)));
  Value lo = e.fmul(kf, e.f(kLn2Lo));
  return nanPassThrough(e, x, expKernel(e, hi, lo, k));
}

Value lowerExp2(Emit &e, Value x) {
  Value xc = clampNaNHigh(e, x, -1080.0, 1030.0);
  Value k = roundToI64(e, xc);
  Value r = e.fsub(xc, e.sToF(k)); // exact, |r| <= 0.5
  // r*ln2 as hi - lo: rh keeps 21 significant bits so rh*ln2Hi is exact.
  Value rh = e.fromBits(e.band(e.bits(r), e.u(0xffffffff00000000ULL)));
  Value rl = e.fsub(r, rh);
  Value hi = e.fmul(rh, e.f(kLn2Hi));
  Value lo = e.fneg(
      e.fadd(e.fmul(rl, e.f(kLn2Hi)), e.fmul(r, e.f(kLn2Lo))));
  return nanPassThrough(e, x, expKernel(e, hi, lo, k));
}

// fdlibm e_log.c constants.
constexpr double kLg[] = {6.666666666666735130e-01, 3.999999999940941908e-01,
                          2.857142874366239149e-01, 2.222219843214978396e-01,
                          1.818357216161805012e-01, 1.531383769920937332e-01,
                          1.479819860511658591e-01};

/// x = 2^k (1+f); returns {k as f64, f, f*f/2, s = f/(2+f), R(s)}.
struct LogParts {
  Value dk, f, hfsq, s, r;
};

LogParts logParts(Emit &e, Value x) {
  Value sub = e.cmpf(arith::CmpFPredicate::OLT, x, e.f(0x1p-1022));
  Value xs = e.sel(sub, e.fmul(x, e.f(0x1p54)), x);
  Value k0 = e.sel(sub, e.i(-54), e.i(0));
  Value ix = e.bits(xs);
  Value hx = e.iadd(e.lshr(ix, 32), e.i(0x3ff00000 - 0x3fe6a09e));
  Value k = e.iadd(k0, e.isub(e.lshr(hx, 20), e.i(0x3ff)));
  Value hx2 = e.iadd(e.band(hx, e.i(0x000fffff)), e.i(0x3fe6a09e));
  Value xr = e.fromBits(e.bor(e.shl(hx2, 32), e.band(ix, e.i(0xffffffff))));
  LogParts p;
  p.dk = e.sToF(k);
  p.f = e.fsub(xr, e.f(1.0));
  p.hfsq = e.fmul(e.f(0.5), e.fmul(p.f, p.f));
  p.s = e.fdiv(p.f, e.fadd(e.f(2.0), p.f));
  Value z = e.fmul(p.s, p.s);
  Value w = e.fmul(z, z);
  Value t1 = e.fmul(w, e.horner(w, {kLg[1], kLg[3], kLg[5]}));
  Value t2 = e.fmul(z, e.horner(w, {kLg[0], kLg[2], kLg[4], kLg[6]}));
  p.r = e.fadd(t2, t1);
  return p;
}

/// Finite positive x: res; +inf, NaN: x; +-0: -inf; negative: NaN.
Value logSpecials(Emit &e, Value x, Value res) {
  Value inf = e.f(std::numeric_limits<double>::infinity());
  Value valid = e.band(e.cmpf(arith::CmpFPredicate::OGT, x, e.f(0.0)),
                       e.cmpf(arith::CmpFPredicate::OLT, x, inf));
  Value r = e.sel(valid, res, e.fadd(x, x));
  r = e.sel(e.cmpf(arith::CmpFPredicate::OEQ, x, e.f(0.0)), e.fneg(inf), r);
  return e.sel(e.cmpf(arith::CmpFPredicate::OLT, x, e.f(0.0)),
               e.f(std::numeric_limits<double>::quiet_NaN()), r);
}

Value safeLogArg(Emit &e, Value x) {
  Value inf = e.f(std::numeric_limits<double>::infinity());
  Value valid = e.band(e.cmpf(arith::CmpFPredicate::OGT, x, e.f(0.0)),
                       e.cmpf(arith::CmpFPredicate::OLT, x, inf));
  return e.sel(valid, x, e.f(1.0));
}

Value lowerLog(Emit &e, Value x) {
  LogParts p = logParts(e, safeLogArg(e, x));
  // s*(hfsq+R) + dk*ln2_lo - hfsq + f + dk*ln2_hi
  Value v = e.fmul(p.s, e.fadd(p.hfsq, p.r));
  v = e.fadd(v, e.fmul(p.dk, e.f(kLn2Lo)));
  v = e.fsub(v, p.hfsq);
  v = e.fadd(v, p.f);
  v = e.fadd(v, e.fmul(p.dk, e.f(kLn2Hi)));
  return logSpecials(e, x, v);
}

Value lowerLog2(Emit &e, Value x) {
  constexpr double kIvLn2Hi = 1.44269504072144627571e+00;
  constexpr double kIvLn2Lo = 1.67517131648865118353e-10;
  LogParts p = logParts(e, safeLogArg(e, x));
  Value hi = e.fsub(p.f, p.hfsq);
  hi = e.fromBits(e.band(e.bits(hi), e.u(0xffffffff00000000ULL)));
  Value lo = e.fadd(e.fsub(e.fsub(p.f, hi), p.hfsq),
                    e.fmul(p.s, e.fadd(p.hfsq, p.r)));
  Value vhi = e.fmul(hi, e.f(kIvLn2Hi));
  Value vlo = e.fadd(e.fmul(e.fadd(lo, hi), e.f(kIvLn2Lo)),
                     e.fmul(lo, e.f(kIvLn2Hi)));
  Value w = e.fadd(p.dk, vhi);
  vlo = e.fadd(vlo, e.fadd(e.fsub(p.dk, w), vhi));
  return logSpecials(e, x, e.fadd(vlo, w));
}

// fdlibm k_sin.c / k_cos.c (musl __sin.c, __cos.c) constants.
constexpr double kS[] = {-1.66666666666666324348e-01, 8.33333333332248946124e-03,
                         -1.98412698298579493134e-04, 2.75573137070700676789e-06,
                         -2.50507602534068634195e-08, 1.58969099521155010221e-10};
constexpr double kC[] = {4.16666666666666019037e-02, -1.38888888888741095749e-03,
                         2.48015872894767294178e-05, -2.75573143513906633035e-07,
                         2.08757232129817482790e-09, -1.13596475577881948265e-11};

/// sin(x + y) for |x + y| <= pi/4, |y| << |x|.
Value sinKernel(Emit &e, Value x, Value y) {
  Value z = e.fmul(x, x);
  Value w = e.fmul(z, z);
  Value r = e.fadd(e.horner(z, {kS[1], kS[2], kS[3]}),
                   e.fmul(e.fmul(z, w), e.horner(z, {kS[4], kS[5]})));
  Value v = e.fmul(z, x);
  // x - ((z*(y/2 - v*r) - y) - v*S1)
  Value inner = e.fmul(z, e.fsub(e.fmul(e.f(0.5), y), e.fmul(v, r)));
  return e.fsub(x, e.fsub(e.fsub(inner, y), e.fmul(v, e.f(kS[0]))));
}

/// cos(x + y) for |x + y| <= pi/4, |y| << |x|.
Value cosKernel(Emit &e, Value x, Value y) {
  Value z = e.fmul(x, x);
  Value w = e.fmul(z, z);
  Value r = e.fadd(e.fmul(z, e.horner(z, {kC[0], kC[1], kC[2]})),
                   e.fmul(e.fmul(w, w), e.horner(z, {kC[3], kC[4], kC[5]})));
  Value hz = e.fmul(e.f(0.5), z);
  Value one = e.f(1.0);
  Value wv = e.fsub(one, hz);
  // w + (((1 - w) - hz) + (z*r - x*y))
  return e.fadd(wv, e.fadd(e.fsub(e.fsub(one, wv), hz),
                           e.fsub(e.fmul(z, r), e.fmul(x, y))));
}

/// Address of the module's 2/pi table; `used` records that the module
/// needs it (the functions lower concurrently, so the table is defined
/// once afterwards, defineTwoOverPiTable).
Value twoOverPiTable(PatternRewriter &rw, Operation *op,
                     std::atomic<bool> &used) {
  used = true;
  auto ptr = LLVM::LLVMPointerType::get(rw.getContext());
  return LLVM::AddressOfOp::create(rw, op->getLoc(), ptr, kTableName);
}

/// Defines the 2/pi table at the start of `module` unless it exists.
void defineTwoOverPiTable(ModuleOp module) {
  if (module.lookupSymbol(kTableName))
    return;
  OpBuilder b = OpBuilder::atBlockBegin(module.getBody());
  auto words = RankedTensorType::get({20}, b.getI64Type());
  auto value = DenseElementsAttr::get(words, ArrayRef<uint64_t>(kTwoOverPi));
  LLVM::GlobalOp::create(b, module.getLoc(),
                         LLVM::LLVMArrayType::get(b.getI64Type(), 20),
                         /*isConstant=*/true, LLVM::Linkage::Internal,
                         kTableName, value, /*alignment=*/8);
}

/// Payne-Hanek reduction of finite or infinite |x| > pi/4: returns
/// {y0, y1, n} with x = n*pi/2 + y0 + y1 (mod 2*pi), |y0 + y1| <= pi/4.
SmallVector<Value> reducePiOver2(Emit &e, Value table, Value x) {
  Value ix = e.bits(x);
  Value ex = e.isub(e.band(e.lshr(ix, 52), e.i(0x7ff)), e.i(1023));
  ex = e.sel(e.cmpi(arith::CmpIPredicate::sgt, ex, e.i(1023)), e.i(1023), ex);
  Value m = e.bor(e.band(ix, e.i((1LL << 52) - 1)), e.i(1LL << 52));
  // x * 2/pi = m * W / 2^190 (mod 4) with W = table bits [e+10, e+202).
  Value q = e.iadd(ex, e.i(10));
  Value wd = e.lshr(q, 6);
  Value sh = e.band(q, e.i(63));
  Value back = e.isub(e.i(63), sh);
  Type i64 = e.i64();
  auto ptrTy = LLVM::LLVMPointerType::get(e.b.getContext());
  auto word = [&](int64_t k) -> Value {
    Value idx = e.iadd(wd, e.i(k));
    Value p = LLVM::GEPOp::create(e.b, ptrTy, i64, table, ValueRange{idx});
    return LLVM::LoadOp::create(e.b, i64, p);
  };
  Value t0 = word(0), t1 = word(1), t2 = word(2), t3 = word(3);
  auto window = [&](Value a, Value b) {
    return e.bor(e.shl(a, sh), e.lshr(e.lshr(b, 1), back));
  };
  Value w0 = window(t0, t1), w1 = window(t1, t2), w2 = window(t2, t3);
  auto p2 = arith::MulUIExtendedOp::create(e.b, m, w2);
  auto p1 = arith::MulUIExtendedOp::create(e.b, m, w1);
  Value l0 = arith::MulIOp::create(e.b, m, w0);
  Value r0 = p2.getLow();
  Value r1 = e.iadd(p2.getHigh(), p1.getLow());
  Value carry = arith::ExtUIOp::create(
      e.b, i64, e.cmpi(arith::CmpIPredicate::ult, r1, p1.getLow()));
  Value r2 = e.iadd(e.iadd(p1.getHigh(), l0), carry);
  Value n = e.lshr(r2, 62);
  Value fh = e.bor(e.shl(r2, 2), e.lshr(r1, 62));
  Value fl = e.bor(e.shl(r1, 2), e.lshr(r0, 62));
  // Round to the nearest quadrant: a fraction >= 1/2 becomes 1 - fraction
  // with the sign flipped.
  Value neg = e.lshr(fh, 63);
  Value isNeg = e.cmpi(arith::CmpIPredicate::ne, neg, e.i(0));
  Value flZero = arith::ExtUIOp::create(
      e.b, i64, e.cmpi(arith::CmpIPredicate::eq, fl, e.i(0)));
  fh = e.sel(isNeg, e.iadd(e.bxor(fh, e.i(-1)), flZero), fh);
  fl = e.sel(isNeg, e.isub(e.i(0), fl), fl);
  n = e.band(e.iadd(n, neg), e.i(3));
  // Normalise the 128-bit fraction (fh is at least 2^2) and convert it to a
  // double-double t = dhi + dlo in units of quadrants.
  Value lz = math::CountLeadingZerosOp::create(e.b, fh);
  Value hi = e.bor(e.shl(fh, lz), e.lshr(e.lshr(fl, 1), e.isub(e.i(63), lz)));
  Value lo = e.shl(fl, lz);
  Value a = e.lshr(hi, 11);
  Value bw = e.bor(e.shl(e.band(hi, e.i(0x7ff)), 53), e.lshr(lo, 11));
  Value dhi = e.fmul(e.sToF(a), e.pow2(e.isub(e.i(-53), lz)));
  Value dlo = e.fmul(e.uToF(bw), e.pow2(e.isub(e.i(-117), lz)));
  // y = t * pi/2 with an exact Dekker product of dhi and the high part.
  constexpr double kPio2Hi = 1.5707963267948966;
  constexpr double kPio2Lo = 6.123233995736766e-17;
  constexpr double kSplit = 134217729.0; // 2^27 + 1
  constexpr double kPio2HiC = kSplit * kPio2Hi;
  constexpr double kPio2HiH = kPio2HiC - (kPio2HiC - kPio2Hi);
  constexpr double kPio2HiL = kPio2Hi - kPio2HiH;
  Value c = e.fmul(e.f(kSplit), dhi);
  Value ah = e.fsub(c, e.fsub(c, dhi));
  Value al = e.fsub(dhi, ah);
  Value yh = e.fmul(dhi, e.f(kPio2Hi));
  Value err = e.fadd(
      e.fadd(e.fadd(e.fsub(e.fmul(ah, e.f(kPio2HiH)), yh),
                    e.fmul(ah, e.f(kPio2HiL))),
             e.fmul(al, e.f(kPio2HiH))),
      e.fmul(al, e.f(kPio2HiL)));
  Value yl = e.fadd(e.fadd(err, e.fmul(dhi, e.f(kPio2Lo))),
                    e.fmul(dlo, e.f(kPio2Hi)));
  Value y0 = e.fadd(yh, yl);
  Value y1 = e.fsub(yl, e.fsub(y0, yh));
  // Apply the rounding sign and the sign of x.
  Value xNeg = e.cmpf(arith::CmpFPredicate::OLT, x, e.f(0.0));
  Value flip = arith::XOrIOp::create(e.b, isNeg, xNeg);
  y0 = e.sel(flip, e.fneg(y0), y0);
  y1 = e.sel(flip, e.fneg(y1), y1);
  n = e.sel(xNeg, e.band(e.isub(e.i(0), n), e.i(3)), n);
  return {y0, y1, n};
}

/// sin (isSin) or cos of a scalar f64.
Value lowerSinCos(PatternRewriter &rw, Emit &e, Operation *op, Value x,
                  bool isSin, std::atomic<bool> &tableUsed) {
  Value ax = e.fabs(x);
  Value big = e.cmpf(arith::CmpFPredicate::OGT, ax, e.f(0.78539816339744828));
  Value table = twoOverPiTable(rw, op, tableUsed);
  Type f64 = e.f64(), i64 = e.i64();
  auto ifOp = scf::IfOp::create(e.b, TypeRange{f64, f64, i64}, big,
                                /*addThenBlock=*/true, /*addElseBlock=*/true);
  {
    OpBuilder::InsertionGuard guard(e.b);
    e.b.setInsertionPointToStart(ifOp.thenBlock());
    SmallVector<Value> red = reducePiOver2(e, table, x);
    scf::YieldOp::create(e.b, red);
    e.b.setInsertionPointToStart(ifOp.elseBlock());
    scf::YieldOp::create(e.b, ValueRange{x, e.f(0.0), e.i(0)});
  }
  Value y0 = ifOp.getResult(0), y1 = ifOp.getResult(1);
  Value n = ifOp.getResult(2);
  Value s = sinKernel(e, y0, y1);
  Value c = cosKernel(e, y0, y1);
  // Quadrant q: sin = {s, c, -s, -c}[q], cos = {c, -s, -c, s}[q].
  Value q0 = e.cmpi(arith::CmpIPredicate::eq, n, e.i(0));
  Value q1 = e.cmpi(arith::CmpIPredicate::eq, n, e.i(1));
  Value q2 = e.cmpi(arith::CmpIPredicate::eq, n, e.i(2));
  Value v0 = isSin ? s : c;
  Value v1 = isSin ? c : e.fneg(s);
  Value v2 = e.fneg(v0);
  Value v3 = e.fneg(v1);
  Value res = e.sel(q0, v0, e.sel(q1, v1, e.sel(q2, v2, v3)));
  Value finite = e.cmpf(arith::CmpFPredicate::OLT, ax,
                        e.f(std::numeric_limits<double>::infinity()));
  return e.sel(finite, res, e.fsub(x, x));
}

/// Cephes tanh.c; exp(2|x|) is emitted as math.exp and expanded in turn.
Value lowerTanh(Emit &e, Value x) {
  constexpr double kP[] = {-9.64399179425052238628e-1,
                           -9.92877231001918586564e1,
                           -1.61468768441708447952e3};
  constexpr double kQ[] = {1.12811678491632931402e2, 2.23548839060100448583e3,
                           4.84406305325125486048e3};
  Value z = e.fabs(x);
  Value zc = e.sel(e.cmpf(arith::CmpFPredicate::OGT, z, e.f(40.0)), e.f(40.0),
                   z);
  Value ex = math::ExpOp::create(e.b, e.fmul(e.f(2.0), zc));
  Value big = e.fsub(e.f(1.0), e.fdiv(e.f(2.0), e.fadd(ex, e.f(1.0))));
  big = math::CopySignOp::create(e.b, big, x);
  Value zz = e.fmul(x, x);
  Value p = e.fadd(e.fmul(e.fadd(e.fmul(e.f(kP[0]), zz), e.f(kP[1])), zz),
                   e.f(kP[2]));
  Value qv = e.fadd(
      e.fmul(e.fadd(e.fmul(e.fadd(zz, e.f(kQ[0])), zz), e.f(kQ[1])), zz),
      e.f(kQ[2]));
  Value small = e.fadd(x, e.fdiv(e.fmul(e.fmul(x, zz), p), qv));
  Value res = e.sel(e.cmpf(arith::CmpFPredicate::OGE, z, e.f(0.625)), big,
                    small);
  return e.sel(e.cmpf(arith::CmpFPredicate::OEQ, x, e.f(0.0)), x, res);
}

// Approximations selected by `fastmath<afn>` (the program asks for an
// approximation; spec §21.3): no division, lower-degree polynomials, the
// same special-value handling.  Coefficients are least-squares fits on
// Chebyshev nodes; the stated bounds are the maximum error measured on 2e6
// evenly spaced points of the reduced interval.
//   log2: x = 2^k (1+f), sqrt(2)/2 <= 1+f < sqrt(2), log2(1+f) = f P8(f):
//         absolute error <= 1.4e-8 (relative error of 2^log2 <= 1e-8).
//   exp2: x = k + r, |r| <= 1/2, 2^r = Q7(r): relative error <= 6e-11.
//   log = log2 * ln 2, exp = exp2(x * log2(e)).
constexpr double kFastLog2[] = {1.4426950037648532, -0.7213473333598536, 0.48091060994447604, -0.36070482810065735, 0.2879183244999783, -0.23892033972661686, 0.21566985859394613, -0.20742103564435685, 0.12614846815359845};
constexpr double kFastExp2[] = {0.9999999999596287, 0.6931471805459087, 0.24022651213607815, 0.05550410941297772, 0.00961802560129414, 0.0013333450481905847, 0.00015469732510023826, 1.5310102023544466e-05};

Value lowerLog2Fast(Emit &e, Value x) {
  Value xs = safeLogArg(e, x);
  Value sub = e.cmpf(arith::CmpFPredicate::OLT, xs, e.f(0x1p-1022));
  xs = e.sel(sub, e.fmul(xs, e.f(0x1p54)), xs);
  Value k0 = e.sel(sub, e.i(-54), e.i(0));
  Value ix = e.bits(xs);
  Value hx = e.iadd(e.lshr(ix, 32), e.i(0x3ff00000 - 0x3fe6a09e));
  Value k = e.iadd(k0, e.isub(e.lshr(hx, 20), e.i(0x3ff)));
  Value hx2 = e.iadd(e.band(hx, e.i(0x000fffff)), e.i(0x3fe6a09e));
  Value xr = e.fromBits(e.bor(e.shl(hx2, 32), e.band(ix, e.i(0xffffffff))));
  Value f = e.fsub(xr, e.f(1.0));
  Value v = e.fadd(e.sToF(k), e.fmul(f, e.horner(f, kFastLog2)));
  return logSpecials(e, x, v);
}

Value lowerExp2Fast(Emit &e, Value x) {
  Value xc = clampNaNHigh(e, x, -1022.0, 1023.0);
  Value k = roundToI64(e, xc);
  Value r = e.fsub(xc, e.sToF(k));
  Value y = e.fmul(e.horner(r, kFastExp2), e.pow2(k));
  // Below the normal range the approximation flushes to 0; above, inf.
  Value inf = e.f(std::numeric_limits<double>::infinity());
  y = e.sel(e.cmpf(arith::CmpFPredicate::OLT, x, e.f(-1022.0)), e.f(0.0), y);
  y = e.sel(e.cmpf(arith::CmpFPredicate::OGT, x, e.f(1023.0)), inf, y);
  return nanPassThrough(e, x, y);
}

enum class Fn { Exp, Exp2, Log, Log2, Sin, Cos, Tanh };

template <typename OpTy, Fn kind>
struct F64Lowering : OpRewritePattern<OpTy> {
  // Above the upstream expansions so f64 never takes their path.
  F64Lowering(MLIRContext *ctx, std::atomic<bool> *tableUsed)
      : OpRewritePattern<OpTy>(ctx, /*benefit=*/2), tableUsed(*tableUsed) {}

  std::atomic<bool> &tableUsed; // the 2/pi table (sin, cos)

  /// The expansion of one scalar or vector value of type `ty`.
  Value expand(PatternRewriter &rw, ImplicitLocOpBuilder &b, OpTy op,
               Value x, bool fast) const {
    Emit e(b, x.getType());
    switch (kind) {
    case Fn::Exp:
      return fast ? lowerExp2Fast(e, e.fmul(x, e.f(1.4426950408889634)))
                  : lowerExp(e, x);
    case Fn::Exp2: return fast ? lowerExp2Fast(e, x) : lowerExp2(e, x);
    case Fn::Log:
      return fast ? e.fmul(lowerLog2Fast(e, x), e.f(0.6931471805599453))
                  : lowerLog(e, x);
    case Fn::Log2: return fast ? lowerLog2Fast(e, x) : lowerLog2(e, x);
    case Fn::Sin: return lowerSinCos(rw, e, op, x, true, tableUsed);
    case Fn::Cos: return lowerSinCos(rw, e, op, x, false, tableUsed);
    case Fn::Tanh: return lowerTanh(e, x);
    }
    llvm_unreachable("covered switch");
  }

  LogicalResult matchAndRewrite(OpTy op, PatternRewriter &rw) const override {
    Type ty = op.getType();
    auto vt = dyn_cast<VectorType>(ty);
    if (!ty.isF64() &&
        !(vt && vt.getRank() == 1 && vt.getElementType().isF64() &&
          !vt.isScalable()))
      return rw.notifyMatchFailure(op, "not f64 or a 1-D vector of f64");
    bool fast = arith::bitEnumContainsAll(op.getFastmath(),
                                          arith::FastMathFlags::afn);
    ImplicitLocOpBuilder b(op.getLoc(), rw);
    Value x = op.getOperand();
    // sin and cos reduce large arguments with table loads at per-element
    // offsets: vectors run the scalar expansion lane by lane.  The others
    // are elementwise and expand on the whole vector.
    bool laneWise = vt && (kind == Fn::Sin || kind == Fn::Cos);
    if (!laneWise) {
      rw.replaceOp(op, expand(rw, b, op, x, fast));
      return success();
    }
    Value acc = LLVM::PoisonOp::create(b, vt);
    for (int64_t l = 0, n = vt.getNumElements(); l < n; ++l) {
      Value idx = arith::ConstantOp::create(b, b.getI64IntegerAttr(l));
      Value lane = LLVM::ExtractElementOp::create(b, x, idx);
      Value r = expand(rw, b, op, lane, fast);
      acc = LLVM::InsertElementOp::create(b, acc, r, idx);
    }
    rw.replaceOp(op, acc);
    return success();
  }
};

struct FmaToFMulAdd : OpRewritePattern<math::FmaOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<LLVM::FMulAddOp>(op, op.getA(), op.getB(),
                                           op.getC());
    return success();
  }
};

/// math.floor / math.trunc on f32 or f64 (scalar or vector), which baseline
/// x86-64 (no SSE4.1 roundsd) would otherwise lower to libm calls:
/// t = (float)(int)x; floor additionally subtracts 1 when t > x.  Values with
/// |x| >= 2^mantissa (and NaN, inf) are already integral and pass through;
/// copysign keeps -0.0 and results like floor(-0.5) = -1 exact.
template <typename OpTy, bool isFloor>
struct RoundToIntegral : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op, PatternRewriter &rw) const override {
    Type type = op.getType();
    auto fty = dyn_cast<FloatType>(getElementTypeOrSelf(type));
    if (!fty || (fty.getWidth() != 32 && fty.getWidth() != 64))
      return rw.notifyMatchFailure(op, "not f32 or f64");
    ImplicitLocOpBuilder b(op.getLoc(), rw);
    Type ity = b.getIntegerType(fty.getWidth());
    if (auto shaped = dyn_cast<ShapedType>(type))
      ity = shaped.clone(ity);
    auto cst = [&](double v) -> Value {
      TypedAttr a = b.getFloatAttr(fty, v);
      if (auto shaped = dyn_cast<ShapedType>(type))
        a = DenseElementsAttr::get(shaped, a);
      return arith::ConstantOp::create(b, a);
    };
    Value x = op.getOperand();
    Value t = arith::SIToFPOp::create(b, type,
                                      arith::FPToSIOp::create(b, ity, x));
    if (isFloor) {
      Value above = arith::CmpFOp::create(b, arith::CmpFPredicate::OGT, t, x);
      t = arith::SelectOp::create(b, above,
                                  arith::SubFOp::create(b, t, cst(1.0)), t);
    }
    t = math::CopySignOp::create(b, t, x);
    double limit = std::ldexp(1.0, fty.getFPMantissaWidth() - 1);
    Value small = arith::CmpFOp::create(b, arith::CmpFPredicate::OLT,
                                        math::AbsFOp::create(b, x),
                                        cst(limit));
    rw.replaceOpWithNewOp<arith::SelectOp>(op, small, t, x);
    return success();
  }
};

//===-- approx --------------------------------------------------------------===//

// struct ApproxPoly and the tables kSin, kCos, kLog2, shortest first.
#include "ApproxTables.inc"

/// The shortest polynomial within `ulp`, or null.
template <size_t N>
const ApproxPoly *pick(const ApproxPoly (&table)[N], int64_t ulp) {
  for (const ApproxPoly &p : table)
    if (p.ulp <= ulp)
      return &p;
  return nullptr;
}

/// Elementwise arith emitter for an f32 scalar or vector shape: constants
/// are splatted and the i32/f64/i64 companions have the same shape.
struct ShapedEmit {
  ImplicitLocOpBuilder &b;
  Type shape; // f32 or vector<...xf32>

  Type like(Type elt) {
    if (auto v = dyn_cast<VectorType>(shape))
      return v.clone(elt);
    return elt;
  }
  Value cst(Type elt, TypedAttr a) {
    Type ty = like(elt);
    if (auto v = dyn_cast<VectorType>(ty))
      a = DenseElementsAttr::get(v, a);
    return arith::ConstantOp::create(b, a);
  }
  Value f(float v) { return cst(b.getF32Type(), b.getF32FloatAttr(v)); }
  Value d(double v) { return cst(b.getF64Type(), b.getF64FloatAttr(v)); }
  Value i32(int32_t v) { return cst(b.getI32Type(), b.getI32IntegerAttr(v)); }
  Value i64(int64_t v) { return cst(b.getI64Type(), b.getI64IntegerAttr(v)); }

  Value add(Value x, Value y) { return arith::AddFOp::create(b, x, y); }
  Value sub(Value x, Value y) { return arith::SubFOp::create(b, x, y); }
  Value mul(Value x, Value y) { return arith::MulFOp::create(b, x, y); }
  Value neg(Value x) { return arith::NegFOp::create(b, x); }
  Value sel(Value c, Value x, Value y) {
    return arith::SelectOp::create(b, c, x, y);
  }
  Value cmpf(arith::CmpFPredicate p, Value x, Value y) {
    return arith::CmpFOp::create(b, p, x, y);
  }
  Value cmpi(arith::CmpIPredicate p, Value x, Value y) {
    return arith::CmpIOp::create(b, p, x, y);
  }
  Value bitcast(Type elt, Value x) {
    return arith::BitcastOp::create(b, like(elt), x);
  }
  /// c[0] + t*(c[1] + t*(... + t*c[n-1])), the generator's order.
  Value horner(Value t, const ApproxPoly &p) {
    Value acc = f(p.c[p.terms - 1]);
    for (unsigned k = p.terms - 1; k-- > 0;)
      acc = add(f(p.c[k]), mul(t, acc));
    return acc;
  }
};

Value sinKernel32(ShapedEmit &e, Value r, const ApproxPoly &p) {
  Value t = e.mul(r, r);
  return e.add(r, e.mul(e.mul(r, t), e.horner(t, p)));
}

Value cosKernel32(ShapedEmit &e, Value r, const ApproxPoly &q) {
  Value t = e.mul(r, r);
  return e.add(e.f(1.0f), e.mul(t, e.horner(t, q)));
}

constexpr double kPio2_1 = 1.57079631090164184570e+00;  // 33 bits of pi/2
constexpr double kPio2_1t = 1.58932547735281966916e-08; // pi/2 - kPio2_1
constexpr double kInvPio2 = 6.36619772367581382433e-01;
constexpr double kToInt = 0x1.8p52;

/// approx.sin / approx.cos; failure (reported) when no polynomial meets the
/// contract.
LogicalResult lowerPeriodic(IRRewriter &rw, Operation *op, Value x,
                            int64_t ulp, float bound, bool isSin) {
  bool reduce = bound > 0.78539816339744828f;
  int64_t need = reduce ? ulp - 1 : ulp;
  const ApproxPoly *p = pick(kSin, need);
  const ApproxPoly *q = pick(kCos, need);
  if (!(isSin ? p : q) || (reduce && !(p && q))) {
    unsigned sinBest = kSin[std::size(kSin) - 1].ulp;
    unsigned cosBest = kCos[std::size(kCos) - 1].ulp;
    unsigned best = reduce ? std::max(sinBest, cosBest) + 1
                           : (isSin ? sinBest : cosBest);
    return op->emitOpError()
           << "no polynomial meets " << ulp << " ulp"
           << (reduce ? " (1 ulp goes to the reduction modulo pi/2)" : "")
           << "; the best reaches " << best << " ulp";
  }
  rw.setInsertionPoint(op);
  ImplicitLocOpBuilder b(op->getLoc(), rw);
  ShapedEmit e{b, x.getType()};
  Value res;
  if (!reduce) {
    res = isSin ? sinKernel32(e, x, *p) : cosKernel32(e, x, *q);
  } else {
    Type f64 = b.getF64Type(), i64 = b.getI64Type();
    Value xd = arith::ExtFOp::create(b, e.like(f64), x);
    Value shifted = e.add(e.mul(xd, e.d(kInvPio2)), e.d(kToInt));
    Value fn = e.sub(shifted, e.d(kToInt));
    Value y = e.sub(e.sub(xd, e.mul(fn, e.d(kPio2_1))),
                    e.mul(fn, e.d(kPio2_1t)));
    Value r = arith::TruncFOp::create(b, x.getType(), y);
    // The shift leaves n in the low mantissa bits (two's complement).
    Value n = arith::AndIOp::create(b, e.bitcast(i64, shifted), e.i64(3));
    Value s = sinKernel32(e, r, *p);
    Value c = cosKernel32(e, r, *q);
    // sin = {s, c, -s, -c}[n], cos = {c, -s, -c, s}[n].
    Value v0 = isSin ? s : c;
    Value v1 = isSin ? c : e.neg(s);
    auto is = [&](int64_t k) {
      return e.cmpi(arith::CmpIPredicate::eq, n, e.i64(k));
    };
    res = e.sel(is(0), v0,
                e.sel(is(1), v1, e.sel(is(2), e.neg(v0), e.neg(v1))));
  }
  rw.replaceOp(op, res);
  return success();
}

LogicalResult lowerLog2Approx(IRRewriter &rw, ring0::approx::Log2Op op) {
  const ApproxPoly *p = pick(kLog2, op.getUlp());
  if (!p)
    return op.emitOpError() << "no polynomial meets " << op.getUlp()
                            << " ulp; the best reaches "
                            << kLog2[std::size(kLog2) - 1].ulp << " ulp";
  rw.setInsertionPoint(op);
  ImplicitLocOpBuilder b(op.getLoc(), rw);
  Value x = op.getX();
  ShapedEmit e{b, x.getType()};
  Type i32 = b.getI32Type(), f32 = b.getF32Type();
  constexpr int32_t kSqrtHalfBits = 0x3f3504f3;
  Value sub = e.cmpi(arith::CmpIPredicate::ult, e.bitcast(i32, x),
                     e.i32(0x00800000));
  Value xs = e.sel(sub, e.mul(x, e.f(0x1p23f)), x);
  Value k0 = e.sel(sub, e.i32(-23), e.i32(0));
  Value ix = arith::SubIOp::create(b, e.bitcast(i32, xs), e.i32(kSqrtHalfBits));
  Value k = arith::AddIOp::create(
      b, arith::ShRSIOp::create(b, ix, e.i32(23)), k0);
  Value mBits = arith::AddIOp::create(
      b, arith::AndIOp::create(b, ix, e.i32(0x007fffff)), e.i32(kSqrtHalfBits));
  Value f = e.sub(e.bitcast(f32, mBits), e.f(1.0f));
  Value kf = arith::SIToFPOp::create(b, x.getType(), k);
  Value res = e.add(kf, e.mul(f, e.horner(f, *p)));
  float inf = std::numeric_limits<float>::infinity();
  Value valid = arith::AndIOp::create(
      b, e.cmpf(arith::CmpFPredicate::OGT, x, e.f(0.0f)),
      e.cmpf(arith::CmpFPredicate::OLT, x, e.f(inf)));
  res = e.sel(valid, res, e.add(x, x));
  res = e.sel(e.cmpf(arith::CmpFPredicate::OEQ, x, e.f(0.0f)), e.f(-inf), res);
  res = e.sel(e.cmpf(arith::CmpFPredicate::OLT, x, e.f(0.0f)),
              e.f(std::numeric_limits<float>::quiet_NaN()), res);
  rw.replaceOp(op, res);
  return success();
}

/// Lowers every approx op of the module; false after reporting a contract
/// no polynomial meets.
bool lowerApprox(Operation *top) {
  SmallVector<Operation *> ops;
  top->walk([&](Operation *op) {
    if (isa<ring0::approx::ApproxDialect>(op->getDialect()))
      ops.push_back(op);
  });
  IRRewriter rw(top->getContext());
  bool ok = true;
  for (Operation *op : ops) {
    LogicalResult r =
        TypeSwitch<Operation *, LogicalResult>(op)
            .Case([&](ring0::approx::SinOp o) {
              return lowerPeriodic(rw, o, o.getX(), o.getUlp(),
                                   o.getBound().convertToFloat(), true);
            })
            .Case([&](ring0::approx::CosOp o) {
              return lowerPeriodic(rw, o, o.getX(), o.getUlp(),
                                   o.getBound().convertToFloat(), false);
            })
            .Case([&](ring0::approx::Log2Op o) {
              return lowerLog2Approx(rw, o);
            });
    ok &= succeeded(r);
  }
  return ok;
}

/// Math ops whose LLVM lowering is inline code on baseline x86-64.
bool lowersInline(Operation *op) {
  return isa<math::AbsFOp, math::AbsIOp, math::CopySignOp,
             math::CountLeadingZerosOp, math::CountTrailingZerosOp,
             math::CtPopOp, math::SqrtOp, math::RsqrtOp, math::IsNaNOp,
             math::IsInfOp, math::IsFiniteOp, math::IsNormalOp>(op);
}

struct LowerMathPass : ring0::impl::LowerMathBase<LowerMathPass> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    std::atomic<bool> tableUsed{false};
    RewritePatternSet patterns(ctx);
    patterns.add<F64Lowering<math::ExpOp, Fn::Exp>,
                 F64Lowering<math::Exp2Op, Fn::Exp2>,
                 F64Lowering<math::LogOp, Fn::Log>,
                 F64Lowering<math::Log2Op, Fn::Log2>,
                 F64Lowering<math::SinOp, Fn::Sin>,
                 F64Lowering<math::CosOp, Fn::Cos>,
                 F64Lowering<math::TanhOp, Fn::Tanh>>(ctx, &tableUsed);
    patterns.add<FmaToFMulAdd, RoundToIntegral<math::FloorOp, true>,
                 RoundToIntegral<math::TruncOp, false>>(ctx);
    populateMathPolynomialApproximationPatterns(patterns);
    math::populateExpansionPatterns(
        patterns, {"tan", "sinh", "cosh", "asinh", "acosh", "atanh", "exp2",
                   "powf", "fpowi", "ceil", "round", "roundeven", "clampf"});
    FrozenRewritePatternSet frozen(std::move(patterns));
    // Every rewrite stays inside its function: the functions (and
    // globals) lower concurrently with the shared frozen pattern set; the
    // one module-level definition, the 2/pi table, follows the region.
    if (failed(ring0::forEachTopLevelOp(getOperation(), [&](Operation *top) -> LogicalResult {
          if (!lowerApprox(top) ||
              failed(applyPatternsGreedily(top, frozen)))
            return failure();
          WalkResult r = top->walk([](Operation *op) {
            if (!isa<math::MathDialect>(op->getDialect()) || lowersInline(op))
              return WalkResult::advance();
            op->emitError() << op->getName()
                            << " has no libm-free lowering for this type";
            return WalkResult::interrupt();
          });
          return failure(r.wasInterrupted());
        })))
      return signalPassFailure();
    if (tableUsed)
      defineTwoOverPiTable(getOperation());
  }
};

} // namespace
