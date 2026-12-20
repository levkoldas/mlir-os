// Vector f64 elementary functions and the fastmath<afn> approximations of
// ring0-lower-math (compiler/lib/Conversion/LowerMath.cpp).
//
// test_vecmath_lanes: exp, exp2, log, log2, sin, cos and tanh of
// vector<4xf64> must equal the scalar expansion lane for lane, bit for bit
// (NaN for NaN), over 16 inputs with zeros, subnormals, infinities, NaN,
// huge sin/cos arguments and the exp overflow/underflow edges.
// test_vecmath_fast: log2 and exp2 with fastmath<afn> stay within their
// stated bounds of the accurate (< 1 ulp) expansions over 4096 points
// (log2: absolute 1.4e-8 on [2^-1000, 2^1000]; exp2: relative 6e-11 on
// [-1000, 1000]), and keep the special values (log2: 0 -> -inf, -1 -> NaN,
// inf -> inf; exp2: 2000 -> inf, -2000 -> 0).
module {
  llvm.mlir.global internal constant @inputs(dense<[0.0, -0.0, 4.9e-324, 1.0e-300, 0.5, 1.0, 2.718281828459045, -3.25, 100.0, 709.7, -745.0, 1.0e22, 5.319372648326541e255, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000]> : tensor<16xf64>) : !llvm.array<16 x f64>
  func.func private @t_expect(i64, i1, i64) -> i64

  func.func private @same(%a: f64, %b: f64) -> i1 {
    %ab = arith.bitcast %a : f64 to i64
    %bb = arith.bitcast %b : f64 to i64
    %eq = arith.cmpi eq, %ab, %bb : i64
    %na = arith.cmpf uno, %a, %a : f64
    %nb = arith.cmpf uno, %b, %b : f64
    %nn = arith.andi %na, %nb : i1
    %r = arith.ori %eq, %nn : i1
    return %r : i1
  }

  // Lane-for-lane equality of one function: kind 0 exp, 1 exp2, 2 log,
  // 3 log2, 4 sin, 5 cos, 6 tanh.
  func.func private @lanes(%kind: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %true = arith.constant true
    %in = llvm.mlir.addressof @inputs : !llvm.ptr
    %ok = scf.for %g = %c0 to %c16 step %c4 iter_args(%acc = %true) -> (i1) : i64 {
      %p = llvm.getelementptr %in[%g] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %v = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> vector<4xf64>
      %r = func.call @vfn(%kind, %v) : (i64, vector<4xf64>) -> vector<4xf64>
      %lane = scf.for %l = %c0 to %c4 step %c1 iter_args(%a2 = %acc) -> (i1) : i64 {
        %li = arith.index_cast %l : i64 to index
        %x = vector.extract %v[%li] : f64 from vector<4xf64>
        %y = vector.extract %r[%li] : f64 from vector<4xf64>
        %s = func.call @sfn(%kind, %x) : (i64, f64) -> f64
        %e = func.call @same(%s, %y) : (f64, f64) -> i1
        %a3 = arith.andi %a2, %e : i1
        scf.yield %a3 : i1
      }
      scf.yield %lane : i1
    }
    return %ok : i1
  }

  func.func private @vfn(%k: i64, %v: vector<4xf64>) -> vector<4xf64> {
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> vector<4xf64>
    case 0 {
      %y = math.exp %v : vector<4xf64>
      scf.yield %y : vector<4xf64>
    }
    case 1 {
      %y = math.exp2 %v : vector<4xf64>
      scf.yield %y : vector<4xf64>
    }
    case 2 {
      %y = math.log %v : vector<4xf64>
      scf.yield %y : vector<4xf64>
    }
    case 3 {
      %y = math.log2 %v : vector<4xf64>
      scf.yield %y : vector<4xf64>
    }
    case 4 {
      %y = math.sin %v : vector<4xf64>
      scf.yield %y : vector<4xf64>
    }
    case 5 {
      %y = math.cos %v : vector<4xf64>
      scf.yield %y : vector<4xf64>
    }
    default {
      %y = math.tanh %v : vector<4xf64>
      scf.yield %y : vector<4xf64>
    }
    return %r : vector<4xf64>
  }

  func.func private @sfn(%k: i64, %x: f64) -> f64 {
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> f64
    case 0 {
      %y = math.exp %x : f64
      scf.yield %y : f64
    }
    case 1 {
      %y = math.exp2 %x : f64
      scf.yield %y : f64
    }
    case 2 {
      %y = math.log %x : f64
      scf.yield %y : f64
    }
    case 3 {
      %y = math.log2 %x : f64
      scf.yield %y : f64
    }
    case 4 {
      %y = math.sin %x : f64
      scf.yield %y : f64
    }
    case 5 {
      %y = math.cos %x : f64
      scf.yield %y : f64
    }
    default {
      %y = math.tanh %x : f64
      scf.yield %y : f64
    }
    return %r : f64
  }

  func.func @test_vecmath_lanes() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %r = scf.for %k = %c0 to %c7 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ok = func.call @lanes(%k) : (i64) -> i1
      %code = arith.addi %k, %c1 : i64
      %a = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %a : i64
    }
    return %r : i64
  }

  func.func @test_vecmath_fast() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 4096 : i64
    %true = arith.constant true
    %nf = arith.constant 4096.0 : f64
    %span = arith.constant 2000.0 : f64
    %neg1000 = arith.constant -1000.0 : f64
    %one = arith.constant 1.0 : f64
    %tl = arith.constant 1.4e-8 : f64
    %te = arith.constant 6.0e-11 : f64
    // log2 on 2^t, exp2 on t, t from -1000 to 1000 in 4096 steps (4 lanes
    // per vector), against the accurate scalar expansion.
    %ok:2 = scf.for %i = %c0 to %n step %c4 iter_args(%al = %true, %ae = %true) -> (i1, i1) : i64 {
      %lanes = arith.constant dense<[0.0, 1.0, 2.0, 3.0]> : vector<4xf64>
      %if = arith.uitofp %i : i64 to f64
      %ib = vector.broadcast %if : f64 to vector<4xf64>
      %iv = arith.addf %ib, %lanes : vector<4xf64>
      %spv = vector.broadcast %span : f64 to vector<4xf64>
      %nfv = vector.broadcast %nf : f64 to vector<4xf64>
      %fr = arith.divf %iv, %nfv : vector<4xf64>
      %sc = arith.mulf %fr, %spv : vector<4xf64>
      %base = vector.broadcast %neg1000 : f64 to vector<4xf64>
      %t = arith.addf %sc, %base : vector<4xf64>
      %x = math.exp2 %t : vector<4xf64>
      %lf = math.log2 %x fastmath<afn> : vector<4xf64>
      %la = math.log2 %x : vector<4xf64>
      %ld = arith.subf %lf, %la : vector<4xf64>
      %lab = math.absf %ld : vector<4xf64>
      %tlv = vector.broadcast %tl : f64 to vector<4xf64>
      %lok = arith.cmpf ole, %lab, %tlv : vector<4xf64>
      %ef = math.exp2 %t fastmath<afn> : vector<4xf64>
      %q = arith.divf %ef, %x : vector<4xf64>
      %onev = vector.broadcast %one : f64 to vector<4xf64>
      %qd = arith.subf %q, %onev : vector<4xf64>
      %qa = math.absf %qd : vector<4xf64>
      %tev = vector.broadcast %te : f64 to vector<4xf64>
      %eok = arith.cmpf ole, %qa, %tev : vector<4xf64>
      %la2 = vector.reduction <and>, %lok : vector<4xi1> into i1
      %ea2 = vector.reduction <and>, %eok : vector<4xi1> into i1
      %nl = arith.andi %al, %la2 : i1
      %ne = arith.andi %ae, %ea2 : i1
      scf.yield %nl, %ne : i1, i1
    }
    %a1 = func.call @t_expect(%c0, %ok#0, %c1) : (i64, i1, i64) -> i64
    %c2 = arith.constant 2 : i64
    %a2 = func.call @t_expect(%a1, %ok#1, %c2) : (i64, i1, i64) -> i64
    // Special values.
    %sv = arith.constant dense<[0.0, -1.0, 0x7FF0000000000000, 1.0]> : vector<4xf64>
    %sl = math.log2 %sv fastmath<afn> : vector<4xf64>
    %l0 = vector.extract %sl[0] : f64 from vector<4xf64>
    %l1 = vector.extract %sl[1] : f64 from vector<4xf64>
    %l2 = vector.extract %sl[2] : f64 from vector<4xf64>
    %l3 = vector.extract %sl[3] : f64 from vector<4xf64>
    %ninf = arith.constant 0xFFF0000000000000 : f64
    %pinf = arith.constant 0x7FF0000000000000 : f64
    %zero = arith.constant 0.0 : f64
    %s0 = arith.cmpf oeq, %l0, %ninf : f64
    %s1 = arith.cmpf uno, %l1, %l1 : f64
    %s2 = arith.cmpf oeq, %l2, %pinf : f64
    %s3 = arith.cmpf oeq, %l3, %zero : f64
    %big = arith.constant 2000.0 : f64
    %small = arith.constant -2000.0 : f64
    %eb = math.exp2 %big fastmath<afn> : f64
    %es = math.exp2 %small fastmath<afn> : f64
    %s4 = arith.cmpf oeq, %eb, %pinf : f64
    %s5 = arith.cmpf oeq, %es, %zero : f64
    %x01 = arith.andi %s0, %s1 : i1
    %x23 = arith.andi %s2, %s3 : i1
    %x45 = arith.andi %s4, %s5 : i1
    %x03 = arith.andi %x01, %x23 : i1
    %all = arith.andi %x03, %x45 : i1
    %c3 = arith.constant 3 : i64
    %a3 = func.call @t_expect(%a2, %all, %c3) : (i64, i1, i64) -> i64
    return %a3 : i64
  }
}
