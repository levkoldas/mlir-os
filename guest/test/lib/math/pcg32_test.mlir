// PCG32 tests against the reference pcg-c-basic algorithm
// (https://www.pcg-random.org/download.html; values computed on the host
// from pcg32_srandom_r / pcg32_random_r):
// test_pcg32_reference: seed 42, sequence 54 gives the pcg32-demo output
// 0xa15c02b7 0x7b47f409 0xba1d3330 0x83d2f293 0xbfa4784b 0xcbed606e and
// continues for 12 outputs; outputs 8 and 11 come from states with
// s >> 59 == 0 (rotation by zero, which used to shift by 32).
// test_pcg32_rot0: a hand-set state with rotation 0 gives the reference
// output and successor state.
module {
  llvm.func @pcg32_seed(!llvm.ptr, i64, i64)
  llvm.func @pcg32_step(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @pcg_ref(dense<[2707161783, 2068313097, 3122475824, 2211639955, 3215226955, 3421331566, 3217466285, 2167406445, 3860803674, 4181216144, 853247742, 499135993]> : tensor<12xi64>) {addr_space = 0 : i32} : !llvm.array<12 x i64>

  func.func @test_pcg32_reference() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c42 = arith.constant 42 : i64
    %c54 = arith.constant 54 : i64
    %c109 = arith.constant 109 : i64
    %seeded = arith.constant 1753877967969059832 : i64
    %one = arith.constant 1 : i32
    %rng = llvm.alloca %one x !llvm.array<2 x i64> : (i32) -> !llvm.ptr
    llvm.call @pcg32_seed(%rng, %c42, %c54) : (!llvm.ptr, i64, i64) -> ()
    %s = llvm.load %rng : !llvm.ptr -> i64
    %pinc = llvm.getelementptr %rng[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %inc = llvm.load %pinc : !llvm.ptr -> i64
    %sok = arith.cmpi eq, %s, %seeded : i64
    %iok = arith.cmpi eq, %inc, %c109 : i64
    %ref = llvm.mlir.addressof @pcg_ref : !llvm.ptr
    %r = scf.if %sok -> (i64) {
      %r2 = scf.if %iok -> (i64) {
        %bad = scf.for %i = %c0 to %c12 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %v = llvm.call @pcg32_step(%rng) : (!llvm.ptr) -> i64
          %p = llvm.getelementptr %ref[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %e = llvm.load %p : !llvm.ptr -> i64
          %ne = arith.cmpi ne, %v, %e : i64
          %first = arith.cmpi eq, %acc, %c0 : i64
          %rec = arith.andi %ne, %first : i1
          %code = arith.addi %i, %c12 : i64
          %acc1 = arith.select %rec, %code, %acc : i64
          scf.yield %acc1 : i64
        }
        scf.yield %bad : i64
      } else {
        scf.yield %c2 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func @test_pcg32_rot0() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c109 = arith.constant 109 : i64
    %state = arith.constant 81985529216486895 : i64
    %want = arith.constant 610837995 : i64
    %next = arith.constant 1791783545744114800 : i64
    %one = arith.constant 1 : i32
    %rng = llvm.alloca %one x !llvm.array<2 x i64> : (i32) -> !llvm.ptr
    %pinc = llvm.getelementptr %rng[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %state, %rng : i64, !llvm.ptr
    llvm.store %c109, %pinc : i64, !llvm.ptr
    %v = llvm.call @pcg32_step(%rng) : (!llvm.ptr) -> i64
    %s = llvm.load %rng : !llvm.ptr -> i64
    %vok = arith.cmpi eq, %v, %want : i64
    %sok = arith.cmpi eq, %s, %next : i64
    %r1 = arith.select %sok, %c0, %c2 : i64
    %r = arith.select %vok, %r1, %c1 : i64
    return %r : i64
  }
}
