// io/readahead.mlir: the window grows with a sequential stream (doubling up
// to the maximum) and stops on a random read or a reset.
//
// test_readahead_window: reads of 8 sectors at 0, 8, 16, 24, 32 give
// windows 0, 16, 32, 64, 64 with a maximum of 64; a read at 1000 gives 0,
// the next one at 1008 (4 sectors) 8, and after ra_reset one at 1012 gives
// 0.  The maximum in force is 64 >> resctl_ra_shift() (the joint resource
// controller halves it while the CPUs are overloaded, which a loaded host
// causes through queue delay), so every expected window is capped at that;
// the shift is read before and after the sequence, and a sequence during
// which the controller changed it (at most once per 100 ms period) is run
// again, up to 8 times.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @ra_init(!llvm.ptr, i64)
  llvm.func @ra_note(!llvm.ptr, i64, i64) -> i64
  llvm.func @ra_reset(!llvm.ptr)
  llvm.func @resctl_ra_shift() -> i64

  // One sequence on a fresh @ra under shift s: true when every window is
  // the expected one capped at 64 >> s.
  func.func private @ra_sequence(%ra: !llvm.ptr, %s: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %s1000 = arith.constant 1000 : i64
    %s1008 = arith.constant 1008 : i64
    %s1012 = arith.constant 1012 : i64
    %max = arith.shrui %c64, %s : i64
    llvm.call @ra_init(%ra, %c64) : (!llvm.ptr, i64) -> ()
    %w0 = llvm.call @ra_note(%ra, %c0, %c8) : (!llvm.ptr, i64, i64) -> i64
    %w1 = llvm.call @ra_note(%ra, %c8, %c8) : (!llvm.ptr, i64, i64) -> i64
    %w2 = llvm.call @ra_note(%ra, %c16, %c8) : (!llvm.ptr, i64, i64) -> i64
    %w3 = llvm.call @ra_note(%ra, %c24, %c8) : (!llvm.ptr, i64, i64) -> i64
    %w4 = llvm.call @ra_note(%ra, %c32, %c8) : (!llvm.ptr, i64, i64) -> i64
    %w5 = llvm.call @ra_note(%ra, %s1000, %c8) : (!llvm.ptr, i64, i64) -> i64
    %w6 = llvm.call @ra_note(%ra, %s1008, %c4) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @ra_reset(%ra) : (!llvm.ptr) -> ()
    %w7 = llvm.call @ra_note(%ra, %s1012, %c4) : (!llvm.ptr, i64, i64) -> i64
    %e1 = arith.minui %c16, %max : i64
    %e2 = arith.minui %c32, %max : i64
    %e3 = arith.minui %c64, %max : i64
    %e6 = arith.minui %c8, %max : i64
    %k0 = arith.cmpi eq, %w0, %c0 : i64
    %k1 = arith.cmpi eq, %w1, %e1 : i64
    %k2 = arith.cmpi eq, %w2, %e2 : i64
    %k3 = arith.cmpi eq, %w3, %e3 : i64
    %k4 = arith.cmpi eq, %w4, %e3 : i64
    %k5 = arith.cmpi eq, %w5, %c0 : i64
    %k6 = arith.cmpi eq, %w6, %e6 : i64
    %k7 = arith.cmpi eq, %w7, %c0 : i64
    %a0 = arith.andi %k0, %k1 : i1
    %a1 = arith.andi %a0, %k2 : i1
    %a2 = arith.andi %a1, %k3 : i1
    %a3 = arith.andi %a2, %k4 : i1
    %a4 = arith.andi %a3, %k5 : i1
    %a5 = arith.andi %a4, %k6 : i1
    %ok = arith.andi %a5, %k7 : i1
    return %ok : i1
  }

  func.func @test_readahead_window() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %rasz = layout.size @ra
    %ra = llvm.call @alloc_zeroed(%rasz) : (i64) -> !llvm.ptr
    // (tries, windows right, shift unchanged over the sequence)
    %r:3 = scf.while (%try = %c0, %ok = %true, %same = %true) : (i64, i1, i1) -> (i64, i1, i1) {
      %first = arith.cmpi eq, %try, %c0 : i64
      %changed = arith.xori %same, %true : i1
      %left = arith.cmpi ult, %try, %c8 : i64
      %again = arith.andi %changed, %left : i1
      %go = arith.ori %first, %again : i1
      scf.condition(%go) %try, %ok, %same : i64, i1, i1
    } do {
    ^bb0(%try: i64, %ok: i1, %same: i1):
      %s0 = llvm.call @resctl_ra_shift() : () -> i64
      %good = func.call @ra_sequence(%ra, %s0) : (!llvm.ptr, i64) -> i1
      %s1 = llvm.call @resctl_ra_shift() : () -> i64
      %same1 = arith.cmpi eq, %s0, %s1 : i64
      %try1 = arith.addi %try, %c1 : i64
      scf.yield %try1, %good, %same1 : i64, i1, i1
    }
    llvm.call @free(%ra) : (!llvm.ptr) -> ()
    %pass = arith.andi %r#1, %r#2 : i1
    %res = arith.select %pass, %c0, %c1 : i64
    return %res : i64
  }
}
