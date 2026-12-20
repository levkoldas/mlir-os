// Receive steering (net/steer.mlir) and jump consistent hashing
// (lib/hash/jumphash.mlir).
//
// test_steer_controller: the rebalancing controller with injected
// counters (no device): 8 groups, 2 owners, groups 0-3 on owner 0 with
// 400 / 200 / 100 / 50 KB per tick and groups 4-7 on owner 1 with 10 KB
// each (values of a host model of the EWMA arithmetic).  Ticks 1-4 move
// nothing (persistence), tick 5 moves group 1 (the heaviest at most half
// the gap; group 0 would invert the skew) to owner 1, ticks 6-9 nothing,
// tick 10 group 2, then the load is balanced within the 5/4 margin and
// nothing moves.  A second table with the same loads but a higher queue
// delay on the cool owner never moves; a balanced one never moves.
// test_steer_jump_hash: buckets in range; growing n to n + 1 moves keys
// only into the new bucket, about 1 / (n + 1) of them (1000 keys, n < 16,
// within 50 % of the expectation).
// test_net_rps_handoff (net-rps: one queue pair, four CPUs, net.rps_us=0):
// software steering is on; 16 TCP connections to the host's "he" service
// each read its banner, and packets were handed off to and processed by
// other CPUs' receive tasks (steer_stat 0 and 1 grow).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @jump_hash(i64, i64) -> i64
  func.func private @mix64(i64) -> i64
  llvm.func @steer_ctl_create(i64, i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @steer_ctl_assign(!llvm.ptr, i64, i64)
  llvm.func @steer_ctl_account(!llvm.ptr, i64, i64)
  llvm.func @steer_ctl_qdelay(!llvm.ptr, i64, i64)
  llvm.func @steer_ctl_tick(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @steer_ctl_move(!llvm.ptr, i64, i64, i64)
  llvm.func @steer_ctl_owner(!llvm.ptr, i64) -> i64
  llvm.func @steer_stat(i64) -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @t_gateway4() -> i64
  llvm.func @t_port(!llvm.ptr, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_recv(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @tcp_close(!llvm.ptr)
  llvm.mlir.global internal constant @k_he("he")
  llvm.mlir.global internal constant @m_nodhcp("no DHCP lease\00")

  // Per-tick bytes of group e in the controller test.
  func.func private @inj(%e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %v0 = arith.constant 400000 : i64
    %v1 = arith.constant 200000 : i64
    %v2 = arith.constant 100000 : i64
    %v3 = arith.constant 50000 : i64
    %v4 = arith.constant 10000 : i64
    %i0 = arith.cmpi eq, %e, %c0 : i64
    %i1 = arith.cmpi eq, %e, %c1 : i64
    %i2 = arith.cmpi eq, %e, %c2 : i64
    %i3 = arith.cmpi eq, %e, %c3 : i64
    %a = arith.select %i3, %v3, %v4 : i64
    %b = arith.select %i2, %v2, %a : i64
    %c = arith.select %i1, %v1, %b : i64
    %d = arith.select %i0, %v0, %c : i64
    return %d : i64
  }

  // A table of 8 groups / 2 owners, groups 0-3 on owner 0.  `flat` gives
  // every group 10 KB per tick instead of @inj.
  func.func private @mk(%qcool: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c = llvm.call @steer_ctl_create(%c8, %c2) : (i64, i64) -> !llvm.ptr
    scf.for %e = %c0 to %c8 step %c1 : i64 {
      %hi = arith.cmpi sge, %e, %c4 : i64
      %o = arith.extui %hi : i1 to i64
      llvm.call @steer_ctl_assign(%c, %e, %o) : (!llvm.ptr, i64, i64) -> ()
    }
    // Queue delay of owner 1 converges to qcool (EWMA 1/8).
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      scf.for %j = %c0 to %c8 step %c1 : i64 {
        llvm.call @steer_ctl_qdelay(%c, %c1, %qcool) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return %c : !llvm.ptr
  }

  // One tick: inject a tick's bytes, run the controller, apply its move.
  // Returns the moved group or -1, and its destination (-1 none).
  func.func private @step(%c: !llvm.ptr, %k: i64, %flat: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %v4 = arith.constant 10000 : i64
    %period = arith.constant 100000000 : i64
    scf.for %e = %c0 to %c8 step %c1 : i64 {
      %b0 = func.call @inj(%e) : (i64) -> i64
      %b = arith.select %flat, %v4, %b0 : i64
      llvm.call @steer_ctl_account(%c, %e, %b) : (!llvm.ptr, i64, i64) -> ()
    }
    %now = arith.muli %k, %period : i64
    %to = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %m1, %to : i64, !llvm.ptr
    %e = llvm.call @steer_ctl_tick(%c, %now, %to) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %d = llvm.load %to : !llvm.ptr -> i64
    %mv = arith.cmpi sge, %e, %c0 : i64
    scf.if %mv {
      llvm.call @steer_ctl_move(%c, %e, %d, %now) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return %e, %d : i64, i64
  }

  func.func @test_steer_controller() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c21 = arith.constant 21 : i64
    %m1 = arith.constant -1 : i64
    %false = arith.constant false
    %true = arith.constant true
    %c = func.call @mk(%c0) : (i64) -> !llvm.ptr
    // Ticks 1..15: expected group per tick.
    %e1 = scf.for %k = %c1 to %c16 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %r:2 = func.call @step(%c, %k, %false) : (!llvm.ptr, i64, i1) -> (i64, i64)
      %is5 = arith.cmpi eq, %k, %c5 : i64
      %is10 = arith.cmpi eq, %k, %c10 : i64
      %w0 = arith.select %is10, %c2, %m1 : i64
      %want = arith.select %is5, %c1, %w0 : i64
      %code = arith.addi %k, %c10 : i64
      %en = func.call @t_expect_eq(%e, %r#0, %want, %code) : (i64, i64, i64, i64) -> i64
      %moved = arith.cmpi sge, %r#0, %c0 : i64
      %dw = arith.select %moved, %c1, %m1 : i64
      %code2 = arith.addi %k, %c21 : i64
      %en2 = func.call @t_expect_eq(%en, %r#1, %dw, %code2) : (i64, i64, i64, i64) -> i64
      scf.yield %en2 : i64
    }
    %o1 = llvm.call @steer_ctl_owner(%c, %c1) : (!llvm.ptr, i64) -> i64
    %o2 = llvm.call @steer_ctl_owner(%c, %c2) : (!llvm.ptr, i64) -> i64
    %o0 = llvm.call @steer_ctl_owner(%c, %c0) : (!llvm.ptr, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %o1, %c1, %c1) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %o2, %c1, %c2) : (i64, i64, i64, i64) -> i64
    %c3 = arith.constant 3 : i64
    %e4 = func.call @t_expect_eq(%e3, %o0, %c0, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    // Queue-delay gate: the cool owner is slower (1 ms), nothing moves.
    %ms = arith.constant 1000000 : i64
    %cq = func.call @mk(%ms) : (i64) -> !llvm.ptr
    %e5 = scf.for %k = %c1 to %c16 step %c1 iter_args(%e = %e4) -> (i64) : i64 {
      %r:2 = func.call @step(%cq, %k, %false) : (!llvm.ptr, i64, i1) -> (i64, i64)
      %c40 = arith.constant 40 : i64
      %code = arith.addi %k, %c40 : i64
      %en = func.call @t_expect_eq(%e, %r#0, %m1, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %en : i64
    }
    llvm.call @free(%cq) : (!llvm.ptr) -> ()
    // Balanced load: nothing moves.
    %cb = func.call @mk(%c0) : (i64) -> !llvm.ptr
    %e6 = scf.for %k = %c1 to %c16 step %c1 iter_args(%e = %e5) -> (i64) : i64 {
      %r:2 = func.call @step(%cb, %k, %true) : (!llvm.ptr, i64, i1) -> (i64, i64)
      %c60 = arith.constant 60 : i64
      %code = arith.addi %k, %c60 : i64
      %en = func.call @t_expect_eq(%e, %r#0, %m1, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %en : i64
    }
    llvm.call @free(%cb) : (!llvm.ptr) -> ()
    return %e6 : i64
  }

  func.func @test_steer_jump_hash() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %keys = arith.constant 1000 : i64
    %r = scf.for %n = %c1 to %c16 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %n1 = arith.addi %n, %c1 : i64
      %res:3 = scf.for %k = %c0 to %keys step %c1 iter_args(%bad = %c0, %stray = %c0, %moved = %c0) -> (i64, i64, i64) : i64 {
        %h = func.call @mix64(%k) : (i64) -> i64
        %a = func.call @jump_hash(%h, %n) : (i64, i64) -> i64
        %b = func.call @jump_hash(%h, %n1) : (i64, i64) -> i64
        %ina = arith.cmpi ult, %a, %n : i64
        %inb = arith.cmpi ult, %b, %n1 : i64
        %in = arith.andi %ina, %inb : i1
        %t = arith.constant true
        %out = arith.xori %in, %t : i1
        %oi = arith.extui %out : i1 to i64
        %chg = arith.cmpi ne, %a, %b : i64
        %tonew = arith.cmpi eq, %b, %n : i64
        %nt = arith.xori %tonew, %t : i1
        %wrong = arith.andi %chg, %nt : i1
        %wi = arith.extui %wrong : i1 to i64
        %ci = arith.extui %chg : i1 to i64
        %b1 = arith.addi %bad, %oi : i64
        %s1 = arith.addi %stray, %wi : i64
        %m1 = arith.addi %moved, %ci : i64
        scf.yield %b1, %s1, %m1 : i64, i64, i64
      }
      %e1 = func.call @t_expect_eq(%e, %res#0, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %e2 = func.call @t_expect_eq(%e1, %res#1, %c0, %c2) : (i64, i64, i64, i64) -> i64
      // moved within [0.5, 1.5] x keys / (n + 1).
      %m2 = arith.muli %res#2, %c2 : i64
      %m2n = arith.muli %m2, %n1 : i64
      %lo = arith.cmpi sge, %m2n, %keys : i64
      %k3 = arith.muli %keys, %c3 : i64
      %hi = arith.cmpi sle, %m2n, %k3 : i64
      %ok = arith.andi %lo, %hi : i1
      %code = arith.addi %n, %c16 : i64
      %e3 = func.call @t_expect(%e2, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %e3 : i64
    }
    return %r : i64
  }

  func.func @test_net_rps_handoff() -> i64 attributes {test.cases = "net-rps"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %wait = arith.constant 10000 : i64
    %d = llvm.call @dhcp_wait(%wait) : (i64) -> i64
    %bound = arith.cmpi eq, %d, %c0 : i64
    %r = scf.if %bound -> (i64) {
      %mode = llvm.call @steer_stat(%c4) : (i64) -> i64
      %on = llvm.call @steer_stat(%c5) : (i64) -> i64
      %e1 = func.call @t_expect_eq(%c0, %mode, %c2, %c1) : (i64, i64, i64, i64) -> i64
      %e2 = func.call @t_expect_eq(%e1, %on, %c1, %c2) : (i64, i64, i64, i64) -> i64
      %h0 = llvm.call @steer_stat(%c0) : (i64) -> i64
      %i0 = llvm.call @steer_stat(%c1) : (i64) -> i64
      %kh = llvm.mlir.addressof @k_he : !llvm.ptr
      %port = llvm.call @t_port(%kh, %c2) : (!llvm.ptr, i64) -> i64
      %dst = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %gw = llvm.call @t_gateway4() : () -> i64
      llvm.call @ipa_set4(%dst, %gw) : (!llvm.ptr, i64) -> ()
      %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
      %to = arith.constant 5000000000 : i64
      %good = scf.for %i = %c0 to %c16 step %c1 iter_args(%g = %c0) -> (i64) : i64 {
        %s = llvm.call @tcp_connect(%dst, %port, %to) : (!llvm.ptr, i64, i64) -> i64
        %conn = arith.cmpi sge, %s, %c0 : i64
        %gi = scf.if %conn -> (i64) {
          %sock = llvm.inttoptr %s : i64 to !llvm.ptr
          %n = llvm.call @tcp_recv(%sock, %buf, %c64, %to) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          llvm.call @tcp_close(%sock) : (!llvm.ptr) -> ()
          %banner = arith.cmpi eq, %n, %c6 : i64
          %b = arith.extui %banner : i1 to i64
          scf.yield %b : i64
        } else {
          scf.yield %c0 : i64
        }
        %g1 = arith.addi %g, %gi : i64
        scf.yield %g1 : i64
      }
      %c3 = arith.constant 3 : i64
      %e3 = func.call @t_expect_eq(%e2, %good, %c16, %c3) : (i64, i64, i64, i64) -> i64
      %h1 = llvm.call @steer_stat(%c0) : (i64) -> i64
      %i1 = llvm.call @steer_stat(%c1) : (i64) -> i64
      %hm = arith.cmpi sgt, %h1, %h0 : i64
      %im = arith.cmpi sgt, %i1, %i0 : i64
      %e4 = func.call @t_expect(%e3, %hm, %c4) : (i64, i1, i64) -> i64
      %e5 = func.call @t_expect(%e4, %im, %c5) : (i64, i1, i64) -> i64
      scf.yield %e5 : i64
    } else {
      %m = llvm.mlir.addressof @m_nodhcp : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }
}
