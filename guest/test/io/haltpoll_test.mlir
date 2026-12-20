// Guest halt polling (io/haltpoll.mlir).
//
// test_haltpoll_window: the adaptive guest poll window (Linux haltpoll
// governor rules: grow to at least 50 us when the idle period was longer
// than the window but within 200 us, at most 200 us; halve after an idle
// period beyond 200 us, to 0 below 50 us; unchanged after a wake-up
// inside the window) and its coordination with device polling (a device
// poll round that ended within the window takes its polling time off
// this idle period's poll).
//
// test_haltpoll_msr: with KVM_FEATURE_POLL_CONTROL (QEMU -cpu host) every
// CPU, once it has been idle, has host halt polling off:
// MSR_KVM_POLL_CONTROL reads 0 (KVM resets it to 1).  Skipped without the
// feature.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @skip_nopc("haltpoll test: no KVM_FEATURE_POLL_CONTROL\00")
  llvm.func @haltpoll_window_next(i64, i64) -> i64
  llvm.func @haltpoll_poll_window(i64, i64, i64) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @t_skip(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_haltpoll_window() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %u10 = arith.constant 10000 : i64
    %u30 = arith.constant 30000 : i64
    %u40 = arith.constant 40000 : i64
    %u50 = arith.constant 50000 : i64
    %u60 = arith.constant 60000 : i64
    %u80 = arith.constant 80000 : i64
    %u100 = arith.constant 100000 : i64
    %u150 = arith.constant 150000 : i64
    %u180 = arith.constant 180000 : i64
    %u200 = arith.constant 200000 : i64
    %ms1 = arith.constant 1000000 : i64
    %a = llvm.call @haltpoll_window_next(%c0, %u10) : (i64, i64) -> i64
    %b = llvm.call @haltpoll_window_next(%u50, %u100) : (i64, i64) -> i64
    %c = llvm.call @haltpoll_window_next(%u150, %u180) : (i64, i64) -> i64
    %d = llvm.call @haltpoll_window_next(%u100, %u80) : (i64, i64) -> i64
    %e = llvm.call @haltpoll_window_next(%u100, %ms1) : (i64, i64) -> i64
    %f = llvm.call @haltpoll_window_next(%u80, %ms1) : (i64, i64) -> i64
    %g = llvm.call @haltpoll_poll_window(%u100, %u30, %u40) : (i64, i64, i64) -> i64
    %h = llvm.call @haltpoll_poll_window(%u100, %u30, %u150) : (i64, i64, i64) -> i64
    %i = llvm.call @haltpoll_poll_window(%u100, %u200, %u40) : (i64, i64, i64) -> i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %s1 = func.call @t_expect_eq(%c0, %a, %u50, %k1) : (i64, i64, i64, i64) -> i64
    %s2 = func.call @t_expect_eq(%s1, %b, %u100, %k2) : (i64, i64, i64, i64) -> i64
    %s3 = func.call @t_expect_eq(%s2, %c, %u200, %k3) : (i64, i64, i64, i64) -> i64
    %s4 = func.call @t_expect_eq(%s3, %d, %u100, %k4) : (i64, i64, i64, i64) -> i64
    %s5 = func.call @t_expect_eq(%s4, %e, %u50, %k5) : (i64, i64, i64, i64) -> i64
    %s6 = func.call @t_expect_eq(%s5, %f, %c0, %k6) : (i64, i64, i64, i64) -> i64
    %s7 = func.call @t_expect_eq(%s6, %g, %u60, %k7) : (i64, i64, i64, i64) -> i64
    %s8 = func.call @t_expect_eq(%s7, %h, %c0, %k8) : (i64, i64, i64, i64) -> i64
    %s9 = func.call @t_expect_eq(%s8, %i, %u100, %k9) : (i64, i64, i64, i64) -> i64
    return %s9 : i64
  }

  // KVM_FEATURE_POLL_CONTROL in CPUID 0x40000001 EAX (bit 12).
  func.func private @has_poll_control() -> i1 {
    %kleaf = arith.constant 1073741824 : i32
    %kfeat = arith.constant 1073741825 : i32
    %z = arith.constant 0 : i32
    %bit = arith.constant 4096 : i32
    %maxk, %b0, %c0, %d0 = native.cpuid %kleaf, %z
    %haskvm = arith.cmpi uge, %maxk, %kfeat : i32
    %r = scf.if %haskvm -> (i1) {
      %a, %b, %c, %d = native.cpuid %kfeat, %z
      %f = arith.andi %a, %bit : i32
      %on = arith.cmpi ne, %f, %z : i32
      scf.yield %on : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // On the CPU this task is pinned to, after it has been idle (2 ms
  // asleep): 0 when MSR_KVM_POLL_CONTROL bit 0 is clear, else 1.
  func.func private @hp_msr_on_cpu(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ms2 = arith.constant 2000000 : i64
    %s = llvm.call @sleep_ns(%ms2) : (i64) -> i1
    %msr64 = layout.constant @MSR_KVM_POLL_CONTROL
    %msr = arith.trunci %msr64 : i64 to i32
    %v = native.rdmsr %msr
    %b = arith.andi %v, %c1 : i64
    return %b : i64
  }

  func.func @test_haltpoll_msr() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = func.call @has_poll_control() : () -> i1
    %r = scf.if %has -> (i64) {
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cg : !llvm.ptr -> i64
      %bad = scf.for %cpu = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
        %t = work.spawn @hp_msr_on_cpu(%z) batch on %cpu
        %none = llvm.icmp "eq" %t, %z : !llvm.ptr
        %x = scf.if %none -> (i64) {
          scf.yield %c1 : i64
        } else {
          %v = work.join %t
          scf.yield %v : i64
        }
        %b1 = arith.addi %b, %x : i64
        scf.yield %b1 : i64
      }
      %s1 = func.call @t_expect_eq(%c0, %bad, %c0, %c1) : (i64, i64, i64, i64) -> i64
      scf.yield %s1 : i64
    } else {
      %why = llvm.mlir.addressof @skip_nopc : !llvm.ptr
      %x = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
}
