// VM generation events of crypto/rng.mlir (verify case `vmgenid`, host side
// tools/vmgenid_ctl.py): with QEMU's vmgenid device the ACPI scan must find
// the GUID; after "rng: vm events wait" the host changes the generation
// GUID over QMP (qom-set guid) and stops and resumes the VM (stop, cont,
// which sets PVCLOCK_GUEST_STOPPED).  The generator must count one
// generation-ID change and at least one resume, and the next request must
// reseed this CPU's generator (its reseed count grows).
module {
  llvm.mlir.global external @acpi_vmgenid_guid() : i64
  llvm.func @rng_u64() -> i64
  func.func private @rng_stats(!llvm.ptr)
  func.func private @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @serial_flush()
  func.func private @t_fail(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @m_wait("rng: vm events wait\0A\00")
  llvm.mlir.global internal constant @m_done("rng: vm events done\0A\00")
  llvm.mlir.global internal constant @m_noguid("no vmgenid GUID in the ACPI tables\00")
  llvm.mlir.global internal constant @m_noevent("no generation change and resume within 30 s\00")
  llvm.mlir.global internal constant @m_noreseed("no reseed after the events\00")

  func.func @test_rng_vm_events() -> i64 attributes {test.cases = "vmgenid", test.timeout_ms = 60000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ms10 = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %gp = llvm.mlir.addressof @acpi_vmgenid_guid : !llvm.ptr
    %ga = llvm.load %gp : !llvm.ptr -> i64
    %none = arith.cmpi eq, %ga, %c0 : i64
    cf.cond_br %none, ^noguid, ^go
  ^noguid:
    %m0 = llvm.mlir.addressof @m_noguid : !llvm.ptr
    %f0 = func.call @t_fail(%m0) : (!llvm.ptr) -> i64
    return %f0 : i64
  ^go:
    %s0 = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %s1 = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %x0 = llvm.call @rng_u64() : () -> i64
    func.call @rng_stats(%s0) : (!llvm.ptr) -> ()
    %mw = llvm.mlir.addressof @m_wait : !llvm.ptr
    llvm.call @puts(%mw) : (!llvm.ptr) -> ()
    llvm.call @serial_flush() : () -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %v0p = llvm.getelementptr %s0[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %r0p = llvm.getelementptr %s0[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %v0 = llvm.load %v0p : !llvm.ptr -> i64
    %r0 = llvm.load %r0p : !llvm.ptr -> i64
    %e0 = llvm.load %s0 : !llvm.ptr -> i64
    // Poll: each request runs the event checks.
    %seen = scf.while (%dummy = %c0) : (i64) -> i1 {
      %x = llvm.call @rng_u64() : () -> i64
      func.call @rng_stats(%s1) : (!llvm.ptr) -> ()
      %v1p = llvm.getelementptr %s1[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %r1p = llvm.getelementptr %s1[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %v1 = llvm.load %v1p : !llvm.ptr -> i64
      %r1 = llvm.load %r1p : !llvm.ptr -> i64
      %gv = arith.cmpi ugt, %v1, %v0 : i64
      %gr = arith.cmpi ugt, %r1, %r0 : i64
      %both = arith.andi %gv, %gr : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %now, %t0 : i64
      %late = arith.cmpi uge, %dt, %limit : i64
      %stop = arith.ori %both, %late : i1
      %true = arith.constant true
      %keep = arith.xori %stop, %true : i1
      scf.condition(%keep) %both : i1
    } do {
    ^bb0(%b: i1):
      %sl = func.call @sleep_ns(%ms10) : (i64) -> i1
      scf.yield %c0 : i64
    }
    cf.cond_br %seen, ^check, ^noevent
  ^noevent:
    %m1 = llvm.mlir.addressof @m_noevent : !llvm.ptr
    %f1 = func.call @t_fail(%m1) : (!llvm.ptr) -> i64
    return %f1 : i64
  ^check:
    %x2 = llvm.call @rng_u64() : () -> i64
    func.call @rng_stats(%s1) : (!llvm.ptr) -> ()
    %e1 = llvm.load %s1 : !llvm.ptr -> i64
    %more = arith.cmpi ugt, %e1, %e0 : i64
    %md = llvm.mlir.addressof @m_done : !llvm.ptr
    llvm.call @puts(%md) : (!llvm.ptr) -> ()
    llvm.call @serial_flush() : () -> ()
    cf.cond_br %more, ^ok, ^noreseed
  ^noreseed:
    %m2 = llvm.mlir.addressof @m_noreseed : !llvm.ptr
    %f2 = func.call @t_fail(%m2) : (!llvm.ptr) -> i64
    return %f2 : i64
  ^ok:
    return %c0 : i64
  }
}
