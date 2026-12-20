// ACPI NUMA parsing (guest/acpi/acpi.mlir: acpi_numa_parse).
//
// test_acpi_srat_dense: a synthetic SRAT listed before the MADT.  SRAT
// processor entries: APIC 0 in domain 0, APIC 1 in domain 9 (byte 8, the
// SAPIC EID, set to check it is not taken for the domain), APIC 2 in domain
// 0x10009 (bits 8-31 in bytes 9-11), APIC 3 disabled; x2APIC 300 in domain
// 9; memory ranges in domains 9 and 0.  MADT: APICs 0-3 and x2APIC 300.
// Expected dense nodes in first-seen order: CPUs 0, 1, 2, 0 (not in the
// SRAT), 1; ranges 1, 0; three domains {0, 9, 0x10009}.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @free(!llvm.ptr)
  llvm.func @acpi_numa_parse(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64

  func.func private @st8(%b: !llvm.ptr, %off: i64, %v: i64) {
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %p : i8, !llvm.ptr
    return
  }
  func.func private @st32(%b: !llvm.ptr, %off: i64, %v: i64) {
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %p {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }
  func.func private @st64(%b: !llvm.ptr, %off: i64, %v: i64) {
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %v, %p {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  // SRAT processor affinity (type 0, 16 bytes) at `off`.
  func.func private @srat_cpu(%b: !llvm.ptr, %off: i64, %apic: i64, %dom: i64, %flags: i64, %eid: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    func.call @st8(%b, %off, %c0) : (!llvm.ptr, i64, i64) -> ()
    %o1 = arith.addi %off, %c1 : i64
    func.call @st8(%b, %o1, %c16) : (!llvm.ptr, i64, i64) -> ()
    %c2 = arith.constant 2 : i64
    %o2 = arith.addi %off, %c2 : i64
    func.call @st8(%b, %o2, %dom) : (!llvm.ptr, i64, i64) -> ()
    %c3 = arith.constant 3 : i64
    %o3 = arith.addi %off, %c3 : i64
    func.call @st8(%b, %o3, %apic) : (!llvm.ptr, i64, i64) -> ()
    %c4 = arith.constant 4 : i64
    %o4 = arith.addi %off, %c4 : i64
    func.call @st32(%b, %o4, %flags) : (!llvm.ptr, i64, i64) -> ()
    // Bytes 8..11: SAPIC EID, then domain bits 8-31.
    %c8 = arith.constant 8 : i64
    %o8 = arith.addi %off, %c8 : i64
    %hi = arith.shrui %dom, %c8 : i64
    %hs = arith.shli %hi, %c8 : i64
    %w = arith.ori %hs, %eid : i64
    func.call @st32(%b, %o8, %w) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // SRAT memory affinity (type 1, 40 bytes) at `off`.
  func.func private @srat_mem(%b: !llvm.ptr, %off: i64, %base: i64, %len: i64, %dom: i64) {
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    func.call @st8(%b, %off, %c1) : (!llvm.ptr, i64, i64) -> ()
    %o1 = arith.addi %off, %c1 : i64
    func.call @st8(%b, %o1, %c40) : (!llvm.ptr, i64, i64) -> ()
    %c2 = arith.constant 2 : i64
    %o2 = arith.addi %off, %c2 : i64
    func.call @st32(%b, %o2, %dom) : (!llvm.ptr, i64, i64) -> ()
    %c8 = arith.constant 8 : i64
    %o8 = arith.addi %off, %c8 : i64
    func.call @st64(%b, %o8, %base) : (!llvm.ptr, i64, i64) -> ()
    %c16 = arith.constant 16 : i64
    %o16 = arith.addi %off, %c16 : i64
    func.call @st64(%b, %o16, %len) : (!llvm.ptr, i64, i64) -> ()
    %c28 = arith.constant 28 : i64
    %o28 = arith.addi %off, %c28 : i64
    func.call @st32(%b, %o28, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // MADT processor-local APIC (type 0, 8 bytes, enabled) at `off`.
  func.func private @madt_lapic(%b: !llvm.ptr, %off: i64, %apic: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    func.call @st8(%b, %off, %c0) : (!llvm.ptr, i64, i64) -> ()
    %o1 = arith.addi %off, %c1 : i64
    func.call @st8(%b, %o1, %c8) : (!llvm.ptr, i64, i64) -> ()
    %c2 = arith.constant 2 : i64
    %o2 = arith.addi %off, %c2 : i64
    func.call @st8(%b, %o2, %apic) : (!llvm.ptr, i64, i64) -> ()
    %c3 = arith.constant 3 : i64
    %o3 = arith.addi %off, %c3 : i64
    func.call @st8(%b, %o3, %apic) : (!llvm.ptr, i64, i64) -> ()
    %c4 = arith.constant 4 : i64
    %o4 = arith.addi %off, %c4 : i64
    func.call @st32(%b, %o4, %c1) : (!llvm.ptr, i64, i64) -> ()
    return
  }


  func.func @test_acpi_srat_dense() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c64 = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %isz = layout.size @numa_info
    %info = llvm.call @alloc_zeroed(%isz) : (i64) -> !llvm.ptr
    %ids = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %nodes = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %tables = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr

    // SRAT at buf: 48-byte header, five processor/x2APIC entries, two ranges.
    %srat_sig = arith.constant 1413567059 : i64
    %srat_len = arith.constant 216 : i64
    func.call @st32(%buf, %c0, %srat_sig) : (!llvm.ptr, i64, i64) -> ()
    func.call @st32(%buf, %c4, %srat_len) : (!llvm.ptr, i64, i64) -> ()
    %o48 = arith.constant 48 : i64
    %o64 = arith.constant 64 : i64
    %o80 = arith.constant 80 : i64
    %o96 = arith.constant 96 : i64
    %o112 = arith.constant 112 : i64
    %o152 = arith.constant 152 : i64
    %o192 = arith.constant 192 : i64
    %eid = arith.constant 85 : i64
    %d3 = arith.constant 65545 : i64
    %d5 = arith.constant 5 : i64
    func.call @srat_cpu(%buf, %o48, %c0, %c0, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @srat_cpu(%buf, %o64, %c1, %c9, %c1, %eid) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @srat_cpu(%buf, %o80, %c2, %d3, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    func.call @srat_cpu(%buf, %o96, %c3, %d5, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %gib = arith.constant 1073741824 : i64
    %b4g = arith.constant 4294967296 : i64
    func.call @srat_mem(%buf, %o112, %b4g, %gib, %c9) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    func.call @srat_mem(%buf, %o152, %c0, %b4g, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    // x2APIC affinity (type 2, 24 bytes): domain @4, id @8, flags @12.
    %x2id = arith.constant 300 : i64
    %c24 = arith.constant 24 : i64
    func.call @st8(%buf, %o192, %c2) : (!llvm.ptr, i64, i64) -> ()
    %o193 = arith.constant 193 : i64
    func.call @st8(%buf, %o193, %c24) : (!llvm.ptr, i64, i64) -> ()
    %o196 = arith.constant 196 : i64
    func.call @st32(%buf, %o196, %c9) : (!llvm.ptr, i64, i64) -> ()
    %o200 = arith.constant 200 : i64
    func.call @st32(%buf, %o200, %x2id) : (!llvm.ptr, i64, i64) -> ()
    %o204 = arith.constant 204 : i64
    func.call @st32(%buf, %o204, %c1) : (!llvm.ptr, i64, i64) -> ()

    // MADT at buf + 256: 44-byte header, APICs 0-3, then x2APIC 300.
    %mo = arith.constant 256 : i64
    %madt = llvm.getelementptr %buf[%mo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %madt_sig = arith.constant 1128878145 : i64
    %madt_len = arith.constant 92 : i64
    func.call @st32(%madt, %c0, %madt_sig) : (!llvm.ptr, i64, i64) -> ()
    func.call @st32(%madt, %c4, %madt_len) : (!llvm.ptr, i64, i64) -> ()
    %o44 = arith.constant 44 : i64
    %o52 = arith.constant 52 : i64
    %o60 = arith.constant 60 : i64
    %o68 = arith.constant 68 : i64
    %o76 = arith.constant 76 : i64
    func.call @madt_lapic(%madt, %o44, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @madt_lapic(%madt, %o52, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @madt_lapic(%madt, %o60, %c2) : (!llvm.ptr, i64, i64) -> ()
    func.call @madt_lapic(%madt, %o68, %c3) : (!llvm.ptr, i64, i64) -> ()
    %t9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    func.call @st8(%madt, %o76, %t9) : (!llvm.ptr, i64, i64) -> ()
    %o77 = arith.constant 77 : i64
    func.call @st8(%madt, %o77, %c16) : (!llvm.ptr, i64, i64) -> ()
    %o80m = arith.constant 80 : i64
    func.call @st32(%madt, %o80m, %x2id) : (!llvm.ptr, i64, i64) -> ()
    %o84 = arith.constant 84 : i64
    func.call @st32(%madt, %o84, %c1) : (!llvm.ptr, i64, i64) -> ()

    // SRAT first, MADT second.
    %sa = llvm.ptrtoint %buf : !llvm.ptr to i64
    %ma = llvm.ptrtoint %madt : !llvm.ptr to i64
    llvm.store %sa, %tables : i64, !llvm.ptr
    %t1p = llvm.getelementptr %tables[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %ma, %t1p : i64, !llvm.ptr
    %ncpu = llvm.call @acpi_numa_parse(%tables, %c2, %info, %ids, %nodes) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64

    %c5 = arith.constant 5 : i64
    %e1 = llvm.call @t_expect_eq(%c0, %ncpu, %c5, %c1) : (i64, i64, i64, i64) -> i64
    %want = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %w1 = llvm.getelementptr %want[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %w2 = llvm.getelementptr %want[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %w3 = llvm.getelementptr %want[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %w4 = llvm.getelementptr %want[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %want : i64, !llvm.ptr
    llvm.store %c1, %w1 : i64, !llvm.ptr
    llvm.store %c2, %w2 : i64, !llvm.ptr
    llvm.store %c0, %w3 : i64, !llvm.ptr
    llvm.store %c1, %w4 : i64, !llvm.ptr
    // Codes 0x10 + i: wrong node for MADT CPU i.
    %e2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %e1) -> (i64) : i64 {
      %np = llvm.getelementptr %nodes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %got = llvm.load %np : !llvm.ptr -> i64
      %wp = llvm.getelementptr %want[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %w = llvm.load %wp : !llvm.ptr -> i64
      %base = arith.constant 16 : i64
      %code = arith.addi %base, %i : i64
      %r = llvm.call @t_expect_eq(%acc, %got, %w, %code) : (i64, i64, i64, i64) -> i64
      scf.yield %r : i64
    }
    %ndom = layout.load %info, @numa_info::@ndom : !llvm.ptr -> i64
    %e3 = llvm.call @t_expect_eq(%e2, %ndom, %c3, %c2) : (i64, i64, i64, i64) -> i64
    %dom1 = layout.load %info, @numa_info::@dom[%c1] : !llvm.ptr -> i64
    %e4 = llvm.call @t_expect_eq(%e3, %dom1, %c9, %c3) : (i64, i64, i64, i64) -> i64
    %dom2 = layout.load %info, @numa_info::@dom[%c2] : !llvm.ptr -> i64
    %e5 = llvm.call @t_expect_eq(%e4, %dom2, %d3, %c4) : (i64, i64, i64, i64) -> i64
    %nmem = layout.load %info, @numa_info::@nmem : !llvm.ptr -> i64
    %e6 = llvm.call @t_expect_eq(%e5, %nmem, %c2, %c5) : (i64, i64, i64, i64) -> i64
    %m0 = layout.addr %info, @numa_info::@mem[%c0] : !llvm.ptr
    %m0n = layout.load %m0, @numa_mem::@node : !llvm.ptr -> i64
    %c6 = arith.constant 6 : i64
    %e7 = llvm.call @t_expect_eq(%e6, %m0n, %c1, %c6) : (i64, i64, i64, i64) -> i64
    %m1 = layout.addr %info, @numa_info::@mem[%c1] : !llvm.ptr
    %m1n = layout.load %m1, @numa_mem::@node : !llvm.ptr -> i64
    %c7 = arith.constant 7 : i64
    %e8 = llvm.call @t_expect_eq(%e7, %m1n, %c0, %c7) : (i64, i64, i64, i64) -> i64
    %ov = layout.load %info, @numa_info::@overflow : !llvm.ptr -> i64
    %e9 = llvm.call @t_expect_eq(%e8, %ov, %c0, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%info) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e9 : i64
  }
}
