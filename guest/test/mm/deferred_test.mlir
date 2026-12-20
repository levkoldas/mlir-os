// Deferred parallel page initialisation (guest/mm/phys.mlir header).
//
// test_phys_deferred: after boot no chunk is pending (phys_stat 8), the
// pages handed to the allocator (phys_stat 0) equal a serial reference
// recomputed here from the PVH memmap (RAM above 1 MiB minus the kernel
// image and the descriptor area, whose size follows from phys_limit), and
// every page of every chunk has its descriptor with the SRAT node
// (phys_node_of == acpi_mem_node on every 64 KiB step).  Then the
// measurement: "bench: phys deferred <chunks> chunks: work <cycles>
// (<steal> ns stolen) wall <cycles> (x100 <work / wall>), boot <cycles>":
// the TSC cycles the deferred chunks took, summed over the CPUs that ran
// them, against phys_init_deferred's elapsed cycles (above 100: the chunks
// overlapped), with the host steal time inside the chunks and the boot
// chunks' cycles on the BSP.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @phys_stat(i64) -> i64
  llvm.func @phys_limit() -> i64
  llvm.func @phys_node_of(i64) -> i64
  llvm.func @acpi_mem_node(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global external @boot_memmap() : i64
  llvm.mlir.global external @boot_memmap_entries() : i64
  llvm.mlir.global external @__image_start() : i8
  llvm.mlir.global external @__bss_end() : i8
  llvm.mlir.global internal constant @m_a("bench: phys deferred \00")
  llvm.mlir.global internal constant @m_w(" chunks: work \00")
  llvm.mlir.global internal constant @m_s(" (\00")
  llvm.mlir.global internal constant @m_wall(" ns stolen) wall \00")
  llvm.mlir.global internal constant @m_x(" (x100 \00")
  llvm.mlir.global internal constant @m_boot("), boot \00")
  llvm.mlir.global internal constant @m_end("\0A\00")

  // Pages of [lo, hi) outside [r0, r1).
  func.func private @outside(%lo: i64, %hi: i64, %r0: i64, %r1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %a_hi = arith.minui %hi, %r0 : i64
    %b_lo = arith.maxui %lo, %r1 : i64
    %ha = arith.cmpi ult, %lo, %a_hi : i64
    %da = arith.subi %a_hi, %lo : i64
    %na = arith.select %ha, %da, %c0 : i64
    %hb = arith.cmpi ult, %b_lo, %hi : i64
    %db = arith.subi %hi, %b_lo : i64
    %nb = arith.select %hb, %db, %c0 : i64
    %t = arith.addi %na, %nb : i64
    %p = arith.shrui %t, %c12 : i64
    return %p : i64
  }

  func.func @test_phys_deferred() -> i64 attributes {test.cases = "base,numa"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c100 = arith.constant 100 : i64
    %round = arith.constant 4095 : i64
    %pmask = arith.constant -4096 : i64
    %mib = arith.constant 1048576 : i64
    %left = llvm.call @phys_stat(%c8) : (i64) -> i64
    %r0 = llvm.call @t_expect_eq(%c0, %left, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %hot = llvm.call @phys_stat(%c4) : (i64) -> i64
    %r1 = llvm.call @t_expect_eq(%r0, %hot, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // Serial reference of the managed pages.
    %lim = llvm.call @phys_limit() : () -> i64
    %maxpfn = arith.shrui %lim, %c12 : i64
    %corder = layout.constant @PHYS_CHUNK_ORDER
    %cp = arith.shli %c1, %corder : i64
    %cm = arith.subi %cp, %c1 : i64
    %nc0 = arith.addi %maxpfn, %cm : i64
    %nch = arith.shrui %nc0, %corder : i64
    %ab = arith.muli %maxpfn, %c4 : i64
    %db0 = arith.addi %ab, %nch : i64
    %db1 = arith.addi %db0, %round : i64
    %db = arith.andi %db1, %pmask : i64
    %ie = llvm.mlir.addressof @__bss_end : !llvm.ptr
    %iei = llvm.ptrtoint %ie : !llvm.ptr to i64
    %da0 = arith.addi %iei, %round : i64
    %da = arith.andi %da0, %pmask : i64
    %rend = arith.addi %da, %db : i64
    %is = llvm.mlir.addressof @__image_start : !llvm.ptr
    %rs = llvm.ptrtoint %is : !llvm.ptr to i64
    %mmg = llvm.mlir.addressof @boot_memmap : !llvm.ptr
    %mm = llvm.load %mmg : !llvm.ptr -> i64
    %neg = llvm.mlir.addressof @boot_memmap_entries : !llvm.ptr
    %ne = llvm.load %neg : !llvm.ptr -> i64
    %want = scf.for %i = %c0 to %ne step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %mesz = layout.size @memmap_entry
      %o = arith.muli %i, %mesz : i64
      %ea = arith.addi %mm, %o : i64
      %ep = llvm.inttoptr %ea : i64 to !llvm.ptr
      %bp = layout.addr %ep, @memmap_entry::@addr : !llvm.ptr
      %base = llvm.load %bp {alignment = 1 : i64} : !llvm.ptr -> i64
      %szp = layout.addr %ep, @memmap_entry::@size : !llvm.ptr
      %size = llvm.load %szp {alignment = 1 : i64} : !llvm.ptr -> i64
      %tp = layout.addr %ep, @memmap_entry::@type : !llvm.ptr
      %type = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i32
      %one32 = arith.constant 1 : i32
      %ram = arith.cmpi eq, %type, %one32 : i32
      %b1 = arith.addi %base, %round : i64
      %b0 = arith.andi %b1, %pmask : i64
      %b = arith.maxui %b0, %mib : i64
      %e0 = arith.addi %base, %size : i64
      %e = arith.andi %e0, %pmask : i64
      %some = arith.cmpi ult, %b, %e : i64
      %take = arith.andi %ram, %some : i1
      %n = scf.if %take -> (i64) {
        %v = func.call @outside(%b, %e, %rs, %rend) : (i64, i64, i64, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.addi %acc, %n : i64
      scf.yield %a : i64
    }
    %got = llvm.call @phys_stat(%c0) : (i64) -> i64
    %c2 = arith.constant 2 : i64
    %r2 = llvm.call @t_expect_eq(%r1, %got, %want, %c2) : (i64, i64, i64, i64) -> i64
    // Every chunk's descriptors carry the SRAT node.
    %step = arith.constant 65536 : i64
    %c3 = arith.constant 3 : i64
    %r3 = scf.for %pa = %c0 to %lim step %step iter_args(%acc = %r2) -> (i64) : i64 {
      %a = llvm.call @phys_node_of(%pa) : (i64) -> i64
      %b = llvm.call @acpi_mem_node(%pa) : (i64) -> i64
      %eq = arith.cmpi eq, %a, %b : i64
      %r = llvm.call @t_expect(%acc, %eq, %c3) : (i64, i1, i64) -> i64
      scf.yield %r : i64
    }
    // Measurement.
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %dch = llvm.call @phys_stat(%c5) : (i64) -> i64
    %wall = llvm.call @phys_stat(%c6) : (i64) -> i64
    %work = llvm.call @phys_stat(%c7) : (i64) -> i64
    %steal = llvm.call @phys_stat(%c9) : (i64) -> i64
    %boot = llvm.call @phys_stat(%c10) : (i64) -> i64
    %ma = llvm.mlir.addressof @m_a : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    llvm.call @putu64(%dch) : (i64) -> ()
    %mw = llvm.mlir.addressof @m_w : !llvm.ptr
    llvm.call @puts(%mw) : (!llvm.ptr) -> ()
    llvm.call @putu64(%work) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_s : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%steal) : (i64) -> ()
    %mwl = llvm.mlir.addressof @m_wall : !llvm.ptr
    llvm.call @puts(%mwl) : (!llvm.ptr) -> ()
    llvm.call @putu64(%wall) : (i64) -> ()
    %mx = llvm.mlir.addressof @m_x : !llvm.ptr
    llvm.call @puts(%mx) : (!llvm.ptr) -> ()
    %w100 = arith.muli %work, %c100 : i64
    %den = arith.maxui %wall, %c1 : i64
    %sp = arith.divui %w100, %den : i64
    llvm.call @putu64(%sp) : (i64) -> ()
    %mb = llvm.mlir.addressof @m_boot : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%boot) : (i64) -> ()
    %me = llvm.mlir.addressof @m_end : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    return %r3 : i64
  }
}
