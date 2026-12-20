// Topology tests (guest/sched/topology.mlir).
//
// test_topology_synthetic: steal orders built from two synthetic
// descriptions.  A: 16 CPUs, 2 NUMA nodes (SLIT 10/21) = 2 packages, each
// package 2 LLCs of 2 cores x 2 threads; logical ids interleave the
// packages (APIC id of logical i: 0, 8, 1, 9, ...).  B: 8 CPUs in 4 nodes
// of 2 (one LLC and package each) with an asymmetric SLIT, so nodes are
// visited by distance, not by id.
// test_topology_detected: the machine's levels are consistent (every
// other CPU appears once in each steal order, sorted by level within a
// NUMA distance, SMT siblings share LLC and package) and printed for
// tools/verify.sh (cases numa and smt compare them, and topology_init's
// boot line "topology: smt <s> llc <l> package <p> nodes <n>", with the
// QEMU topology); the ids are the APIC id shifted by topology_shift of
// the level and the CPU's NUMA node:
//   topology: cpu <i> apic <a> core <c> llc <l> pkg <p> node <n>
//   topology: order <i>: <cpu> <cpu> ...
module {
  llvm.mlir.global internal @desc(dense<0> : tensor<197xi64>) {alignment = 64 : i64} : !llvm.array<197 x i64>
  llvm.mlir.global internal @order(dense<0> : tensor<4096xi64>) {alignment = 64 : i64} : !llvm.array<4096 x i64>
  // A: APIC id of each logical CPU; expected orders of CPUs 0 and 5.
  llvm.mlir.global internal constant @a_apic(dense<[0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]> : tensor<16xi64>) : !llvm.array<16 x i64>
  llvm.mlir.global internal constant @a_order0(dense<[2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]> : tensor<15xi64>) : !llvm.array<15 x i64>
  llvm.mlir.global internal constant @a_order5(dense<[7, 1, 3, 9, 11, 13, 15, 6, 8, 10, 12, 14, 0, 2, 4]> : tensor<15xi64>) : !llvm.array<15 x i64>
  // B: SLIT rows of 4 nodes; expected orders of CPUs 0 and 6.
  llvm.mlir.global internal constant @b_slit(dense<[10, 30, 20, 40, 30, 10, 40, 20, 20, 40, 10, 30, 40, 20, 30, 10]> : tensor<16xi64>) : !llvm.array<16 x i64>
  llvm.mlir.global internal constant @b_order0(dense<[1, 4, 5, 2, 3, 6, 7]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @b_order6(dense<[7, 2, 3, 4, 5, 0, 1]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_llc(" llc \00") : !llvm.array<6 x i8>
  llvm.mlir.global internal constant @m_cpu("topology: cpu \00") : !llvm.array<15 x i8>
  llvm.mlir.global internal constant @m_apic(" apic \00") : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @m_core(" core \00") : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @m_pk(" pkg \00") : !llvm.array<6 x i8>
  llvm.mlir.global internal constant @m_node(" node \00") : !llvm.array<7 x i8>
  llvm.mlir.global internal constant @m_order("topology: order \00") : !llvm.array<17 x i8>
  llvm.mlir.global internal constant @m_colon(":\00") : !llvm.array<2 x i8>

  llvm.func @topology_build(!llvm.ptr, !llvm.ptr)
  llvm.func @steal_order(i64, i64) -> i64
  llvm.func @steal_nearest(i64, i64) -> i64
  llvm.func @topology_level(i64, i64) -> i64
  llvm.func @topology_shift(i64) -> i64
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  func.func private @elem(%g: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Number of positions where row `me` of the built order differs from
  // the n - 1 expected entries.
  func.func private @diff_row(%me: i64, %want: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %og = llvm.mlir.addressof @order : !llvm.ptr
    %m = arith.subi %n, %c1 : i64
    %row = arith.muli %me, %c64 : i64
    %bad = scf.for %i = %c0 to %m step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %ix = arith.addi %row, %i : i64
      %got = func.call @elem(%og, %ix) : (!llvm.ptr, i64) -> i64
      %exp = func.call @elem(%want, %i) : (!llvm.ptr, i64) -> i64
      %ne = arith.cmpi ne, %got, %exp : i64
      %b1 = arith.addi %b, %c1 : i64
      %nb = arith.select %ne, %b1, %b : i64
      scf.yield %nb : i64
    }
    return %bad : i64
  }

  func.func @test_topology_synthetic() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c21 = arith.constant 21 : i64
    %d = llvm.mlir.addressof @desc : !llvm.ptr
    %og = llvm.mlir.addressof @order : !llvm.ptr
    // A.
    layout.store %c16, %d, @topo_desc::@n : i64, !llvm.ptr
    layout.store %c1, %d, @topo_desc::@smt_shift : i64, !llvm.ptr
    layout.store %c2, %d, @topo_desc::@llc_shift : i64, !llvm.ptr
    layout.store %c3, %d, @topo_desc::@pkg_shift : i64, !llvm.ptr
    layout.store %c2, %d, @topo_desc::@slit_nodes : i64, !llvm.ptr
    %ag = llvm.mlir.addressof @a_apic : !llvm.ptr
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %a = func.call @elem(%ag, %i) : (!llvm.ptr, i64) -> i64
      layout.store %a, %d, @topo_desc::@apic[%i] : i64, !llvm.ptr
      %node = arith.shrui %a, %c3 : i64
      layout.store %node, %d, @topo_desc::@node[%i] : i64, !llvm.ptr
    }
    layout.store %c10, %d, @topo_desc::@slit[%c0] : i64, !llvm.ptr
    layout.store %c21, %d, @topo_desc::@slit[%c1] : i64, !llvm.ptr
    layout.store %c21, %d, @topo_desc::@slit[%c2] : i64, !llvm.ptr
    layout.store %c10, %d, @topo_desc::@slit[%c3] : i64, !llvm.ptr
    llvm.call @topology_build(%d, %og) : (!llvm.ptr, !llvm.ptr) -> ()
    %w0 = llvm.mlir.addressof @a_order0 : !llvm.ptr
    %w5 = llvm.mlir.addressof @a_order5 : !llvm.ptr
    %bad0 = func.call @diff_row(%c0, %w0, %c16) : (i64, !llvm.ptr, i64) -> i64
    %bad5 = func.call @diff_row(%c5, %w5, %c16) : (i64, !llvm.ptr, i64) -> i64
    // B: no SMT, 2-CPU LLC = package = node, 4 nodes.
    layout.store %c8, %d, @topo_desc::@n : i64, !llvm.ptr
    layout.store %c0, %d, @topo_desc::@smt_shift : i64, !llvm.ptr
    layout.store %c1, %d, @topo_desc::@llc_shift : i64, !llvm.ptr
    layout.store %c1, %d, @topo_desc::@pkg_shift : i64, !llvm.ptr
    layout.store %c4, %d, @topo_desc::@slit_nodes : i64, !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      layout.store %i, %d, @topo_desc::@apic[%i] : i64, !llvm.ptr
      %node = arith.shrui %i, %c1 : i64
      layout.store %node, %d, @topo_desc::@node[%i] : i64, !llvm.ptr
    }
    %bs = llvm.mlir.addressof @b_slit : !llvm.ptr
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %v = func.call @elem(%bs, %i) : (!llvm.ptr, i64) -> i64
      layout.store %v, %d, @topo_desc::@slit[%i] : i64, !llvm.ptr
    }
    llvm.call @topology_build(%d, %og) : (!llvm.ptr, !llvm.ptr) -> ()
    %v0 = llvm.mlir.addressof @b_order0 : !llvm.ptr
    %v6 = llvm.mlir.addressof @b_order6 : !llvm.ptr
    %bad6 = func.call @diff_row(%c0, %v0, %c8) : (i64, !llvm.ptr, i64) -> i64
    %bad7 = func.call @diff_row(%c6, %v6, %c8) : (i64, !llvm.ptr, i64) -> i64
    // Codes: 1, 2 topology A rows 0, 5; 3, 4 topology B rows 0, 6.
    %ok0 = arith.cmpi eq, %bad0, %c0 : i64
    %ok5 = arith.cmpi eq, %bad5, %c0 : i64
    %ok6 = arith.cmpi eq, %bad6, %c0 : i64
    %ok7 = arith.cmpi eq, %bad7, %c0 : i64
    %e4 = arith.select %ok7, %c0, %c4 : i64
    %e3 = arith.select %ok6, %e4, %c3 : i64
    %e2 = arith.select %ok5, %e3, %c2 : i64
    %e1 = arith.select %ok0, %e2, %c1 : i64
    return %e1 : i64
  }

  func.func private @sp() {
    %c32 = arith.constant 32 : i8
    llvm.call @putc(%c32) : (i8) -> ()
    return
  }

  func.func @test_topology_detected() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %neg = arith.constant -1 : i64
    %nl = arith.constant 10 : i8
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %smt = llvm.call @topology_shift(%c0) : (i64) -> i64
    %llc = llvm.call @topology_shift(%c1) : (i64) -> i64
    %pkg = llvm.call @topology_shift(%c2) : (i64) -> i64
    // Shifts nest: SMT <= LLC <= package.
    %o1 = arith.cmpi ule, %smt, %llc : i64
    %o2 = arith.cmpi ule, %llc, %pkg : i64
    %nested = arith.andi %o1, %o2 : i1
    %bad = scf.for %a = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %apic = llvm.call @cpu_apic_id(%a) : (i64) -> i64
      %core = arith.shrui %apic, %smt : i64
      %lid = arith.shrui %apic, %llc : i64
      %pid = arith.shrui %apic, %pkg : i64
      %nidp = work.percpu_ref_of %a, @percpu::@node
      %nid = llvm.load %nidp : !llvm.ptr -> i64
      %mc = llvm.mlir.addressof @m_cpu : !llvm.ptr
      llvm.call @puts(%mc) : (!llvm.ptr) -> ()
      llvm.call @putu64(%a) : (i64) -> ()
      %ma = llvm.mlir.addressof @m_apic : !llvm.ptr
      llvm.call @puts(%ma) : (!llvm.ptr) -> ()
      llvm.call @putu64(%apic) : (i64) -> ()
      %mco = llvm.mlir.addressof @m_core : !llvm.ptr
      llvm.call @puts(%mco) : (!llvm.ptr) -> ()
      llvm.call @putu64(%core) : (i64) -> ()
      %m1 = llvm.mlir.addressof @m_llc : !llvm.ptr
      llvm.call @puts(%m1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%lid) : (i64) -> ()
      %mp = llvm.mlir.addressof @m_pk : !llvm.ptr
      llvm.call @puts(%mp) : (!llvm.ptr) -> ()
      llvm.call @putu64(%pid) : (i64) -> ()
      %mn = llvm.mlir.addressof @m_node : !llvm.ptr
      llvm.call @puts(%mn) : (!llvm.ptr) -> ()
      llvm.call @putu64(%nid) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
      %mo = llvm.mlir.addressof @m_order : !llvm.ptr
      llvm.call @puts(%mo) : (!llvm.ptr) -> ()
      llvm.call @putu64(%a) : (i64) -> ()
      %mcl = llvm.mlir.addressof @m_colon : !llvm.ptr
      llvm.call @puts(%mcl) : (!llvm.ptr) -> ()
      // Walk the order: every other CPU once (bit set), levels per NUMA
      // node non-decreasing (same node first: level <= 3 before 4).
      %m1n = arith.subi %n, %c1 : i64
      %high = arith.shli %c1, %m1n : i64
      %below = arith.subi %high, %c1 : i64
      %all = arith.ori %high, %below : i64
      %self = arith.shli %c1, %a : i64
      %others = arith.xori %all, %self : i64
      %r:3 = scf.for %i = %c0 to %m1n step %c1 iter_args(%seen = %c0, %prevl = %c0, %bb = %b) -> (i64, i64, i64) : i64 {
        %v = llvm.call @steal_order(%a, %i) : (i64, i64) -> i64
        func.call @sp() : () -> ()
        llvm.call @putu64(%v) : (i64) -> ()
        %valid0 = arith.cmpi ne, %v, %neg : i64
        %notself = arith.cmpi ne, %v, %a : i64
        %inr = arith.cmpi ult, %v, %n : i64
        %valid1 = arith.andi %valid0, %notself : i1
        %valid = arith.andi %valid1, %inr : i1
        %bit = arith.shli %c1, %v : i64
        %has = arith.andi %seen, %bit : i64
        %dup = arith.cmpi ne, %has, %c0 : i64
        %seen1 = arith.ori %seen, %bit : i64
        %lvl = llvm.call @topology_level(%a, %v) : (i64, i64) -> i64
        %back = arith.cmpi slt, %lvl, %prevl : i64
        // A farther node may come before a nearer level only across nodes.
        %local = arith.cmpi ult, %lvl, %c4 : i64
        %wrong0 = arith.andi %back, %local : i1
        %ok0 = arith.xori %dup, %valid : i1
        %okv = arith.andi %ok0, %valid : i1
        %true = arith.constant true
        %notok = arith.xori %okv, %true : i1
        %wrong = arith.ori %wrong0, %notok : i1
        // SMT siblings share LLC and package.
        %sib = arith.cmpi eq, %lvl, %c0 : i64
        %vapic = llvm.call @cpu_apic_id(%v) : (i64) -> i64
        %vl = arith.shrui %vapic, %llc : i64
        %vp = arith.shrui %vapic, %pkg : i64
        %sl = arith.cmpi eq, %vl, %lid : i64
        %sp2 = arith.cmpi eq, %vp, %pid : i64
        %shares = arith.andi %sl, %sp2 : i1
        %nosh = arith.xori %shares, %true : i1
        %sibbad = arith.andi %sib, %nosh : i1
        %left = arith.xori %others, %seen : i64
        %winner = llvm.call @steal_nearest(%a, %left) : (i64, i64) -> i64
        %different = arith.cmpi ne, %winner, %v : i64
        %bad_order = arith.ori %wrong, %different : i1
        %w = arith.ori %bad_order, %sibbad : i1
        %bb1 = arith.addi %bb, %c1 : i64
        %nb = arith.select %w, %bb1, %bb : i64
        scf.yield %seen1, %lvl, %nb : i64, i64, i64
      }
      llvm.call @putc(%nl) : (i8) -> ()
      scf.yield %r#2 : i64
    }
    %okb = arith.cmpi eq, %bad, %c0 : i64
    %e2 = arith.select %okb, %c0, %c2 : i64
    %e1 = arith.select %nested, %e2, %c1 : i64
    return %e1 : i64
  }
}
