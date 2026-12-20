// CPU topology (spec 4.2, 5.3): SMT sibling -> shared last-level cache ->
// package -> NUMA node, for the order in which an idle CPU looks for work
// (sched/distribute.mlir) and the imbalance a balancing pull must see.
//
// Detection (once all CPUs are online):
// - SMT and package: the x2APIC topology leaves, 0x1F when present else
//   0xB (Intel SDM Vol. 2A, CPUID leaves 0BH/1FH; AMD APM Vol. 3,
//   Fn0000_000B): subleaves until level type 0; the SMT level's EAX[4:0]
//   is the shift that strips the thread bits from an APIC id, the last
//   level's the shift to the package id.  Without them: CPUID.1 EBX[23:16]
//   logical processors and CPUID.4 EAX[31:26] + 1 cores per package.
// - Last-level cache: the deterministic cache parameters, CPUID.4 (Intel)
//   or Fn8000_001D (AMD), of the highest cache level: EAX[25:14] + 1 is the
//   number of APIC ids sharing it, rounded up to a power of two that is the
//   size of the aligned APIC id block sharing it.
// - NUMA node of each CPU from ACPI SRAT and node distances from SLIT
//   (guest/acpi, recorded per CPU at boot); without SLIT a node is 10 from
//   itself and 20 from any other (ACPI 6.5 section 5.2.17).
//
// Level of CPU b seen from a: 0 SMT sibling (same core), 1 same LLC, 2 same
// package, 3 same node in another package, 4 another node.  The steal order
// of a sorts the other CPUs by (SLIT distance, level, (b - a) mod n): nodes
// by distance, the nearest cache domains first, and equal candidates
// rotated so that CPUs of one domain start their search at different
// victims.  Build is O(n^2 log n) per call (n <= MAX_CPUS; each row
// sorted by algo.sort), lookups O(1).
//
// Topology description: @topo_desc (guest/layout/topology.mlir).  Steal
// orders: a MAX_CPUS x MAX_CPUS i64 matrix.
//
//   topology_init()                      detect, build the steal orders,
//                                        print "topology: smt S llc L
//                                        package P nodes N" (the shifts and
//                                        the ACPI NUMA node count)
//   topology_build(desc, order)          order[me * 64 + i] for desc
//   steal_order(me, i) -> cpu | -1       i-th CPU `me` searches
//   topology_level(a, b) -> 0..4
//   topology_shift(level) -> bits        APIC id shift of level 0 core
//                                        (SMT bits), 1 LLC, 2 package
module {
  llvm.mlir.global internal @order(dense<0> : tensor<4096xi64>) {alignment = 64 : i64} : !llvm.array<4096 x i64>
  llvm.mlir.global internal @rank_zero(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  llvm.mlir.global internal @desc(dense<0> : tensor<197xi64>) {alignment = 64 : i64} : !llvm.array<197 x i64>
  llvm.mlir.global internal @order_ready(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global external @acpi_slit_count() : i64
  llvm.mlir.global external @acpi_slit_dist() : !llvm.array<64 x i64>
  llvm.mlir.global external @acpi_numa_nodes() : i64
  llvm.mlir.global internal constant @m_lvl("topology: smt \00")
  llvm.mlir.global internal constant @m_llc(" llc \00")
  llvm.mlir.global internal constant @m_pkg(" package \00")
  llvm.mlir.global internal constant @m_nodes(" nodes \00")
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  func.func private @oget(%d: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @oset(%d: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  func.func private @apic(%d: !llvm.ptr, %cpu: i64) -> i64 {
    %v = layout.load %d, @topo_desc::@apic[%cpu] : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @node(%d: !llvm.ptr, %cpu: i64) -> i64 {
    %v = layout.load %d, @topo_desc::@node[%cpu] : !llvm.ptr -> i64
    return %v : i64
  }

  // Smallest k with 2^k >= v (v >= 1).
  func.func private @ceil_log2(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = scf.while (%i = %c0) : (i64) -> i64 {
      %p = arith.shli %c1, %i : i64
      %small = arith.cmpi ult, %p, %v : i64
      scf.condition(%small) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %k : i64
  }

  func.func private @level_in(%d: !llvm.ptr, %a: i64, %b: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %smt = layout.load %d, @topo_desc::@smt_shift : !llvm.ptr -> i64
    %llc = layout.load %d, @topo_desc::@llc_shift : !llvm.ptr -> i64
    %pkg = layout.load %d, @topo_desc::@pkg_shift : !llvm.ptr -> i64
    %aa = func.call @apic(%d, %a) : (!llvm.ptr, i64) -> i64
    %ab = func.call @apic(%d, %b) : (!llvm.ptr, i64) -> i64
    %ca = arith.shrui %aa, %smt : i64
    %cb = arith.shrui %ab, %smt : i64
    %la = arith.shrui %aa, %llc : i64
    %lb = arith.shrui %ab, %llc : i64
    %pa = arith.shrui %aa, %pkg : i64
    %pb = arith.shrui %ab, %pkg : i64
    %na = func.call @node(%d, %a) : (!llvm.ptr, i64) -> i64
    %nb = func.call @node(%d, %b) : (!llvm.ptr, i64) -> i64
    %samecore = arith.cmpi eq, %ca, %cb : i64
    %samellc = arith.cmpi eq, %la, %lb : i64
    %samepkg = arith.cmpi eq, %pa, %pb : i64
    %samenode = arith.cmpi eq, %na, %nb : i64
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %l3 = arith.select %samenode, %c3, %c4 : i64
    %l2 = arith.select %samepkg, %c2, %l3 : i64
    %l1 = arith.select %samellc, %c1, %l2 : i64
    %l0 = arith.select %samecore, %c0, %l1 : i64
    return %l0 : i64
  }

  func.func private @numa_dist(%d: !llvm.ptr, %a: i64, %b: i64) -> i64 {
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %na = func.call @node(%d, %a) : (!llvm.ptr, i64) -> i64
    %nb = func.call @node(%d, %b) : (!llvm.ptr, i64) -> i64
    %sn = layout.load %d, @topo_desc::@slit_nodes : !llvm.ptr -> i64
    %ina = arith.cmpi ult, %na, %sn : i64
    %inb = arith.cmpi ult, %nb, %sn : i64
    %in = arith.andi %ina, %inb : i1
    %same = arith.cmpi eq, %na, %nb : i64
    %dflt = arith.select %same, %c10, %c20 : i64
    %r = scf.if %in -> (i64) {
      %row = arith.muli %na, %sn : i64
      %ix = arith.addi %row, %nb : i64
      %v = layout.load %d, @topo_desc::@slit[%ix] : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %dflt : i64
    }
    return %r : i64
  }

  // Sort key of b in a's order: distance << 16 | level << 8 | rotation.
  func.func private @key(%d: !llvm.ptr, %a: i64, %b: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %n = layout.load %d, @topo_desc::@n : !llvm.ptr -> i64
    %dist = func.call @numa_dist(%d, %a, %b) : (!llvm.ptr, i64, i64) -> i64
    %lvl = func.call @level_in(%d, %a, %b) : (!llvm.ptr, i64, i64) -> i64
    %diff = arith.subi %b, %a : i64
    %wrap = arith.addi %diff, %n : i64
    %rot = arith.remui %wrap, %n : i64
    %k1 = arith.shli %dist, %c16 : i64
    %k2 = arith.shli %lvl, %c8 : i64
    %k3 = arith.ori %k1, %k2 : i64
    %k = arith.ori %k3, %rot : i64
    return %k : i64
  }

  // Every CPU's other CPUs sorted by key into its order row: the row is
  // filled with key << 8 | cpu (keys stay below 2^56, cpu < MAX_CPUS <=
  // 256), sorted with algo.sort (at most MAX_CPUS keys: its sequential
  // base case), and the cpu bytes kept.
  func.func @topology_build(%d: !llvm.ptr, %og: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %ncpu = layout.constant @MAX_CPUS
    %n = layout.load %d, @topo_desc::@n : !llvm.ptr -> i64
    scf.for %me = %c0 to %n step %c1 : i64 {
      %row = arith.muli %me, %ncpu : i64
      %cnt = scf.for %o = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
        %self = arith.cmpi eq, %o, %me : i64
        %next = scf.if %self -> (i64) {
          scf.yield %k : i64
        } else {
          %ko = func.call @key(%d, %me, %o) : (!llvm.ptr, i64, i64) -> i64
          %ks = arith.shli %ko, %c8 : i64
          %packed = arith.ori %ks, %o : i64
          %ix = arith.addi %row, %k : i64
          func.call @oset(%og, %ix, %packed) : (!llvm.ptr, i64, i64) -> ()
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %k1 : i64
        }
        scf.yield %next : i64
      }
      %rp = llvm.getelementptr %og[%row] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      algo.sort %rp, %cnt
      scf.for %i = %c0 to %cnt step %c1 : i64 {
        %ix = arith.addi %row, %i : i64
        %v = func.call @oget(%og, %ix) : (!llvm.ptr, i64) -> i64
        %cpu = arith.andi %v, %c255 : i64
        func.call @oset(%og, %ix, %cpu) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // SMT and package shifts from the x2APIC topology leaf `leaf`.
  func.func private @x2apic_shifts(%leaf: i32) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %c255 = arith.constant 255 : i64
    %c1 = arith.constant 1 : i64
    %sub0 = arith.constant 0 : i32
    %one32 = arith.constant 1 : i32
    %max = arith.constant 8 : i32
    %true = arith.constant true
    %r:4 = scf.while (%s = %sub0, %smt = %c0, %pkg = %c0, %more = %true) : (i32, i64, i64, i1) -> (i32, i64, i64, i1) {
      %inrange = arith.cmpi ult, %s, %max : i32
      %go = arith.andi %more, %inrange : i1
      scf.condition(%go) %s, %smt, %pkg, %more : i32, i64, i64, i1
    } do {
    ^bb0(%s: i32, %smt: i64, %pkg: i64, %more: i1):
      %a, %b, %c, %dd = native.cpuid %leaf, %s
      %a64 = arith.extui %a : i32 to i64
      %c64v = arith.extui %c : i32 to i64
      %ty0 = arith.shrui %c64v, %c8 : i64
      %ty = arith.andi %ty0, %c255 : i64
      %valid = arith.cmpi ne, %ty, %c0 : i64
      %shift = arith.andi %a64, %c31 : i64
      %issmt = arith.cmpi eq, %ty, %c1 : i64
      %smtv = arith.andi %valid, %issmt : i1
      %smt1 = arith.select %smtv, %shift, %smt : i64
      %pkg1 = arith.select %valid, %shift, %pkg : i64
      %s1 = arith.addi %s, %one32 : i32
      scf.yield %s1, %smt1, %pkg1, %valid : i32, i64, i64, i1
    }
    return %r#1, %r#2 : i64, i64
  }

  // log2 of the APIC id block sharing the highest-level cache described by
  // deterministic cache leaf `leaf` (4 or 0x8000001D); -1 when the leaf
  // describes no cache.
  func.func private @llc_shift(%leaf: i32) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c14 = arith.constant 14 : i64
    %c31 = arith.constant 31 : i64
    %c4095 = arith.constant 4095 : i64
    %m1 = arith.constant -1 : i64
    %sub0 = arith.constant 0 : i32
    %one32 = arith.constant 1 : i32
    %max = arith.constant 16 : i32
    %true = arith.constant true
    %r:4 = scf.while (%s = %sub0, %lvl = %c0, %share = %c0, %more = %true) : (i32, i64, i64, i1) -> (i32, i64, i64, i1) {
      %inrange = arith.cmpi ult, %s, %max : i32
      %go = arith.andi %more, %inrange : i1
      scf.condition(%go) %s, %lvl, %share, %more : i32, i64, i64, i1
    } do {
    ^bb0(%s: i32, %lvl: i64, %share: i64, %more: i1):
      %a, %b, %c, %dd = native.cpuid %leaf, %s
      %a64 = arith.extui %a : i32 to i64
      %ty = arith.andi %a64, %c31 : i64
      %valid = arith.cmpi ne, %ty, %c0 : i64
      %l0 = arith.shrui %a64, %c5 : i64
      %l = arith.andi %l0, %c7 : i64
      %sh0 = arith.shrui %a64, %c14 : i64
      %sh1 = arith.andi %sh0, %c4095 : i64
      %sh = arith.addi %sh1, %c1 : i64
      %higher = arith.cmpi uge, %l, %lvl : i64
      %take = arith.andi %valid, %higher : i1
      %lvl1 = arith.select %take, %l, %lvl : i64
      %share1 = arith.select %take, %sh, %share : i64
      %s1 = arith.addi %s, %one32 : i32
      scf.yield %s1, %lvl1, %share1, %valid : i32, i64, i64, i1
    }
    %none = arith.cmpi eq, %r#2, %c0 : i64
    %res = scf.if %none -> (i64) {
      scf.yield %m1 : i64
    } else {
      %k = func.call @ceil_log2(%r#2) : (i64) -> i64
      scf.yield %k : i64
    }
    return %res : i64
  }

  // (smt, llc, package) APIC id shifts of this CPU.
  func.func private @detect_shifts() -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c26 = arith.constant 26 : i64
    %c63 = arith.constant 63 : i64
    %c255 = arith.constant 255 : i64
    %m1 = arith.constant -1 : i64
    %l0 = arith.constant 0 : i32
    %l1 = arith.constant 1 : i32
    %l4 = arith.constant 4 : i32
    %lb = arith.constant 11 : i32
    %l1f = arith.constant 31 : i32
    %ext = arith.constant -2147483648 : i32
    %amdc = arith.constant -2147483619 : i32
    %ma, %mb, %mc, %md = native.cpuid %l0, %l0
    %has1f = arith.cmpi uge, %ma, %l1f : i32
    %hasb = arith.cmpi uge, %ma, %lb : i32
    %has4 = arith.cmpi uge, %ma, %l4 : i32
    // A topology leaf is valid when subleaf 0 reports logical processors.
    %use1f = scf.if %has1f -> (i1) {
      %a, %b, %c, %d = native.cpuid %l1f, %l0
      %z = arith.constant 0 : i32
      %nz = arith.cmpi ne, %b, %z : i32
      scf.yield %nz : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %useb = scf.if %hasb -> (i1) {
      %a, %b, %c, %d = native.cpuid %lb, %l0
      %z = arith.constant 0 : i32
      %nz = arith.cmpi ne, %b, %z : i32
      scf.yield %nz : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %x2 = arith.ori %use1f, %useb : i1
    %leaf = arith.select %use1f, %l1f, %lb : i32
    %sp:2 = scf.if %x2 -> (i64, i64) {
      %s:2 = func.call @x2apic_shifts(%leaf) : (i32) -> (i64, i64)
      scf.yield %s#0, %s#1 : i64, i64
    } else {
      // Legacy: logical processors per package (CPUID.1 EBX[23:16]) and
      // cores per package (CPUID.4 EAX[31:26] + 1).
      %a, %b, %c, %d = native.cpuid %l1, %l0
      %b64 = arith.extui %b : i32 to i64
      %lg0 = arith.shrui %b64, %c16 : i64
      %lg1 = arith.andi %lg0, %c255 : i64
      %lg = arith.maxui %lg1, %c1 : i64
      %cores = scf.if %has4 -> (i64) {
        %a4, %b4, %c4, %d4 = native.cpuid %l4, %l0
        %a464 = arith.extui %a4 : i32 to i64
        %k0 = arith.shrui %a464, %c26 : i64
        %k1 = arith.andi %k0, %c63 : i64
        %k = arith.addi %k1, %c1 : i64
        scf.yield %k : i64
      } else {
        scf.yield %c1 : i64
      }
      %per = arith.divui %lg, %cores : i64
      %per1 = arith.maxui %per, %c1 : i64
      %smt = func.call @ceil_log2(%per1) : (i64) -> i64
      %pkg = func.call @ceil_log2(%lg) : (i64) -> i64
      scf.yield %smt, %pkg : i64, i64
    }
    %intel = scf.if %has4 -> (i64) {
      %s = func.call @llc_shift(%l4) : (i32) -> i64
      scf.yield %s : i64
    } else {
      scf.yield %m1 : i64
    }
    %xa, %xb, %xc, %xd = native.cpuid %ext, %l0
    %hasamd = arith.cmpi uge, %xa, %amdc : i32
    %noi = arith.cmpi eq, %intel, %m1 : i64
    %tryamd = arith.andi %noi, %hasamd : i1
    %llc0 = scf.if %tryamd -> (i64) {
      %s = func.call @llc_shift(%amdc) : (i32) -> i64
      scf.yield %s : i64
    } else {
      scf.yield %intel : i64
    }
    // No cache description: one LLC per package.  The LLC spans at least a
    // core and at most a package.
    %nollc = arith.cmpi eq, %llc0, %m1 : i64
    %llc1 = arith.select %nollc, %sp#1, %llc0 : i64
    %llc2 = arith.maxsi %llc1, %sp#0 : i64
    %llc = arith.minsi %llc2, %sp#1 : i64
    return %sp#0, %llc, %sp#1 : i64, i64, i64
  }

  func.func @topology_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %maxn = layout.constant @MAX_NODES
    %d = llvm.mlir.addressof @desc : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    layout.store %n, %d, @topo_desc::@n : i64, !llvm.ptr
    %s:3 = func.call @detect_shifts() : () -> (i64, i64, i64)
    layout.store %s#0, %d, @topo_desc::@smt_shift : i64, !llvm.ptr
    layout.store %s#1, %d, @topo_desc::@llc_shift : i64, !llvm.ptr
    layout.store %s#2, %d, @topo_desc::@pkg_shift : i64, !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a = llvm.call @cpu_apic_id(%i) : (i64) -> i64
      layout.store %a, %d, @topo_desc::@apic[%i] : i64, !llvm.ptr
      %np = work.percpu_ref_of %i, @percpu::@node
      %node = llvm.load %np : !llvm.ptr -> i64
      layout.store %node, %d, @topo_desc::@node[%i] : i64, !llvm.ptr
    }
    %sg = llvm.mlir.addressof @acpi_slit_count : !llvm.ptr
    %sn0 = llvm.load %sg : !llvm.ptr -> i64
    %sn = arith.minui %sn0, %maxn : i64
    layout.store %sn, %d, @topo_desc::@slit_nodes : i64, !llvm.ptr
    %dg = llvm.mlir.addressof @acpi_slit_dist : !llvm.ptr
    %cells = arith.muli %sn, %sn : i64
    scf.for %i = %c0 to %cells step %c1 : i64 {
      %vp = llvm.getelementptr %dg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %vp : !llvm.ptr -> i64
      layout.store %v, %d, @topo_desc::@slit[%i] : i64, !llvm.ptr
    }
    %og = llvm.mlir.addressof @order : !llvm.ptr
    func.call @topology_build(%d, %og) : (!llvm.ptr, !llvm.ptr) -> ()
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %ncpu = layout.constant @MAX_CPUS
    %others = arith.subi %n, %c1 : i64
    %masks = llvm.mlir.addressof @rank_zero : !llvm.ptr
    scf.for %me = %c0 to %n step %c1 : i64 {
      %row = arith.muli %me, %ncpu : i64
      %base = arith.muli %me, %c8 : i64
      scf.for %k = %c0 to %c6 step %c1 : i64 {
        %shift = arith.subi %c5, %k : i64
        %bit = arith.shli %c1, %shift : i64
        %mask = scf.for %rank = %c0 to %others step %c1 iter_args(%m = %c0) -> (i64) : i64 {
          %idx = arith.addi %row, %rank : i64
          %cpu = func.call @oget(%og, %idx) : (!llvm.ptr, i64) -> i64
          %b = arith.andi %rank, %bit : i64
          %zero = arith.cmpi eq, %b, %c0 : i64
          %flag = arith.extui %zero : i1 to i64
          %set = arith.shli %flag, %cpu : i64
          %m1 = arith.ori %m, %set : i64
          scf.yield %m1 : i64
        }
        %ix = arith.addi %base, %k : i64
        func.call @oset(%masks, %ix, %mask) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %rg = llvm.mlir.addressof @order_ready : !llvm.ptr
    llvm.store %c1, %rg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %c2 = arith.constant 2 : i64
    %smt = func.call @topology_shift(%c0) : (i64) -> i64
    %llc = func.call @topology_shift(%c1) : (i64) -> i64
    %pkg = func.call @topology_shift(%c2) : (i64) -> i64
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nodes = llvm.load %ng : !llvm.ptr -> i64
    %m0 = llvm.mlir.addressof @m_lvl : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%smt) : (i64) -> ()
    %m1 = llvm.mlir.addressof @m_llc : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%llc) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_pkg : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%pkg) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_nodes : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nodes) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  // i-th CPU `me` should search, or -1 past the end.  Before topology_init
  // the order is plain id order.
  func.func @steal_order(%me: i64, %i: i64) -> i64 {
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %others = arith.subi %n, %c1 : i64
    %past = arith.cmpi uge, %i, %others : i64
    %r = scf.if %past -> (i64) {
      scf.yield %neg : i64
    } else {
      %rg = llvm.mlir.addressof @order_ready : !llvm.ptr
      %ready = llvm.load %rg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %c0 = arith.constant 0 : i64
      %isready = arith.cmpi ne, %ready, %c0 : i64
      %v = scf.if %isready -> (i64) {
        %og = llvm.mlir.addressof @order : !llvm.ptr
        %ncpu = layout.constant @MAX_CPUS
        %row = arith.muli %me, %ncpu : i64
        %ix = arith.addi %row, %i : i64
        %x = func.call @oget(%og, %ix) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        // Skip self: ids below me map directly, the rest shift by one.
        %below = arith.cmpi ult, %i, %me : i64
        %i1 = arith.addi %i, %c1 : i64
        %x = arith.select %below, %i, %i1 : i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @steal_nearest(%me: i64, %candidates: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %one_less = arith.subi %candidates, %c1 : i64
    %others = arith.andi %candidates, %one_less : i64
    %multiple = arith.cmpi ne, %others, %c0 : i64
    %rg = llvm.mlir.addressof @order_ready : !llvm.ptr
    %state = llvm.load %rg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %ready = arith.cmpi ne, %state, %c0 : i64
    %ranked = arith.andi %multiple, %ready : i1
    %best = scf.if %ranked -> (i64) {
      %masks = llvm.mlir.addressof @rank_zero : !llvm.ptr
      %base = arith.muli %me, %c8 : i64
      %winner = scf.for %k = %c0 to %c6 step %c1 iter_args(%set = %candidates) -> (i64) : i64 {
        %ix = arith.addi %base, %k : i64
        %zero = func.call @oget(%masks, %ix) : (!llvm.ptr, i64) -> i64
        %low = arith.andi %set, %zero : i64
        %any = arith.cmpi ne, %low, %c0 : i64
        %next = arith.select %any, %low, %set : i64
        scf.yield %next : i64
      }
      scf.yield %winner : i64
    } else {
      scf.yield %candidates : i64
    }
    %cpu = math.cttz %best : i64
    return %cpu : i64
  }

  // Level of b seen from a (4, another node, before topology_init).
  func.func @topology_level(%a: i64, %b: i64) -> i64 {
    %rg = llvm.mlir.addressof @order_ready : !llvm.ptr
    %ready = llvm.load %rg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %isready = arith.cmpi ne, %ready, %c0 : i64
    %r = scf.if %isready -> (i64) {
      %d = llvm.mlir.addressof @desc : !llvm.ptr
      %l = func.call @level_in(%d, %a, %b) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %l : i64
    } else {
      scf.yield %c4 : i64
    }
    return %r : i64
  }

  func.func @topology_shift(%level: i64) -> i64 {
    %d = llvm.mlir.addressof @desc : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %smt = layout.load %d, @topo_desc::@smt_shift : !llvm.ptr -> i64
    %llc = layout.load %d, @topo_desc::@llc_shift : !llvm.ptr -> i64
    %pkg = layout.load %d, @topo_desc::@pkg_shift : !llvm.ptr -> i64
    %is0 = arith.cmpi eq, %level, %c0 : i64
    %is1 = arith.cmpi eq, %level, %c1 : i64
    %v1 = arith.select %is1, %llc, %pkg : i64
    %v = arith.select %is0, %smt, %v1 : i64
    return %v : i64
  }
}
