// VT-d DMA remapping (io/vtd_pt.mlir): page tables, domains, root and
// context entries and the software translation walk.
//
// DMA remapping (Ch. 3, structure formats Ch. 9): translation is enabled
// with an empty root table, so every requester is blocked until a domain is
// attached to it.  Domains are created per IOMMU group by io/dma.mlir
// (vtd_domain_new); each has its own domain id (from the unit's CAP.ND
// range, DID 0 reserved), its own page tables and, in scalable mode, its
// own PASID directory and table.  Attaching a requester id writes its
// context entry (§9.3 legacy: SLPTPTR | P, AW, DID; §9.4 scalable: PASID
// directory pointer, RID_PASID 0) and invalidates the device's
// context-cache entry and the domain's IOTLB.  Second-stage tables in
// legacy mode (RTADDR.TTM = 00) with the smallest page-table depth in
// CAP.SAGAW covering 39 bits and every RMRR (3 levels/39 bits, 4/48,
// 5/57; CAP.SLLPS gives the superpage sizes).  A unit that supports only
// first-stage translation (ECAP.SMTS = 1, SSTS = 0, FSTS = 1) runs in
// scalable mode (TTM = 01): scalable root and context entries (§9.2, §9.4),
// a PASID directory entry and PASID-table entry 0 per domain (§9.5, §9.6:
// PGTT first-stage, the domain's DID, FSPM 4- or 5-level) and IA-32e
// first-stage tables (§9.7: P|R/W|U/S|A, D on leaves; 1 GiB leaves when
// CAP.FS1GP).  The IOVA space of a domain is [4 KiB, 2^width) with width =
// 12 + 9 x levels (second-stage: at most CAP.MGAW + 1); vtd_resv lists the
// ranges no IOVA may use: the interrupt address range 0xFEE00000 -
// 0xFEEFFFFF (§3.14: requests there are interrupts, never translated) and
// every RMRR.  An RMRR is identity-mapped read/write in the domain of each
// requester its scope names (§8.4).
//
// Mappings (§9.8 second-stage, §9.7 first-stage entries): vtd_map writes
// leaves for [iova, iova + len) -> [pa, pa + len) with the largest page
// (1 GiB, 2 MiB, 4 KiB) that the unit supports and that both addresses'
// alignment and the remaining length allow; intermediate tables are
// installed with compare-and-exchange, so mappings of disjoint ranges (the
// IOVA allocator guarantees disjointness) proceed without a lock.  Second-
// stage leaves carry R (device reads) and W (device writes) as requested;
// first-stage leaves are always readable.  vtd_unmap clears the leaves of a
// range; a superpage must be unmapped whole (-EINVAL otherwise).  Page
// tables stay allocated until the domain is freed.  Both walk once per run
// of leaves sharing a table (one walk for a 2 MiB window of 4 KiB leaves)
// and write the run's entries in a loop.  When ECAP.C is 0 the hardware
// does not snoop, so every new table is written back with CLFLUSH (+ a
// fence) and a run's entries once per 64-byte line (8 entries per line).  With CAP.CM (caching mode: not-present
// entries may be cached) a map is followed by an invalidation of the range;
// with CAP.RWBF the write buffer is flushed before an invalidation (§6.8).
// Mapping and unmapping cost O(levels x runs + leaves); a run covers up to
// 512 leaves.
//
// API (errors are negative errno values; requester ids are
// bus << 8 | device << 3 | function):
//
//   vtd_domain_new(rid, out) -> 0 | -ENODEV | -ENOSPC (no domain id) |
//       -ENOMEM   *out = a fresh domain on rid's unit, RMRRs naming rid
//       mapped 1:1
//   vtd_domain_free(dom) -> 0 | -EBUSY (requester ids still attached)
//   vtd_domain_tables() -> page-table pages held by all domains
//   vtd_domain_attach(dom, rid) -> 0 | -EBUSY (rid attached or changing) |
//       -EINVAL (rid on another unit) | -ENOMEM | invalidation error
//   vtd_domain_detach(dom, rid) -> 0 | -ENOENT (rid not attached to dom) |
//       invalidation error
//       Concurrency (no global lock): requester id -> domain is a table of
//       256 bus pages of 256 words (@rid_dir, O(1) lookup); an attach or
//       detach claims rid's word by CAS (RID_ATTACHING / RID_DETACHING),
//       writes the context entry under its unit's ctx_lock (with the
//       domain-id bitmap the only state under it), runs the context-cache
//       and IOTLB invalidations with no lock held and interrupts enabled,
//       and publishes the result with a release store, so attaches of
//       different devices (parallel probes, io/device.mlir) overlap their
//       invalidation round trips (and interrupts stay enabled meanwhile).
//       Measured (test_vtd_attach_parallel, case iommu, QEMU intel-iommu,
//       4 vCPUs pinned to host CPUs 16-19 with SCHED_RR, 4 idle
//       pci-testdev functions, 64 attach+detach pairs each): one task
//       65753 ns per pair, one task per CPU 61721 ns per pair aggregate
//       (1.07x): QEMU processes queued invalidations under its global
//       lock, so the emulated unit serialises them; the guest no longer
//       does, which a unit that runs invalidations concurrently turns
//       into the parallel gain.  One rid contended by 4 tasks: 16927 ns
//       per attempt (a lost race is one failed CAS).
//   vtd_domain_width(dom) -> IOVA bits   vtd_domain_superpages(dom) ->
//       bit 0 2 MiB, bit 1 1 GiB leaves supported   vtd_domain_id(dom)
//   vtd_resv(i, out) -> 0 | -ENOENT   reserved IOVA range i as
//       out[0..1] = {start, end}: 0 the interrupt range, 1.. the RMRRs
//   vtd_map(dom, iova, pa, len, prot) -> 0 | -EINVAL | -EEXIST | -ENOMEM
//       prot bit 0 device reads, bit 1 device writes; 4 KiB aligned
//   vtd_unmap(dom, iova, len) -> 0 | -EINVAL | -ENOENT
//   vtd_flush(dom, iova, len) -> 0|err   IOTLB invalidation of the range
//       (len 0: the whole domain)
//   vtd_rid_domain(rid) -> the domain attached to rid | null
//   vtd_translate(rid, iova) -> address | -ENODEV | -ENOENT (no context)
//       | -EFAULT (not mapped)   software walk of rid's tables
//
// Records (layout/vtd.mlir): @vtd_unit per DRHD unit, @vtd_domain per
// domain.
module {
  llvm.mlir.global external @vtd_scopes() : !llvm.array<320 x i64>
  llvm.mlir.global external @vtd_nscopes() : i64
  llvm.mlir.global external @vtd_rmrr() : !llvm.array<32 x i64>
  llvm.mlir.global external @vtd_nrmrr() : i64
  llvm.mlir.global external @vtd_dom_tables() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  func.func private @vtd_mget(i64) -> i64
  func.func private @vtd_mset(i64, i64)
  func.func private @vtd_gget(!llvm.ptr, i64) -> i64
  func.func private @vtd_gset(!llvm.ptr, i64, i64)
  func.func private @vtd_unit_at(i64) -> !llvm.ptr
  func.func private @vtd_pt_new() -> i64
  func.func private @vtd_dom_pt_new() -> i64
  func.func private @vtd_dom_pt_free(i64)
  func.func private @vtd_cache_flush(!llvm.ptr, i64, i64)
  func.func private @vtd_scalable(!llvm.ptr) -> i1
  func.func private @vtd_wbflush(!llvm.ptr) -> i64
  func.func private @vtd_inv_ctx(!llvm.ptr, i64, i64) -> i64
  func.func private @vtd_inv_tlb(!llvm.ptr, i1, i64) -> i64
  func.func private @vtd_inv_psi(!llvm.ptr, i64, i64, i64) -> i64
  func.func private @vtd_inv_domain(!llvm.ptr) -> i64
  func.func private @vtd_owner(i64) -> i64

  // Requester id -> attached domain: a directory of 256 bus pages, each
  // 256 words indexed by devfn, created on a bus's first attach (CAS
  // publication).  A word is 0 (none), d (attached), d | RID_ATTACHING or
  // d | RID_DETACHING (an attach or detach of d in progress: claimed by
  // CAS, published by a release store once its invalidations completed).
  llvm.mlir.global internal @rid_dir(dense<0> : tensor<256xi64>) {alignment = 64 : i64} : !llvm.array<256 x i64>

  //===-- page tables (§9.7, §9.8) --------------------------------------===//

  func.func private @aget(%a: i64) -> i64 {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %v = llvm.load %p atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @aset(%a: i64, %v: i64) {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    llvm.store %v, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // Index shift of page-table level l: 12 + 9 (l - 1).
  func.func private @lshift(%l: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %lm1 = arith.subi %l, %c1 : i64
    %s9 = arith.muli %lm1, %c9 : i64
    %r = arith.addi %s9, %c12 : i64
    return %r : i64
  }

  // Address of va's entry in table t at level l.
  func.func private @slot(%t: i64, %l: i64, %va: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c511 = arith.constant 511 : i64
    %sh = func.call @lshift(%l) : (i64) -> i64
    %ix0 = arith.shrui %va, %sh : i64
    %ix = arith.andi %ix0, %c511 : i64
    %off = arith.muli %ix, %c8 : i64
    %ea = arith.addi %t, %off : i64
    return %ea : i64
  }

  // Entry bits: tables (second-stage R|W, first-stage P|R/W|U/S|A) and
  // leaves (second-stage prot & 3; first-stage P|U/S|A|D, + R/W when the
  // device writes).
  func.func private @tbl_bits(%fl: i1) -> i64 {
    %sl = arith.constant 3 : i64
    %f = arith.constant 39 : i64
    %r = arith.select %fl, %f, %sl : i64
    return %r : i64
  }
  func.func private @leaf_bits(%fl: i1, %prot: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %base = arith.constant 101 : i64
    %w = arith.andi %prot, %c2 : i64
    %f = arith.ori %base, %w : i64
    %s = arith.andi %prot, %c3 : i64
    %r = arith.select %fl, %f, %s : i64
    return %r : i64
  }

  func.func private @dom_fl(%d: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %f = layout.load %d, @vtd_domain::@first_stage : !llvm.ptr -> i64
    %r = arith.cmpi ne, %f, %c0 : i64
    return %r : i1
  }

  // One more page-table walk on u (vtd_unit_info key 8).
  func.func private @count_walk(%u: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %p = layout.addr %u, @vtd_unit::@walks : !llvm.ptr
    %o = llvm.atomicrmw add %p, %c1 monotonic : !llvm.ptr, i64
    return
  }

  // Writes back the n consecutive entries at ea (one batch of leaves) when
  // the unit does not snoop: one CLFLUSH per 64-byte line they span.  The
  // lines are counted (vtd_unit_info key 9) whether or not ECAP.C asks for
  // the write-back.
  func.func private @flush_leaves(%u: !llvm.ptr, %ea: i64, %n: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %bytes = arith.shli %n, %c3 : i64
    func.call @vtd_cache_flush(%u, %ea, %bytes) : (!llvm.ptr, i64, i64) -> ()
    %end = arith.addi %ea, %bytes : i64
    %last = arith.subi %end, %c1 : i64
    %l1 = arith.shrui %last, %c6 : i64
    %l0 = arith.shrui %ea, %c6 : i64
    %d = arith.subi %l1, %l0 : i64
    %lines = arith.addi %d, %c1 : i64
    %p = layout.addr %u, @vtd_unit::@leaf_lines : !llvm.ptr
    %o = llvm.atomicrmw add %p, %lines monotonic : !llvm.ptr, i64
    return
  }

  // Walks domain d's tables from the root down to the table of level lvl
  // (1 4 KiB, 2 2 MiB, 3 1 GiB) that holds va's entry, creating missing
  // intermediate tables (compare-and-exchange; a table that lost the race
  // is freed).  (table, 0), or (0, -EEXIST) when a superpage leaf above lvl
  // covers va, or (0, -ENOMEM).
  func.func private @walk_to(%d: !llvm.ptr, %va: i64, %lvl: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %c4096 = arith.constant 4096 : i64
    %amask = arith.constant 4503599627366400 : i64
    %enomem = arith.constant -12 : i64
    %eexist = arith.constant -17 : i64
    %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
    func.call @count_walk(%u) : (!llvm.ptr) -> ()
    %root = layout.load %d, @vtd_domain::@root : !llvm.ptr -> i64
    %levels = layout.load %d, @vtd_domain::@levels : !llvm.ptr -> i64
    %fl = func.call @dom_fl(%d) : (!llvm.ptr) -> i1
    %tb = func.call @tbl_bits(%fl) : (i1) -> i64
    %w:3 = scf.while (%l = %levels, %t = %root, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %above = arith.cmpi ugt, %l, %lvl : i64
      %clean = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %above, %clean : i1
      scf.condition(%go) %l, %t, %err : i64, i64, i64
    } do {
    ^bb0(%l2: i64, %t2: i64, %e2: i64):
      %ea = func.call @slot(%t2, %l2, %va) : (i64, i64, i64) -> i64
      %e0 = func.call @aget(%ea) : (i64) -> i64
      %empty = arith.cmpi eq, %e0, %c0 : i64
      %e:2 = scf.if %empty -> (i64, i64) {
        %n = func.call @vtd_dom_pt_new() : () -> i64
        %fail = arith.cmpi eq, %n, %c0 : i64
        %x:2 = scf.if %fail -> (i64, i64) {
          scf.yield %c0, %enomem : i64, i64
        } else {
          func.call @vtd_cache_flush(%u, %n, %c4096) : (!llvm.ptr, i64, i64) -> ()
          %v = arith.ori %n, %tb : i64
          %p = llvm.inttoptr %ea : i64 to !llvm.ptr
          %cx = llvm.cmpxchg %p, %c0, %v acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
          %won = llvm.extractvalue %cx[1] : !llvm.struct<(i64, i1)>
          %cur = llvm.extractvalue %cx[0] : !llvm.struct<(i64, i1)>
          %got = scf.if %won -> (i64) {
            func.call @vtd_cache_flush(%u, %ea, %c8) : (!llvm.ptr, i64, i64) -> ()
            scf.yield %v : i64
          } else {
            func.call @vtd_dom_pt_free(%n) : (i64) -> ()
            scf.yield %cur : i64
          }
          scf.yield %got, %c0 : i64, i64
        }
        scf.yield %x#0, %x#1 : i64, i64
      } else {
        scf.yield %e0, %c0 : i64, i64
      }
      %ps = arith.andi %e#0, %c128 : i64
      %big = arith.cmpi ne, %ps, %c0 : i64
      %ok = arith.cmpi eq, %e#1, %c0 : i64
      %clash = arith.andi %big, %ok : i1
      %er = arith.select %clash, %eexist, %e#1 : i64
      %next = arith.andi %e#0, %amask : i64
      %l3 = arith.subi %l2, %c1 : i64
      scf.yield %l3, %next, %er : i64, i64, i64
    }
    %clean = arith.cmpi eq, %w#2, %c0 : i64
    %t = arith.select %clean, %w#1, %c0 : i64
    return %t, %w#2 : i64, i64
  }

  // Leaf level for va -> p with rem bytes left: the largest page (3 1 GiB,
  // 2 2 MiB, 1 4 KiB) the domain supports (sp: bit 0 2 MiB, bit 1 1 GiB)
  // that both addresses' alignment and rem allow.
  func.func private @leaf_level(%sp: i64, %va: i64, %p: i64, %rem: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %g1 = arith.constant 1073741824 : i64
    %m1g = arith.constant 1073741823 : i64
    %m2 = arith.constant 2097152 : i64
    %m2m = arith.constant 2097151 : i64
    %s2 = arith.andi %sp, %c1 : i64
    %s1 = arith.andi %sp, %c2 : i64
    %h2 = arith.cmpi ne, %s2, %c0 : i64
    %h1 = arith.cmpi ne, %s1, %c0 : i64
    %al = arith.ori %va, %p : i64
    %a1 = arith.andi %al, %m1g : i64
    %a2 = arith.andi %al, %m2m : i64
    %al1 = arith.cmpi eq, %a1, %c0 : i64
    %al2 = arith.cmpi eq, %a2, %c0 : i64
    %f1 = arith.cmpi uge, %rem, %g1 : i64
    %f2 = arith.cmpi uge, %rem, %m2 : i64
    %k1a = arith.andi %al1, %f1 : i1
    %k1 = arith.andi %k1a, %h1 : i1
    %k2a = arith.andi %al2, %f2 : i1
    %k2 = arith.andi %k2a, %h2 : i1
    %l2 = arith.select %k2, %c2, %c1 : i64
    %l0 = arith.select %k1, %c3, %l2 : i64
    return %l0 : i64
  }

  // Writes leaves va -> p, va + size -> p + size, ... of level lvl into
  // table t (which holds va's entry) while the range continues at that
  // level: entries left in t, at least one page of rem left and, after the
  // first, leaf_level still choosing lvl.  Returns (leaves written,
  // status): 0, 1 when the next entry holds a table (map it a level
  // lower), or -EEXIST.  The written entries are written back as one batch.
  func.func private @leaf_batch(%d: !llvm.ptr, %t: i64, %lvl: i64, %va: i64, %p: i64, %rem: i64, %prot: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %c511 = arith.constant 511 : i64
    %c512 = arith.constant 512 : i64
    %eexist = arith.constant -17 : i64
    %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
    %sp = layout.load %d, @vtd_domain::@superpages : !llvm.ptr -> i64
    %fl = func.call @dom_fl(%d) : (!llvm.ptr) -> i1
    %lb = func.call @leaf_bits(%fl, %prot) : (i1, i64) -> i64
    %sup = arith.cmpi ugt, %lvl, %c1 : i64
    %psb = arith.select %sup, %c128, %c0 : i64
    %bits = arith.ori %lb, %psb : i64
    %sh = func.call @lshift(%lvl) : (i64) -> i64
    %size = arith.shli %c1, %sh : i64
    %ix0 = arith.shrui %va, %sh : i64
    %idx0 = arith.andi %ix0, %c511 : i64
    %ea0 = func.call @slot(%t, %lvl, %va) : (i64, i64, i64) -> i64
    %w:2 = scf.while (%n = %c0, %st = %c0) : (i64, i64) -> (i64, i64) {
      %o = arith.muli %n, %size : i64
      %vai = arith.addi %va, %o : i64
      %pi = arith.addi %p, %o : i64
      %remi = arith.subi %rem, %o : i64
      %first = arith.cmpi eq, %n, %c0 : i64
      %ix = arith.addi %idx0, %n : i64
      %inr = arith.cmpi ult, %ix, %c512 : i64
      %page = arith.cmpi uge, %remi, %size : i64
      %lv = func.call @leaf_level(%sp, %vai, %pi, %remi) : (i64, i64, i64, i64) -> i64
      %same = arith.cmpi eq, %lv, %lvl : i64
      %k0 = arith.andi %inr, %page : i1
      %k1 = arith.andi %k0, %same : i1
      %more = arith.ori %first, %k1 : i1
      %ok = arith.cmpi eq, %st, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %n, %st : i64, i64
    } do {
    ^bb0(%n2: i64, %s2: i64):
      %o = arith.muli %n2, %size : i64
      %pi = arith.addi %p, %o : i64
      %c3 = arith.constant 3 : i64
      %eoff = arith.shli %n2, %c3 : i64
      %ea = arith.addi %ea0, %eoff : i64
      %e = func.call @aget(%ea) : (i64) -> i64
      %empty = arith.cmpi eq, %e, %c0 : i64
      %r:2 = scf.if %empty -> (i64, i64) {
        %v = arith.ori %pi, %bits : i64
        func.call @aset(%ea, %v) : (i64, i64) -> ()
        %n3 = arith.addi %n2, %c1 : i64
        scf.yield %n3, %c0 : i64, i64
      } else {
        %pse = arith.andi %e, %c128 : i64
        %leaf = arith.cmpi ne, %pse, %c0 : i64
        %bottom = arith.cmpi eq, %lvl, %c1 : i64
        %isleaf = arith.ori %leaf, %bottom : i1
        %x = arith.select %isleaf, %eexist, %c1 : i64
        scf.yield %n2, %x : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    %any = arith.cmpi ne, %w#0, %c0 : i64
    scf.if %any {
      func.call @flush_leaves(%u, %ea0, %w#0) : (!llvm.ptr, i64, i64) -> ()
    }
    return %w#0, %w#1 : i64, i64
  }

  // [iova, iova + len) is 4 KiB aligned, non-empty and inside d's IOVA
  // space; pa (or iova again) is aligned too.
  func.func private @range_ok(%d: !llvm.ptr, %iova: i64, %pa: i64, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4095 = arith.constant 4095 : i64
    %w = layout.load %d, @vtd_domain::@width : !llvm.ptr -> i64
    %top = arith.shli %c1, %w : i64
    %a0 = arith.ori %iova, %pa : i64
    %a1 = arith.ori %a0, %len : i64
    %mis = arith.andi %a1, %c4095 : i64
    %al = arith.cmpi eq, %mis, %c0 : i64
    %nz = arith.cmpi ne, %len, %c0 : i64
    %below = arith.cmpi ult, %iova, %top : i64
    %room = arith.subi %top, %iova : i64
    %fits = arith.cmpi ule, %len, %room : i64
    %k0 = arith.andi %al, %nz : i1
    %k1 = arith.andi %k0, %below : i1
    %r = arith.andi %k1, %fits : i1
    return %r : i1
  }

  func.func @vtd_map(%d: !llvm.ptr, %iova: i64, %pa: i64, %len: i64, %prot: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %einval = arith.constant -22 : i64
    %rng = func.call @range_ok(%d, %iova, %pa, %len) : (!llvm.ptr, i64, i64, i64) -> i1
    %pr = arith.andi %prot, %c3 : i64
    %hasp = arith.cmpi ne, %pr, %c0 : i64
    %valid = arith.andi %rng, %hasp : i1
    %r = scf.if %valid -> (i64) {
      %sp = layout.load %d, @vtd_domain::@superpages : !llvm.ptr -> i64
      // One walk per run of leaves sharing a table (a 2 MiB window of
      // 4 KiB leaves, a 1 GiB window of 2 MiB leaves): the run's entries
      // are written in a loop and written back once.  `cap` lowers the
      // level after a run stopped at an entry holding a table.
      %w:3 = scf.while (%off = %c0, %err = %c0, %cap = %c3) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi ult, %off, %len : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %clean : i1
        scf.condition(%go) %off, %err, %cap : i64, i64, i64
      } do {
      ^bb0(%o: i64, %e: i64, %cp: i64):
        %va = arith.addi %iova, %o : i64
        %p = arith.addi %pa, %o : i64
        %rem = arith.subi %len, %o : i64
        %lc = func.call @leaf_level(%sp, %va, %p, %rem) : (i64, i64, i64, i64) -> i64
        %l0 = arith.minui %lc, %cp : i64
        %t, %werr = func.call @walk_to(%d, %va, %l0) : (!llvm.ptr, i64, i64) -> (i64, i64)
        %walked = arith.cmpi eq, %werr, %c0 : i64
        %nx:3 = scf.if %walked -> (i64, i64, i64) {
          %n, %st = func.call @leaf_batch(%d, %t, %l0, %va, %p, %rem, %prot) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> (i64, i64)
          %sh = func.call @lshift(%l0) : (i64) -> i64
          %bytes = arith.shli %n, %sh : i64
          %o2 = arith.addi %o, %bytes : i64
          %table = arith.cmpi eq, %st, %c1 : i64
          %none = arith.cmpi eq, %n, %c0 : i64
          %lower = arith.andi %table, %none : i1
          %lm = arith.subi %l0, %c1 : i64
          %cap2 = arith.select %lower, %lm, %c3 : i64
          %er = arith.select %table, %c0, %st : i64
          scf.yield %o2, %er, %cap2 : i64, i64, i64
        } else {
          scf.yield %o, %werr, %cp : i64, i64, i64
        }
        scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
      }
      %failed = arith.cmpi ne, %w#1, %c0 : i64
      %res = scf.if %failed -> (i64) {
        // Undo the part already mapped; the first error is reported.
        %some = arith.cmpi ne, %w#0, %c0 : i64
        scf.if %some {
          %un = func.call @vtd_unmap(%d, %iova, %w#0) : (!llvm.ptr, i64, i64) -> i64
        }
        scf.yield %w#1 : i64
      } else {
        %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
        %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
        %cmb = arith.andi %cap, %c128 : i64
        %cm = arith.cmpi ne, %cmb, %c0 : i64
        %x = scf.if %cm -> (i64) {
          %f = func.call @vtd_flush(%d, %iova, %len) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %f : i64
        } else {
          %f = func.call @vtd_wbflush(%u) : (!llvm.ptr) -> i64
          scf.yield %f : i64
        }
        scf.yield %x : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Walks from the root to the leaf entry covering va: (level, table
  // holding it, 0) or (0, 0, -ENOENT) when nothing maps va.
  func.func private @walk_leaf(%d: !llvm.ptr, %va: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %amask = arith.constant 4503599627366400 : i64
    %pending = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
    func.call @count_walk(%u) : (!llvm.ptr) -> ()
    %root = layout.load %d, @vtd_domain::@root : !llvm.ptr -> i64
    %levels = layout.load %d, @vtd_domain::@levels : !llvm.ptr -> i64
    %k:3 = scf.while (%l = %levels, %t = %root, %res = %pending) : (i64, i64, i64) -> (i64, i64, i64) {
      %wait = arith.cmpi eq, %res, %pending : i64
      scf.condition(%wait) %l, %t, %res : i64, i64, i64
    } do {
    ^bb0(%l2: i64, %t2: i64, %r2: i64):
      %ea = func.call @slot(%t2, %l2, %va) : (i64, i64, i64) -> i64
      %ent = func.call @aget(%ea) : (i64) -> i64
      %absent = arith.cmpi eq, %ent, %c0 : i64
      %psb = arith.andi %ent, %c128 : i64
      %ps = arith.cmpi ne, %psb, %c0 : i64
      %bottom = arith.cmpi eq, %l2, %c1 : i64
      %leaf = arith.ori %ps, %bottom : i1
      %next = arith.andi %ent, %amask : i64
      %l3 = arith.subi %l2, %c1 : i64
      %nl = arith.select %leaf, %l2, %l3 : i64
      %nt = arith.select %leaf, %t2, %next : i64
      %done = arith.select %leaf, %c0, %pending : i64
      %res = arith.select %absent, %enoent, %done : i64
      scf.yield %nl, %nt, %res : i64, i64, i64
    }
    %ok = arith.cmpi eq, %k#2, %c0 : i64
    %l = arith.select %ok, %k#0, %c0 : i64
    %t = arith.select %ok, %k#1, %c0 : i64
    return %l, %t, %k#2 : i64, i64, i64
  }

  // One walk per run of leaves sharing a table: the run's entries are
  // cleared in a loop and written back once.  A superpage must be unmapped
  // whole (-EINVAL), an unmapped page is -ENOENT.
  func.func @vtd_unmap(%d: !llvm.ptr, %iova: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c128 = arith.constant 128 : i64
    %c511 = arith.constant 511 : i64
    %c512 = arith.constant 512 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %rng = func.call @range_ok(%d, %iova, %iova, %len) : (!llvm.ptr, i64, i64, i64) -> i1
    %r = scf.if %rng -> (i64) {
      %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
      %w:2 = scf.while (%off = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %off, %len : i64
        %clean = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %clean : i1
        scf.condition(%go) %off, %err : i64, i64
      } do {
      ^bb0(%o: i64, %e: i64):
        %va = arith.addi %iova, %o : i64
        %rem = arith.subi %len, %o : i64
        %l, %t, %we = func.call @walk_leaf(%d, %va) : (!llvm.ptr, i64) -> (i64, i64, i64)
        %found = arith.cmpi eq, %we, %c0 : i64
        %nx:2 = scf.if %found -> (i64, i64) {
          %sh = func.call @lshift(%l) : (i64) -> i64
          %size = arith.shli %c1, %sh : i64
          %ix0 = arith.shrui %va, %sh : i64
          %idx0 = arith.andi %ix0, %c511 : i64
          %ea0 = func.call @slot(%t, %l, %va) : (i64, i64, i64) -> i64
          // Clears leaf after leaf while each lies wholly in the range;
          // stops at the table's end, an entry that is absent or a table
          // (the next walk handles it) or a partial superpage (-EINVAL
          // when it is the first).
          %b:2 = scf.while (%n = %c0, %st = %c0) : (i64, i64) -> (i64, i64) {
            %o2 = arith.muli %n, %size : i64
            %remi = arith.subi %rem, %o2 : i64
            %ix = arith.addi %idx0, %n : i64
            %inr = arith.cmpi ult, %ix, %c512 : i64
            %left = arith.cmpi ne, %remi, %c0 : i64
            %ok = arith.cmpi eq, %st, %c0 : i64
            %k0 = arith.andi %inr, %left : i1
            %go = arith.andi %k0, %ok : i1
            scf.condition(%go) %n, %st : i64, i64
          } do {
          ^bb0(%n2: i64, %s2: i64):
            %o2 = arith.muli %n2, %size : i64
            %vai = arith.addi %va, %o2 : i64
            %remi = arith.subi %rem, %o2 : i64
            %eoff = arith.shli %n2, %c3 : i64
            %ea = arith.addi %ea0, %eoff : i64
            %ent = func.call @aget(%ea) : (i64) -> i64
            %present = arith.cmpi ne, %ent, %c0 : i64
            %psb = arith.andi %ent, %c128 : i64
            %ps = arith.cmpi ne, %psb, %c0 : i64
            %bottom = arith.cmpi eq, %l, %c1 : i64
            %isleaf0 = arith.ori %ps, %bottom : i1
            %isleaf = arith.andi %present, %isleaf0 : i1
            %sm = arith.subi %size, %c1 : i64
            %mis = arith.andi %vai, %sm : i64
            %al = arith.cmpi eq, %mis, %c0 : i64
            %whole = arith.cmpi uge, %remi, %size : i64
            %fits = arith.andi %al, %whole : i1
            %clear = arith.andi %isleaf, %fits : i1
            %res:2 = scf.if %clear -> (i64, i64) {
              func.call @aset(%ea, %c0) : (i64, i64) -> ()
              %n3 = arith.addi %n2, %c1 : i64
              scf.yield %n3, %c0 : i64, i64
            } else {
              // A partial superpage fails; anything else ends the run.
              %partial = arith.andi %isleaf, %present : i1
              %stop = arith.select %partial, %einval, %c1 : i64
              scf.yield %n2, %stop : i64, i64
            }
            scf.yield %res#0, %res#1 : i64, i64
          }
          %any = arith.cmpi ne, %b#0, %c0 : i64
          scf.if %any {
            func.call @flush_leaves(%u, %ea0, %b#0) : (!llvm.ptr, i64, i64) -> ()
          }
          %bytes = arith.muli %b#0, %size : i64
          %o3 = arith.addi %o, %bytes : i64
          %bad = arith.cmpi eq, %b#1, %einval : i64
          %none = arith.cmpi eq, %b#0, %c0 : i64
          %fail = arith.andi %bad, %none : i1
          %er = arith.select %fail, %einval, %c0 : i64
          scf.yield %o3, %er : i64, i64
        } else {
          scf.yield %o, %we : i64, i64
        }
        scf.yield %nx#0, %nx#1 : i64, i64
      }
      scf.yield %w#1 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // IOTLB invalidation of [iova, iova + len) in domain d, after the
  // write-buffer flush CAP.RWBF asks for.  The whole domain (len 0, or a
  // range page-selective invalidation cannot express) goes through
  // vtd_inv_domain, which coalesces concurrent callers (io/vtd_inv.mlir).
  func.func @vtd_flush(%d: !llvm.ptr, %iova: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c39 = arith.constant 39 : i64
    %c48 = arith.constant 48 : i64
    %c63 = arith.constant 63 : i64
    %false = arith.constant false
    %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
    %did = layout.load %d, @vtd_domain::@did : !llvm.ptr -> i64
    %all = arith.cmpi eq, %len, %c0 : i64
    %r = scf.if %all -> (i64) {
      %t = func.call @vtd_inv_domain(%d) : (!llvm.ptr) -> i64
      scf.yield %t : i64
    } else {
      %first = arith.shrui %iova, %c12 : i64
      %e0 = arith.addi %iova, %len : i64
      %e1 = arith.subi %e0, %c1 : i64
      %last = arith.shrui %e1, %c12 : i64
      // The smallest k with first >> k == last >> k: the bit length of
      // first ^ last (math.ctlz of 0 is 64, so k = 0 for one page).
      %x = arith.xori %first, %last : i64
      %lz = math.ctlz %x : i64
      %c64 = arith.constant 64 : i64
      %am = arith.subi %c64, %lz : i64
      %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
      %p0 = arith.shrui %cap, %c39 : i64
      %psi = arith.andi %p0, %c1 : i64
      %hpsi = arith.cmpi ne, %psi, %c0 : i64
      %m0 = arith.shrui %cap, %c48 : i64
      %mamv = arith.andi %m0, %c63 : i64
      %small = arith.cmpi ule, %am, %mamv : i64
      %sel = arith.andi %hpsi, %small : i1
      %y = scf.if %sel -> (i64) {
        %wb = func.call @vtd_wbflush(%u) : (!llvm.ptr) -> i64
        %wok = arith.cmpi eq, %wb, %c0 : i64
        %z = scf.if %wok -> (i64) {
          %blk = arith.shrui %first, %am : i64
          %sh = arith.addi %am, %c12 : i64
          %addr = arith.shli %blk, %sh : i64
          %t = func.call @vtd_inv_psi(%u, %did, %addr, %am) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %t : i64
        } else {
          scf.yield %wb : i64
        }
        scf.yield %z : i64
      } else {
        %t = func.call @vtd_inv_domain(%d) : (!llvm.ptr) -> i64
        scf.yield %t : i64
      }
      scf.yield %y : i64
    }
    return %r : i64
  }

  // Walks `levels` levels of tables from root for iova (first-stage when
  // fl): the address it maps to and the size of the leaf, or -EFAULT.
  func.func private @walk(%root: i64, %levels: i64, %iova: i64, %fl: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c9 = arith.constant 9 : i64
    %c12 = arith.constant 12 : i64
    %c128 = arith.constant 128 : i64
    %m1 = arith.constant -1 : i64
    %amask = arith.constant 4503599627366400 : i64
    %efault = arith.constant -14 : i64
    %lw = arith.muli %levels, %c9 : i64
    %width = arith.addi %lw, %c12 : i64
    %over = arith.shrui %iova, %width : i64
    %inr = arith.cmpi eq, %over, %c0 : i64
    %r:2 = scf.if %inr -> (i64, i64) {
      %w:4 = scf.while (%lvl = %levels, %t = %root, %res = %m1, %sz = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
        %pending = arith.cmpi eq, %res, %m1 : i64
        scf.condition(%pending) %lvl, %t, %res, %sz : i64, i64, i64, i64
      } do {
      ^bb0(%l: i64, %tt: i64, %rs: i64, %s0: i64):
        %ea = func.call @slot(%tt, %l, %iova) : (i64, i64, i64) -> i64
        %e = func.call @aget(%ea) : (i64) -> i64
        %pm = arith.select %fl, %c1, %c3 : i64
        %pb = arith.andi %e, %pm : i64
        %present = arith.cmpi ne, %pb, %c0 : i64
        %psb = arith.andi %e, %c128 : i64
        %ps = arith.cmpi ne, %psb, %c0 : i64
        %bottom = arith.cmpi eq, %l, %c1 : i64
        %leaf = arith.ori %bottom, %ps : i1
        %sh = func.call @lshift(%l) : (i64) -> i64
        %size = arith.shli %c1, %sh : i64
        %lowm = arith.subi %size, %c1 : i64
        %low = arith.andi %iova, %lowm : i64
        %hm = arith.xori %lowm, %m1 : i64
        %fr0 = arith.andi %e, %amask : i64
        %frame = arith.andi %fr0, %hm : i64
        %pa = arith.ori %frame, %low : i64
        %found = arith.select %leaf, %pa, %m1 : i64
        %nr = arith.select %present, %found, %efault : i64
        %next = arith.andi %e, %amask : i64
        %lm1 = arith.subi %l, %c1 : i64
        scf.yield %lm1, %next, %nr, %size : i64, i64, i64, i64
      }
      scf.yield %w#2, %w#3 : i64, i64
    } else {
      scf.yield %efault, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Frees table t of level l and every table below it.
  func.func private @free_tables(%t: i64, %l: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c128 = arith.constant 128 : i64
    %c512 = arith.constant 512 : i64
    %amask = arith.constant 4503599627366400 : i64
    %deeper = arith.cmpi ugt, %l, %c1 : i64
    scf.if %deeper {
      %l1 = arith.subi %l, %c1 : i64
      scf.for %i = %c0 to %c512 step %c1 : i64 {
        %o = arith.muli %i, %c8 : i64
        %a = arith.addi %t, %o : i64
        %e = func.call @vtd_mget(%a) : (i64) -> i64
        %nz = arith.cmpi ne, %e, %c0 : i64
        %ps = arith.andi %e, %c128 : i64
        %tbl0 = arith.cmpi eq, %ps, %c0 : i64
        %tbl = arith.andi %nz, %tbl0 : i1
        scf.if %tbl {
          %n = arith.andi %e, %amask : i64
          func.call @free_tables(%n, %l1) : (i64, i64) -> ()
        }
      }
    }
    func.call @vtd_dom_pt_free(%t) : (i64) -> ()
    return
  }

  //===-- domains -------------------------------------------------------===//

  // Domain ids of unit u (the unit's ctx_lock held): bitmap at u+256, ids 1 .. limit-1
  // with limit = min(2^(4 + 2 CAP.ND), 1024).
  func.func private @did_alloc(%u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %c1024 = arith.constant 1024 : i64
    %m1 = arith.constant -1 : i64
    %enospc = arith.constant -28 : i64
    %nd = layout.load %u, @vtd_unit::@ndid : !llvm.ptr -> i64
    %lim = arith.minui %nd, %c1024 : i64
    %found = scf.for %id = %c1 to %lim step %c1 iter_args(%acc = %m1) -> (i64) : i64 {
      %free = arith.cmpi slt, %acc, %c1 : i64
      %x = scf.if %free -> (i64) {
        %w = arith.shrui %id, %c6 : i64
        %word = layout.load %u, @vtd_unit::@did_map[%w] : !llvm.ptr -> i64
        %b = arith.andi %id, %c63 : i64
        %bit = arith.shli %c1, %b : i64
        %used0 = arith.andi %word, %bit : i64
        %avail = arith.cmpi eq, %used0, %c0 : i64
        %y = scf.if %avail -> (i64) {
          %nw = arith.ori %word, %bit : i64
          layout.store %nw, %u, @vtd_unit::@did_map[%w] : i64, !llvm.ptr
          scf.yield %id : i64
        } else {
          scf.yield %acc : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %x : i64
    }
    %none = arith.cmpi slt, %found, %c1 : i64
    %r = arith.select %none, %enospc, %found : i64
    return %r : i64
  }

  func.func private @did_free(%u: !llvm.ptr, %id: i64) {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c63 = arith.constant 63 : i64
    %m1 = arith.constant -1 : i64
    %w = arith.shrui %id, %c6 : i64
    %word = layout.load %u, @vtd_unit::@did_map[%w] : !llvm.ptr -> i64
    %b = arith.andi %id, %c63 : i64
    %bit = arith.shli %c1, %b : i64
    %nb = arith.xori %bit, %m1 : i64
    %nw = arith.andi %word, %nb : i64
    layout.store %nw, %u, @vtd_unit::@did_map[%w] : i64, !llvm.ptr
    return
  }

  // True when RMRR k's device scope names rid (an endpoint, or a bridge
  // whose hierarchy holds it).
  func.func private @rmrr_covers(%k: i64, %rid: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %tag = arith.subi %m1, %k : i64
    %bus = arith.shrui %rid, %c8 : i64
    %g = llvm.mlir.addressof @vtd_scopes : !llvm.ptr
    %gn = llvm.mlir.addressof @vtd_nscopes : !llvm.ptr
    %ns = llvm.load %gn : !llvm.ptr -> i64
    %f = arith.constant false
    %r = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %f) -> (i1) : i64 {
      %b0 = arith.muli %i, %c5 : i64
      %ui = func.call @vtd_gget(%g, %b0) : (!llvm.ptr, i64) -> i64
      %b1 = arith.addi %b0, %c1 : i64
      %ty = func.call @vtd_gget(%g, %b1) : (!llvm.ptr, i64) -> i64
      %b2 = arith.addi %b0, %c2 : i64
      %sr = func.call @vtd_gget(%g, %b2) : (!llvm.ptr, i64) -> i64
      %b3 = arith.addi %b0, %c3 : i64
      %sec = func.call @vtd_gget(%g, %b3) : (!llvm.ptr, i64) -> i64
      %b4 = arith.addi %b0, %c4 : i64
      %sub = func.call @vtd_gget(%g, %b4) : (!llvm.ptr, i64) -> i64
      %mine = arith.cmpi eq, %ui, %tag : i64
      %same = arith.cmpi eq, %sr, %rid : i64
      %isbr = arith.cmpi eq, %ty, %c2 : i64
      %ge = arith.cmpi uge, %bus, %sec : i64
      %le = arith.cmpi ule, %bus, %sub : i64
      %nz = arith.cmpi ne, %sec, %c0 : i64
      %in0 = arith.andi %ge, %le : i1
      %in1 = arith.andi %in0, %nz : i1
      %below = arith.andi %isbr, %in1 : i1
      %hit0 = arith.ori %same, %below : i1
      %hit = arith.andi %hit0, %mine : i1
      %acc1 = arith.ori %acc, %hit : i1
      scf.yield %acc1 : i1
    }
    return %r : i1
  }

  // Highest end address of the RMRRs (0 without any).
  func.func @vtd_rmrr_top() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %gr = llvm.mlir.addressof @vtd_rmrr : !llvm.ptr
    %grn = llvm.mlir.addressof @vtd_nrmrr : !llvm.ptr
    %nr = llvm.load %grn : !llvm.ptr -> i64
    %t = scf.for %j = %c0 to %nr step %c1 iter_args(%top = %c0) -> (i64) : i64 {
      %k = arith.muli %j, %c2 : i64
      %k1 = arith.addi %k, %c1 : i64
      %end = func.call @vtd_gget(%gr, %k1) : (!llvm.ptr, i64) -> i64
      %hi = arith.maxui %top, %end : i64
      scf.yield %hi : i64
    }
    return %t : i64
  }

  func.func @vtd_resv(%i: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enoent = arith.constant -2 : i64
    %grn = llvm.mlir.addressof @vtd_nrmrr : !llvm.ptr
    %nr = llvm.load %grn : !llvm.ptr -> i64
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %first = arith.cmpi eq, %i, %c0 : i64
    %k = arith.subi %i, %c1 : i64
    %isr = arith.cmpi ult, %k, %nr : i64
    %r = scf.if %first -> (i64) {
      %lo = arith.constant 4276092928 : i64
      %hi = arith.constant 4277141504 : i64
      llvm.store %lo, %out : i64, !llvm.ptr
      llvm.store %hi, %o1 : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      %rr = scf.if %isr -> (i64) {
        %gr = llvm.mlir.addressof @vtd_rmrr : !llvm.ptr
        %k2 = arith.muli %k, %c2 : i64
        %b = func.call @vtd_gget(%gr, %k2) : (!llvm.ptr, i64) -> i64
        %k3 = arith.addi %k2, %c1 : i64
        %e = func.call @vtd_gget(%gr, %k3) : (!llvm.ptr, i64) -> i64
        llvm.store %b, %out : i64, !llvm.ptr
        llvm.store %e, %o1 : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %enoent : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  func.func @vtd_domain_width(%d: !llvm.ptr) -> i64 {
    %v = layout.load %d, @vtd_domain::@width : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @vtd_domain_superpages(%d: !llvm.ptr) -> i64 {
    %v = layout.load %d, @vtd_domain::@superpages : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @vtd_domain_id(%d: !llvm.ptr) -> i64 {
    %v = layout.load %d, @vtd_domain::@did : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @vtd_domain_tables() -> i64 {
    %g = llvm.mlir.addressof @vtd_dom_tables : !llvm.ptr
    %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @vtd_domain_free(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ebusy = arith.constant -16 : i64
    %false = arith.constant false
    %refs = layout.load %d, @vtd_domain::@rids : !llvm.ptr -> i64
    %busy = arith.cmpi ne, %refs, %c0 : i64
    %r = scf.if %busy -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
      %did = layout.load %d, @vtd_domain::@did : !llvm.ptr -> i64
      // Cached translations of the domain id go before its tables do.
      %inv = func.call @vtd_inv_tlb(%u, %false, %did) : (!llvm.ptr, i1, i64) -> i64
      %ok = arith.cmpi eq, %inv, %c0 : i64
      scf.if %ok {
        %root = layout.load %d, @vtd_domain::@root : !llvm.ptr -> i64
        %levels = layout.load %d, @vtd_domain::@levels : !llvm.ptr -> i64
        %hasroot = arith.cmpi ne, %root, %c0 : i64
        scf.if %hasroot {
          func.call @free_tables(%root, %levels) : (i64, i64) -> ()
        }
        %dir = layout.load %d, @vtd_domain::@pasid_dir : !llvm.ptr -> i64
        %tbl = layout.load %d, @vtd_domain::@pasid_table : !llvm.ptr -> i64
        func.call @vtd_dom_pt_free(%dir) : (i64) -> ()
        func.call @vtd_dom_pt_free(%tbl) : (i64) -> ()
        %l = layout.addr %u, @vtd_unit::@ctx_lock : !llvm.ptr
        %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
        func.call @did_free(%u, %did) : (!llvm.ptr, i64) -> ()
        func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
        llvm.call @free(%d) : (!llvm.ptr) -> ()
      }
      scf.yield %inv : i64
    }
    return %r : i64
  }

  // A domain on rid's unit: domain id, empty root table, the PASID
  // directory and table in scalable mode, RMRRs naming rid mapped 1:1.
  func.func @vtd_domain_new(%rid: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c23 = arith.constant 23 : i64
    %c34 = arith.constant 34 : i64
    %c35 = arith.constant 35 : i64
    %c48 = arith.constant 48 : i64
    %c56 = arith.constant 56 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %idx = func.call @vtd_owner(%rid) : (i64) -> i64
    %has = arith.cmpi sge, %idx, %c0 : i64
    %r = scf.if %has -> (i64) {
      %u = func.call @vtd_unit_at(%idx) : (i64) -> !llvm.ptr
      %dsz = layout.size @vtd_domain
      %d = llvm.call @alloc_zeroed(%dsz) : (i64) -> !llvm.ptr
      %di = llvm.ptrtoint %d : !llvm.ptr to i64
      %got = arith.cmpi ne, %di, %c0 : i64
      %rr = scf.if %got -> (i64) {
        %l = layout.addr %u, @vtd_unit::@ctx_lock : !llvm.ptr
        %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
        %did = func.call @did_alloc(%u) : (!llvm.ptr) -> i64
        func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
        %idok = arith.cmpi sgt, %did, %c0 : i64
        %r2 = scf.if %idok -> (i64) {
          layout.store %u, %d, @vtd_domain::@unit : !llvm.ptr, !llvm.ptr
          layout.store %did, %d, @vtd_domain::@did : i64, !llvm.ptr
          %levels = layout.load %u, @vtd_unit::@levels : !llvm.ptr -> i64
          layout.store %levels, %d, @vtd_domain::@levels : i64, !llvm.ptr
          %width = layout.load %u, @vtd_unit::@width : !llvm.ptr -> i64
          layout.store %width, %d, @vtd_domain::@width : i64, !llvm.ptr
          %fl1 = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
          %fli = arith.extui %fl1 : i1 to i64
          layout.store %fli, %d, @vtd_domain::@first_stage : i64, !llvm.ptr
          %cap = layout.load %u, @vtd_unit::@cap : !llvm.ptr -> i64
          %s34 = arith.shrui %cap, %c34 : i64
          %sl2m = arith.andi %s34, %c1 : i64
          %s35 = arith.shrui %cap, %c35 : i64
          %sl1g = arith.andi %s35, %c1 : i64
          %s56 = arith.shrui %cap, %c56 : i64
          %fs1g = arith.andi %s56, %c1 : i64
          %b2m = arith.select %fl1, %c1, %sl2m : i64
          %g1 = arith.select %fl1, %fs1g, %sl1g : i64
          %b1g = arith.shli %g1, %c1 : i64
          %sp = arith.ori %b2m, %b1g : i64
          layout.store %sp, %d, @vtd_domain::@superpages : i64, !llvm.ptr
          %root = func.call @vtd_dom_pt_new() : () -> i64
          layout.store %root, %d, @vtd_domain::@root : i64, !llvm.ptr
          %rok = arith.cmpi ne, %root, %c0 : i64
          %e1 = scf.if %rok -> (i64) {
            func.call @vtd_cache_flush(%u, %root, %c4096) : (!llvm.ptr, i64, i64) -> ()
            %x = scf.if %fl1 -> (i64) {
              %dir = func.call @vtd_dom_pt_new() : () -> i64
              %tbl = func.call @vtd_dom_pt_new() : () -> i64
              layout.store %dir, %d, @vtd_domain::@pasid_dir : i64, !llvm.ptr
              layout.store %tbl, %d, @vtd_domain::@pasid_table : i64, !llvm.ptr
              %d0 = arith.cmpi ne, %dir, %c0 : i64
              %t0 = arith.cmpi ne, %tbl, %c0 : i64
              %both = arith.andi %d0, %t0 : i1
              %y = scf.if %both -> (i64) {
                // PASID table entry 0: P, AW, PGTT 001 (first-stage) | DID,
                // PWSNP = ECAP.SMPWC | FSPTPTR, FSPM (0 4-level, 1 5-level)
                %ecap = layout.load %u, @vtd_unit::@ecap : !llvm.ptr -> i64
                %lm2 = arith.subi %levels, %c2 : i64
                %aw = arith.shli %lm2, %c2 : i64
                %pg = arith.constant 64 : i64
                %q00 = arith.ori %c1, %aw : i64
                %q0 = arith.ori %q00, %pg : i64
                %s48 = arith.shrui %ecap, %c48 : i64
                %pw = arith.andi %s48, %c1 : i64
                %pws = arith.shli %pw, %c23 : i64
                %q1 = arith.ori %did, %pws : i64
                %lm4 = arith.subi %levels, %c4 : i64
                %fspm = arith.shli %lm4, %c2 : i64
                %q2 = arith.ori %root, %fspm : i64
                %t8 = arith.addi %tbl, %c8 : i64
                %t16 = arith.addi %tbl, %c16 : i64
                func.call @vtd_mset(%t8, %q1) : (i64, i64) -> ()
                func.call @vtd_mset(%t16, %q2) : (i64, i64) -> ()
                func.call @vtd_mset(%tbl, %q0) : (i64, i64) -> ()
                %de = arith.ori %tbl, %c1 : i64
                func.call @vtd_mset(%dir, %de) : (i64, i64) -> ()
                func.call @vtd_cache_flush(%u, %tbl, %c4096) : (!llvm.ptr, i64, i64) -> ()
                func.call @vtd_cache_flush(%u, %dir, %c4096) : (!llvm.ptr, i64, i64) -> ()
                scf.yield %c0 : i64
              } else {
                scf.yield %enomem : i64
              }
              scf.yield %y : i64
            } else {
              scf.yield %c0 : i64
            }
            scf.yield %x : i64
          } else {
            scf.yield %enomem : i64
          }
          // RMRRs naming rid, 1:1 read/write.
          %grn = llvm.mlir.addressof @vtd_nrmrr : !llvm.ptr
          %nr = llvm.load %grn : !llvm.ptr -> i64
          %gr = llvm.mlir.addressof @vtd_rmrr : !llvm.ptr
          %e2 = scf.for %k = %c0 to %nr step %c1 iter_args(%err = %e1) -> (i64) : i64 {
            %clean = arith.cmpi eq, %err, %c0 : i64
            %cov = func.call @rmrr_covers(%k, %rid) : (i64, i64) -> i1
            %doit = arith.andi %clean, %cov : i1
            %y = scf.if %doit -> (i64) {
              %k2 = arith.muli %k, %c2 : i64
              %b = func.call @vtd_gget(%gr, %k2) : (!llvm.ptr, i64) -> i64
              %k3 = arith.addi %k2, %c1 : i64
              %e = func.call @vtd_gget(%gr, %k3) : (!llvm.ptr, i64) -> i64
              %len = arith.subi %e, %b : i64
              %m = func.call @vtd_map(%d, %b, %b, %len, %c3) : (!llvm.ptr, i64, i64, i64, i64) -> i64
              scf.yield %m : i64
            } else {
              scf.yield %err : i64
            }
            scf.yield %y : i64
          }
          %ok = arith.cmpi eq, %e2, %c0 : i64
          scf.if %ok {
            llvm.store %d, %out : !llvm.ptr, !llvm.ptr
          } else {
            %fr = func.call @vtd_domain_free(%d) : (!llvm.ptr) -> i64
          }
          scf.yield %e2 : i64
        } else {
          llvm.call @free(%d) : (!llvm.ptr) -> ()
          scf.yield %did : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %idx : i64
    }
    return %r : i64
  }

  // Address of rid's word in the requester-id table (@rid_dir), creating
  // its bus page when `create` (a racing creator frees its copy); null when
  // there is none (or no memory for it).  O(1).
  func.func private @rid_slot(%rid: i64, %create: i1) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %page_bytes = arith.constant 2048 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b0 = arith.shrui %rid, %c8 : i64
    %bus = arith.andi %b0, %c255 : i64
    %devfn = arith.andi %rid, %c255 : i64
    %g = llvm.mlir.addressof @rid_dir : !llvm.ptr
    %bp = llvm.getelementptr %g[0, %bus] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<256 x i64>
    %pg = llvm.load %bp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %pg, %null : !llvm.ptr
    %make = arith.andi %none, %create : i1
    %page = scf.if %make -> (!llvm.ptr) {
      %n = llvm.call @alloc_zeroed(%page_bytes) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %n, %null : !llvm.ptr
      %p = scf.if %got -> (!llvm.ptr) {
        %pair = llvm.cmpxchg %bp, %null, %n acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
        %old = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
        %w = scf.if %won -> (!llvm.ptr) {
          scf.yield %n : !llvm.ptr
        } else {
          llvm.call @free(%n) : (!llvm.ptr) -> ()
          scf.yield %old : !llvm.ptr
        }
        scf.yield %w : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %pg : !llvm.ptr
    }
    %absent = llvm.icmp "eq" %page, %null : !llvm.ptr
    %e = llvm.getelementptr %page[%devfn] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %r = arith.select %absent, %null, %e : !llvm.ptr
    return %r : !llvm.ptr
  }

  // Context entry of rid in unit u pointing at domain d (or cleared when d
  // is null), written under the unit's ctx_lock (the context table of a
  // bus may be created by two attaches at once), then -- outside the lock
  // -- the device's context-cache entry and the IOTLB entries of domain id
  // `did` invalidated: the queued invalidations poll the device for up to
  // 1 s, so no lock and no interrupt mask is held across them (Linux
  // qi_submit_sync runs outside device_domain_lock likewise).  The caller
  // owns rid's table word (RID_ATTACHING / RID_DETACHING), so no other
  // attach or detach of rid runs meanwhile.
  func.func private @ctx_set(%u: !llvm.ptr, %rid: i64, %d: !llvm.ptr, %did: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %on = llvm.icmp "ne" %d, %null : !llvm.ptr
    %l = layout.addr %u, @vtd_unit::@ctx_lock : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
    %ce = func.call @ctx_entry(%u, %rid, %on) : (!llvm.ptr, i64, i1) -> i64
    %none = arith.cmpi eq, %ce, %c0 : i64
    scf.if %none {
    } else {
      func.call @ctx_write(%u, %ce, %d) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    }
    func.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
    %r = scf.if %none -> (i64) {
      %e = arith.select %on, %enomem, %c0 : i64
      scf.yield %e : i64
    } else {
      %a = func.call @vtd_inv_ctx(%u, %rid, %did) : (!llvm.ptr, i64, i64) -> i64
      %aok = arith.cmpi eq, %a, %c0 : i64
      %b = scf.if %aok -> (i64) {
        %t = func.call @vtd_inv_tlb(%u, %false, %did) : (!llvm.ptr, i1, i64) -> i64
        scf.yield %t : i64
      } else {
        scf.yield %a : i64
      }
      scf.yield %b : i64
    }
    return %r : i64
  }

  // Attached-requester counts of d and of its unit, by delta.
  func.func private @rid_count(%d: !llvm.ptr, %u: !llvm.ptr, %delta: i64) {
    %dp = layout.addr %d, @vtd_domain::@rids : !llvm.ptr
    %o1 = llvm.atomicrmw add %dp, %delta acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %up = layout.addr %u, @vtd_unit::@rids : !llvm.ptr
    %o2 = llvm.atomicrmw add %up, %delta acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // Attach: claim rid's word 0 -> d | RID_ATTACHING by CAS (-EBUSY when
  // rid is attached or changing), write the context entry and invalidate
  // (ctx_set), then publish d with a release store (or 0 when ctx_set
  // failed).  Attaches and detaches of different requester ids run in
  // parallel; only the context-entry write is under the unit's lock.
  func.func @vtd_domain_attach(%d: !llvm.ptr, %rid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
    %idx = func.call @vtd_owner(%rid) : (i64) -> i64
    %mine = layout.load %u, @vtd_unit::@index : !llvm.ptr -> i64
    %same = arith.cmpi eq, %idx, %mine : i64
    %r = scf.if %same -> (i64) {
      %slot = func.call @rid_slot(%rid, %true) : (i64, i1) -> !llvm.ptr
      %noslot = llvm.icmp "eq" %slot, %null : !llvm.ptr
      %x = scf.if %noslot -> (i64) {
        scf.yield %enomem : i64
      } else {
        %di = llvm.ptrtoint %d : !llvm.ptr to i64
        %att = layout.constant @RID_ATTACHING
        %claim = arith.ori %di, %att : i64
        %pair = llvm.cmpxchg %slot, %c0, %claim acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        %y = scf.if %won -> (i64) {
          %did = layout.load %d, @vtd_domain::@did : !llvm.ptr -> i64
          %s = func.call @ctx_set(%u, %rid, %d, %did) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %ok = arith.cmpi eq, %s, %c0 : i64
          scf.if %ok {
            func.call @rid_count(%d, %u, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          %pub = arith.select %ok, %di, %c0 : i64
          llvm.store %pub, %slot atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          scf.yield %s : i64
        } else {
          scf.yield %ebusy : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      %bad = arith.cmpi slt, %idx, %c0 : i64
      %e = arith.select %bad, %idx, %einval : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // Detach: claim rid's word d -> d | RID_DETACHING by CAS (-ENOENT when
  // rid is not attached to d or is changing), clear the context entry and
  // invalidate (ctx_set), then release the word (0).
  func.func @vtd_domain_detach(%d: !llvm.ptr, %rid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %u = layout.load %d, @vtd_domain::@unit : !llvm.ptr -> !llvm.ptr
    %slot = func.call @rid_slot(%rid, %false) : (i64, i1) -> !llvm.ptr
    %noslot = llvm.icmp "eq" %slot, %null : !llvm.ptr
    %r = scf.if %noslot -> (i64) {
      scf.yield %enoent : i64
    } else {
      %di = llvm.ptrtoint %d : !llvm.ptr to i64
      %det = layout.constant @RID_DETACHING
      %claim = arith.ori %di, %det : i64
      %pair = llvm.cmpxchg %slot, %di, %claim acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      %y = scf.if %won -> (i64) {
        %did = layout.load %d, @vtd_domain::@did : !llvm.ptr -> i64
        %s = func.call @ctx_set(%u, %rid, %null, %did) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        func.call @rid_count(%d, %u, %m1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        llvm.store %c0, %slot atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        scf.yield %s : i64
      } else {
        scf.yield %enoent : i64
      }
      scf.yield %y : i64
    }
    return %r : i64
  }

  //===-- root and context entries (§9.1-§9.4) ---------------------------===//

  // Address of rid's context entry in unit u (16 B legacy, 32 B scalable),
  // creating the context table when `create`; 0 when there is none.
  func.func private @ctx_entry(%u: !llvm.ptr, %rid: i64, %create: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %c255 = arith.constant 255 : i64
    %c4096 = arith.constant 4096 : i64
    %amask = arith.constant 4503599627366400 : i64
    %root = layout.load %u, @vtd_unit::@root : !llvm.ptr -> i64
    %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
    %b0 = arith.shrui %rid, %c8 : i64
    %bus = arith.andi %b0, %c255 : i64
    %devfn = arith.andi %rid, %c255 : i64
    %upper = arith.cmpi uge, %devfn, %c128 : i64
    %hs = arith.andi %sm, %upper : i1
    %half = arith.select %hs, %c8, %c0 : i64
    %ro = arith.muli %bus, %c16 : i64
    %re0 = arith.addi %root, %ro : i64
    %re = arith.addi %re0, %half : i64
    %e = func.call @vtd_mget(%re) : (i64) -> i64
    %p = arith.andi %e, %c1 : i64
    %present = arith.cmpi ne, %p, %c0 : i64
    %t = scf.if %present -> (i64) {
      %x = arith.andi %e, %amask : i64
      scf.yield %x : i64
    } else {
      %y = scf.if %create -> (i64) {
        %n = func.call @vtd_pt_new() : () -> i64
        %got = arith.cmpi ne, %n, %c0 : i64
        scf.if %got {
          func.call @vtd_cache_flush(%u, %n, %c4096) : (!llvm.ptr, i64, i64) -> ()
          %v = arith.ori %n, %c1 : i64
          func.call @vtd_mset(%re, %v) : (i64, i64) -> ()
          func.call @vtd_cache_flush(%u, %re, %c8) : (!llvm.ptr, i64, i64) -> ()
        }
        scf.yield %n : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %y : i64
    }
    %lo = arith.andi %devfn, %c127 : i64
    %sidx = arith.muli %lo, %c32 : i64
    %lidx = arith.muli %devfn, %c16 : i64
    %idx = arith.select %sm, %sidx, %lidx : i64
    %ea = arith.addi %t, %idx : i64
    %none = arith.cmpi eq, %t, %c0 : i64
    %r = arith.select %none, %c0, %ea : i64
    return %r : i64
  }

  // Context entry ce of unit u pointing at domain d, or cleared when d is
  // null.  Legacy: SLPTPTR | P, AW | DID << 8 (TT 00).  Scalable: PDTP | P
  // (PDTS 0: 128 PASID directory entries), RID_PASID 0.
  func.func private @ctx_write(%u: !llvm.ptr, %ce: i64, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.icmp "ne" %d, %null : !llvm.ptr
    %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
    %ce8 = arith.addi %ce, %c8 : i64
    func.call @vtd_mset(%ce, %c0) : (i64, i64) -> ()
    scf.if %sm {
      %ce16 = arith.addi %ce, %c16 : i64
      %ce24 = arith.addi %ce, %c24 : i64
      func.call @vtd_mset(%ce8, %c0) : (i64, i64) -> ()
      func.call @vtd_mset(%ce16, %c0) : (i64, i64) -> ()
      func.call @vtd_mset(%ce24, %c0) : (i64, i64) -> ()
      scf.if %present {
        %dir = layout.load %d, @vtd_domain::@pasid_dir : !llvm.ptr -> i64
        %q0 = arith.ori %dir, %c1 : i64
        func.call @vtd_mset(%ce, %q0) : (i64, i64) -> ()
      }
    } else {
      scf.if %present {
        %levels = layout.load %d, @vtd_domain::@levels : !llvm.ptr -> i64
        %aw = arith.subi %levels, %c2 : i64
        %did = layout.load %d, @vtd_domain::@did : !llvm.ptr -> i64
        %dd = arith.shli %did, %c8 : i64
        %hi = arith.ori %aw, %dd : i64
        func.call @vtd_mset(%ce8, %hi) : (i64, i64) -> ()
        %root = layout.load %d, @vtd_domain::@root : !llvm.ptr -> i64
        %lo = arith.ori %root, %c1 : i64
        func.call @vtd_mset(%ce, %lo) : (i64, i64) -> ()
      } else {
        func.call @vtd_mset(%ce8, %c0) : (i64, i64) -> ()
      }
    }
    %len = arith.select %sm, %c32, %c16 : i64
    func.call @vtd_cache_flush(%u, %ce, %len) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Domain attached to rid (null when none, or while an attach of rid is
  // in progress; during a detach still the old domain): one acquire load,
  // no lock.
  func.func @vtd_rid_domain(%rid: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %slot = func.call @rid_slot(%rid, %false) : (i64, i1) -> !llvm.ptr
    %noslot = llvm.icmp "eq" %slot, %null : !llvm.ptr
    %r = scf.if %noslot -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %v = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %att = layout.constant @RID_ATTACHING
      %ab = arith.andi %v, %att : i64
      %attaching = arith.cmpi ne, %ab, %c0 : i64
      %m4 = arith.constant -4 : i64
      %dv = arith.andi %v, %m4 : i64
      %dv1 = arith.select %attaching, %c0, %dv : i64
      %d = llvm.inttoptr %dv1 : i64 to !llvm.ptr
      scf.yield %d : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Hardware view of rid: context entry, PASID tables in scalable mode,
  // then the page tables; (address, leaf size) or (-ENOENT / -EFAULT, 0).
  func.func private @ctx_walk(%rid: i64, %iova: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %false = arith.constant false
    %true = arith.constant true
    %amask = arith.constant 4503599627366400 : i64
    %enoent = arith.constant -2 : i64
    %idx = func.call @vtd_owner(%rid) : (i64) -> i64
    %has = arith.cmpi sge, %idx, %c0 : i64
    %r:2 = scf.if %has -> (i64, i64) {
      %u = func.call @vtd_unit_at(%idx) : (i64) -> !llvm.ptr
      %ce = func.call @ctx_entry(%u, %rid, %false) : (!llvm.ptr, i64, i1) -> i64
      %nz = arith.cmpi ne, %ce, %c0 : i64
      %q0 = scf.if %nz -> (i64) {
        %v = func.call @vtd_mget(%ce) : (i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %p0 = arith.andi %q0, %c1 : i64
      %present = arith.cmpi ne, %p0, %c0 : i64
      %x:2 = scf.if %present -> (i64, i64) {
        %sm = func.call @vtd_scalable(%u) : (!llvm.ptr) -> i1
        %y:2 = scf.if %sm -> (i64, i64) {
          %dir = arith.andi %q0, %amask : i64
          %de = func.call @vtd_mget(%dir) : (i64) -> i64
          %dp0 = arith.andi %de, %c1 : i64
          %dp = arith.cmpi ne, %dp0, %c0 : i64
          %z:2 = scf.if %dp -> (i64, i64) {
            %tbl = arith.andi %de, %amask : i64
            %pe = func.call @vtd_mget(%tbl) : (i64) -> i64
            %pp0 = arith.andi %pe, %c1 : i64
            %pp = arith.cmpi ne, %pp0, %c0 : i64
            %t16 = arith.addi %tbl, %c16 : i64
            %q2 = func.call @vtd_mget(%t16) : (i64) -> i64
            %root = arith.andi %q2, %amask : i64
            %fs0 = arith.shrui %q2, %c2 : i64
            %fspm = arith.andi %fs0, %c3 : i64
            %levels = arith.addi %fspm, %c4 : i64
            %wk:2 = scf.if %pp -> (i64, i64) {
              %a, %s = func.call @walk(%root, %levels, %iova, %true) : (i64, i64, i64, i1) -> (i64, i64)
              scf.yield %a, %s : i64, i64
            } else {
              scf.yield %enoent, %c0 : i64, i64
            }
            scf.yield %wk#0, %wk#1 : i64, i64
          } else {
            scf.yield %enoent, %c0 : i64, i64
          }
          scf.yield %z#0, %z#1 : i64, i64
        } else {
          %root = arith.andi %q0, %amask : i64
          %ce8 = arith.addi %ce, %c8 : i64
          %hi = func.call @vtd_mget(%ce8) : (i64) -> i64
          %aw = arith.andi %hi, %c7 : i64
          %levels = arith.addi %aw, %c2 : i64
          %a, %s = func.call @walk(%root, %levels, %iova, %false) : (i64, i64, i64, i1) -> (i64, i64)
          scf.yield %a, %s : i64, i64
        }
        scf.yield %y#0, %y#1 : i64, i64
      } else {
        scf.yield %enoent, %c0 : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      scf.yield %idx, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  func.func @vtd_translate(%rid: i64, %iova: i64) -> i64 {
    %a, %s = func.call @ctx_walk(%rid, %iova) : (i64, i64) -> (i64, i64)
    return %a : i64
  }

  func.func @vtd_page_size(%rid: i64, %iova: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %a, %s = func.call @ctx_walk(%rid, %iova) : (i64, i64) -> (i64, i64)
    %bad = arith.cmpi slt, %a, %c0 : i64
    %r = arith.select %bad, %a, %s : i64
    return %r : i64
  }
}
