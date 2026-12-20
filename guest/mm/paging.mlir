// Kernel page tables (spec 7.1): an identity map (physical == virtual) of
// RAM and devices, plus the kernel-stack and meshing-pool regions above it.
//
// Meshing-pool region.  [MESH_BASE, +MESH_PAGES pages) (guest/layout/
// mesh.mlir) is mapped through page tables in .bss (@mesh_pt), linked into
// the directory at paging_init like the kernel-stack region; mm/mesh.mlir
// owns the PTEs (paging_mesh_pte) and shoots TLBs down after changing
// them (mm/tlb.mlir).
//
// Identity map.  paging_init() replaces the boot stub's 4 GiB map with one
// built from the PVH memory map (x86-64 4-level paging, Intel SDM vol. 3A
// 4.5).  A 2 MiB frame that one RAM range covers entirely is one
// write-back 2 MiB page; a frame RAM covers only in part gets a page table
// whose RAM pages are write-back 4 KiB pages; nothing outside RAM is mapped
// write-back.  Below 4 GiB every non-RAM page (PCI hole, ECAM, IOAPIC,
// LAPIC, firmware) is mapped uncached (PCD|PWT), with 2 MiB pages where the
// frame holds no RAM; above 4 GiB only RAM is mapped.  Cost: O(frames x
// memmap entries), O(512 x entries) more per partly-RAM frame.
// paging_map() identity-maps device or hot-added ranges later (64-bit
// BARs, persistent memory, virtio-mem, GPU windows) with a memory type
// (spec 3.3; MEMTYPE_WB / WC / UC / WT, layout/x86.mlir): the type's
// IA32_PAT index (Linux layout, programmed by core/cpu.mlir) becomes the
// leaf's PWT / PCD bits, so WB is none, WC is PWT, UC is PCD|PWT as at
// boot; WT needs the PAT bit and is mapped with 4 KiB pages only (2 MiB
// leaves never carry PAT).  2 MiB pages where a whole frame is requested
// and has no page table, 4 KiB pages otherwise (a 2 MiB page is split
// into a table carrying the same attributes first); pages already mapped
// are rewritten with the new type and invalidated here, and when a
// present translation changed every other CPU's TLB is flushed too
// (tlb_shootdown, after pt_lock is dropped), so no CPU keeps the old
// memory type.  Table pages come from a fixed pool in .bss; exhausting it
// panics.
// paging_unmap() removes such a range again when its device goes away
// (persistent memory, virtio-mem): a 2 MiB leaf the range covers whole is
// cleared, one it covers in part split first, 4 KiB entries cleared, then
// every CPU's TLB is flushed (tlb_shootdown, mm/tlb.mlir); boot RAM is
// never unmapped.  O(pages) entries plus one shootdown; emptied tables stay
// linked (the pool never frees) and serve the range's next paging_map.
// paging_translate(va) walks the tables: the physical address, or -1.
//
// Kernel stacks.  [KSTACK_BASE, +KSTACK_SLOTS x KSTACK_SLOT_PAGES pages)
// (guest/layout/kstack.mlir) is mapped through page tables in .bss (@ks_pt,
// one PTE per page of the region, linked into the directory at
// paging_init).  kstack_alloc(size <= KSTACK_MAX) takes a slot (free list,
// else the next never-used slot; O(1)), backs it with one physically
// contiguous buddy block (so a buffer on a stack is contiguous for DMA) and
// maps the block at the top of the slot: the page below the stack, and
// every page under it in the slot, stays unmapped, so an overflow faults
// (r0_exception reports it through kstack_overflow).  kstack_free unmaps
// the stack at once but recycles the slot and its memory only after every
// online CPU has flushed its TLB since (other CPUs may still cache the old
// translation): each free bumps a global generation; each CPU's timer tick
// (kstack_tick) reloads CR3 when its last flush predates the current
// generation, records the generation, then returns every retired stack
// whose generation all online CPUs have covered (retired list in
// generation order; O(1) per stack plus O(CPUs) per pass).  Deferred
// recycling costs at most two ticks of retention per stack; CPUs whose
// tick is stopped are interrupted (sched_poke_all, sched/idle.mlir) by the
// first free after a reap and then once per tick while stacks stay
// retired, not once per free, and flush on that interrupt.  kstack_reap() runs that recycling
// pass for a caller that knows every CPU has flushed since (heap_drain_all,
// mm/heap.mlir) and reports whether retired stacks remain.
//
// Free slots reach kstack_alloc_batch through per-CPU slot magazines
// (mm/magazine.mlir, KSTACK_MAG_ROUNDS slots each, a depot of at most
// KSTACK_MAG_FULL full magazines) refilled from and spilled to the free
// list under the region lock, so fork bursts on every CPU take that lock
// once per magazine instead of once per batch; recycling stays global
// (ks_reap).  heap_drain_tick returns each CPU's cached slots
// (kstack_slots_drain).  At most MAX_CPUS x 2 x KSTACK_MAG_ROUNDS +
// KSTACK_MAG_FULL x KSTACK_MAG_ROUNDS of the KSTACK_SLOTS slots sit cached.
module {
  llvm.func @sched_poke_all()
  // 1 PML4 + 64 directory/PDPT/table pages.
  llvm.mlir.global internal @pt_pool(dense<0> : tensor<33280xi64>) {alignment = 4096 : i64} : !llvm.array<33280 x i64>
  llvm.mlir.global internal @pt_next(1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @pt_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @boot_memmap(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @boot_memmap_entries(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @msg_pool("paging: table pool exhausted, tables\00")
  llvm.mlir.global internal constant @msg_map("paging: cannot map 2 MiB frame\00")
  llvm.mlir.global internal constant @msg_ksfree("kstack: free of an address that is not a live stack\00")

  // Meshing-pool region (mm/mesh.mlir): MESH_PAGES PTEs (32 tables).
  llvm.mlir.global internal @mesh_pt(dense<0> : tensor<16384xi64>) {alignment = 4096 : i64} : !llvm.array<16384 x i64>
  // Kernel-stack region: KSTACK_SLOTS x KSTACK_SLOT_PAGES PTEs (136 tables).
  llvm.mlir.global internal @ks_pt(dense<0> : tensor<69632xi64>) {alignment = 4096 : i64} : !llvm.array<69632 x i64>
  // Per slot: backing physical address | order (bits 0-4) | USED 32 |
  // RETIRED 64; 0 while the slot is free.
  llvm.mlir.global internal @ks_meta(dense<0> : tensor<4096xi64>) {alignment = 64 : i64} : !llvm.array<4096 x i64>
  // Per slot: next slot + 1 on the free or retired list (0 ends it).
  llvm.mlir.global internal @ks_next(dense<0> : tensor<4096xi64>) {alignment = 64 : i64} : !llvm.array<4096 x i64>
  // Per retired slot: the generation of its retirement.
  llvm.mlir.global internal @ks_stamp(dense<0> : tensor<4096xi64>) {alignment = 64 : i64} : !llvm.array<4096 x i64>
  // lock 0, free head + 1 (0 none) 1, slots ever used 2, retired head + 1
  // 3, retired tail + 1 4.
  llvm.mlir.global internal @ks(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  // Free slots cached per CPU: a @mag_pair per CPU in front of the
  // @mag_depot @ks_depot (mm/magazine.mlir), whose backing layer is the
  // slot free list under the region lock.
  llvm.mlir.global internal @ks_mags(dense<0> : tensor<128xi64>) {alignment = 64 : i64} : !llvm.array<128 x i64>
  llvm.mlir.global internal @ks_depot(dense<0> : tensor<16xi64>) {alignment = 64 : i64} : !llvm.array<16 x i64>
  // TLB generation: bumped by every kstack_free.
  llvm.mlir.global internal @ks_gen(0 : i64) {alignment = 64 : i64} : i64
  // Per CPU (8-word stride): the generation its last TLB flush covers.
  llvm.mlir.global internal @ks_seen(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>

  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_alloc_batch(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @phys_free_order(!llvm.ptr, i64)
  llvm.func @tlb_shootdown()
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @phys_node_of(i64) -> i64
  llvm.func @mag_bytes(i64) -> i64
  llvm.func @mag_depot_init(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @mag_get(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
  llvm.func @mag_pair_drain(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mag_depot_drain(!llvm.ptr) -> i64
  llvm.func @cpu_id() -> i64

  func.func private @pool_base() -> !llvm.ptr {
    %p = llvm.mlir.addressof @pt_pool : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Next zeroed table page; panics when the pool is exhausted.
  func.func private @table_alloc() -> !llvm.ptr {
    %g = llvm.mlir.addressof @pt_next : !llvm.ptr
    %n = llvm.load %g : !llvm.ptr -> i64
    %limit = arith.constant 65 : i64
    %full = arith.cmpi uge, %n, %limit : i64
    scf.if %full {
      %m = llvm.mlir.addressof @msg_pool : !llvm.ptr
      llvm.call @r0_panic(%m, %n) : (!llvm.ptr, i64) -> ()
    }
    %one = arith.constant 1 : i64
    %nn = arith.addi %n, %one : i64
    llvm.store %nn, %g : i64, !llvm.ptr
    %base = func.call @pool_base() : () -> !llvm.ptr
    %c512 = arith.constant 512 : i64
    %off = arith.muli %n, %c512 : i64
    %p = llvm.getelementptr %base[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Returns the table referenced by entry `idx` of `table`, creating it.
  func.func private @table_child(%table: !llvm.ptr, %idx: i64) -> !llvm.ptr {
    %e = llvm.getelementptr %table[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %e : !llvm.ptr -> i64
    %present = arith.constant 1 : i64
    %p = arith.andi %v, %present : i64
    %zero = arith.constant 0 : i64
    %has = arith.cmpi ne, %p, %zero : i64
    %r = scf.if %has -> (!llvm.ptr) {
      %mask = arith.constant 4503599627366400 : i64
      %a = arith.andi %v, %mask : i64
      %t = llvm.inttoptr %a : i64 to !llvm.ptr
      scf.yield %t : !llvm.ptr
    } else {
      %t = func.call @table_alloc() : () -> !llvm.ptr
      %ti = llvm.ptrtoint %t : !llvm.ptr to i64
      %rw = arith.constant 3 : i64
      %ent = arith.ori %ti, %rw : i64
      llvm.store %ent, %e : i64, !llvm.ptr
      scf.yield %t : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Index of va at the level whose index starts at bit `shift`.
  func.func private @pt_index(%va: i64, %shift: i64) -> i64 {
    %m9 = arith.constant 511 : i64
    %s = arith.shrui %va, %shift : i64
    %i = arith.andi %s, %m9 : i64
    return %i : i64
  }

  // The page-directory entry for va, creating the PDPT and directory.
  func.func private @pd_entry(%va: i64) -> !llvm.ptr {
    %c39 = arith.constant 39 : i64
    %c30 = arith.constant 30 : i64
    %c21 = arith.constant 21 : i64
    %pml4 = func.call @pool_base() : () -> !llvm.ptr
    %i4 = func.call @pt_index(%va, %c39) : (i64, i64) -> i64
    %i3 = func.call @pt_index(%va, %c30) : (i64, i64) -> i64
    %i2 = func.call @pt_index(%va, %c21) : (i64, i64) -> i64
    %pdpt = func.call @table_child(%pml4, %i4) : (!llvm.ptr, i64) -> !llvm.ptr
    %pd = func.call @table_child(%pdpt, %i3) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.getelementptr %pd[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %e : !llvm.ptr
  }

  // Maps the 2 MiB frame at `pa` with flags (present|rw|ps [|pcd|pwt]).
  // False when the directory entry already references a page table.
  func.func private @map_2m(%pa: i64, %flags: i64) -> i1 {
    %e = func.call @pd_entry(%pa) : (i64) -> !llvm.ptr
    %old = llvm.load %e : !llvm.ptr -> i64
    // Present without PS: a page table.
    %pps = arith.constant 129 : i64
    %kind = arith.andi %old, %pps : i64
    %one = arith.constant 1 : i64
    %table = arith.cmpi eq, %kind, %one : i64
    %true = arith.constant true
    %ok = arith.xori %table, %true : i1
    scf.if %ok {
      %ent = arith.ori %pa, %flags : i64
      llvm.store %ent, %e : i64, !llvm.ptr
    }
    return %ok : i1
  }

  // The page table the directory entry e references: created when e is
  // absent, split from a 2 MiB leaf (512 4 KiB pages carrying its
  // attributes) when e maps one.
  func.func private @pt_of(%e: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c512 = arith.constant 512 : i64
    %page = arith.constant 4096 : i64
    %ps = arith.constant 128 : i64
    %rw = arith.constant 3 : i64
    %old = llvm.load %e : !llvm.ptr -> i64
    %pbit = arith.andi %old, %c1 : i64
    %present = arith.cmpi ne, %pbit, %c0 : i64
    %psbit = arith.andi %old, %ps : i64
    %large = arith.cmpi ne, %psbit, %c0 : i64
    %leaf = arith.andi %present, %large : i1
    %true = arith.constant true
    %absent = arith.xori %present, %true : i1
    %fresh = arith.ori %absent, %leaf : i1
    %pt = scf.if %fresh -> (!llvm.ptr) {
      %t = func.call @table_alloc() : () -> !llvm.ptr
      scf.if %leaf {
        %m2 = arith.constant 4503599625273344 : i64
        %base = arith.andi %old, %m2 : i64
        // Attribute bits of the leaf without PS (PAT is never set).
        %am = arith.constant 3967 : i64
        %fl = arith.andi %old, %am : i64
        scf.for %i = %c0 to %c512 step %c1 : i64 {
          %o = arith.muli %i, %page : i64
          %a = arith.addi %base, %o : i64
          %v = arith.ori %a, %fl : i64
          %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %v, %p : i64, !llvm.ptr
        }
      }
      %ti = llvm.ptrtoint %t : !llvm.ptr to i64
      %ent = arith.ori %ti, %rw : i64
      llvm.store %ent, %e : i64, !llvm.ptr
      scf.yield %t : !llvm.ptr
    } else {
      %mask = arith.constant 4503599627366400 : i64
      %a = arith.andi %old, %mask : i64
      %t = llvm.inttoptr %a : i64 to !llvm.ptr
      scf.yield %t : !llvm.ptr
    }
    return %pt : !llvm.ptr
  }

  // Maps the 4 KiB page at va to pa with flags (present|rw [|pcd|pwt]).  A
  // 2 MiB page covering va is first split into a table of 4 KiB pages with
  // its attributes.  Returns whether a present entry was rewritten with
  // other bits.
  func.func private @map_4k(%va: i64, %pa: i64, %flags: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %e = func.call @pd_entry(%va) : (i64) -> !llvm.ptr
    %pt = func.call @pt_of(%e) : (!llvm.ptr) -> !llvm.ptr
    %i1 = func.call @pt_index(%va, %c12) : (i64, i64) -> i64
    %pe = llvm.getelementptr %pt[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %old = llvm.load %pe : !llvm.ptr -> i64
    %ent = arith.ori %pa, %flags : i64
    llvm.store %ent, %pe : i64, !llvm.ptr
    %pb = arith.andi %old, %c1 : i64
    %present = arith.cmpi ne, %pb, %c0 : i64
    %diff = arith.cmpi ne, %old, %ent : i64
    %changed = arith.andi %present, %diff : i1
    return %changed : i1
  }

  // The page-directory entry for va, or null when no directory covers it
  // (a lookup: nothing is created).
  func.func private @pd_find(%va: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c21 = arith.constant 21 : i64
    %c30 = arith.constant 30 : i64
    %c39 = arith.constant 39 : i64
    %ps = arith.constant 128 : i64
    %mask = arith.constant 4503599627366400 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pml4 = func.call @pool_base() : () -> !llvm.ptr
    %i4 = func.call @pt_index(%va, %c39) : (i64, i64) -> i64
    %i3 = func.call @pt_index(%va, %c30) : (i64, i64) -> i64
    %i2 = func.call @pt_index(%va, %c21) : (i64, i64) -> i64
    %e4p = llvm.getelementptr %pml4[%i4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %e4 = llvm.load %e4p : !llvm.ptr -> i64
    %p4 = arith.andi %e4, %c1 : i64
    %ok4 = arith.cmpi ne, %p4, %c0 : i64
    %r = scf.if %ok4 -> (!llvm.ptr) {
      %a3 = arith.andi %e4, %mask : i64
      %t3 = llvm.inttoptr %a3 : i64 to !llvm.ptr
      %e3p = llvm.getelementptr %t3[%i3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e3 = llvm.load %e3p : !llvm.ptr -> i64
      %p3 = arith.andi %e3, %c1 : i64
      %s3 = arith.andi %e3, %ps : i64
      %has3 = arith.cmpi ne, %p3, %c0 : i64
      %dir3 = arith.cmpi eq, %s3, %c0 : i64
      %ok3 = arith.andi %has3, %dir3 : i1
      %r3 = scf.if %ok3 -> (!llvm.ptr) {
        %a2 = arith.andi %e3, %mask : i64
        %t2 = llvm.inttoptr %a2 : i64 to !llvm.ptr
        %e = llvm.getelementptr %t2[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        scf.yield %e : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %r3 : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Clears the identity mapping of [lo, hi) (page aligned): a 2 MiB leaf
  // inside the range goes whole, one the range covers in part is split
  // (pt_of) and its pages in the range cleared, 4 KiB entries are cleared;
  // unmapped stretches are skipped.  pt_lock held; no TLB flush.
  func.func private @unmap_range(%lo: i64, %hi: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %page = arith.constant 4096 : i64
    %two_m = arith.constant 2097152 : i64
    %m2 = arith.constant 2097151 : i64
    %ps = arith.constant 128 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %end = scf.while (%a = %lo) : (i64) -> i64 {
      %more = arith.cmpi ult, %a, %hi : i64
      scf.condition(%more) %a : i64
    } do {
    ^bb0(%a: i64):
      %mis = arith.andi %a, %m2 : i64
      %fbase = arith.subi %a, %mis : i64
      %fe = arith.addi %fbase, %two_m : i64
      %e = func.call @pd_find(%a) : (i64) -> !llvm.ptr
      %nodir = llvm.icmp "eq" %e, %null : !llvm.ptr
      %next = scf.if %nodir -> (i64) {
        scf.yield %fe : i64
      } else {
        %old = llvm.load %e : !llvm.ptr -> i64
        %pbit = arith.andi %old, %c1 : i64
        %absent = arith.cmpi eq, %pbit, %c0 : i64
        %n = scf.if %absent -> (i64) {
          scf.yield %fe : i64
        } else {
          %psbit = arith.andi %old, %ps : i64
          %large = arith.cmpi ne, %psbit, %c0 : i64
          %al = arith.cmpi eq, %mis, %c0 : i64
          %fits = arith.cmpi ule, %fe, %hi : i64
          %whole0 = arith.andi %al, %fits : i1
          %whole = arith.andi %large, %whole0 : i1
          %n2 = scf.if %whole -> (i64) {
            llvm.store %c0, %e : i64, !llvm.ptr
            scf.yield %fe : i64
          } else {
            %pt = func.call @pt_of(%e) : (!llvm.ptr) -> !llvm.ptr
            %i1 = func.call @pt_index(%a, %c12) : (i64, i64) -> i64
            %pe = llvm.getelementptr %pt[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %c0, %pe : i64, !llvm.ptr
            %na = arith.addi %a, %page : i64
            scf.yield %na : i64
          }
          scf.yield %n2 : i64
        }
        scf.yield %n : i64
      }
      scf.yield %next : i64
    }
    return
  }

  // Memory-map entry i: {base, size, RAM (type 1)}.
  func.func private @mm_entry(%i: i64) -> (i64, i64, i1) {
    %mmg = llvm.mlir.addressof @boot_memmap : !llvm.ptr
    %mm = llvm.load %mmg : !llvm.ptr -> i64
    %mesz_off = layout.size @memmap_entry
      %off = arith.muli %i, %mesz_off : i64
    %ea = arith.addi %mm, %off : i64
    %ep = llvm.inttoptr %ea : i64 to !llvm.ptr
    %ap_base = layout.addr %ep, @memmap_entry::@addr : !llvm.ptr
    %base = llvm.load %ap_base {alignment = 1 : i64} : !llvm.ptr -> i64
    %szp = layout.addr %ep, @memmap_entry::@size : !llvm.ptr
    %size = llvm.load %szp {alignment = 1 : i64} : !llvm.ptr -> i64
    %tp = layout.addr %ep, @memmap_entry::@type : !llvm.ptr
    %type = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i32
    %one = arith.constant 1 : i32
    %isram = arith.cmpi eq, %type, %one : i32
    return %base, %size, %isram : i64, i64, i1
  }

  // [lo, hi) against RAM: (one RAM range covers it, some RAM overlaps it).
  func.func private @ram_class(%lo: i64, %hi: i64) -> (i1, i1) {
    %neg = llvm.mlir.addressof @boot_memmap_entries : !llvm.ptr
    %n = llvm.load %neg : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%cov = %f, %ovl = %f) -> (i1, i1) : i64 {
      %base, %size, %isram = func.call @mm_entry(%i) : (i64) -> (i64, i64, i1)
      %top = arith.addi %base, %size : i64
      %a = arith.cmpi ule, %base, %lo : i64
      %b = arith.cmpi uge, %top, %hi : i64
      %ab = arith.andi %a, %b : i1
      %in = arith.andi %ab, %isram : i1
      %x = arith.cmpi ult, %base, %hi : i64
      %y = arith.cmpi ugt, %top, %lo : i64
      %xy = arith.andi %x, %y : i1
      %meet = arith.andi %xy, %isram : i1
      %c = arith.ori %cov, %in : i1
      %o = arith.ori %ovl, %meet : i1
      scf.yield %c, %o : i1, i1
    }
    return %r#0, %r#1 : i1, i1
  }

  // Highest end address of any RAM range.
  func.func private @ram_top() -> i64 {
    %neg = llvm.mlir.addressof @boot_memmap_entries : !llvm.ptr
    %n = llvm.load %neg : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %base, %size, %isram = func.call @mm_entry(%i) : (i64) -> (i64, i64, i1)
      %top = arith.addi %base, %size : i64
      %t = arith.select %isram, %top, %c0 : i64
      %m = arith.maxui %acc, %t : i64
      scf.yield %m : i64
    }
    return %r : i64
  }

  func.func private @map_2m_or_panic(%pa: i64, %flags: i64) {
    %ok = func.call @map_2m(%pa, %flags) : (i64, i64) -> i1
    scf.if %ok {
    } else {
      %m = llvm.mlir.addressof @msg_map : !llvm.ptr
      llvm.call @r0_panic(%m, %pa) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @paging_init() {
    // Slot magazines (header): bounded depot of KSTACK_MAG_FULL.
    %ksd = llvm.mlir.addressof @ks_depot : !llvm.ptr
    %ksr = layout.constant @KSTACK_MAG_ROUNDS
    %ksf = layout.constant @KSTACK_MAG_FULL
    %ksz = llvm.mlir.zero : !llvm.ptr
    %ks0 = arith.constant 0 : i64
    %ksfr = work.fn_addr @ks_cb_refill
    %ksfs = work.fn_addr @ks_cb_spill
    %ksfn = work.fn_addr @ks_cb_mnew
    %ksff = work.fn_addr @ks_cb_mfree
    llvm.call @mag_depot_init(%ksd, %ksr, %ksf, %ksr, %ksz, %ks0, %ksfr, %ksfs, %ksfn, %ksff) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %page = arith.constant 4096 : i64
    %two_m = arith.constant 2097152 : i64
    %four_g = arith.constant 4294967296 : i64
    %wb = arith.constant 3 : i64
    %uc = arith.constant 27 : i64
    %wb2 = arith.constant 131 : i64
    %uc2 = arith.constant 155 : i64
    %top = func.call @ram_top() : () -> i64
    %lim = arith.maxui %top, %four_g : i64
    scf.for %pa = %c0 to %lim step %two_m : i64 {
      %end = arith.addi %pa, %two_m : i64
      %low = arith.cmpi ult, %pa, %four_g : i64
      %cov, %ovl = func.call @ram_class(%pa, %end) : (i64, i64) -> (i1, i1)
      scf.if %cov {
        func.call @map_2m_or_panic(%pa, %wb2) : (i64, i64) -> ()
      } else {
        scf.if %ovl {
          scf.for %q = %pa to %end step %page : i64 {
            %qe = arith.addi %q, %page : i64
            %ram, %any = func.call @ram_class(%q, %qe) : (i64, i64) -> (i1, i1)
            scf.if %ram {
              %rw = func.call @map_4k(%q, %q, %wb) : (i64, i64, i64) -> i1
            } else {
              scf.if %low {
                %rw = func.call @map_4k(%q, %q, %uc) : (i64, i64, i64) -> i1
              }
            }
          }
        } else {
          scf.if %low {
            func.call @map_2m_or_panic(%pa, %uc2) : (i64, i64) -> ()
          }
        }
      }
    }
    // Kernel-stack and meshing-pool regions: their directory entries point
    // at @ks_pt and @mesh_pt.
    %kb = layout.constant @KSTACK_BASE
    %slots = layout.constant @KSTACK_SLOTS
    %spages = layout.constant @KSTACK_SLOT_PAGES
    %npages = arith.muli %slots, %spages : i64
    %ks = llvm.mlir.addressof @ks_pt : !llvm.ptr
    func.call @link_tables(%kb, %ks, %npages) : (i64, !llvm.ptr, i64) -> ()
    %mb = layout.constant @MESH_BASE
    %mpages = layout.constant @MESH_PAGES
    %mpt = llvm.mlir.addressof @mesh_pt : !llvm.ptr
    func.call @link_tables(%mb, %mpt, %mpages) : (i64, !llvm.ptr, i64) -> ()
    %pml4 = func.call @pool_base() : () -> !llvm.ptr
    %cr3 = llvm.ptrtoint %pml4 : !llvm.ptr to i64
    native.cr_write 3, %cr3
    return
  }

  // Links the page tables at `tables` (npages PTEs, whole tables) into the
  // directory covering the region at `base` (within one 1 GiB directory).
  func.func private @link_tables(%base: i64, %tables: !llvm.ptr, %npages: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %page = arith.constant 4096 : i64
    %c511 = arith.constant 511 : i64
    %c512 = arith.constant 512 : i64
    %nt0 = arith.addi %npages, %c511 : i64
    %ntables = arith.divui %nt0, %c512 : i64
    %c39 = arith.constant 39 : i64
    %c30 = arith.constant 30 : i64
    %c21 = arith.constant 21 : i64
    %pml4 = func.call @pool_base() : () -> !llvm.ptr
    %i4 = func.call @pt_index(%base, %c39) : (i64, i64) -> i64
    %i3 = func.call @pt_index(%base, %c30) : (i64, i64) -> i64
    %i2 = func.call @pt_index(%base, %c21) : (i64, i64) -> i64
    %pdpt = func.call @table_child(%pml4, %i4) : (!llvm.ptr, i64) -> !llvm.ptr
    %pd = func.call @table_child(%pdpt, %i3) : (!llvm.ptr, i64) -> !llvm.ptr
    %ti = llvm.ptrtoint %tables : !llvm.ptr to i64
    %rw = arith.constant 3 : i64
    scf.for %j = %c0 to %ntables step %c1 : i64 {
      %o = arith.muli %j, %page : i64
      %t = arith.addi %ti, %o : i64
      %ent = arith.ori %t, %rw : i64
      %ix = arith.addi %i2, %j : i64
      %pe = llvm.getelementptr %pd[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %ent, %pe : i64, !llvm.ptr
    }
    return
  }

  // PTE of page i of the meshing-pool region (mm/mesh.mlir owns its
  // contents and the TLB shootdowns that follow changes).
  func.func @paging_mesh_pte(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @mesh_pt : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Identity-maps [lo, hi) (page aligned) with 4 KiB flags f: 2 MiB pages
  // for whole frames without a page table, 4 KiB pages otherwise (always
  // when f carries the 4 KiB PAT bit 7, whose 2 MiB position is bit 12);
  // each changed page is invalidated in this CPU's TLB.  Returns whether
  // a present translation changed (a leaf rewritten with other bits):
  // other CPUs may cache it, so the caller shoots their TLBs down.
  // pt_lock held.
  func.func private @map_range(%lo: i64, %hi: i64, %f: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %page = arith.constant 4096 : i64
    %two_m = arith.constant 2097152 : i64
    %m2 = arith.constant 2097151 : i64
    %ps = arith.constant 128 : i64
    %f2 = arith.ori %f, %ps : i64
    %patb = arith.andi %f, %ps : i64
    %nopat = arith.cmpi eq, %patb, %c0 : i64
    %false = arith.constant false
    %end:2 = scf.while (%a = %lo, %ch = %false) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi ult, %a, %hi : i64
      scf.condition(%more) %a, %ch : i64, i1
    } do {
    ^bb0(%a: i64, %ch: i1):
      %mis = arith.andi %a, %m2 : i64
      %al = arith.cmpi eq, %mis, %c0 : i64
      %fe = arith.addi %a, %two_m : i64
      %fits = arith.cmpi ule, %fe, %hi : i64
      %whole0 = arith.andi %al, %fits : i1
      %whole = arith.andi %whole0, %nopat : i1
      // The directory entry before: a present 2 MiB leaf is either
      // rewritten whole or split.
      %e = func.call @pd_entry(%a) : (i64) -> !llvm.ptr
      %old = llvm.load %e : !llvm.ptr -> i64
      %pb = arith.andi %old, %c1 : i64
      %present = arith.cmpi ne, %pb, %c0 : i64
      %sb = arith.andi %old, %ps : i64
      %large = arith.cmpi ne, %sb, %c0 : i64
      %wasleaf = arith.andi %present, %large : i1
      %big = scf.if %whole -> (i1) {
        %ok = func.call @map_2m(%a, %f2) : (i64, i64) -> i1
        scf.yield %ok : i1
      } else {
        scf.yield %false : i1
      }
      %c = scf.if %big -> (i1) {
        %new = arith.ori %a, %f2 : i64
        %diff = arith.cmpi ne, %old, %new : i64
        %rw = arith.andi %wasleaf, %diff : i1
        scf.yield %rw : i1
      } else {
        // A split copies the leaf's attributes into every 4 KiB entry,
        // so map_4k sees the page's old translation.
        %rw = func.call @map_4k(%a, %a, %f) : (i64, i64, i64) -> i1
        scf.yield %rw : i1
      }
      %p = llvm.inttoptr %a : i64 to !llvm.ptr
      native.invlpg %p
      %step = arith.select %big, %two_m, %page : i64
      %n = arith.addi %a, %step : i64
      %ch1 = arith.ori %ch, %c : i1
      scf.yield %n, %ch1 : i64, i1
    }
    return %end#1 : i1
  }

  // Identity-maps the pages covering [pa, pa + len) with memory type
  // memtype (MEMTYPE_*, layout/x86.mlir: its PAT index becomes the leaves'
  // PWT, PCD and PAT bits); pages already mapped take the new type.
  // Returns 0, or -22 (EINVAL) for an unknown memtype or when the range
  // reaches the kernel-stack region (no identity mapping exists up there).
  func.func @paging_map(%pa: i64, %len: i64, %memtype: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %pmask = arith.constant -4096 : i64
    %round = arith.constant 4095 : i64
    %lo = arith.andi %pa, %pmask : i64
    %e0 = arith.addi %pa, %len : i64
    %e1 = arith.addi %e0, %round : i64
    %hi = arith.andi %e1, %pmask : i64
    %kb = layout.constant @KSTACK_BASE
    %below = arith.cmpi ule, %hi, %kb : i64
    %ordered = arith.cmpi ule, %lo, %hi : i64
    %wbt = layout.constant @MEMTYPE_WB
    %wct = layout.constant @MEMTYPE_WC
    %uct = layout.constant @MEMTYPE_UC
    %wtt = layout.constant @MEMTYPE_WT
    %is_wb = arith.cmpi eq, %memtype, %wbt : i64
    %is_wc = arith.cmpi eq, %memtype, %wct : i64
    %is_uc = arith.cmpi eq, %memtype, %uct : i64
    %is_wt = arith.cmpi eq, %memtype, %wtt : i64
    %k0 = arith.ori %is_wb, %is_wc : i1
    %k1 = arith.ori %is_uc, %is_wt : i1
    %known = arith.ori %k0, %k1 : i1
    %ok0 = arith.andi %below, %ordered : i1
    %ok = arith.andi %ok0, %known : i1
    %r = scf.if %ok -> (i64) {
      // PAT index bits 0-1 -> PWT (3), PCD (4); bit 2 -> PAT (7).
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %pp = arith.andi %memtype, %c3 : i64
      %ppb = arith.shli %pp, %c3 : i64
      %pt = arith.andi %memtype, %c4 : i64
      %ptb = arith.shli %pt, %c5 : i64
      %a = arith.ori %ppb, %ptb : i64
      %f = arith.ori %a, %c3 : i64
      %fl = native.irq_save
      %lk = llvm.mlir.addressof @pt_lock : !llvm.ptr
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      %changed = func.call @map_range(%lo, %hi, %f) : (i64, i64, i64) -> i1
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      scf.if %changed {
        llvm.call @tlb_shootdown() : () -> ()
      }
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Removes the identity mapping of the pages covering [pa, pa + len)
  // (unmap_range), then flushes every CPU's TLB (tlb_shootdown,
  // mm/tlb.mlir): when it returns no CPU reaches the range through a stale
  // translation, so a pointer into it faults.  Returns 0, or -22 (EINVAL)
  // when the range reaches the kernel-stack region or meets boot RAM (the
  // kernel's own memory is never unmapped).
  func.func @paging_unmap(%pa: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %pmask = arith.constant -4096 : i64
    %round = arith.constant 4095 : i64
    %lo = arith.andi %pa, %pmask : i64
    %e0 = arith.addi %pa, %len : i64
    %e1 = arith.addi %e0, %round : i64
    %hi = arith.andi %e1, %pmask : i64
    %kb = layout.constant @KSTACK_BASE
    %below = arith.cmpi ule, %hi, %kb : i64
    %ordered = arith.cmpi ule, %lo, %hi : i64
    %cov, %ram = func.call @ram_class(%lo, %hi) : (i64, i64) -> (i1, i1)
    %true = arith.constant true
    %noram = arith.xori %ram, %true : i1
    %ok0 = arith.andi %below, %ordered : i1
    %ok = arith.andi %ok0, %noram : i1
    %r = scf.if %ok -> (i64) {
      %fl = native.irq_save
      %lk = llvm.mlir.addressof @pt_lock : !llvm.ptr
      llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
      func.call @unmap_range(%lo, %hi) : (i64, i64) -> ()
      llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      llvm.call @tlb_shootdown() : () -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Physical address that virtual address va maps to, or -1 when no
  // present entry maps it (4-level walk from CR3; 1 GiB, 2 MiB and 4 KiB
  // leaves).
  func.func @paging_translate(%va: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %c12 = arith.constant 12 : i64
    %c21 = arith.constant 21 : i64
    %c30 = arith.constant 30 : i64
    %c39 = arith.constant 39 : i64
    %ps = arith.constant 128 : i64
    %mask = arith.constant 4503599627366400 : i64
    %cr3 = native.cr_read 3
    %t4 = arith.andi %cr3, %mask : i64
    %i4 = func.call @pt_index(%va, %c39) : (i64, i64) -> i64
    %i3 = func.call @pt_index(%va, %c30) : (i64, i64) -> i64
    %i2 = func.call @pt_index(%va, %c21) : (i64, i64) -> i64
    %i1 = func.call @pt_index(%va, %c12) : (i64, i64) -> i64
    %e4 = func.call @pt_load(%t4, %i4) : (i64, i64) -> i64
    %p4 = arith.andi %e4, %c1 : i64
    %ok4 = arith.cmpi ne, %p4, %c0 : i64
    %r = scf.if %ok4 -> (i64) {
      %t3 = arith.andi %e4, %mask : i64
      %e3 = func.call @pt_load(%t3, %i3) : (i64, i64) -> i64
      %p3 = arith.andi %e3, %c1 : i64
      %ok3 = arith.cmpi ne, %p3, %c0 : i64
      %r3 = scf.if %ok3 -> (i64) {
        %s3 = arith.andi %e3, %ps : i64
        %g3 = arith.cmpi ne, %s3, %c0 : i64
        %r2 = scf.if %g3 -> (i64) {
          %x = func.call @leaf_pa(%e3, %va, %c30) : (i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          %t2 = arith.andi %e3, %mask : i64
          %e2 = func.call @pt_load(%t2, %i2) : (i64, i64) -> i64
          %p2 = arith.andi %e2, %c1 : i64
          %ok2 = arith.cmpi ne, %p2, %c0 : i64
          %r1 = scf.if %ok2 -> (i64) {
            %s2 = arith.andi %e2, %ps : i64
            %g2 = arith.cmpi ne, %s2, %c0 : i64
            %r0 = scf.if %g2 -> (i64) {
              %x = func.call @leaf_pa(%e2, %va, %c21) : (i64, i64, i64) -> i64
              scf.yield %x : i64
            } else {
              %t1 = arith.andi %e2, %mask : i64
              %e1 = func.call @pt_load(%t1, %i1) : (i64, i64) -> i64
              %p1 = arith.andi %e1, %c1 : i64
              %ok1 = arith.cmpi ne, %p1, %c0 : i64
              %x = scf.if %ok1 -> (i64) {
                %y = func.call @leaf_pa(%e1, %va, %c12) : (i64, i64, i64) -> i64
                scf.yield %y : i64
              } else {
                scf.yield %neg : i64
              }
              scf.yield %x : i64
            }
            scf.yield %r0 : i64
          } else {
            scf.yield %neg : i64
          }
          scf.yield %r1 : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %neg : i64
      }
      scf.yield %r3 : i64
    } else {
      scf.yield %neg : i64
    }
    return %r : i64
  }

  // Entry i of the table at physical (= virtual) address t.
  func.func private @pt_load(%t: i64, %i: i64) -> i64 {
    %tp = llvm.inttoptr %t : i64 to !llvm.ptr
    %p = llvm.getelementptr %tp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Physical address of va under a leaf entry mapping 2^bits bytes.
  func.func private @leaf_pa(%e: i64, %va: i64, %bits: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %mask = arith.constant 4503599627366400 : i64
    %size = arith.shli %c1, %bits : i64
    %low = arith.subi %size, %c1 : i64
    %nlow = arith.xori %low, %mask : i64
    %frame0 = arith.andi %e, %mask : i64
    %frame = arith.andi %frame0, %nlow : i64
    %off = arith.andi %va, %low : i64
    %pa = arith.addi %frame, %off : i64
    return %pa : i64
  }

  //===-- kernel stacks ---------------------------------------------------===//

  func.func private @ksw(%i: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @ks : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Element `slot` of a per-slot table.
  func.func private @ks_at(%g: !llvm.ptr, %slot: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %g[%slot] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func private @ks_lock() -> i64 {
    %fl = native.irq_save
    %c0 = arith.constant 0 : i64
    %l = func.call @ksw(%c0) : (i64) -> !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return %fl : i64
  }

  func.func private @ks_unlock(%fl: i64) {
    %c0 = arith.constant 0 : i64
    %l = func.call @ksw(%c0) : (i64) -> !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return
  }

  // Pushes `slot` on the free list.  Lock held.
  func.func private @ks_push_free(%slot: i64) {
    %c1 = arith.constant 1 : i64
    %hp = func.call @ksw(%c1) : (i64) -> !llvm.ptr
    %h = llvm.load %hp : !llvm.ptr -> i64
    %ng = llvm.mlir.addressof @ks_next : !llvm.ptr
    %np = func.call @ks_at(%ng, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %h, %np : i64, !llvm.ptr
    %s1 = arith.addi %slot, %c1 : i64
    llvm.store %s1, %hp : i64, !llvm.ptr
    return
  }

  // Recycles every retired stack whose generation all online CPUs' TLB
  // flushes cover: memory back to the buddy allocator, slot to the free
  // list.  Lock held.
  func.func private @ks_reap() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %omask = arith.constant 31 : i64
    %pmask = arith.constant -4096 : i64
    %hp = func.call @ksw(%c3) : (i64) -> !llvm.ptr
    %h0 = llvm.load %hp : !llvm.ptr -> i64
    %some = arith.cmpi ne, %h0, %c0 : i64
    scf.if %some {
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cg : !llvm.ptr -> i64
      %seen = llvm.mlir.addressof @ks_seen : !llvm.ptr
      %max = arith.constant -1 : i64
      %min = scf.for %c = %c0 to %n step %c1 iter_args(%m = %max) -> (i64) : i64 {
        %o = arith.muli %c, %c8 : i64
        %sp = llvm.getelementptr %seen[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %mm = arith.minui %m, %s : i64
        scf.yield %mm : i64
      }
      %stamps = llvm.mlir.addressof @ks_stamp : !llvm.ptr
      %nexts = llvm.mlir.addressof @ks_next : !llvm.ptr
      %metas = llvm.mlir.addressof @ks_meta : !llvm.ptr
      %h = scf.while (%x = %h0) : (i64) -> i64 {
        %live = arith.cmpi ne, %x, %c0 : i64
        %ready = scf.if %live -> (i1) {
          %slot = arith.subi %x, %c1 : i64
          %stp = func.call @ks_at(%stamps, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
          %st = llvm.load %stp : !llvm.ptr -> i64
          %covered = arith.cmpi ule, %st, %min : i64
          scf.yield %covered : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%ready) %x : i64
      } do {
      ^bb0(%x: i64):
        %slot = arith.subi %x, %c1 : i64
        %np = func.call @ks_at(%nexts, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
        %next = llvm.load %np : !llvm.ptr -> i64
        %mp = func.call @ks_at(%metas, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
        %meta = llvm.load %mp : !llvm.ptr -> i64
        %pa = arith.andi %meta, %pmask : i64
        %order = arith.andi %meta, %omask : i64
        %blk = llvm.inttoptr %pa : i64 to !llvm.ptr
        llvm.call @phys_free_order(%blk, %order) : (!llvm.ptr, i64) -> ()
        llvm.store %c0, %mp : i64, !llvm.ptr
        func.call @ks_push_free(%slot) : (i64) -> ()
        scf.yield %next : i64
      }
      llvm.store %h, %hp : i64, !llvm.ptr
      %empty = arith.cmpi eq, %h, %c0 : i64
      scf.if %empty {
        %tp = func.call @ksw(%c4) : (i64) -> !llvm.ptr
        llvm.store %c0, %tp : i64, !llvm.ptr
      }
    }
    return
  }

  // A free slot (free list, else a never-used one), or -1.  Lock held.
  func.func private @ks_take() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %neg = arith.constant -1 : i64
    %hp0 = func.call @ksw(%c1) : (i64) -> !llvm.ptr
    %h0 = llvm.load %hp0 : !llvm.ptr -> i64
    %none = arith.cmpi eq, %h0, %c0 : i64
    scf.if %none {
      func.call @ks_reap() : () -> ()
    }
    %h = llvm.load %hp0 : !llvm.ptr -> i64
    %has = arith.cmpi ne, %h, %c0 : i64
    %r = scf.if %has -> (i64) {
      %slot = arith.subi %h, %c1 : i64
      %ng = llvm.mlir.addressof @ks_next : !llvm.ptr
      %np = func.call @ks_at(%ng, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %next = llvm.load %np : !llvm.ptr -> i64
      llvm.store %next, %hp0 : i64, !llvm.ptr
      scf.yield %slot : i64
    } else {
      %up = func.call @ksw(%c2) : (i64) -> !llvm.ptr
      %used = llvm.load %up : !llvm.ptr -> i64
      %slots = layout.constant @KSTACK_SLOTS
      %room = arith.cmpi ult, %used, %slots : i64
      %s = scf.if %room -> (i64) {
        %u1 = arith.addi %used, %c1 : i64
        llvm.store %u1, %up : i64, !llvm.ptr
        scf.yield %used : i64
      } else {
        scf.yield %neg : i64
      }
      scf.yield %s : i64
    }
    return %r : i64
  }

  // Slot magazine backing layer: up to n free slots (one region-lock
  // hold), slots back to the free list, magazine memory from the heap.
  func.func private @ks_cb_refill(%ctx: !llvm.ptr, %arg: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fl = func.call @ks_lock() : () -> i64
    %k = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %n : i64
      %took = scf.if %more -> (i1) {
        %slot = func.call @ks_take() : () -> i64
        %has = arith.cmpi sge, %slot, %c0 : i64
        scf.if %has {
          %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %slot, %op : i64, !llvm.ptr
        }
        scf.yield %has : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%took) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    func.call @ks_unlock(%fl) : (i64) -> ()
    return %k : i64
  }
  func.func private @ks_cb_spill(%ctx: !llvm.ptr, %arg: i64, %items: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fl = func.call @ks_lock() : () -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %ip = llvm.getelementptr %items[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %slot = llvm.load %ip : !llvm.ptr -> i64
      func.call @ks_push_free(%slot) : (i64) -> ()
    }
    func.call @ks_unlock(%fl) : (i64) -> ()
    return
  }
  func.func private @ks_cb_mnew(%ctx: !llvm.ptr, %arg: i64) -> !llvm.ptr {
    %r = layout.constant @KSTACK_MAG_ROUNDS
    %b = llvm.call @mag_bytes(%r) : (i64) -> i64
    %m = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    return %m : !llvm.ptr
  }
  func.func private @ks_cb_mfree(%ctx: !llvm.ptr, %arg: i64, %m: !llvm.ptr) {
    llvm.call @free(%m) : (!llvm.ptr) -> ()
    return
  }

  // Returns the calling CPU's cached slots and the depot's to the free
  // list (heap_drain_tick: every CPU on its own).
  func.func @kstack_slots_drain() {
    %fl = native.irq_save
    %d = llvm.mlir.addressof @ks_depot : !llvm.ptr
    %cpu = llvm.call @cpu_id() : () -> i64
    %pair = func.call @ks_pair(%cpu) : (i64) -> !llvm.ptr
    %a = llvm.call @mag_pair_drain(%d, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
    %b = llvm.call @mag_depot_drain(%d) : (!llvm.ptr) -> i64
    native.irq_restore %fl
    return
  }

  func.func private @ks_pair(%cpu: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @ks_mags : !llvm.ptr
    %sz = layout.size @mag_pair
    %o = arith.muli %cpu, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // NUMA node of the memory behind the live stack at p (task.mlir's stack
  // pools keep stacks by it).
  func.func @kstack_node(%p: !llvm.ptr) -> i64 {
    %pmask = arith.constant -4096 : i64
    %va = llvm.ptrtoint %p : !llvm.ptr to i64
    %slot, %meta = func.call @ks_slot_of(%va) : (i64) -> (i64, i64)
    %pa = arith.andi %meta, %pmask : i64
    %n = llvm.call @phys_node_of(%pa) : (i64) -> i64
    return %n : i64
  }

  // First page (within its slot) of a stack of 2^order pages.
  func.func private @ks_first(%order: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %spages = layout.constant @KSTACK_SLOT_PAGES
    %n = arith.shli %c1, %order : i64
    %f = arith.subi %spages, %n : i64
    return %f : i64
  }

  // A kernel stack of at least `size` bytes (at most KSTACK_MAX), mapped
  // with an unmapped guard page below it; returns its lowest address (the
  // top is that plus the size rounded up to a power-of-two number of
  // pages), or null when out of slots or memory.
  func.func @kstack_alloc(%size: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.store %z, %out : !llvm.ptr, !llvm.ptr
    %n = func.call @kstack_alloc_batch(%size, %out, %c1) : (i64, !llvm.ptr, i64) -> i64
    %p = llvm.load %out : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }

  // Up to n stacks as kstack_alloc's into out[]; returns how many.  The
  // blocks come from one phys_alloc_batch (one node-lock hold) and the
  // slots from one hold of the region lock, so a refill of a per-CPU stack
  // cache costs two lock acquisitions instead of 2n (fork bursts on every
  // CPU otherwise queue on the node lock, a convoy under vCPU
  // oversubscription).  With no block on this CPU's node, one comes from
  // phys_alloc (the other nodes).
  func.func @kstack_alloc_batch(%size: i64, %out: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %round = arith.constant 4095 : i64
    %page = arith.constant 4096 : i64
    %neg = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @KSTACK_MAX
    %nz = arith.cmpi ne, %size, %c0 : i64
    %fits = arith.cmpi ule, %size, %max : i64
    %some = arith.cmpi ne, %n, %c0 : i64
    %v0 = arith.andi %nz, %fits : i1
    %valid = arith.andi %v0, %some : i1
    %r = scf.if %valid -> (i64) {
      %b = arith.addi %size, %round : i64
      %pages = arith.shrui %b, %c12 : i64
      %order = scf.while (%k = %c0) : (i64) -> i64 {
        %pn = arith.shli %c1, %k : i64
        %small = arith.cmpi ult, %pn, %pages : i64
        scf.condition(%small) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      %blocks = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
      %np = work.percpu_ref @percpu::@node
      %node = llvm.load %np : !llvm.ptr -> i64
      %nb0 = llvm.call @phys_alloc_batch(%node, %order, %blocks, %n) : (i64, i64, !llvm.ptr, i64) -> i64
      %none = arith.cmpi eq, %nb0, %c0 : i64
      %nb = scf.if %none -> (i64) {
        %blk = llvm.call @phys_alloc(%order, %node) : (i64, i64) -> !llvm.ptr
        llvm.store %blk, %blocks : !llvm.ptr, !llvm.ptr
        %ok = llvm.icmp "ne" %blk, %z : !llvm.ptr
        %one = arith.select %ok, %c1, %c0 : i64
        scf.yield %one : i64
      } else {
        scf.yield %nb0 : i64
      }
      // One slot per block from this CPU's slot magazine (the region
      // lock only on a depot refill, KSTACK_MAG_ROUNDS slots at a time).
      %slots = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
      %fl = native.irq_save
      %kd = llvm.mlir.addressof @ks_depot : !llvm.ptr
      %kcpu = llvm.call @cpu_id() : () -> i64
      %kpair = func.call @ks_pair(%kcpu) : (i64) -> !llvm.ptr
      %ns = scf.while (%k = %c0) : (i64) -> i64 {
        %more = arith.cmpi ult, %k, %nb : i64
        %took = scf.if %more -> (i1) {
          %sp = llvm.getelementptr %slots[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %has = llvm.call @mag_get(%kd, %kpair, %sp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
          scf.yield %has : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%took) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      native.irq_restore %fl
      // Blocks without a slot go back.
      scf.for %k = %ns to %nb step %c1 : i64 {
        %bp = llvm.getelementptr %blocks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %blk = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        llvm.call @phys_free_order(%blk, %order) : (!llvm.ptr, i64) -> ()
      }
      %pn = arith.shli %c1, %order : i64
      %first = func.call @ks_first(%order) : (i64) -> i64
      %spages = layout.constant @KSTACK_SLOT_PAGES
      %pt = llvm.mlir.addressof @ks_pt : !llvm.ptr
      %metas = llvm.mlir.addressof @ks_meta : !llvm.ptr
      %kb = layout.constant @KSTACK_BASE
      %wb = arith.constant 3 : i64
      %used = arith.constant 32 : i64
      scf.for %k = %c0 to %ns step %c1 : i64 {
        %bp = llvm.getelementptr %blocks[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %blk = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %sp = llvm.getelementptr %slots[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %slot = llvm.load %sp : !llvm.ptr -> i64
        %pa = llvm.ptrtoint %blk : !llvm.ptr to i64
        %s0 = arith.muli %slot, %spages : i64
        %g0 = arith.addi %s0, %first : i64
        scf.for %j = %c0 to %pn step %c1 : i64 {
          %o = arith.muli %j, %page : i64
          %a = arith.addi %pa, %o : i64
          %ent = arith.ori %a, %wb : i64
          %g = arith.addi %g0, %j : i64
          %pe = func.call @ks_at(%pt, %g) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %ent, %pe : i64, !llvm.ptr
        }
        %m0 = arith.ori %pa, %order : i64
        %meta = arith.ori %m0, %used : i64
        %mp = func.call @ks_at(%metas, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %meta, %mp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %off = arith.muli %g0, %page : i64
        %va = arith.addi %kb, %off : i64
        %p = llvm.inttoptr %va : i64 to !llvm.ptr
        %op = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %op : !llvm.ptr, !llvm.ptr
      }
      scf.yield %ns : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // (slot, meta) of the slot holding va, or (-1, 0) outside the region.
  func.func private @ks_slot_of(%va: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %neg = arith.constant -1 : i64
    %page = arith.constant 4096 : i64
    %kb = layout.constant @KSTACK_BASE
    %slots = layout.constant @KSTACK_SLOTS
    %spages = layout.constant @KSTACK_SLOT_PAGES
    %sbytes = arith.muli %spages, %page : i64
    %total = arith.muli %slots, %sbytes : i64
    %off = arith.subi %va, %kb : i64
    %above = arith.cmpi uge, %va, %kb : i64
    %below = arith.cmpi ult, %off, %total : i64
    %in = arith.andi %above, %below : i1
    %r:2 = scf.if %in -> (i64, i64) {
      %slot = arith.divui %off, %sbytes : i64
      %metas = llvm.mlir.addressof @ks_meta : !llvm.ptr
      %mp = func.call @ks_at(%metas, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %meta = llvm.load %mp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %slot, %meta : i64, i64
    } else {
      scf.yield %neg, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // Unmaps the stack kstack_alloc returned at p; its slot and memory are
  // recycled once every CPU has flushed its TLB.  Panics on any other
  // address.  Must not run on that stack.
  func.func @kstack_free(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %page = arith.constant 4096 : i64
    %omask = arith.constant 31 : i64
    %usedbit = arith.constant 32 : i64
    %va = llvm.ptrtoint %p : !llvm.ptr to i64
    %slot, %meta = func.call @ks_slot_of(%va) : (i64) -> (i64, i64)
    %order = arith.andi %meta, %omask : i64
    %first = func.call @ks_first(%order) : (i64) -> i64
    %spages = layout.constant @KSTACK_SLOT_PAGES
    %s0 = arith.muli %slot, %spages : i64
    %g0 = arith.addi %s0, %first : i64
    %kb = layout.constant @KSTACK_BASE
    %off = arith.muli %g0, %page : i64
    %want = arith.addi %kb, %off : i64
    %ub = arith.andi %meta, %usedbit : i64
    %used = arith.cmpi ne, %ub, %c0 : i64
    %inregion = arith.cmpi sge, %slot, %c0 : i64
    %exact = arith.cmpi eq, %va, %want : i64
    %ok0 = arith.andi %inregion, %used : i1
    %ok = arith.andi %ok0, %exact : i1
    scf.if %ok {
    } else {
      %m = llvm.mlir.addressof @msg_ksfree : !llvm.ptr
      llvm.call @r0_panic(%m, %va) : (!llvm.ptr, i64) -> ()
    }
    %fl = func.call @ks_lock() : () -> i64
    %n = arith.shli %c1, %order : i64
    %pt = llvm.mlir.addressof @ks_pt : !llvm.ptr
    scf.for %j = %c0 to %n step %c1 : i64 {
      %g = arith.addi %g0, %j : i64
      %pe = func.call @ks_at(%pt, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %c0, %pe : i64, !llvm.ptr
      %o = arith.muli %j, %page : i64
      %a = arith.addi %va, %o : i64
      %ap = llvm.inttoptr %a : i64 to !llvm.ptr
      native.invlpg %ap
    }
    %retired = arith.constant 64 : i64
    %keep = arith.constant -33 : i64
    %m0 = arith.andi %meta, %keep : i64
    %m1 = arith.ori %m0, %retired : i64
    %metas = llvm.mlir.addressof @ks_meta : !llvm.ptr
    %mp = func.call @ks_at(%metas, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %m1, %mp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    // The cleared entries are visible before the new generation.
    %gg = llvm.mlir.addressof @ks_gen : !llvm.ptr
    %old = llvm.atomicrmw add %gg, %c1 seq_cst : !llvm.ptr, i64
    %gen = arith.addi %old, %c1 : i64
    %stamps = llvm.mlir.addressof @ks_stamp : !llvm.ptr
    %stp = func.call @ks_at(%stamps, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %gen, %stp : i64, !llvm.ptr
    // Append to the retired list (generation order).
    %nexts = llvm.mlir.addressof @ks_next : !llvm.ptr
    %np = func.call @ks_at(%nexts, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %c0, %np : i64, !llvm.ptr
    %s1 = arith.addi %slot, %c1 : i64
    %tp = func.call @ksw(%c4) : (i64) -> !llvm.ptr
    %t = llvm.load %tp : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %t, %c0 : i64
    scf.if %empty {
      %hp = func.call @ksw(%c3) : (i64) -> !llvm.ptr
      llvm.store %s1, %hp : i64, !llvm.ptr
    } else {
      %ts = arith.subi %t, %c1 : i64
      %tn = func.call @ks_at(%nexts, %ts) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %s1, %tn : i64, !llvm.ptr
    }
    llvm.store %s1, %tp : i64, !llvm.ptr
    func.call @ks_unlock(%fl) : (i64) -> ()
    // The first stack retired since the last reap pokes every CPU (one
    // whose tick is stopped flushes on the IPI); later ones ride on that
    // round, and kstack_tick pokes again while stacks stay retired.  One
    // poke per free was an IPI broadcast and a CR3 reload on every CPU per
    // task exit once the stack caches overflow (fork-join spawning).
    scf.if %empty {
      llvm.call @sched_poke_all() : () -> ()
    }
    return
  }

  // Timer tick on `cpu` (interrupts off): flush this CPU's TLB when a stack
  // was freed since its last flush, then recycle what every CPU's flushes
  // now cover.
  func.func @kstack_tick(%cpu: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %gg = llvm.mlir.addressof @ks_gen : !llvm.ptr
    %g = llvm.load %gg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %seen = llvm.mlir.addressof @ks_seen : !llvm.ptr
    %o = arith.muli %cpu, %c8 : i64
    %sp = llvm.getelementptr %seen[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    %stale = arith.cmpi ult, %s, %g : i64
    scf.if %stale {
      %cr3 = native.cr_read 3
      native.cr_write 3, %cr3
      llvm.store %g, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %hp = func.call @ksw(%c3) : (i64) -> !llvm.ptr
    %h = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %some = arith.cmpi ne, %h, %c0 : i64
    scf.if %some {
      %fl = func.call @ks_lock() : () -> i64
      func.call @ks_reap() : () -> ()
      %h2 = llvm.load %hp : !llvm.ptr -> i64
      func.call @ks_unlock(%fl) : (i64) -> ()
      // Stacks still wait for some CPU's flush: keep the ticks going and
      // interrupt the tick-stopped CPUs again (at most once per tick).
      %left = arith.cmpi ne, %h2, %c0 : i64
      scf.if %left {
        llvm.call @sched_poke_all() : () -> ()
      }
    }
    return
  }

  // Recycles every retired stack that all CPUs' flushes cover now (the
  // caller has seen each CPU's kstack_tick, e.g. heap_drain_all); true
  // while retired stacks remain.
  func.func @kstack_reap() -> i1 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %fl = func.call @ks_lock() : () -> i64
    func.call @ks_reap() : () -> ()
    %hp = func.call @ksw(%c3) : (i64) -> !llvm.ptr
    %h = llvm.load %hp : !llvm.ptr -> i64
    func.call @ks_unlock(%fl) : (i64) -> ()
    %left = arith.cmpi ne, %h, %c0 : i64
    return %left : i1
  }

  // True when va lies in a live stack's slot below the stack: a guard page
  // (or an access farther below), i.e. a stack overflow.
  func.func @kstack_overflow(%va: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c12 = arith.constant 12 : i64
    %omask = arith.constant 31 : i64
    %usedbit = arith.constant 32 : i64
    %slot, %meta = func.call @ks_slot_of(%va) : (i64) -> (i64, i64)
    %ub = arith.andi %meta, %usedbit : i64
    %used = arith.cmpi ne, %ub, %c0 : i64
    %inregion = arith.cmpi sge, %slot, %c0 : i64
    %live = arith.andi %inregion, %used : i1
    %order = arith.andi %meta, %omask : i64
    %first = func.call @ks_first(%order) : (i64) -> i64
    %kb = layout.constant @KSTACK_BASE
    %spages = layout.constant @KSTACK_SLOT_PAGES
    %off = arith.subi %va, %kb : i64
    %gpage = arith.shrui %off, %c12 : i64
    %inslot = arith.remui %gpage, %spages : i64
    %under = arith.cmpi ult, %inslot, %first : i64
    %r = arith.andi %live, %under : i1
    return %r : i1
  }
}
