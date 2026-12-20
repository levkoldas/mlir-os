// virtio/mem.mlir against the device of tools/verify.sh case memio (256 MiB
// region at 4 GiB, 2 MiB blocks, 8 MiB requested).  Skips without
// touching anything when no virtio-mem device is present.
//
// test_vmem_plug_unplug: device protocol (plug, state, unplug, refused
//   ranges, resize, unplug-all) and the page allocator: a plugged block
//   adds 512 managed pages and one online block, unplugging removes them.
// test_vmem_hotplug_migrate: a plugged block serves movable allocations
//   (meshing-pool frames land in it); unplugging it moves those frames
//   out through the meshing pool's relocator (objects keep their
//   addresses and contents, their frames now lie outside the block); a
//   pinned page (movable without a relocator) in the block makes unplug
//   fail with -EBUSY and leaves the block plugged.
module {
  llvm.mlir.global internal constant @msg_fail("vmem test: failed step \00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @skip_none("vmem: no device\00")
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @vmem_present() -> i1
  llvm.func @vmem_config(i64) -> i64
  llvm.func @vmem_plug(i64, i64) -> i64
  llvm.func @vmem_unplug(i64, i64) -> i64
  llvm.func @vmem_unplug_all() -> i64
  llvm.func @vmem_state(i64, i64) -> i64
  llvm.func @vmem_resize() -> i64
  llvm.func @phys_stat(i64) -> i64
  llvm.func @phys_alloc_movable(i64, i64, i64) -> !llvm.ptr
  llvm.func @phys_free(!llvm.ptr)
  llvm.func @mesh_alloc(i64) -> !llvm.ptr
  llvm.func @mesh_stat(i64) -> i64
  llvm.func @free(!llvm.ptr)
  llvm.func @paging_translate(i64) -> i64

  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_vmem_plug_unplug() -> i64 attributes {test.cases = "memio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %two_m = arith.constant 2097152 : i64
    %eight_m = arith.constant 8388608 : i64
    %einval = arith.constant -22 : i64
    %present = llvm.call @vmem_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %bs = llvm.call @vmem_config(%c0) : (i64) -> i64
      %addr = llvm.call @vmem_config(%c2) : (i64) -> i64
      %req = llvm.call @vmem_config(%c6) : (i64) -> i64
      %pl0 = llvm.call @vmem_config(%c5) : (i64) -> i64
      %k1a = arith.cmpi eq, %bs, %two_m : i64
      %k1b = arith.cmpi eq, %req, %eight_m : i64
      %k1c = arith.cmpi eq, %pl0, %c0 : i64
      %k1d = arith.andi %k1a, %k1b : i1
      %k1 = arith.andi %k1d, %k1c : i1
      %f1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
      // The first block starts unplugged; plug it (the driver maps it).
      %s0 = llvm.call @vmem_state(%addr, %c1) : (i64, i64) -> i64
      %k2 = arith.cmpi eq, %s0, %c1 : i64
      %f2 = func.call @t_expect(%f1, %k2, %c2) : (i64, i1, i64) -> i64
      %man0 = llvm.call @phys_stat(%c0) : (i64) -> i64
      %on0 = llvm.call @phys_stat(%c4) : (i64) -> i64
      %e1 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %s1 = llvm.call @vmem_state(%addr, %c1) : (i64, i64) -> i64
      %pl1 = llvm.call @vmem_config(%c5) : (i64) -> i64
      %k3a = arith.cmpi eq, %e1, %c0 : i64
      %k3b = arith.cmpi eq, %s1, %c0 : i64
      %k3c = arith.cmpi eq, %pl1, %two_m : i64
      %k3d = arith.andi %k3a, %k3b : i1
      %k3 = arith.andi %k3d, %k3c : i1
      %f3 = func.call @t_expect(%f2, %k3, %c3) : (i64, i1, i64) -> i64
      // The plugged block went to the page allocator.
      %man1 = llvm.call @phys_stat(%c0) : (i64) -> i64
      %on1 = llvm.call @phys_stat(%c4) : (i64) -> i64
      %dman = arith.subi %man1, %man0 : i64
      %don = arith.subi %on1, %on0 : i64
      %c512 = arith.constant 512 : i64
      %ka = arith.cmpi eq, %dman, %c512 : i64
      %kb = arith.cmpi eq, %don, %c1 : i64
      %wrote = arith.andi %ka, %kb : i1
      %f4 = func.call @t_expect(%f3, %wrote, %c4) : (i64, i1, i64) -> i64
      // Unplugged again: offline first.
      %e3 = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
      %s2 = llvm.call @vmem_state(%addr, %c1) : (i64, i64) -> i64
      %man2 = llvm.call @phys_stat(%c0) : (i64) -> i64
      %k5d = arith.cmpi eq, %e3, %c0 : i64
      %k5e = arith.cmpi eq, %s2, %c1 : i64
      %k5f = arith.cmpi eq, %man2, %man0 : i64
      %k5g = arith.andi %k5d, %k5e : i1
      %k5 = arith.andi %k5g, %k5f : i1
      %f5 = func.call @t_expect(%f4, %k5, %c5) : (i64, i1, i64) -> i64
      // Misaligned / outside / not plugged ranges are refused.
      %one = arith.constant 4096 : i64
      %mis = arith.addi %addr, %one : i64
      %e4 = llvm.call @vmem_plug(%mis, %c1) : (i64, i64) -> i64
      %below = arith.subi %addr, %two_m : i64
      %e5 = llvm.call @vmem_plug(%below, %c1) : (i64, i64) -> i64
      %e6 = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
      %k6a = arith.cmpi eq, %e4, %einval : i64
      %k6b = arith.cmpi eq, %e5, %einval : i64
      %k6c = arith.cmpi eq, %e6, %einval : i64
      %k6e = arith.andi %k6a, %k6b : i1
      %k6 = arith.andi %k6e, %k6c : i1
      %f6 = func.call @t_expect(%f5, %k6, %c6) : (i64, i1, i64) -> i64
      // Resize to the requested 8 MiB: four blocks plugged; then unplug all.
      %e8 = llvm.call @vmem_resize() : () -> i64
      %pl2 = llvm.call @vmem_config(%c5) : (i64) -> i64
      %s3 = llvm.call @vmem_state(%addr, %c4) : (i64, i64) -> i64
      %e9 = llvm.call @vmem_unplug_all() : () -> i64
      %pl3 = llvm.call @vmem_config(%c5) : (i64) -> i64
      %k7a = arith.cmpi eq, %e8, %c0 : i64
      %k7b = arith.cmpi eq, %pl2, %eight_m : i64
      %k7c = arith.cmpi eq, %s3, %c0 : i64
      %k7d = arith.cmpi eq, %e9, %c0 : i64
      %k7e = arith.cmpi eq, %pl3, %c0 : i64
      %k7f = arith.andi %k7a, %k7b : i1
      %k7g = arith.andi %k7c, %k7d : i1
      %k7h = arith.andi %k7f, %k7g : i1
      %k7 = arith.andi %k7h, %k7e : i1
      %c7 = arith.constant 7 : i64
      %f7 = func.call @t_expect(%f6, %k7, %c7) : (i64, i1, i64) -> i64
      %failed = arith.cmpi ne, %f7, %c0 : i64
      scf.if %failed {
        %m = llvm.mlir.addressof @msg_fail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @putu64(%f7) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      %v = arith.select %failed, %c1, %c0 : i64
      scf.yield %v : i64
    } else {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // Whether the frame behind virtual address p lies in [lo, lo + len).
  func.func private @backed_in(%p: !llvm.ptr, %lo: i64, %len: i64) -> i1 {
    %a = llvm.ptrtoint %p : !llvm.ptr to i64
    %pa = llvm.call @paging_translate(%a) : (i64) -> i64
    %ge = arith.cmpi uge, %pa, %lo : i64
    %off = arith.subi %pa, %lo : i64
    %lt = arith.cmpi ult, %off, %len : i64
    %in = arith.andi %ge, %lt : i1
    return %in : i1
  }

  func.func @test_vmem_hotplug_migrate() -> i64 attributes {test.cases = "memio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c48 = arith.constant 48 : i64
    %two_m = arith.constant 2097152 : i64
    %ebusy = arith.constant -16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %present = llvm.call @vmem_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %addr = llvm.call @vmem_config(%c2) : (i64) -> i64
      %e1 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %false_c = arith.constant false
      %pok = arith.cmpi eq, %e1, %c0 : i64
      %f1 = func.call @t_expect(%c0, %pok, %c1) : (i64, i1, i64) -> i64
      // Movable allocations prefer the hot block: allocate meshing-pool
      // objects (tagged with their index) until one is backed by it.
      %n = arith.constant 512 : i64
      %objs = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
      %got:2 = scf.while (%i = %c0, %hit = %false_c) : (i64, i1) -> (i64, i1) {
        %more = arith.cmpi ult, %i, %n : i64
        %t = arith.constant true
        %nohit = arith.xori %hit, %t : i1
        %go = arith.andi %more, %nohit : i1
        scf.condition(%go) %i, %hit : i64, i1
      } do {
      ^bb0(%i: i64, %hit: i1):
        %o = llvm.call @mesh_alloc(%c48) : (i64) -> !llvm.ptr
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %o, %sp : !llvm.ptr, !llvm.ptr
        %tag = arith.addi %i, %two_m : i64
        llvm.store %tag, %o : i64, !llvm.ptr
        %in = func.call @backed_in(%o, %addr, %two_m) : (!llvm.ptr, i64, i64) -> i1
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %in : i64, i1
      }
      %f2 = func.call @t_expect(%f1, %got#1, %c2) : (i64, i1, i64) -> i64
      // Unplug moves the frames out; contents and addresses stay.
      %c4i = arith.constant 4 : i64
      %rel0 = llvm.call @mesh_stat(%c4i) : (i64) -> i64
      %tm0 = native.rdtsc
      %e2 = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
      %tm1 = native.rdtsc
      %rel1 = llvm.call @mesh_stat(%c4i) : (i64) -> i64
      // Batch relocation (mm/phys.mlir migrate_owner): frames moved and
      // the cycles of the whole unplug, two shootdowns per batch.
      %mbm = llvm.mlir.addressof @m_mig : !llvm.ptr
      llvm.call @puts(%mbm) : (!llvm.ptr) -> ()
      %nmv = arith.subi %rel1, %rel0 : i64
      llvm.call @putu64(%nmv) : (i64) -> ()
      %mbi = llvm.mlir.addressof @m_mig_in : !llvm.ptr
      llvm.call @puts(%mbi) : (!llvm.ptr) -> ()
      %tmd = arith.subi %tm1, %tm0 : i64
      llvm.call @putu64(%tmd) : (i64) -> ()
      %mbc = llvm.mlir.addressof @m_vc : !llvm.ptr
      llvm.call @puts(%mbc) : (!llvm.ptr) -> ()
      %ok2 = arith.cmpi eq, %e2, %c0 : i64
      %moved = arith.cmpi ugt, %rel1, %rel0 : i64
      %k3 = arith.andi %ok2, %moved : i1
      %c3 = arith.constant 3 : i64
      %f3 = func.call @t_expect(%f2, %k3, %c3) : (i64, i1, i64) -> i64
      %true = arith.constant true
      %intact = scf.for %i = %c0 to %got#0 step %c1 iter_args(%acc = %true) -> (i1) : i64 {
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %o = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        %v = llvm.load %o : !llvm.ptr -> i64
        %tag = arith.addi %i, %two_m : i64
        %same = arith.cmpi eq, %v, %tag : i64
        %in = func.call @backed_in(%o, %addr, %two_m) : (!llvm.ptr, i64, i64) -> i1
        %out = arith.xori %in, %true : i1
        %good = arith.andi %same, %out : i1
        %a = arith.andi %acc, %good : i1
        llvm.call @free(%o) : (!llvm.ptr) -> ()
        scf.yield %a : i1
      }
      %f4 = func.call @t_expect(%f3, %intact, %c4) : (i64, i1, i64) -> i64
      // A pinned page (movable, no relocator) makes the block busy.
      %e3 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %pin = llvm.call @phys_alloc_movable(%c0, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
      %pinned = func.call @backed_in_pa(%pin, %addr, %two_m) : (!llvm.ptr, i64, i64) -> i1
      %e4 = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
      %s4 = llvm.call @vmem_state(%addr, %c1) : (i64, i64) -> i64
      %busy = arith.cmpi eq, %e4, %ebusy : i64
      %still = arith.cmpi eq, %s4, %c0 : i64
      %k5a = arith.andi %pinned, %busy : i1
      %k5 = arith.andi %k5a, %still : i1
      %c5 = arith.constant 5 : i64
      %f5 = func.call @t_expect(%f4, %k5, %c5) : (i64, i1, i64) -> i64
      llvm.call @phys_free(%pin) : (!llvm.ptr) -> ()
      %e5 = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
      %k6 = arith.cmpi eq, %e5, %c0 : i64
      %c6 = arith.constant 6 : i64
      %f6 = func.call @t_expect(%f5, %k6, %c6) : (i64, i1, i64) -> i64
      %failed = arith.cmpi ne, %f6, %c0 : i64
      scf.if %failed {
        %m = llvm.mlir.addressof @msg_fail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @putu64(%f6) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      %v = arith.select %failed, %c1, %c0 : i64
      scf.yield %v : i64
    } else {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // Whether the identity-mapped block p lies in [lo, lo + len).
  func.func private @backed_in_pa(%p: !llvm.ptr, %lo: i64, %len: i64) -> i1 {
    %pa = llvm.ptrtoint %p : !llvm.ptr to i64
    %ge = arith.cmpi uge, %pa, %lo : i64
    %off = arith.subi %pa, %lo : i64
    %lt = arith.cmpi ult, %off, %len : i64
    %in = arith.andi %ge, %lt : i1
    return %in : i1
  }

  // test_vmem_range: four blocks plugged (and unplugged) one request
  // and one block at a time (the serial reference) and as one range (one
  // PLUG request, the blocks onlined by apply_list) leave the same state:
  // +4 x 512 managed pages, +4 online blocks, the range plugged.  Then,
  // with the whole region requested, ranges of 1 to 128 blocks plugged and
  // unplugged (range_bench, 14) and a range of 64 blocks checked
  // (range_check, 150 + its step).  Then vmem_resize both ways, the
  // requested size set by the host (tools/vmem_ctl.py; the device NACKs
  // plugging past requested_size, so only the host can make the driver
  // shrink): 16 MiB requested, one PLUG of the 8 blocks (grow_step); 4 MiB
  // requested, 6 blocks offlined and unplugged as one run (shrink_step);
  // then everything unplugged and 8 MiB restored for the other tests (13).
  // Prints "bench: vmem 4 blocks plug <serial> -> <range> cycles, unplug
  // <serial> -> <range> cycles".
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.mlir.global internal constant @m_req("vmem: test requested \00")
  // Asks the host for requested_size `bytes` and waits (at most 30 s)
  // until the device reports it.
  func.func private @host_requested(%bytes: i64) -> i1 {
    %c6 = arith.constant 6 : i64
    %ms1 = arith.constant 1000000 : i64
    %span = arith.constant 30000000000 : i64
    %true = arith.constant true
    %m = llvm.mlir.addressof @m_req : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%bytes) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %span : i64
    %ok = scf.while : () -> i1 {
      %v = llvm.call @vmem_config(%c6) : (i64) -> i64
      %done = arith.cmpi eq, %v, %bytes : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sgt, %now, %dl : i64
      %stop = arith.ori %done, %late : i1
      %cont = arith.xori %stop, %true : i1
      scf.if %cont {
        %s = llvm.call @sleep_ns(%ms1) : (i64) -> i1
      }
      scf.condition(%cont) %done : i1
    } do {
    ^bb0(%d: i1):
      scf.yield
    }
    return %ok : i1
  }
  llvm.mlir.global internal constant @m_mig("bench: vmem unplug moved \00")
  llvm.mlir.global internal constant @m_mig_in(" mesh frames in \00")
  llvm.mlir.global internal constant @m_vb("bench: vmem 4 blocks plug \00")
  llvm.mlir.global internal constant @m_va(" -> \00")
  llvm.mlir.global internal constant @m_vu(" cycles, unplug \00")
  llvm.mlir.global internal constant @m_vc(" cycles\0A\00")
  llvm.mlir.global internal constant @m_rb("bench: vmem range \00")
  llvm.mlir.global internal constant @m_rp(" blocks plug \00")
  llvm.mlir.global internal constant @m_ru(" unplug \00")
  // The data behind apply_list's design (virtio/mem.mlir header: block
  // after block, tasks per block measured slower): ranges of k = 1..128
  // blocks (@bench_k, those that fit the region) plugged and unplugged as
  // one request each, best of 3: "bench: vmem range <k> blocks plug
  // <cycles> unplug <cycles>".  Needs requested_size >= the region and
  // every block unplugged; leaves them so.  Returns 0 or the first failed
  // plug or unplug.
  llvm.mlir.global internal constant @bench_k(dense<[1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]> : tensor<13xi64>) {addr_space = 0 : i32} : !llvm.array<13 x i64>
  func.func private @range_bench(%addr: i64, %nblocks: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c13 = arith.constant 13 : i64
    %max = arith.constant 9223372036854775807 : i64
    %mb = llvm.mlir.addressof @m_rb : !llvm.ptr
    %mp = llvm.mlir.addressof @m_rp : !llvm.ptr
    %mu = llvm.mlir.addressof @m_ru : !llvm.ptr
    %mc = llvm.mlir.addressof @m_vc : !llvm.ptr
    %tab = llvm.mlir.addressof @bench_k : !llvm.ptr
    %err = scf.for %j = %c0 to %c13 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %kp = llvm.getelementptr %tab[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %fits = arith.cmpi ule, %k, %nblocks : i64
      %ej = scf.if %fits -> (i64) {
        %b:3 = scf.for %r = %c0 to %c3 step %c1 iter_args(%bp = %max, %bu = %max, %ee = %e) -> (i64, i64, i64) : i64 {
          %t0 = native.rdtsc
          %ep = llvm.call @vmem_plug(%addr, %k) : (i64, i64) -> i64
          %t1 = native.rdtsc
          %eu = llvm.call @vmem_unplug(%addr, %k) : (i64, i64) -> i64
          %t2 = native.rdtsc
          %dp = arith.subi %t1, %t0 : i64
          %du = arith.subi %t2, %t1 : i64
          %bp1 = arith.minui %bp, %dp : i64
          %bu1 = arith.minui %bu, %du : i64
          %first = arith.cmpi eq, %ee, %c0 : i64
          %epu = arith.ori %ep, %eu : i64
          %e1 = arith.select %first, %epu, %ee : i64
          scf.yield %bp1, %bu1, %e1 : i64, i64, i64
        }
        llvm.call @puts(%mb) : (!llvm.ptr) -> ()
        llvm.call @putu64(%k) : (i64) -> ()
        llvm.call @puts(%mp) : (!llvm.ptr) -> ()
        llvm.call @putu64(%b#0) : (i64) -> ()
        llvm.call @puts(%mu) : (!llvm.ptr) -> ()
        llvm.call @putu64(%b#1) : (i64) -> ()
        llvm.call @puts(%mc) : (!llvm.ptr) -> ()
        scf.yield %b#2 : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %ej : i64
    }
    return %err : i64
  }
  // A range of n = 64 blocks from block 3 plugged as one PLUG and unplugged
  // as one UNPLUG.  Checks the device's STATE (range plugged, the range
  // with its two neighbours mixed), the driver's bitmap at the edges (the
  // neighbours refuse UNPLUG as not plugged, the range's last block refuses
  // PLUG as plugged), plugged_size, the allocator (+n x 512 managed pages,
  // +n online blocks), and the memory: n order-9 movable allocations land
  // in n distinct blocks of the range and every word written reads back;
  // after the unplug everything is back to the start.  Needs
  // requested_size >= the region and every block unplugged; leaves them
  // so.  Returns 0 or the failed step.
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  func.func private @range_check(%addr: i64, %bs: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %n = arith.constant 64 : i64
    %c512 = arith.constant 512 : i64
    %einval = arith.constant -22 : i64
    %pat = arith.constant 6510615555426900570 : i64
    %true = arith.constant true
    %man0 = llvm.call @phys_stat(%c0) : (i64) -> i64
    %on0 = llvm.call @phys_stat(%c4) : (i64) -> i64
    %pl0 = llvm.call @vmem_config(%c5) : (i64) -> i64
    %o3 = arith.muli %bs, %c3 : i64
    %a0 = arith.addi %addr, %o3 : i64
    %below = arith.subi %a0, %bs : i64
    %len = arith.muli %n, %bs : i64
    %above = arith.addi %a0, %len : i64
    %last = arith.subi %above, %bs : i64
    %e1 = llvm.call @vmem_plug(%a0, %n) : (i64, i64) -> i64
    %f2 = func.call @t_expect_eq(%c0, %e1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    // Device state and plugged size.
    %s1 = llvm.call @vmem_state(%a0, %n) : (i64, i64) -> i64
    %n2 = arith.addi %n, %c2 : i64
    %s2 = llvm.call @vmem_state(%below, %n2) : (i64, i64) -> i64
    %pl1 = llvm.call @vmem_config(%c5) : (i64) -> i64
    %pl0n = arith.addi %pl0, %len : i64
    %f3a = func.call @t_expect_eq(%f2, %s1, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %f3b = func.call @t_expect_eq(%f3a, %s2, %c2, %c3) : (i64, i64, i64, i64) -> i64
    %f3 = func.call @t_expect_eq(%f3b, %pl1, %pl0n, %c3) : (i64, i64, i64, i64) -> i64
    // Allocator: every block onlined.
    %man1 = llvm.call @phys_stat(%c0) : (i64) -> i64
    %on1 = llvm.call @phys_stat(%c4) : (i64) -> i64
    %dman = arith.subi %man1, %man0 : i64
    %don = arith.subi %on1, %on0 : i64
    %wman = arith.muli %n, %c512 : i64
    %f4a = func.call @t_expect_eq(%f3, %dman, %wman, %c4) : (i64, i64, i64, i64) -> i64
    %f4 = func.call @t_expect_eq(%f4a, %don, %n, %c4) : (i64, i64, i64, i64) -> i64
    // Driver bitmap at the edges.
    %u1 = llvm.call @vmem_unplug(%below, %c1) : (i64, i64) -> i64
    %u2 = llvm.call @vmem_unplug(%above, %c1) : (i64, i64) -> i64
    %p3 = llvm.call @vmem_plug(%last, %c1) : (i64, i64) -> i64
    %f5a = func.call @t_expect_eq(%f4, %u1, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %f5b = func.call @t_expect_eq(%f5a, %u2, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %f5 = func.call @t_expect_eq(%f5b, %p3, %einval, %c5) : (i64, i64, i64, i64) -> i64
    // The memory: one 2 MiB movable allocation per block (pinned: owner
    // 0), each in its own block of the range, written and read back.
    // n block pointers, then n seen flags.
    %n9 = arith.muli %n, %c9 : i64
    %ptrs = llvm.call @alloc_zeroed(%n9) : (i64) -> !llvm.ptr
    %n8 = arith.muli %n, %c8 : i64
    %seen = llvm.getelementptr %ptrs[%n8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z8 = arith.constant 0 : i8
    %one8 = arith.constant 1 : i8
    // Only when the range was plugged (the allocations would come from
    // boot RAM otherwise).
    %plugged = arith.cmpi eq, %e1, %c0 : i64
    %na = arith.select %plugged, %n, %c0 : i64
    %placed = scf.for %i = %c0 to %na step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %p = llvm.call @phys_alloc_movable(%c9, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
      %sp = llvm.getelementptr %ptrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %p, %sp : !llvm.ptr, !llvm.ptr
      %in = func.call @backed_in_pa(%p, %a0, %len) : (!llvm.ptr, i64, i64) -> i1
      %fresh = scf.if %in -> (i1) {
        %pa = llvm.ptrtoint %p : !llvm.ptr to i64
        %off = arith.subi %pa, %a0 : i64
        %blk = arith.divui %off, %bs : i64
        %bp = llvm.getelementptr %seen[%blk] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %was = llvm.load %bp : !llvm.ptr -> i8
        llvm.store %one8, %bp : i8, !llvm.ptr
        %new = arith.cmpi eq, %was, %z8 : i8
        scf.yield %new : i1
      } else {
        scf.yield %in : i1
      }
      %a = arith.andi %acc, %fresh : i1
      scf.yield %a : i1
    }
    %f6 = func.call @t_expect(%f5, %placed, %c6) : (i64, i1, i64) -> i64
    %words = arith.divui %bs, %c8 : i64
    scf.for %i = %c0 to %na step %c1 : i64 {
      %sp = llvm.getelementptr %ptrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %nz = llvm.ptrtoint %p : !llvm.ptr to i64
      %ok = arith.cmpi ne, %nz, %c0 : i64
      scf.if %ok {
        scf.for %w = %c0 to %words step %c1 : i64 {
          %wp = llvm.getelementptr %p[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %wa = llvm.ptrtoint %wp : !llvm.ptr to i64
          %v = arith.xori %wa, %pat : i64
          llvm.store %v, %wp : i64, !llvm.ptr
        }
      }
    }
    %intact = scf.for %i = %c0 to %na step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %sp = llvm.getelementptr %ptrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %nz = llvm.ptrtoint %p : !llvm.ptr to i64
      %ok = arith.cmpi ne, %nz, %c0 : i64
      %good = scf.if %ok -> (i1) {
        %all = scf.for %w = %c0 to %words step %c1 iter_args(%g = %true) -> (i1) : i64 {
          %wp = llvm.getelementptr %p[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %wa = llvm.ptrtoint %wp : !llvm.ptr to i64
          %want = arith.xori %wa, %pat : i64
          %v = llvm.load %wp : !llvm.ptr -> i64
          %eq = arith.cmpi eq, %v, %want : i64
          %g1 = arith.andi %g, %eq : i1
          scf.yield %g1 : i1
        }
        llvm.call @phys_free(%p) : (!llvm.ptr) -> ()
        scf.yield %all : i1
      } else {
        scf.yield %ok : i1
      }
      %a = arith.andi %acc, %good : i1
      scf.yield %a : i1
    }
    %f7 = func.call @t_expect(%f6, %intact, %c7) : (i64, i1, i64) -> i64
    // One UNPLUG of the range, offlined in parallel: back to the start.
    %e2 = llvm.call @vmem_unplug(%a0, %n) : (i64, i64) -> i64
    %s3 = llvm.call @vmem_state(%a0, %n) : (i64, i64) -> i64
    %man2 = llvm.call @phys_stat(%c0) : (i64) -> i64
    %on2 = llvm.call @phys_stat(%c4) : (i64) -> i64
    %pl2 = llvm.call @vmem_config(%c5) : (i64) -> i64
    %f8a = func.call @t_expect_eq(%f7, %e2, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %f8b = func.call @t_expect_eq(%f8a, %s3, %c1, %c8) : (i64, i64, i64, i64) -> i64
    %f8c = func.call @t_expect_eq(%f8b, %man2, %man0, %c8) : (i64, i64, i64, i64) -> i64
    %f8d = func.call @t_expect_eq(%f8c, %on2, %on0, %c8) : (i64, i64, i64, i64) -> i64
    %f8 = func.call @t_expect_eq(%f8d, %pl2, %pl0, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%ptrs) : (!llvm.ptr) -> ()
    return %f8 : i64
  }
  func.func private @plug_each(%addr: i64, %bs: i64, %n: i64, %plug: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %bs : i64
      %a = arith.addi %addr, %o : i64
      %x = scf.if %plug -> (i64) {
        %v = llvm.call @vmem_plug(%a, %c1) : (i64, i64) -> i64
        scf.yield %v : i64
      } else {
        %v = llvm.call @vmem_unplug(%a, %c1) : (i64, i64) -> i64
        scf.yield %v : i64
      }
      %first = arith.cmpi eq, %acc, %c0 : i64
      %r = arith.select %first, %x, %acc : i64
      scf.yield %r : i64
    }
    return %e : i64
  }
  func.func @test_vmem_range() -> i64 attributes {test.cases = "memio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %true = arith.constant true
    %false = arith.constant false
    %present = llvm.call @vmem_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %bs = llvm.call @vmem_config(%c0) : (i64) -> i64
      %addr = llvm.call @vmem_config(%c2) : (i64) -> i64
      %man0 = llvm.call @phys_stat(%c0) : (i64) -> i64
      %on0 = llvm.call @phys_stat(%c4) : (i64) -> i64
      %c2048 = arith.constant 2048 : i64
      // Serial reference.
      %t0 = native.rdtsc
      %e1 = func.call @plug_each(%addr, %bs, %c4, %true) : (i64, i64, i64, i1) -> i64
      %t1 = native.rdtsc
      %man1 = llvm.call @phys_stat(%c0) : (i64) -> i64
      %on1 = llvm.call @phys_stat(%c4) : (i64) -> i64
      %st1 = llvm.call @vmem_state(%addr, %c4) : (i64, i64) -> i64
      %t2 = native.rdtsc
      %e2 = func.call @plug_each(%addr, %bs, %c4, %false) : (i64, i64, i64, i1) -> i64
      %t3 = native.rdtsc
      // One range.
      %t4 = native.rdtsc
      %e3 = llvm.call @vmem_plug(%addr, %c4) : (i64, i64) -> i64
      %t5 = native.rdtsc
      %man2 = llvm.call @phys_stat(%c0) : (i64) -> i64
      %on2 = llvm.call @phys_stat(%c4) : (i64) -> i64
      %st2 = llvm.call @vmem_state(%addr, %c4) : (i64, i64) -> i64
      %t6 = native.rdtsc
      %e4 = llvm.call @vmem_unplug(%addr, %c4) : (i64, i64) -> i64
      %t7 = native.rdtsc
      %man3 = llvm.call @phys_stat(%c0) : (i64) -> i64
      %on3 = llvm.call @phys_stat(%c4) : (i64) -> i64
      %dm1 = arith.subi %man1, %man0 : i64
      %do1 = arith.subi %on1, %on0 : i64
      %dm2 = arith.subi %man2, %man0 : i64
      %do2 = arith.subi %on2, %on0 : i64
      %k1 = arith.cmpi eq, %e1, %c0 : i64
      %k2 = arith.cmpi eq, %e2, %c0 : i64
      %k3 = arith.cmpi eq, %e3, %c0 : i64
      %k4 = arith.cmpi eq, %e4, %c0 : i64
      %k5 = arith.cmpi eq, %dm1, %c2048 : i64
      %k6 = arith.cmpi eq, %dm2, %dm1 : i64
      %k7 = arith.cmpi eq, %do1, %c4 : i64
      %k8 = arith.cmpi eq, %do2, %do1 : i64
      %k9 = arith.cmpi eq, %st1, %c0 : i64
      %k10 = arith.cmpi eq, %st2, %st1 : i64
      %k11 = arith.cmpi eq, %man3, %man0 : i64
      %k12 = arith.cmpi eq, %on3, %on0 : i64
      %f1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
      %f2 = func.call @t_expect(%f1, %k2, %c2) : (i64, i1, i64) -> i64
      %c3 = arith.constant 3 : i64
      %f3 = func.call @t_expect(%f2, %k3, %c3) : (i64, i1, i64) -> i64
      %f4 = func.call @t_expect(%f3, %k4, %c4) : (i64, i1, i64) -> i64
      %f5 = func.call @t_expect(%f4, %k5, %c5) : (i64, i1, i64) -> i64
      %f6 = func.call @t_expect(%f5, %k6, %c6) : (i64, i1, i64) -> i64
      %c7 = arith.constant 7 : i64
      %f7 = func.call @t_expect(%f6, %k7, %c7) : (i64, i1, i64) -> i64
      %c8 = arith.constant 8 : i64
      %f8 = func.call @t_expect(%f7, %k8, %c8) : (i64, i1, i64) -> i64
      %c9 = arith.constant 9 : i64
      %f9 = func.call @t_expect(%f8, %k9, %c9) : (i64, i1, i64) -> i64
      %c10 = arith.constant 10 : i64
      %f10 = func.call @t_expect(%f9, %k10, %c10) : (i64, i1, i64) -> i64
      %c11 = arith.constant 11 : i64
      %f11 = func.call @t_expect(%f10, %k11, %c11) : (i64, i1, i64) -> i64
      %c12 = arith.constant 12 : i64
      %f12 = func.call @t_expect(%f11, %k12, %c12) : (i64, i1, i64) -> i64
      // vmem_resize both ways, the requested size from the host.
      %mib4 = arith.constant 4194304 : i64
      %mib8 = arith.constant 8388608 : i64
      %mib16 = arith.constant 16777216 : i64
      %usable = llvm.call @vmem_config(%c4) : (i64) -> i64
      %nblocks = arith.divui %usable, %bs : i64
      %h0 = func.call @host_requested(%usable) : (i64) -> i1
      %rbe = func.call @range_bench(%addr, %nblocks) : (i64, i64) -> i64
      %pce = func.call @range_check(%addr, %bs) : (i64, i64) -> i64
      %h1a = func.call @host_requested(%mib16) : (i64) -> i1
      %h1 = arith.andi %h0, %h1a : i1
      %e5 = llvm.call @vmem_resize() : () -> i64
      %pl5 = llvm.call @vmem_config(%c5) : (i64) -> i64
      %h2 = func.call @host_requested(%mib4) : (i64) -> i1
      %e6 = llvm.call @vmem_resize() : () -> i64
      %pl6 = llvm.call @vmem_config(%c5) : (i64) -> i64
      %e7 = llvm.call @vmem_unplug_all() : () -> i64
      %h3 = func.call @host_requested(%mib8) : (i64) -> i1
      %man4 = llvm.call @phys_stat(%c0) : (i64) -> i64
      %k13a = arith.cmpi eq, %e5, %c0 : i64
      %k13b = arith.cmpi eq, %e6, %c0 : i64
      %k13c = arith.cmpi eq, %e7, %c0 : i64
      %k13d = arith.cmpi eq, %pl5, %mib16 : i64
      %k13e = arith.cmpi eq, %pl6, %mib4 : i64
      %k13f = arith.cmpi eq, %man4, %man0 : i64
      %h12 = arith.andi %h1, %h2 : i1
      %h123 = arith.andi %h12, %h3 : i1
      %k13g = arith.andi %k13a, %k13b : i1
      %k13h = arith.andi %k13c, %k13d : i1
      %k13i = arith.andi %k13e, %k13f : i1
      %k13j = arith.andi %k13g, %k13h : i1
      %k13k = arith.andi %k13i, %h123 : i1
      %k13 = arith.andi %k13j, %k13k : i1
      %c13 = arith.constant 13 : i64
      %f13a = func.call @t_expect(%f12, %k13, %c13) : (i64, i1, i64) -> i64
      %k14 = arith.cmpi eq, %rbe, %c0 : i64
      %c14 = arith.constant 14 : i64
      %f13b = func.call @t_expect(%f13a, %k14, %c14) : (i64, i1, i64) -> i64
      // 150 + the failed step of range_check.
      %k15 = arith.cmpi eq, %pce, %c0 : i64
      %c150 = arith.constant 150 : i64
      %c15 = arith.addi %c150, %pce : i64
      %f13 = func.call @t_expect(%f13b, %k15, %c15) : (i64, i1, i64) -> i64
      %mb = llvm.mlir.addressof @m_vb : !llvm.ptr
      %ma = llvm.mlir.addressof @m_va : !llvm.ptr
      %mu = llvm.mlir.addressof @m_vu : !llvm.ptr
      %mc = llvm.mlir.addressof @m_vc : !llvm.ptr
      %d0 = arith.subi %t1, %t0 : i64
      %d1 = arith.subi %t3, %t2 : i64
      %d2 = arith.subi %t5, %t4 : i64
      %d3 = arith.subi %t7, %t6 : i64
      llvm.call @puts(%mb) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d0) : (i64) -> ()
      llvm.call @puts(%ma) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d2) : (i64) -> ()
      llvm.call @puts(%mu) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d1) : (i64) -> ()
      llvm.call @puts(%ma) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d3) : (i64) -> ()
      llvm.call @puts(%mc) : (!llvm.ptr) -> ()
      %failed = arith.cmpi ne, %f13, %c0 : i64
      scf.if %failed {
        %m = llvm.mlir.addressof @msg_fail : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        llvm.call @putu64(%f13) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      %v = arith.select %failed, %c1, %c0 : i64
      scf.yield %v : i64
    } else {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
