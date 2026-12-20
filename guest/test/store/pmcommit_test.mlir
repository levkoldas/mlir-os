// The pmem metadata write-back of a store commit (store/store_log.mlir
// st_pm_write, virtio/pmem.mlir pmem_writeback), case store-pmem.
//
//   test_store_pmem_fence  64 blocks of 4 KiB copied into a scratch area of
//       the pmem region ([256 KiB, 512 KiB): outside the pmem test's pages
//       and the store's window): each followed by its own CLWB + SFENCE
//       (pmem_writeback and a fence, the per-block form) against each written back with
//       pmem_writeback and one SFENCE after the last (the commit's form),
//       alternating, 8 rounds; then a pmem-backed volume commits 6 rounds
//       of 32 new 4 KiB objects on 2 shards (store_sync: node and record
//       blocks into the window, one FLUSH each phase).  The scratch blocks
//       read back; prints the best and the median of each form and of the
//       commits.
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("pmcommit test: no r0store disk or pmem device\0A\00")
  llvm.mlir.global internal constant @m_blk("store pmem write-back: blocks 64 per_block_fence best_ns \00")
  llvm.mlir.global internal constant @m_med(" median_ns \00")
  llvm.mlir.global internal constant @m_one(" one_fence best_ns \00")
  llvm.mlir.global internal constant @m_com("store pmem commit: objects 32 best_ns \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @pmem_size() -> i64
  llvm.func @pmem_get(i64, i64) -> !llvm.ptr
  llvm.func @pmem_put()
  llvm.func @pmem_writeback(!llvm.ptr, i64)
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @sort_u64(!llvm.ptr, i64)

  // Copies src (64 x 4 KiB) into dst block by block; per-block fences
  // (one) or write-backs with one fence at the end (two).  Wall ns.
  func.func private @blocks(%dst: !llvm.ptr, %src: !llvm.ptr, %one: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %o = arith.muli %i, %c4096 : i64
      %d = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%d, %s, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.if %one {
        llvm.call @pmem_writeback(%d, %c4096) : (!llvm.ptr, i64) -> ()
      } else {
        llvm.call @pmem_writeback(%d, %c4096) : (!llvm.ptr, i64) -> ()
        io.device_fence store_store persistent
      }
    }
    scf.if %one {
      io.device_fence store_store persistent
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    return %dt : i64
  }

  // Prints "<label best> <best> median_ns <median>" of n sorted samples.
  func.func private @say(%label: !llvm.ptr, %v: !llvm.ptr, %n: i64, %div: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    llvm.call @sort_u64(%v, %n) : (!llvm.ptr, i64) -> ()
    %b = llvm.load %v : !llvm.ptr -> i64
    %h = arith.divui %n, %c2 : i64
    %mp = llvm.getelementptr %v[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %m = llvm.load %mp : !llvm.ptr -> i64
    %bd = arith.divui %b, %div : i64
    %md = arith.divui %m, %div : i64
    llvm.call @puts(%label) : (!llvm.ptr) -> ()
    llvm.call @putu64(%bd) : (i64) -> ()
    %mm = llvm.mlir.addressof @m_med : !llvm.ptr
    llvm.call @puts(%mm) : (!llvm.ptr) -> ()
    llvm.call @putu64(%md) : (i64) -> ()
    return
  }

  func.func @test_store_pmem_fence() -> i64 attributes {test.cases = "store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c4096 = arith.constant 4096 : i64
    %mib = arith.constant 1048576 : i64
    %c2mib = arith.constant 2097152 : i64
    %area = arith.constant 262144 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %nodev = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %pms = llvm.call @pmem_size() : () -> i64
    %small = arith.cmpi ult, %pms, %c2mib : i64
    %skip = arith.ori %nodev, %small : i1
    %r = scf.if %skip -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    } else {
      %src = llvm.call @alloc(%area) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%src, %c0, %area, %c3, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %dst = llvm.call @pmem_get(%area, %area) : (i64, i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %dst, %null : !llvm.ptr
      %e0 = llvm.call @t_expect(%c0, %got, %c1) : (i64, i1, i64) -> i64
      %e1 = scf.if %got -> (i64) {
        %per = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
        %bat = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
        %t = arith.constant true
        %f = arith.constant false
        scf.for %k = %c0 to %c8 step %c1 : i64 {
          %a = func.call @blocks(%dst, %src, %f) : (!llvm.ptr, !llvm.ptr, i1) -> i64
          %b = func.call @blocks(%dst, %src, %t) : (!llvm.ptr, !llvm.ptr, i1) -> i64
          %pa = llvm.getelementptr %per[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %a, %pa : i64, !llvm.ptr
          %pb = llvm.getelementptr %bat[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %b, %pb : i64, !llvm.ptr
        }
        %mc = llvm.call @memcmp(%dst, %src, %area) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        llvm.call @pmem_put() : () -> ()
        %z32 = arith.constant 0 : i32
        %same = arith.cmpi eq, %mc, %z32 : i32
        %m0 = llvm.mlir.addressof @m_blk : !llvm.ptr
        func.call @say(%m0, %per, %c8, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %m1 = llvm.mlir.addressof @m_one : !llvm.ptr
        func.call @say(%m1, %bat, %c8, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
        llvm.call @puts(%nl) : (!llvm.ptr) -> ()
        %x = llvm.call @t_expect(%e0, %same, %c2) : (i64, i1, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %e0 : i64
      }
      llvm.call @free(%src) : (!llvm.ptr) -> ()
      // Commits on a pmem-backed volume (window [1 MiB, size)).
      %len = arith.subi %pms, %mib : i64
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c2, %mib, %len, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %fr, %c0 : i64
      %e2 = llvm.call @t_expect(%e1, %fok, %c3) : (i64, i1, i64) -> i64
      %e3 = scf.if %fok -> (i64) {
        %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
        %ts = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
        %ec = scf.for %k = %c0 to %c6 step %c1 iter_args(%e = %e2) -> (i64) : i64 {
          %eo = scf.for %j = %c0 to %c32 step %c1 iter_args(%ea = %e) -> (i64) : i64 {
            %kk = arith.muli %k, %c32 : i64
            %seed0 = arith.addi %kk, %j : i64
            %seed = arith.addi %seed0, %c1 : i64
            llvm.call @stt_fill(%buf, %c0, %c4096, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
            %shd = arith.remui %j, %c2 : i64
            %id = llvm.call @obj_create(%st, %shd, %buf, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %idok = arith.cmpi sgt, %id, %c0 : i64
            %x = llvm.call @t_expect(%ea, %idok, %c4) : (i64, i1, i64) -> i64
            scf.yield %x : i64
          }
          %t0 = llvm.call @monotonic_ns() : () -> i64
          %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
          %t1 = llvm.call @monotonic_ns() : () -> i64
          %dt = arith.subi %t1, %t0 : i64
          %tp = llvm.getelementptr %ts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %dt, %tp : i64, !llvm.ptr
          %syok = arith.cmpi eq, %sy, %c0 : i64
          %c5 = arith.constant 5 : i64
          %x = llvm.call @t_expect(%eo, %syok, %c5) : (i64, i1, i64) -> i64
          scf.yield %x : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %m2 = llvm.mlir.addressof @m_com : !llvm.ptr
        func.call @say(%m2, %ts, %c6, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
        llvm.call @puts(%nl) : (!llvm.ptr) -> ()
        %tr = arith.constant true
        %u = llvm.call @store_unmount(%st, %tr) : (!llvm.ptr, i1) -> i64
        scf.yield %ec : i64
      } else {
        scf.yield %e2 : i64
      }
      scf.yield %e3 : i64
    }
    return %r : i64
  }
}
