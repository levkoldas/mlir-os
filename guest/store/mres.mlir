// Bounded memory reserve for reclamation (spec §41.9: "Maintain a reserve
// that can hold relocation output and critical commit metadata even under
// pressure"; §6.6: reserve enough already allocated request state to
// finish outstanding operations and perform necessary reclaim).
//
// The cleaner relocates each shard's part of a pass in its own task
// (store/cleaner.mlir clean_task, all shards of the volume at once), and
// inside a shard prepares the extents of a wave in parallel (read, check,
// recompress or seal; clean_shard), each relocation holding one stored-
// extent buffer while it reads, re-appends and frees an extent.  The
// cleaner is what frees space under pressure, so its reads must not
// depend on the heap: at mount the volume sets aside buffers of
// @CHUNK_MAX + @SEAL_OVERHEAD bytes (the largest stored extent), shards x
// compress width of them, at most @MRES_MAX, and every wave takes its
// buffers in one call (st_mres_take: it waits only while the reserve is
// empty, then takes as many as are free, up to what it asked for) and
// gives each back after its extent was re-appended (st_mres_free).  A wave
// never waits for more buffers while it holds some, so the holder of every
// buffer finishes its wave (no deadlock), and when the heap could not
// supply them all at mount, fewer buffers only narrow the waves.  The
// reserve is shared by the shards (cross-shard reclaim), bounded, and also
// spares the heap one large allocation per relocated extent.  This is the
// element pool of Linux mempools (mm/mempool.c: preallocated elements,
// sleep until one is freed), taken in batches.
//
//   st_mres_init(st) -> 0 | -ENOMEM     (st_create; -ENOMEM when no
//       buffer could be allocated, and the volume is not created)
//   st_mres_free_all(st)                (st_destroy; no buffer in use)
//   st_mres_take(st, want, out) -> got: 1 <= got <= want buffers into
//       out[] (want >= 1; may block until one is free)
//   st_mres_bsize(st) -> bytes per buffer
//   st_mres_free(st, p)                 a buffer from st_mres_take (heap
//       buffers allowed, null allowed)
//   st_mres_stat(st, k) -> 0 buffers in the reserve, 1 buffers handed out,
//       2 takers that waited, 3 buffers free now | -EINVAL
// Complexity: take O(got) plus any wait, free O(@MRES_MAX) (the ownership
// test); space min(shards x width, @MRES_MAX) x (@CHUNK_MAX +
// @SEAL_OVERHEAD) bytes.
module {
  llvm.func @st_compress_width(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)

  func.func @st_mres_init(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ch = layout.constant @CHUNK_MAX
    %ov = layout.constant @SEAL_OVERHEAD
    %max = layout.constant @MRES_MAX
    %bs = arith.addi %ch, %ov : i64
    %msz = layout.size @mres
    %m = llvm.call @alloc_zeroed(%msz) : (i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %m, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      scf.yield %enomem : i64
    } else {
      %w = layout.addr %m, @mres::@wait : !llvm.ptr
      llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      layout.store %bs, %m, @mres::@bsize : i64, !llvm.ptr
      layout.store %m, %s, @store::@mres : !llvm.ptr, !llvm.ptr
      %ns = layout.load %s, @store::@nshards : !llvm.ptr -> i64
      %wd = llvm.call @st_compress_width(%s) : (!llvm.ptr) -> i64
      %nw = arith.muli %ns, %wd : i64
      %want = arith.minui %nw, %max : i64
      %got = scf.for %i = %c0 to %want step %c1 iter_args(%n = %c0) -> (i64) : i64 {
        %b = llvm.call @alloc(%bs) : (i64) -> !llvm.ptr
        %ok = llvm.icmp "ne" %b, %null : !llvm.ptr
        %n2 = scf.if %ok -> (i64) {
          layout.store %b, %m, @mres::@free[%n] : !llvm.ptr, !llvm.ptr
          layout.store %b, %m, @mres::@all[%n] : !llvm.ptr, !llvm.ptr
          %n1 = arith.addi %n, %c1 : i64
          scf.yield %n1 : i64
        } else {
          scf.yield %n : i64
        }
        scf.yield %n2 : i64
      }
      layout.store %got, %m, @mres::@cap : i64, !llvm.ptr
      layout.store %got, %m, @mres::@nfree : i64, !llvm.ptr
      %none = arith.cmpi eq, %got, %c0 : i64
      %x = arith.select %none, %enomem, %c0 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @st_mres_free_all(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = layout.load %s, @store::@mres : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %m, %null : !llvm.ptr
    scf.if %has {
      %cap = layout.load %m, @mres::@cap : !llvm.ptr -> i64
      scf.for %i = %c0 to %cap step %c1 : i64 {
        %b = layout.load %m, @mres::@all[%i] : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%b) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%m) : (!llvm.ptr) -> ()
      layout.store %null, %s, @store::@mres : !llvm.ptr, !llvm.ptr
    }
    return
  }

  func.func @st_mres_bsize(%s: !llvm.ptr) -> i64 {
    %m = layout.load %s, @store::@mres : !llvm.ptr -> !llvm.ptr
    %bs = layout.load %m, @mres::@bsize : !llvm.ptr -> i64
    return %bs : i64
  }
  func.func @st_mres_take(%s: !llvm.ptr, %want: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = layout.load %s, @store::@mres : !llvm.ptr -> !llvm.ptr
    %l = layout.addr %m, @mres::@lock : !llvm.ptr
    %w = layout.addr %m, @mres::@wait : !llvm.ptr
    // (buffers taken, waited)
    %got:2 = scf.while (%k = %c0, %waited = %c0) : (i64, i64) -> (i64, i64) {
      %none = arith.cmpi eq, %k, %c0 : i64
      scf.condition(%none) %k, %waited : i64, i64
    } do {
    ^bb0(%k0: i64, %w0: i64):
      %fl = llvm.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
      %nf = layout.load %m, @mres::@nfree : !llvm.ptr -> i64
      %take = arith.minui %nf, %want : i64
      %have = arith.cmpi sgt, %take, %c0 : i64
      scf.if %have {
        %rest = arith.subi %nf, %take : i64
        scf.for %j = %c0 to %take step %c1 : i64 {
          %i = arith.addi %rest, %j : i64
          %v = layout.load %m, @mres::@free[%i] : !llvm.ptr -> !llvm.ptr
          %op = llvm.getelementptr %out[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %v, %op : !llvm.ptr, !llvm.ptr
        }
        layout.store %rest, %m, @mres::@nfree : i64, !llvm.ptr
        %u = layout.load %m, @mres::@uses : !llvm.ptr -> i64
        %u1 = arith.addi %u, %take : i64
        layout.store %u1, %m, @mres::@uses atomic monotonic : i64, !llvm.ptr
      } else {
        // Re-armed under the lock: a buffer returned after the unlock
        // signals it, so the wait below cannot miss it.
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      }
      llvm.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
      %t = arith.constant true
      %miss = arith.xori %have, %t : i1
      %w1 = scf.if %miss -> (i64) {
        %v = work.wait %w
        scf.yield %c1 : i64
      } else {
        scf.yield %w0 : i64
      }
      scf.yield %take, %w1 : i64, i64
    }
    %waited = arith.cmpi ne, %got#1, %c0 : i64
    scf.if %waited {
      %wa = layout.addr %m, @mres::@waits : !llvm.ptr
      %o = llvm.atomicrmw add %wa, %c1 monotonic : !llvm.ptr, i64
    }
    return %got#0 : i64
  }

  func.func @st_mres_free(%s: !llvm.ptr, %p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %m = layout.load %s, @store::@mres : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %m, @mres::@cap : !llvm.ptr -> i64
    %mine = scf.for %i = %c0 to %cap step %c1 iter_args(%f = %false) -> (i1) : i64 {
      %b = layout.load %m, @mres::@all[%i] : !llvm.ptr -> !llvm.ptr
      %eq = llvm.icmp "eq" %b, %p : !llvm.ptr
      %f2 = arith.ori %f, %eq : i1
      scf.yield %f2 : i1
    }
    scf.if %mine {
      %l = layout.addr %m, @mres::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%l) : (!llvm.ptr) -> i64
      %nf = layout.load %m, @mres::@nfree : !llvm.ptr -> i64
      layout.store %p, %m, @mres::@free[%nf] : !llvm.ptr, !llvm.ptr
      %nf1 = arith.addi %nf, %c1 : i64
      layout.store %nf1, %m, @mres::@nfree : i64, !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%l, %fl) : (!llvm.ptr, i64) -> ()
      %w = layout.addr %m, @mres::@wait : !llvm.ptr
      work.wake %w, %c0
    } else {
      %has = llvm.icmp "ne" %p, %null : !llvm.ptr
      scf.if %has {
        llvm.call @free(%p) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  func.func @st_mres_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %m = layout.load %s, @store::@mres : !llvm.ptr -> !llvm.ptr
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = layout.load %m, @mres::@cap : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = layout.load %m, @mres::@uses atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = layout.load %m, @mres::@waits atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = layout.load %m, @mres::@nfree atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    default {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
