// Region arena with scoped release (Hanson, "Fast allocation and
// deallocation of memory based on object lifetimes", Software: Practice
// and Experience 20(1), 1990; the "bump arena with scoped reset" of the
// spec's request-temporary row).  An arena is an object (@arena,
// guest/layout/arena.mlir) holding a list of heap chunks, newest first;
// allocation bumps a pointer in the newest chunk and starts a new chunk
// (min_chunk data bytes, or the request plus its alignment slack when that
// is larger) when it does not fit.  Positions are logical and run on
// across chunks: a chunk records the position of its first data byte, so
// a mark is just the position, and releasing to a mark frees every chunk
// that starts after it (and an oversized one that starts exactly at it)
// and rewinds the position.  An ordinary chunk current at the mark stays,
// so a steady-state mark/allocate/release cycle that fits touches no heap,
// while a large request's chunk goes back at the end of its scope.
//
// Reclaim (spec 7.1 "temporary work buffers are reclaimable first", 33.8):
// the chunk an arena keeps across scopes is memory without live data once
// the position is back at or before its start.  Every arena is on a
// registry, and the first arena_new registers a memory-pressure shrinker
// (core/pressure.mlir) that frees, in every arena, the newest chunks that
// start at or after the arena's position: exactly the chunks no
// allocation since the last release lives in, so a scope in progress
// (its data below the position) is never touched.  The owner's
// allocation and release take the arena's lock around their pointer
// updates (never around a heap call); the shrinker only try-locks an
// arena and skips it when the owner is inside one of those updates.
//
// Users: every task has one scratch arena (sched_scratch in
// sched/task.mlir, created on first use, destroyed at task exit); the
// TLS handshake flight buffers (net/tls/hs_*.mlir), the QPACK
// field-section decode buffer (net/quic/qpack.mlir) and the HTTP/3
// request-header decode (net/quic/h3.mlir) take a mark, allocate, and
// release before they return, so nested users on one task stack their
// scopes.
//
//   arena_new(min_chunk) -> arena | null (no memory)
//   arena_alloc(a, n, align) -> p | null   align a power of two; p valid
//       until a release to a mark taken before the call
//   arena_mark(a) -> mark                  current position
//   arena_release(a, mark)                 frees everything allocated
//       after the mark was taken
//   arena_destroy(a)                       frees every chunk and a
//   arena_stat(k) -> 0 live arenas, 1 chunk bytes held (headers
//       included), 2 bytes the shrinker has returned since boot
//
// Costs: arena_alloc O(1) (plus one heap allocation when a chunk is
// started), arena_mark O(1), arena_release O(chunks freed), arena_destroy
// O(chunks); the shrinker O(arenas + chunks freed); space: 32-byte chunk
// headers plus at most one alignment slack and one abandoned chunk tail
// per chunk.
module {
  llvm.mlir.global internal @registry(dense<0> : tensor<2xi64>) {alignment = 16 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal @reg_lock(0 : i32) {alignment = 4 : i64} : i32
  llvm.mlir.global internal @shrinker_on(0 : i64) {alignment = 8 : i64} : i64
  // live arenas, chunk bytes held, bytes trimmed
  llvm.mlir.global internal @counts(dense<0> : tensor<3xi64>) {alignment = 8 : i64} : !llvm.array<3 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @spin_trylock(!llvm.ptr) -> i1
  llvm.func @pressure_register(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @il_push(!llvm.ptr, !llvm.ptr)
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @il_first(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_next(!llvm.ptr, !llvm.ptr) -> !llvm.ptr

  func.func private @count_add(%i: i64, %d: i64) {
    %g = llvm.mlir.addressof @counts : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %p, %d monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // Frees chunk ch (not linked any more) and accounts for it.
  func.func private @chunk_free(%ch: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hdr = layout.size @arena_chunk
    %cap = layout.load %ch, @arena_chunk::@cap : !llvm.ptr -> i64
    %b = arith.addi %cap, %hdr : i64
    %nb = arith.subi %c0, %b : i64
    func.call @count_add(%c1, %nb) : (i64, i64) -> ()
    llvm.call @free(%ch) : (!llvm.ptr) -> ()
    return %b : i64
  }

  func.func @arena_new(%min_chunk: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sz = layout.size @arena
    %a = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %a, %z : !llvm.ptr
    scf.if %none {
    } else {
      layout.store %min_chunk, %a, @arena::@min_chunk : i64, !llvm.ptr
      %rl = llvm.mlir.addressof @reg_lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%rl) : (!llvm.ptr) -> i64
      %h = llvm.mlir.addressof @registry : !llvm.ptr
      %ln = layout.addr %a, @arena::@link : !llvm.ptr
      llvm.call @il_push(%h, %ln) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @spin_unlock_irqrestore(%rl, %fl) : (!llvm.ptr, i64) -> ()
      func.call @count_add(%c0, %c1) : (i64, i64) -> ()
      %on = llvm.mlir.addressof @shrinker_on : !llvm.ptr
      %was = llvm.atomicrmw xchg %on, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %first = arith.cmpi eq, %was, %c0 : i64
      scf.if %first {
        %f = work.fn_addr @arena_shrink
        %r = llvm.call @pressure_register(%f, %z) : (!llvm.ptr, !llvm.ptr) -> i64
      }
    }
    return %a : !llvm.ptr
  }

  // Padding that aligns address p to align.
  func.func private @pad(%p: !llvm.ptr, %align: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %neg = arith.subi %c0, %pi : i64
    %m = arith.subi %align, %c1 : i64
    %r = arith.andi %neg, %m : i64
    return %r : i64
  }

  func.func @arena_alloc(%a: !llvm.ptr, %n: i64, %align: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %hdr = layout.size @arena_chunk
    %z = llvm.mlir.zero : !llvm.ptr
    %lk = layout.addr %a, @arena::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %ch = layout.load %a, @arena::@chunk : !llvm.ptr -> !llvm.ptr
    %pos = layout.load %a, @arena::@pos : !llvm.ptr -> i64
    %nochunk = llvm.icmp "eq" %ch, %z : !llvm.ptr
    // Bump in the newest chunk: (fits, address).
    %fit:2 = scf.if %nochunk -> (i1, !llvm.ptr) {
      %f = arith.constant false
      scf.yield %f, %z : i1, !llvm.ptr
    } else {
      %start = layout.load %ch, @arena_chunk::@start : !llvm.ptr -> i64
      %cap = layout.load %ch, @arena_chunk::@cap : !llvm.ptr -> i64
      %off = arith.subi %pos, %start : i64
      %data = llvm.getelementptr %ch[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pd = func.call @pad(%p, %align) : (!llvm.ptr, i64) -> i64
      %used = arith.addi %pd, %n : i64
      %end = arith.addi %off, %used : i64
      %fits = arith.cmpi ule, %end, %cap : i64
      %q = llvm.getelementptr %p[%pd] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %fits {
        %np = arith.addi %pos, %used : i64
        layout.store %np, %a, @arena::@pos : i64, !llvm.ptr
      }
      scf.yield %fits, %q : i1, !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %r = scf.if %fit#0 -> (!llvm.ptr) {
      scf.yield %fit#1 : !llvm.ptr
    } else {
      // New chunk starting at the current position (only the owner moves
      // the position, so it is still `pos`).
      %min = layout.load %a, @arena::@min_chunk : !llvm.ptr -> i64
      %slack = arith.subi %align, %c1 : i64
      %want = arith.addi %n, %slack : i64
      %dcap = arith.maxui %min, %want : i64
      %total = arith.addi %hdr, %dcap : i64
      %nc = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
      %oom = llvm.icmp "eq" %nc, %z : !llvm.ptr
      %p2 = scf.if %oom -> (!llvm.ptr) {
        scf.yield %z : !llvm.ptr
      } else {
        %c1i = arith.constant 1 : i64
        func.call @count_add(%c1i, %total) : (i64, i64) -> ()
        layout.store %pos, %nc, @arena_chunk::@start : i64, !llvm.ptr
        layout.store %dcap, %nc, @arena_chunk::@cap : i64, !llvm.ptr
        %data = llvm.getelementptr %nc[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pd = func.call @pad(%data, %align) : (!llvm.ptr, i64) -> i64
        %used = arith.addi %pd, %n : i64
        %np = arith.addi %pos, %used : i64
        llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
        // The shrinker may have freed the old newest chunk meanwhile.
        %cur = layout.load %a, @arena::@chunk : !llvm.ptr -> !llvm.ptr
        layout.store %cur, %nc, @arena_chunk::@prev : !llvm.ptr, !llvm.ptr
        layout.store %nc, %a, @arena::@chunk : !llvm.ptr, !llvm.ptr
        layout.store %np, %a, @arena::@pos : i64, !llvm.ptr
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
        %q = llvm.getelementptr %data[%pd] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %q : !llvm.ptr
      }
      scf.yield %p2 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @arena_mark(%a: !llvm.ptr) -> i64 {
    %pos = layout.load %a, @arena::@pos : !llvm.ptr -> i64
    return %pos : i64
  }

  // Unlinks, newest first, the chunks of `a` that `drop` selects; returns
  // them as a list (through @arena_chunk::@prev) for freeing outside the
  // lock.  Arena lock held.
  func.func private @unlink_head(%a: !llvm.ptr, %mark: i64, %trim: i1) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %ch0 = layout.load %a, @arena::@chunk : !llvm.ptr -> !llvm.ptr
    %keep = scf.while (%ch = %ch0) : (!llvm.ptr) -> !llvm.ptr {
      %some = llvm.icmp "ne" %ch, %z : !llvm.ptr
      %after = scf.if %some -> (i1) {
        %start = layout.load %ch, @arena_chunk::@start : !llvm.ptr -> i64
        %cap = layout.load %ch, @arena_chunk::@cap : !llvm.ptr -> i64
        %min = layout.load %a, @arena::@min_chunk : !llvm.ptr -> i64
        %gt = arith.cmpi sgt, %start, %mark : i64
        %at = arith.cmpi eq, %start, %mark : i64
        %big = arith.cmpi ugt, %cap, %min : i64
        // Release keeps an ordinary chunk starting exactly at the mark;
        // trimming takes it too (nothing lives in it).
        %atbig = arith.andi %at, %big : i1
        %atany = arith.ori %atbig, %trim : i1
        %atgo = arith.andi %at, %atany : i1
        %go = arith.ori %gt, %atgo : i1
        scf.yield %go : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%after) %ch : !llvm.ptr
    } do {
    ^bb0(%ch: !llvm.ptr):
      %prev = layout.load %ch, @arena_chunk::@prev : !llvm.ptr -> !llvm.ptr
      scf.yield %prev : !llvm.ptr
    }
    // Chunks from ch0 down to (not including) keep are dropped; cut the
    // list there.
    %dropped = llvm.icmp "ne" %ch0, %keep : !llvm.ptr
    %r = scf.if %dropped -> (!llvm.ptr) {
      %last = scf.while (%ch = %ch0) : (!llvm.ptr) -> !llvm.ptr {
        %prev = layout.load %ch, @arena_chunk::@prev : !llvm.ptr -> !llvm.ptr
        %more = llvm.icmp "ne" %prev, %keep : !llvm.ptr
        scf.condition(%more) %ch : !llvm.ptr
      } do {
      ^bb0(%ch: !llvm.ptr):
        %prev = layout.load %ch, @arena_chunk::@prev : !llvm.ptr -> !llvm.ptr
        scf.yield %prev : !llvm.ptr
      }
      layout.store %z, %last, @arena_chunk::@prev : !llvm.ptr, !llvm.ptr
      scf.yield %ch0 : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    layout.store %keep, %a, @arena::@chunk : !llvm.ptr, !llvm.ptr
    return %r : !llvm.ptr
  }

  // Frees a list of unlinked chunks; returns their bytes.
  func.func private @free_list(%l: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %res:2 = scf.while (%ch = %l, %acc = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %some = llvm.icmp "ne" %ch, %z : !llvm.ptr
      scf.condition(%some) %ch, %acc : !llvm.ptr, i64
    } do {
    ^bb0(%ch: !llvm.ptr, %acc: i64):
      %prev = layout.load %ch, @arena_chunk::@prev : !llvm.ptr -> !llvm.ptr
      %b = func.call @chunk_free(%ch) : (!llvm.ptr) -> i64
      %s = arith.addi %acc, %b : i64
      scf.yield %prev, %s : !llvm.ptr, i64
    }
    return %res#1 : i64
  }

  func.func @arena_release(%a: !llvm.ptr, %mark: i64) {
    %false = arith.constant false
    %lk = layout.addr %a, @arena::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %l = func.call @unlink_head(%a, %mark, %false) : (!llvm.ptr, i64, i1) -> !llvm.ptr
    layout.store %mark, %a, @arena::@pos : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %b = func.call @free_list(%l) : (!llvm.ptr) -> i64
    return
  }

  func.func @arena_destroy(%a: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %neg = arith.constant -1 : i64
    %rl = llvm.mlir.addressof @reg_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%rl) : (!llvm.ptr) -> i64
    %ln = layout.addr %a, @arena::@link : !llvm.ptr
    llvm.call @il_remove(%ln) : (!llvm.ptr) -> ()
    llvm.call @spin_unlock_irqrestore(%rl, %fl) : (!llvm.ptr, i64) -> ()
    func.call @count_add(%c0, %neg) : (i64, i64) -> ()
    %ch0 = layout.load %a, @arena::@chunk : !llvm.ptr -> !llvm.ptr
    %b = func.call @free_list(%ch0) : (!llvm.ptr) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    return
  }

  // Memory-pressure shrinker (pressure_register): frees every arena's
  // chunks that start at or after its position.  Returns pages released.
  func.func private @arena_shrink(%ctx: !llvm.ptr, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %true = arith.constant true
    %z = llvm.mlir.zero : !llvm.ptr
    %o = layout.offset @arena::@link
    %no = arith.subi %c0, %o : i64
    %rl = llvm.mlir.addressof @reg_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%rl) : (!llvm.ptr) -> i64
    %h = llvm.mlir.addressof @registry : !llvm.ptr
    %first = llvm.call @il_first(%h) : (!llvm.ptr) -> !llvm.ptr
    // Chunks are unlinked under the registry lock and freed afterwards.
    %res:2 = scf.while (%n = %first, %acc = %z) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
      %some = llvm.icmp "ne" %n, %z : !llvm.ptr
      scf.condition(%some) %n, %acc : !llvm.ptr, !llvm.ptr
    } do {
    ^bb0(%n: !llvm.ptr, %acc: !llvm.ptr):
      %a = llvm.getelementptr %n[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lk = layout.addr %a, @arena::@lock : !llvm.ptr
      %got = llvm.call @spin_trylock(%lk) : (!llvm.ptr) -> i1
      %acc2 = scf.if %got -> (!llvm.ptr) {
        %pos = layout.load %a, @arena::@pos : !llvm.ptr -> i64
        %l = func.call @unlink_head(%a, %pos, %true) : (!llvm.ptr, i64, i1) -> !llvm.ptr
        llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
        // Append the accumulated list behind l's last chunk.
        %hasl = llvm.icmp "ne" %l, %z : !llvm.ptr
        %joined = scf.if %hasl -> (!llvm.ptr) {
          %last = scf.while (%ch = %l) : (!llvm.ptr) -> !llvm.ptr {
            %prev = layout.load %ch, @arena_chunk::@prev : !llvm.ptr -> !llvm.ptr
            %more = llvm.icmp "ne" %prev, %z : !llvm.ptr
            scf.condition(%more) %ch : !llvm.ptr
          } do {
          ^bb0(%ch: !llvm.ptr):
            %prev = layout.load %ch, @arena_chunk::@prev : !llvm.ptr -> !llvm.ptr
            scf.yield %prev : !llvm.ptr
          }
          layout.store %acc, %last, @arena_chunk::@prev : !llvm.ptr, !llvm.ptr
          scf.yield %l : !llvm.ptr
        } else {
          scf.yield %acc : !llvm.ptr
        }
        scf.yield %joined : !llvm.ptr
      } else {
        scf.yield %acc : !llvm.ptr
      }
      %next = llvm.call @il_next(%h, %n) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %next, %acc2 : !llvm.ptr, !llvm.ptr
    }
    llvm.call @spin_unlock_irqrestore(%rl, %fl) : (!llvm.ptr, i64) -> ()
    %bytes = func.call @free_list(%res#1) : (!llvm.ptr) -> i64
    func.call @count_add(%c2, %bytes) : (i64, i64) -> ()
    %pages = arith.shrui %bytes, %c12 : i64
    return %pages : i64
  }

  func.func @arena_stat(%k: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ule, %k, %c2 : i64
    %r = scf.if %ok -> (i64) {
      %g = llvm.mlir.addressof @counts : !llvm.ptr
      %p = llvm.getelementptr %g[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
