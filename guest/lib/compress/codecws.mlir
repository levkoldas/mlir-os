// Worker-local codec workspaces (spec §14.6): every CPU keeps at most one
// cached workspace per codec kind (guest/layout/codecws.mlir), so a codec call reuses the
// buffer the previous call on that CPU released instead of allocating,
// clearing and freeing hundreds of KiB per chunk.  This is the reference
// codecs' context reuse (zstd's ZSTD_CCtx/ZSTD_cwksp kept by a caller
// across ZSTD_compress2 calls, lz4's LZ4_stream_t reset with
// LZ4_resetStream_fast) made per CPU, as Linux's zswap/crypto layer keeps
// per-CPU compression contexts (crypto_acomp per-CPU streams, mm/zswap.c).
//
// A slot is taken with an atomic exchange (null left behind), so a task
// preempted or migrated while it holds the workspace never shares it: a
// second call on the same CPU meanwhile finds the slot empty and
// allocates; at release a workspace goes back into its CPU's slot when
// that is empty and no larger than @CWS_KEEP_MAX, else to the heap.
// Preemption is disabled only around reading the CPU id and the exchange
// so the slot is the running CPU's.
//
// Memory pressure: the first workspace request registers a shrinker
// (core/pressure.mlir pressure_register) that empties every slot of every
// CPU, so CPUs that are idle under pressure retain nothing; a workspace in
// use is not in a slot and is unaffected.
//
//   codec_ws_get(kind, n) -> p | null   >= n bytes (contents undefined)
//   codec_ws_put(kind, p)               p from codec_ws_get(kind, _)
//   codec_ws_stat(k) -> 0 requests served from a slot, 1 requests that
//       allocated, 2 bytes cached in slots now, 3 bytes the shrinker
//       released since boot; -EINVAL for another k
//
// Costs: get/put O(1) plus one heap allocation on a miss; the shrinker
// O(MAX_CPUS * @CWS_KINDS).  Space: at most MAX_CPUS * @CWS_KINDS cached
// workspaces of at most @CWS_KEEP_MAX bytes each.
module {
  // Slot (cpu, kind) at index cpu * @CWS_KINDS + kind (MAX_CPUS x
  // @CWS_KINDS words): header address or 0.
  llvm.mlir.global internal @slots(dense<0> : tensor<256xi64>) {alignment = 64 : i64} : !llvm.array<256 x i64>
  // hits, misses, bytes cached, bytes released
  llvm.mlir.global internal @counts(dense<0> : tensor<4xi64>) {alignment = 8 : i64} : !llvm.array<4 x i64>
  llvm.mlir.global internal @shrinker_on(0 : i64) {alignment = 8 : i64} : i64

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @pressure_register(!llvm.ptr, !llvm.ptr) -> i64

  func.func private @count_add(%i: i64, %d: i64) {
    %g = llvm.mlir.addressof @counts : !llvm.ptr
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %p, %d monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // Exchanges the running CPU's slot of kind with v; returns the old value.
  func.func private @swap_slot(%kind: i64, %v: i64) -> i64 {
    %nk = layout.constant @CWS_KINDS
    %g = llvm.mlir.addressof @slots : !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    %cpu = llvm.call @cpu_id() : () -> i64
    %b = arith.muli %cpu, %nk : i64
    %i = arith.addi %b, %kind : i64
    %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %old = llvm.atomicrmw xchg %p, %v acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    llvm.call @preempt_enable() : () -> ()
    return %old : i64
  }

  func.func @codec_ws_get(%kind: i64, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %on = llvm.mlir.addressof @shrinker_on : !llvm.ptr
    %was = llvm.load %on atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %first = arith.cmpi eq, %was, %c0 : i64
    scf.if %first {
      %w2 = llvm.atomicrmw xchg %on, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %mine = arith.cmpi eq, %w2, %c0 : i64
      scf.if %mine {
        %f = work.fn_addr @codec_ws_shrink
        %r = llvm.call @pressure_register(%f, %z) : (!llvm.ptr, !llvm.ptr) -> i64
      }
    }
    %hdr = layout.size @cws_hdr
    %old = func.call @swap_slot(%kind, %c0) : (i64, i64) -> i64
    %had = arith.cmpi ne, %old, %c0 : i64
    %oh = llvm.inttoptr %old : i64 to !llvm.ptr
    %reuse = scf.if %had -> (i1) {
      %cap = layout.load %oh, @cws_hdr::@cap : !llvm.ptr -> i64
      %ncap = arith.subi %c0, %cap : i64
      func.call @count_add(%c2, %ncap) : (i64, i64) -> ()
      %fits = arith.cmpi uge, %cap, %n : i64
      scf.if %fits {
      } else {
        llvm.call @free(%oh) : (!llvm.ptr) -> ()
      }
      scf.yield %fits : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %reuse -> (!llvm.ptr) {
      func.call @count_add(%c0, %c1) : (i64, i64) -> ()
      %p = llvm.getelementptr %oh[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %p : !llvm.ptr
    } else {
      %tot = arith.addi %n, %hdr : i64
      %h = llvm.call @alloc(%tot) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %h, %z : !llvm.ptr
      %p = scf.if %none -> (!llvm.ptr) {
        scf.yield %z : !llvm.ptr
      } else {
        func.call @count_add(%c1, %c1) : (i64, i64) -> ()
        layout.store %n, %h, @cws_hdr::@cap : i64, !llvm.ptr
        %q = llvm.getelementptr %h[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %q : !llvm.ptr
      }
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @codec_ws_put(%kind: i64, %p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %hdr = layout.size @cws_hdr
    %nh = arith.subi %c0, %hdr : i64
    %h = llvm.getelementptr %p[%nh] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cap = layout.load %h, @cws_hdr::@cap : !llvm.ptr -> i64
    %max = layout.constant @CWS_KEEP_MAX
    %keep = arith.cmpi ule, %cap, %max : i64
    scf.if %keep {
      %hv = llvm.ptrtoint %h : !llvm.ptr to i64
      // Count before publishing: the shrinker subtracts what it takes.
      func.call @count_add(%c2, %cap) : (i64, i64) -> ()
      %old = func.call @swap_slot(%kind, %hv) : (i64, i64) -> i64
      // The slot was refilled meanwhile: keep the newcomer, free the other.
      %had = arith.cmpi ne, %old, %c0 : i64
      scf.if %had {
        %oh = llvm.inttoptr %old : i64 to !llvm.ptr
        %ocap = layout.load %oh, @cws_hdr::@cap : !llvm.ptr -> i64
        %nocap = arith.subi %c0, %ocap : i64
        func.call @count_add(%c2, %nocap) : (i64, i64) -> ()
        llvm.call @free(%oh) : (!llvm.ptr) -> ()
      }
    } else {
      llvm.call @free(%h) : (!llvm.ptr) -> ()
    }
    return
  }

  // Memory-pressure shrinker (pressure_register): empties every slot.
  // Returns pages released.
  func.func private @codec_ws_shrink(%ctx: !llvm.ptr, %level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c12 = arith.constant 12 : i64
    %hdr = layout.size @cws_hdr
    %ncpu = layout.constant @MAX_CPUS
    %nk = layout.constant @CWS_KINDS
    %n = arith.muli %ncpu, %nk : i64
    %g = llvm.mlir.addressof @slots : !llvm.ptr
    %bytes = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %g[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %old = llvm.atomicrmw xchg %p, %c0 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %had = arith.cmpi ne, %old, %c0 : i64
      %b = scf.if %had -> (i64) {
        %oh = llvm.inttoptr %old : i64 to !llvm.ptr
        %cap = layout.load %oh, @cws_hdr::@cap : !llvm.ptr -> i64
        %ncap = arith.subi %c0, %cap : i64
        func.call @count_add(%c2, %ncap) : (i64, i64) -> ()
        func.call @count_add(%c3, %cap) : (i64, i64) -> ()
        llvm.call @free(%oh) : (!llvm.ptr) -> ()
        %t = arith.addi %cap, %hdr : i64
        scf.yield %t : i64
      } else {
        scf.yield %c0 : i64
      }
      %a2 = arith.addi %acc, %b : i64
      scf.yield %a2 : i64
    }
    %pages = arith.shrui %bytes, %c12 : i64
    return %pages : i64
  }

  func.func @codec_ws_stat(%k: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ule, %k, %c3 : i64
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
