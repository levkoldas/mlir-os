// Lookahead peak limiter (spec 18.1, 18.2): output samples never exceed a
// ceiling, the gain reduction is applied before a peak arrives instead of
// clipping it, and the lookahead delay is the node's reported latency
// (au_limiter_latency) rather than a hidden buffer.
//
//   au_limiter_new(channels, lookahead, ceiling f64, release f64)
//       -> node | null   lookahead L >= 1 frames, 0 < ceiling (linear
//       full scale), release time constant in frames (> 0); null for bad
//       arguments or no memory.  One allocation, released with free().
//   au_limiter_run(node, in, out, frames)   interleaved f32; in may equal
//       out.  out frame t = g(t) in frame t - L (the first L frames come
//       from the initial silence).
//   au_limiter_latency(node) -> L
//   au_limiter_carry(dst, src) -> 0|-EINVAL   state carried at a graph
//       mode transition (spec 42.2): dst takes src's gain state, peak
//       deque and delay line (dst channel c from src channel min(c,
//       src channels - 1)), so the L frames in flight leave dst as they
//       would have left src; -EINVAL unless the lookahead, ceiling and
//       release are equal.  O(L channels).
//
// Gain computer (stereo-linked: one gain for all channels from the frame
// peak p(v) = max_c |x_c(v)|):
//   env(v) = min(1, ceiling / max_{v-L <= u <= v} p(u))
//       the sliding-window maximum over L + 1 frames by a monotonic deque
//       (D. Lemire, "Streaming maximum-minimum filter using no more than
//       three comparisons per element", Nordic J. Computing 13, 2006):
//       O(1) amortised per frame, L + 1 entries;
//   s(v) = env(v) when env(v) < s(v-1) (instant attack), else
//       s(v-1) + (env(v) - s(v-1)) (1 - exp(-1/release)) (exponential
//       release), so s(v) <= env(v);
//   g(t) = mean of s over the L frames t-L+1 .. t (the attack is a linear
//       ramp spread over the lookahead, after D. Giannoulis, M. Massberg
//       and J. D. Reiss, "Digital Dynamic Range Compressor Design - A
//       Tutorial and Analysis", JAES 60(6), 2012, section 4).
// Every one of those L windows [u - L, u] contains t - L, so g(t) <=
// env(t - L) <= ceiling / p(t - L): the gain has reached its target by the
// time the delayed peak leaves, and |out| <= ceiling.  The running mean
// sums s in Q30 fixed point (exact integer arithmetic: no drift over long
// runs, and a mean of ones is exactly 1.0); the applied gain is also capped
// by ceiling / p(t - L) of the delayed frame itself and the product is
// clamped to +-ceiling, which only ever absorbs the last f32 rounding.
// Below the ceiling (env = s = 1) the output is the input delayed by L
// frames, bit for bit.  Time O(channels) per frame (amortised), space
// O(L channels).
// Production user: the system audio graph's `limit` actor
// (media/mediasched.mlir, guest/media/audio.sdf), between mix and upmix.
// State: @au_limiter (guest/layout/dsp.mlir), then the gain ring (L i64),
// the deque's frame indices (L + 1 i64) and peaks (L + 1 f64), and the
// delay line (L frames of interleaved f32).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func private @ld64(%b: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st64(%b: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  func.func private @ldd(%b: !llvm.ptr, %i: i64) -> f64 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    %v = llvm.load %p : !llvm.ptr -> f64
    return %v : f64
  }
  func.func private @std(%b: !llvm.ptr, %i: i64, %v: f64) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    llvm.store %v, %p : f64, !llvm.ptr
    return
  }
  func.func private @ldf(%b: !llvm.ptr, %i: i64) -> f32 {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %v = llvm.load %p : !llvm.ptr -> f32
    return %v : f32
  }
  func.func private @stf(%b: !llvm.ptr, %i: i64, %v: f32) {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %v, %p : f32, !llvm.ptr
    return
  }

  // The trailing arrays: gain ring, deque indices, deque peaks, delay.
  func.func private @arrays(%n: !llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %l = layout.load %n, @au_limiter::@look : !llvm.ptr -> i64
    %hdr = layout.size @au_limiter
    %ring = llvm.getelementptr %n[%hdr] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %l1 = arith.addi %l, %c1 : i64
    %dqi = llvm.getelementptr %ring[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %dqp = llvm.getelementptr %dqi[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %delay = llvm.getelementptr %dqp[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, f64
    return %ring, %dqi, %dqp, %delay : !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
  }

  func.func @au_limiter_new(%ch: i64, %look: i64, %ceiling: f64, %release: f64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c3 = arith.constant 3 : i64
    %maxl = arith.constant 1048576 : i64
    %maxc = arith.constant 64 : i64
    %q30 = arith.constant 1073741824 : i64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %b0 = arith.cmpi slt, %ch, %c1 : i64
    %b1 = arith.cmpi sgt, %ch, %maxc : i64
    %b2 = arith.cmpi slt, %look, %c1 : i64
    %b3 = arith.cmpi sgt, %look, %maxl : i64
    %okc = arith.cmpf ogt, %ceiling, %zero : f64
    %okr = arith.cmpf ogt, %release, %zero : f64
    %okf = arith.andi %okc, %okr : i1
    %true = arith.constant true
    %b4 = arith.xori %okf, %true : i1
    %b01 = arith.ori %b0, %b1 : i1
    %b23 = arith.ori %b2, %b3 : i1
    %b03 = arith.ori %b01, %b23 : i1
    %bad = arith.ori %b03, %b4 : i1
    cf.cond_br %bad, ^ret(%null : !llvm.ptr), ^make
  ^make:
    // L i64 + (L + 1) i64 + (L + 1) f64 + L ch f32.
    %l1 = arith.addi %look, %c1 : i64
    %w0 = arith.addi %look, %l1 : i64
    %w1 = arith.addi %w0, %l1 : i64
    %b8 = arith.muli %w1, %c8 : i64
    %dl = arith.muli %look, %ch : i64
    %b4b = arith.muli %dl, %c4 : i64
    %hdr = layout.size @au_limiter
    %s0 = arith.addi %hdr, %b8 : i64
    %sz = arith.addi %s0, %b4b : i64
    %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nn = llvm.icmp "eq" %n, %null : !llvm.ptr
    cf.cond_br %nn, ^ret(%null : !llvm.ptr), ^init
  ^init:
    layout.store %ch, %n, @au_limiter::@channels : i64, !llvm.ptr
    layout.store %look, %n, @au_limiter::@look : i64, !llvm.ptr
    layout.store %ceiling, %n, @au_limiter::@ceiling : f64, !llvm.ptr
    %ninv = arith.divf %one, %release : f64
    %neg = arith.negf %ninv : f64
    %alpha = math.exp %neg : f64
    %rel = arith.subf %one, %alpha : f64
    layout.store %rel, %n, @au_limiter::@release : f64, !llvm.ptr
    layout.store %one, %n, @au_limiter::@smooth : f64, !llvm.ptr
    %sum = arith.muli %look, %q30 : i64
    layout.store %sum, %n, @au_limiter::@sum : i64, !llvm.ptr
    %ring, %dqi, %dqp, %delay = func.call @arrays(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    scf.for %i = %c0 to %look step %c1 : i64 {
      func.call @st64(%ring, %i, %q30) : (!llvm.ptr, i64, i64) -> ()
    }
    cf.br ^ret(%n : !llvm.ptr)
  ^ret(%x: !llvm.ptr):
    return %x : !llvm.ptr
  }

  func.func @au_limiter_latency(%n: !llvm.ptr) -> i64 {
    %l = layout.load %n, @au_limiter::@look : !llvm.ptr -> i64
    return %l : i64
  }

  // max_c |x[base + c]|.
  func.func private @peak(%x: !llvm.ptr, %base: i64, %ch: i64) -> f64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %m = scf.for %c = %c0 to %ch step %c1 iter_args(%a = %zero) -> (f64) : i64 {
      %i = arith.addi %base, %c : i64
      %v = func.call @ldf(%x, %i) : (!llvm.ptr, i64) -> f32
      %vd = arith.extf %v : f32 to f64
      %av = math.absf %vd : f64
      %a1 = arith.maximumf %a, %av : f64
      scf.yield %a1 : f64
    }
    return %m : f64
  }

  func.func private @wrap(%i: i64, %m: i64) -> i64 {
    %over = arith.cmpi uge, %i, %m : i64
    %d = arith.subi %i, %m : i64
    %r = arith.select %over, %d, %i : i64
    return %r : i64
  }

  // min(1, ceiling / p).
  func.func private @target(%p: f64, %ceiling: f64) -> f64 {
    %one = arith.constant 1.0 : f64
    %over = arith.cmpf ogt, %p, %ceiling : f64
    %q = arith.divf %ceiling, %p : f64
    %g = arith.select %over, %q, %one : f64
    return %g : f64
  }

  func.func @au_limiter_run(%n: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %frames: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %q30f = arith.constant 1073741824.0 : f64
    %ch = layout.load %n, @au_limiter::@channels : !llvm.ptr -> i64
    %look = layout.load %n, @au_limiter::@look : !llvm.ptr -> i64
    %ceiling = layout.load %n, @au_limiter::@ceiling : !llvm.ptr -> f64
    %rel = layout.load %n, @au_limiter::@release : !llvm.ptr -> f64
    %s0 = layout.load %n, @au_limiter::@smooth : !llvm.ptr -> f64
    %sum0 = layout.load %n, @au_limiter::@sum : !llvm.ptr -> i64
    %t0 = layout.load %n, @au_limiter::@frame : !llvm.ptr -> i64
    %h0 = layout.load %n, @au_limiter::@dq_head : !llvm.ptr -> i64
    %len0 = layout.load %n, @au_limiter::@dq_len : !llvm.ptr -> i64
    %ring, %dqi, %dqp, %delay = func.call @arrays(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    %cap = arith.addi %look, %c1 : i64
    %lf = arith.sitofp %look : i64 to f64
    %denom = arith.mulf %lf, %q30f : f64
    %cf = arith.truncf %ceiling : f64 to f32
    %ncf = arith.negf %cf : f32
    %slot0 = arith.remui %t0, %look : i64
    %res:6 = scf.for %j = %c0 to %frames step %c1 iter_args(%s = %s0, %sum = %sum0, %t = %t0, %head = %h0, %len = %len0, %slot = %slot0) -> (f64, i64, i64, i64, i64, i64) : i64 {
      %base = arith.muli %j, %ch : i64
      %p = func.call @peak(%in, %base, %ch) : (!llvm.ptr, i64, i64) -> f64
      // Expire the front entry once it leaves [t - L, t] (at most one per
      // frame: indices are distinct and increasing), then drop the tail
      // entries the new peak dominates and append it; at most L + 1
      // entries remain.
      %nonempty = arith.cmpi sgt, %len, %c0 : i64
      %fi = func.call @ld64(%dqi, %head) : (!llvm.ptr, i64) -> i64
      %oldest = arith.subi %t, %look : i64
      %old_f = arith.cmpi slt, %fi, %oldest : i64
      %stale = arith.andi %nonempty, %old_f : i1
      %h1 = arith.addi %head, %c1 : i64
      %h2 = func.call @wrap(%h1, %cap) : (i64, i64) -> i64
      %head2 = arith.select %stale, %h2, %head : i64
      %lm = arith.subi %len, %c1 : i64
      %lenx = arith.select %stale, %lm, %len : i64
      %len1 = scf.while (%k = %lenx) : (i64) -> i64 {
        %some = arith.cmpi sgt, %k, %c0 : i64
        %dom = scf.if %some -> (i1) {
          %b0 = arith.addi %head2, %k : i64
          %b1 = arith.subi %b0, %c1 : i64
          %bi = func.call @wrap(%b1, %cap) : (i64, i64) -> i64
          %bp = func.call @ldd(%dqp, %bi) : (!llvm.ptr, i64) -> f64
          %le = arith.cmpf ole, %bp, %p : f64
          scf.yield %le : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%dom) %k : i64
      } do {
      ^bb0(%k1: i64):
        %k2 = arith.subi %k1, %c1 : i64
        scf.yield %k2 : i64
      }
      %e0 = arith.addi %head2, %len1 : i64
      %ei = func.call @wrap(%e0, %cap) : (i64, i64) -> i64
      func.call @st64(%dqi, %ei, %t) : (!llvm.ptr, i64, i64) -> ()
      func.call @std(%dqp, %ei, %p) : (!llvm.ptr, i64, f64) -> ()
      %len3 = arith.addi %len1, %c1 : i64
      %mp = func.call @ldd(%dqp, %head2) : (!llvm.ptr, i64) -> f64
      %env = func.call @target(%mp, %ceiling) : (f64, f64) -> f64
      // Instant attack, exponential release.
      %down = arith.cmpf olt, %env, %s : f64
      %d = arith.subf %env, %s : f64
      %dr = arith.mulf %d, %rel : f64
      %up = arith.addf %s, %dr : f64
      %s1 = arith.select %down, %env, %up : f64
      // Running mean of s over the last L frames, in Q30.
      %sq = arith.mulf %s1, %q30f : f64
      %q = arith.fptosi %sq : f64 to i64
      %old = func.call @ld64(%ring, %slot) : (!llvm.ptr, i64) -> i64
      func.call @st64(%ring, %slot, %q) : (!llvm.ptr, i64, i64) -> ()
      %sum1 = arith.subi %sum, %old : i64
      %sum2 = arith.addi %sum1, %q : i64
      %sf = arith.sitofp %sum2 : i64 to f64
      %mean = arith.divf %sf, %denom : f64
      // The frame from L frames ago leaves; frame t takes its slot.
      %dbase = arith.muli %slot, %ch : i64
      %pd = func.call @peak(%delay, %dbase, %ch) : (!llvm.ptr, i64, i64) -> f64
      %cap_g = func.call @target(%pd, %ceiling) : (f64, f64) -> f64
      %g = arith.minimumf %mean, %cap_g : f64
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %di = arith.addi %dbase, %c : i64
        %si = arith.addi %base, %c : i64
        %dv = func.call @ldf(%delay, %di) : (!llvm.ptr, i64) -> f32
        %xv = func.call @ldf(%in, %si) : (!llvm.ptr, i64) -> f32
        func.call @stf(%delay, %di, %xv) : (!llvm.ptr, i64, f32) -> ()
        %dd = arith.extf %dv : f32 to f64
        %yd = arith.mulf %dd, %g : f64
        %y = arith.truncf %yd : f64 to f32
        %y1 = arith.minimumf %y, %cf : f32
        %y2 = arith.maximumf %y1, %ncf : f32
        func.call @stf(%out, %si, %y2) : (!llvm.ptr, i64, f32) -> ()
      }
      %t1 = arith.addi %t, %c1 : i64
      %sl1 = arith.addi %slot, %c1 : i64
      %slot1 = func.call @wrap(%sl1, %look) : (i64, i64) -> i64
      scf.yield %s1, %sum2, %t1, %head2, %len3, %slot1 : f64, i64, i64, i64, i64, i64
    }
    layout.store %res#0, %n, @au_limiter::@smooth : f64, !llvm.ptr
    layout.store %res#1, %n, @au_limiter::@sum : i64, !llvm.ptr
    layout.store %res#2, %n, @au_limiter::@frame : i64, !llvm.ptr
    layout.store %res#3, %n, @au_limiter::@dq_head : i64, !llvm.ptr
    layout.store %res#4, %n, @au_limiter::@dq_len : i64, !llvm.ptr
    return
  }

  func.func @au_limiter_carry(%d: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %dl = layout.load %d, @au_limiter::@look : !llvm.ptr -> i64
    %sl = layout.load %s, @au_limiter::@look : !llvm.ptr -> i64
    %dc = layout.load %d, @au_limiter::@ceiling : !llvm.ptr -> f64
    %sc = layout.load %s, @au_limiter::@ceiling : !llvm.ptr -> f64
    %dr = layout.load %d, @au_limiter::@release : !llvm.ptr -> f64
    %sr = layout.load %s, @au_limiter::@release : !llvm.ptr -> f64
    %e0 = arith.cmpi eq, %dl, %sl : i64
    %e1 = arith.cmpf oeq, %dc, %sc : f64
    %e2 = arith.cmpf oeq, %dr, %sr : f64
    %a0 = arith.andi %e0, %e1 : i1
    %ok = arith.andi %a0, %e2 : i1
    cf.cond_br %ok, ^copy, ^ret(%einval : i64)
  ^copy:
    %sm = layout.load %s, @au_limiter::@smooth : !llvm.ptr -> f64
    %sum = layout.load %s, @au_limiter::@sum : !llvm.ptr -> i64
    %fr = layout.load %s, @au_limiter::@frame : !llvm.ptr -> i64
    %hd = layout.load %s, @au_limiter::@dq_head : !llvm.ptr -> i64
    %ln = layout.load %s, @au_limiter::@dq_len : !llvm.ptr -> i64
    layout.store %sm, %d, @au_limiter::@smooth : f64, !llvm.ptr
    layout.store %sum, %d, @au_limiter::@sum : i64, !llvm.ptr
    layout.store %fr, %d, @au_limiter::@frame : i64, !llvm.ptr
    layout.store %hd, %d, @au_limiter::@dq_head : i64, !llvm.ptr
    layout.store %ln, %d, @au_limiter::@dq_len : i64, !llvm.ptr
    // Gain ring, deque indices and peaks: 3 L + 2 words, same layout.
    %sring, %sdi, %sdp, %sdel = func.call @arrays(%s) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    %dring, %ddi, %ddp, %ddel = func.call @arrays(%d) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    %w0 = arith.addi %dl, %dl : i64
    %w1 = arith.addi %w0, %dl : i64
    %c2 = arith.constant 2 : i64
    %w = arith.addi %w1, %c2 : i64
    %wb = arith.muli %w, %c8 : i64
    %cp = llvm.call @memcpy(%dring, %sring, %wb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %dch = layout.load %d, @au_limiter::@channels : !llvm.ptr -> i64
    %sch = layout.load %s, @au_limiter::@channels : !llvm.ptr -> i64
    %smax = arith.subi %sch, %c1 : i64
    scf.for %f = %c0 to %dl step %c1 : i64 {
      %db = arith.muli %f, %dch : i64
      %sb = arith.muli %f, %sch : i64
      scf.for %c = %c0 to %dch step %c1 : i64 {
        %sc2 = arith.minsi %c, %smax : i64
        %si = arith.addi %sb, %sc2 : i64
        %di = arith.addi %db, %c : i64
        %v = func.call @ldf(%sdel, %si) : (!llvm.ptr, i64) -> f32
        func.call @stf(%ddel, %di, %v) : (!llvm.ptr, i64, f32) -> ()
      }
    }
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
