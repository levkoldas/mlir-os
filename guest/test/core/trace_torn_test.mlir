// test_trace_torn: a task pinned to another CPU writes trace records
// (kind panic, a = i, b = ~i) as fast as it can while this task reads,
// for 300 ms, alternately the oldest record of the writer's ring (the
// slot the writer overwrites next) and one half a ring back: every record
// a read accepts must be whole (b = ~a, its own sequence number).  A
// reader that validated a copy against the head alone accepted records
// the writer was overwriting (fields of two records).  Codes: 1 a torn
// record accepted, 2 no read succeeded.
// Skipped with one CPU.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @trace_set_mask(i64) -> i64
  llvm.func @trace_mask_get() -> i64
  llvm.func @trace_event(i64, i64, i64)
  llvm.func @trace_head(i64) -> i64
  llvm.func @trace_rec_read(i64, i64, !llvm.ptr) -> i1
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @skip_one("trace torn: one cpu\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @msg_counts("trace torn: whole reads \00")
  llvm.mlir.global internal constant @msg_torn(", torn \00")
  llvm.mlir.global internal @stop(0 : i64) {alignment = 64 : i64} : i64

  func.func private @writer(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %kp = layout.constant @TRACE_PANIC
    %sg = llvm.mlir.addressof @stop : !llvm.ptr
    %n = scf.while (%i = %c0) : (i64) -> i64 {
      %s = llvm.load %sg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %go = arith.cmpi eq, %s, %c0 : i64
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %b = arith.xori %i, %m1 : i64
      llvm.call @trace_event(%kp, %i, %b) : (i64, i64, i64) -> ()
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    return %n : i64
  }

  // One read of record head - back of cpu's ring (records from h0 on): 0
  // not read, 1 whole, 2 torn.
  func.func private @attempt(%cpu: i64, %h0: i64, %back: i64, %rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %kp = layout.constant @TRACE_PANIC
    %h = llvm.call @trace_head(%cpu) : (i64) -> i64
    %seq = arith.subi %h, %back : i64
    %fresh = arith.cmpi sge, %seq, %h0 : i64
    %r = scf.if %fresh -> (i64) {
      %ok = llvm.call @trace_rec_read(%cpu, %seq, %rec) : (i64, i64, !llvm.ptr) -> i1
      %v = scf.if %ok -> (i64) {
        %a = layout.load %rec, @trace_rec::@a : !llvm.ptr -> i64
        %b = layout.load %rec, @trace_rec::@b : !llvm.ptr -> i64
        %q32 = layout.load %rec, @trace_rec::@seq : !llvm.ptr -> i32
        %k16 = layout.load %rec, @trace_rec::@kind : !llvm.ptr -> i16
        %x = arith.xori %a, %b : i64
        %whole = arith.cmpi eq, %x, %m1 : i64
        %s32 = arith.trunci %seq : i64 to i32
        %sameq = arith.cmpi eq, %q32, %s32 : i32
        %kx = arith.extui %k16 : i16 to i64
        %samek = arith.cmpi eq, %kx, %kp : i64
        %w0 = arith.andi %whole, %sameq : i1
        %w = arith.andi %w0, %samek : i1
        %g = arith.select %w, %c1, %c2 : i64
        scf.yield %g : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @test_trace_torn() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %one = arith.cmpi ult, %ncpu, %c2 : i64
    %r = scf.if %one -> (i64) {
      %m = llvm.mlir.addressof @skip_one : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %kp = layout.constant @TRACE_PANIC
      %bit = arith.shli %c1, %kp : i64
      %old = llvm.call @trace_mask_get() : () -> i64
      %e0 = llvm.call @trace_set_mask(%bit) : (i64) -> i64
      %sg = llvm.mlir.addressof @stop : !llvm.ptr
      llvm.store %c0, %sg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %me = llvm.call @cpu_id() : () -> i64
      %w1 = arith.addi %me, %c1 : i64
      %wcpu = arith.remui %w1, %ncpu : i64
      %z = llvm.mlir.zero : !llvm.ptr
      %h0 = llvm.call @trace_head(%wcpu) : (i64) -> i64
      %t = work.spawn @writer(%z) batch on %wcpu
      %ring = layout.constant @TRACE_RING
      %rsz = layout.size @trace_rec
      %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %span = arith.constant 300000000 : i64
      %end = arith.addi %t0, %span : i64
      %half = arith.shrui %ring, %c1 : i64
      %c4096 = arith.constant 4096 : i64
      // Time is checked every 4096 attempts, so the reader stays fast.
      %res:2 = scf.while (%bad = %c0, %good = %c0) : (i64, i64) -> (i64, i64) {
        %now = llvm.call @monotonic_ns() : () -> i64
        %more = arith.cmpi slt, %now, %end : i64
        scf.condition(%more) %bad, %good : i64, i64
      } do {
      ^bb0(%bad: i64, %good: i64):
        %acc:2 = scf.for %k = %c0 to %c4096 step %c1 iter_args(%bb = %bad, %gg = %good) -> (i64, i64) : i64 {
          // Every other read the oldest record (being overwritten next),
          // else one half a ring back (whole until the writer laps it).
          %odd = arith.andi %k, %c1 : i64
          %isodd = arith.cmpi ne, %odd, %c0 : i64
          %back = arith.select %isodd, %half, %ring : i64
          %o = func.call @attempt(%wcpu, %h0, %back, %rec) : (i64, i64, i64, !llvm.ptr) -> i64
          %isgood = arith.cmpi eq, %o, %c1 : i64
          %isbad = arith.cmpi eq, %o, %c2 : i64
          %gi = arith.extui %isgood : i1 to i64
          %bi = arith.extui %isbad : i1 to i64
          %b1 = arith.addi %bb, %bi : i64
          %g1 = arith.addi %gg, %gi : i64
          scf.yield %b1, %g1 : i64, i64
        }
        scf.yield %acc#0, %acc#1 : i64, i64
      }
      %mg = llvm.mlir.addressof @msg_counts : !llvm.ptr
      llvm.call @puts(%mg) : (!llvm.ptr) -> ()
      llvm.call @putu64(%res#1) : (i64) -> ()
      %ms = llvm.mlir.addressof @msg_torn : !llvm.ptr
      llvm.call @puts(%ms) : (!llvm.ptr) -> ()
      llvm.call @putu64(%res#0) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      llvm.store %c1, %sg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %wn = work.join %t
      %e1 = llvm.call @trace_set_mask(%old) : (i64) -> i64
      %none = arith.cmpi eq, %res#0, %c0 : i64
      %some = arith.cmpi ne, %res#1, %c0 : i64
      %r1 = func.call @t_expect(%c0, %none, %c1) : (i64, i1, i64) -> i64
      %r2 = func.call @t_expect(%r1, %some, %c2) : (i64, i1, i64) -> i64
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
