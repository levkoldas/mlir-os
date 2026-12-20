// Pipe tests (sync/pipe.mlir).
//
//   test_pipe_stream  a writer task pushes 50000 patterned bytes through a
//                     64-byte pipe in chunks of 1..97 bytes while the test
//                     reads in chunks of 1..61: every byte arrives in
//                     order, then end of stream
//   test_pipe_epipe   the reader closes after 5 bytes; the blocked writer
//                     returns -EPIPE; an empty pipe whose writer closed
//                     reads 0 at once
//   test_pipe_records 200 typed records of 0..299 bytes through a 32-byte
//                     pipe arrive whole with their types and lengths; a
//                     record over the reader's buffer is skipped with
//                     -EMSGSIZE and the stream stays framed; then end
//   test_pipe_cancel  a reader blocked on an empty pipe and a writer
//                     blocked on a full one return -ECANCELED when the
//                     pipes are cancelled; later reads fail at once
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pipe_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @pipe_cancel(!llvm.ptr)
  llvm.func @pipe_retain(!llvm.ptr)
  llvm.func @pipe_release(!llvm.ptr)
  llvm.func @pipe_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pipe_get(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

  func.func private @pattern(%i: i64) -> i8 {
    %c7 = arith.constant 7 : i64
    %c3 = arith.constant 3 : i64
    %a = arith.muli %i, %c7 : i64
    %b = arith.addi %a, %c3 : i64
    %t = arith.trunci %b : i64 to i8
    return %t : i8
  }

  // Writes 50000 pattern bytes in chunks of 1..97, closes; 0 or an error.
  func.func private @writer(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c97 = arith.constant 97 : i64
    %total = arith.constant 50000 : i64
    %buf = llvm.call @alloc(%c97) : (i64) -> !llvm.ptr
    %res:3 = scf.while (%off = %c0, %k = %c0, %e = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %off, %total : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %off, %k, %e : i64, i64, i64
    } do {
    ^bb0(%off2: i64, %k2: i64, %e2: i64):
      %m = arith.remui %k2, %c97 : i64
      %want = arith.addi %m, %c1 : i64
      %left = arith.subi %total, %off2 : i64
      %n = arith.minui %want, %left : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %g = arith.addi %off2, %i : i64
        %b = func.call @pattern(%g) : (i64) -> i8
        %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %bp : i8, !llvm.ptr
      }
      %w = llvm.call @pipe_write(%p, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %okw = arith.cmpi eq, %w, %n : i64
      %err = arith.select %okw, %c0, %w : i64
      %off3 = arith.addi %off2, %n : i64
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %off3, %k3, %err : i64, i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
    return %res#2 : i64
  }

  func.func @test_pipe_stream() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c61 = arith.constant 61 : i64
    %c64 = arith.constant 64 : i64
    %total = arith.constant 50000 : i64
    %p = llvm.call @pipe_create(%c64) : (i64) -> !llvm.ptr
    %t = work.spawn @writer(%p) batch
    %buf = llvm.call @alloc(%c61) : (i64) -> !llvm.ptr
    // (bytes received, read count, mismatches, ended)
    %res:4 = scf.while (%got = %c0, %k = %c0, %bad = %c0, %end = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %go = arith.cmpi eq, %end, %c0 : i64
      scf.condition(%go) %got, %k, %bad, %end : i64, i64, i64, i64
    } do {
    ^bb0(%g2: i64, %k2: i64, %b2: i64, %e2: i64):
      %m = arith.remui %k2, %c61 : i64
      %want = arith.addi %m, %c1 : i64
      %n = llvm.call @pipe_read(%p, %buf, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %eof = arith.cmpi sle, %n, %c0 : i64
      %cnt = arith.maxsi %n, %c0 : i64
      %wrong = scf.for %i = %c0 to %cnt step %c1 iter_args(%w = %b2) -> (i64) : i64 {
        %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %idx = arith.addi %g2, %i : i64
        %e = func.call @pattern(%idx) : (i64) -> i8
        %same = arith.cmpi eq, %b, %e : i8
        %inc = arith.select %same, %c0, %c1 : i64
        %w2 = arith.addi %w, %inc : i64
        scf.yield %w2 : i64
      }
      %over = arith.cmpi sgt, %n, %want : i64
      %oi = arith.extui %over : i1 to i64
      %wrong2 = arith.addi %wrong, %oi : i64
      %g3 = arith.addi %g2, %cnt : i64
      %k3 = arith.addi %k2, %c1 : i64
      %e3 = arith.extui %eof : i1 to i64
      scf.yield %g3, %k3, %wrong2, %e3 : i64, i64, i64, i64
    }
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %wr = work.join %t
    %okall = arith.cmpi eq, %res#0, %total : i64
    %okbytes = arith.cmpi eq, %res#2, %c0 : i64
    %okw = arith.cmpi eq, %wr, %c0 : i64
    %r1 = arith.select %okw, %c0, %c3 : i64
    %r2 = arith.select %okbytes, %r1, %c2 : i64
    %r3 = arith.select %okall, %r2, %c1 : i64
    return %r3 : i64
  }

  // Writes 1000 bytes into a 16-byte pipe; returns pipe_write's result.
  func.func private @big_writer(%p: !llvm.ptr) -> i64 {
    %c1000 = arith.constant 1000 : i64
    %buf = llvm.call @alloc(%c1000) : (i64) -> !llvm.ptr
    %w = llvm.call @pipe_write(%p, %buf, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
    return %w : i64
  }

  func.func @test_pipe_epipe() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %epipe = arith.constant -32 : i64
    %p = llvm.call @pipe_create(%c16) : (i64) -> !llvm.ptr
    %t = work.spawn @big_writer(%p) batch
    %buf = llvm.call @alloc(%c16) : (i64) -> !llvm.ptr
    // Exactly five bytes, then the reader leaves.
    %got = scf.while (%g = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %g, %c5 : i64
      scf.condition(%more) %g : i64
    } do {
    ^bb0(%g2: i64):
      %want = arith.subi %c5, %g2 : i64
      %n = llvm.call @pipe_read(%p, %buf, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %pos = arith.maxsi %n, %c1 : i64
      %g3 = arith.addi %g2, %pos : i64
      scf.yield %g3 : i64
    }
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %wr = work.join %t
    %ok1 = arith.cmpi eq, %wr, %epipe : i64
    // Writer closes an empty pipe: the reader sees end of stream.
    %q = llvm.call @pipe_create(%c16) : (i64) -> !llvm.ptr
    llvm.call @pipe_close_write(%q) : (!llvm.ptr) -> ()
    %n0 = llvm.call @pipe_read(%q, %buf, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @pipe_close_read(%q) : (!llvm.ptr) -> ()
    %ok2 = arith.cmpi eq, %n0, %c0 : i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %r1 = arith.select %ok2, %c0, %c2 : i64
    %r2 = arith.select %ok1, %r1, %c1 : i64
    return %r2 : i64
  }

  // Record i: type i mod 5 + 1, length 7i mod 300, bytes pattern(i + j).
  func.func private @rec_type(%i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %m = arith.remui %i, %c5 : i64
    %t = arith.addi %m, %c1 : i64
    return %t : i64
  }
  func.func private @rec_len(%i: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c300 = arith.constant 300 : i64
    %a = arith.muli %i, %c7 : i64
    %m = arith.remui %a, %c300 : i64
    return %m : i64
  }

  // 200 records, one 5000-byte record (over the reader's buffer), one
  // 8-byte record, then close; 0 or the first pipe_put error.
  func.func private @rec_writer(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c200 = arith.constant 200 : i64
    %c5000 = arith.constant 5000 : i64
    %buf = llvm.call @alloc(%c5000) : (i64) -> !llvm.ptr
    %e = scf.for %i = %c0 to %c200 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %t = func.call @rec_type(%i) : (i64) -> i64
      %n = func.call @rec_len(%i) : (i64) -> i64
      scf.for %j = %c0 to %n step %c1 : i64 {
        %g = arith.addi %i, %j : i64
        %b = func.call @pattern(%g) : (i64) -> i8
        %bp = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %bp : i8, !llvm.ptr
      }
      %w = llvm.call @pipe_put(%p, %t, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %e2 = arith.minsi %err, %w : i64
      scf.yield %e2 : i64
    }
    %w1 = llvm.call @pipe_put(%p, %c1, %buf, %c5000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %w2 = llvm.call @pipe_put(%p, %c3, %buf, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_write(%p) : (!llvm.ptr) -> ()
    %e1 = arith.minsi %e, %w1 : i64
    %e3 = arith.minsi %e1, %w2 : i64
    return %e3 : i64
  }

  func.func @test_pipe_records() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c200 = arith.constant 200 : i64
    %c512 = arith.constant 512 : i64
    %emsgsize = arith.constant -90 : i64
    %p = llvm.call @pipe_create(%c32) : (i64) -> !llvm.ptr
    %t = work.spawn @rec_writer(%p) batch
    %buf = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bad = scf.for %i = %c0 to %c200 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %ty = llvm.call @pipe_get(%p, %buf, %c512, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %n = llvm.load %lp : !llvm.ptr -> i64
      %wt = func.call @rec_type(%i) : (i64) -> i64
      %wn = func.call @rec_len(%i) : (i64) -> i64
      %okt = arith.cmpi eq, %ty, %wt : i64
      %okn = arith.cmpi eq, %n, %wn : i64
      %hdr = arith.andi %okt, %okn : i1
      %okb = scf.if %hdr -> (i1) {
        %m = scf.for %j = %c0 to %n step %c1 iter_args(%x = %c0) -> (i64) : i64 {
          %g = arith.addi %i, %j : i64
          %want = func.call @pattern(%g) : (i64) -> i8
          %bp = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %got = llvm.load %bp : !llvm.ptr -> i8
          %ne = arith.cmpi ne, %got, %want : i8
          %inc = arith.extui %ne : i1 to i64
          %x2 = arith.addi %x, %inc : i64
          scf.yield %x2 : i64
        }
        %z = arith.cmpi eq, %m, %c0 : i64
        scf.yield %z : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %inc = arith.select %okb, %c0, %c1 : i64
      %b2 = arith.addi %b, %inc : i64
      scf.yield %b2 : i64
    }
    %big = llvm.call @pipe_get(%p, %buf, %c512, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %last = llvm.call @pipe_get(%p, %buf, %c512, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %lastn = llvm.load %lp : !llvm.ptr -> i64
    %end = llvm.call @pipe_get(%p, %buf, %c512, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %wr = work.join %t
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %ok1 = arith.cmpi eq, %bad, %c0 : i64
    %ok2 = arith.cmpi eq, %big, %emsgsize : i64
    %ok3a = arith.cmpi eq, %last, %c3 : i64
    %ok3b = arith.cmpi eq, %lastn, %c8 : i64
    %ok3 = arith.andi %ok3a, %ok3b : i1
    %ok4 = arith.cmpi eq, %end, %c0 : i64
    %ok5 = arith.cmpi eq, %wr, %c0 : i64
    %r5 = arith.select %ok5, %c0, %c5 : i64
    %r4 = arith.select %ok4, %r5, %c4 : i64
    %r3 = arith.select %ok3, %r4, %c3 : i64
    %r2 = arith.select %ok2, %r3, %c2 : i64
    %r1 = arith.select %ok1, %r2, %c1 : i64
    return %r1 : i64
  }

  // Blocks reading an empty pipe; returns pipe_read's result.
  func.func private @blocked_reader(%p: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %r = llvm.call @pipe_read(%p, %buf, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // A reader blocked on an empty pipe and a writer blocked on a full one
  // both return -ECANCELED when a third party cancels their pipes; the
  // third party's reference keeps each pipe valid until it releases it.
  func.func @test_pipe_cancel() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %ms20 = arith.constant 20000000 : i64
    %ecanceled = arith.constant -125 : i64
    %pr = llvm.call @pipe_create(%c16) : (i64) -> !llvm.ptr
    %pw = llvm.call @pipe_create(%c16) : (i64) -> !llvm.ptr
    llvm.call @pipe_retain(%pr) : (!llvm.ptr) -> ()
    llvm.call @pipe_retain(%pw) : (!llvm.ptr) -> ()
    %tr = work.spawn @blocked_reader(%pr) batch
    %tw = work.spawn @big_writer(%pw) batch
    %s = llvm.call @sleep_ns(%ms20) : (i64) -> i1
    llvm.call @pipe_cancel(%pr) : (!llvm.ptr) -> ()
    llvm.call @pipe_cancel(%pw) : (!llvm.ptr) -> ()
    %rr = work.join %tr
    %rw = work.join %tw
    // Later calls fail at once.
    %buf = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %again = llvm.call @pipe_read(%pw, %buf, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @pipe_close_write(%pr) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_read(%pw) : (!llvm.ptr) -> ()
    llvm.call @pipe_release(%pr) : (!llvm.ptr) -> ()
    llvm.call @pipe_release(%pw) : (!llvm.ptr) -> ()
    %ok1 = arith.cmpi eq, %rr, %ecanceled : i64
    %ok2 = arith.cmpi eq, %rw, %ecanceled : i64
    %ok3 = arith.cmpi eq, %again, %ecanceled : i64
    %r3 = arith.select %ok3, %c0, %c3 : i64
    %r2 = arith.select %ok2, %r3, %c2 : i64
    %r1 = arith.select %ok1, %r2, %c1 : i64
    return %r1 : i64
  }
}
