// Piece table tests (lib/container/piecetab.mlir).
//
// test_piecetab_basic: a loaded text ("hello world", held by reference and
//   left unchanged), an insertion in a piece, a deletion across pieces,
//   typing that extends its piece, range errors.
// test_piecetab_random: 20000 random rounds of insertions (1..8 bytes),
//   deletions (0..40 bytes) and occasional loads of a fresh source against
//   a plain byte-array model; the text matches the model every 250 rounds
//   and at the end, and the piece count never exceeds PT_PIECES_MAX + 2.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @pt_create() -> !llvm.ptr
  llvm.func @pt_destroy(!llvm.ptr)
  llvm.func @pt_load(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @pt_len(!llvm.ptr) -> i64
  llvm.func @pt_insert(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pt_delete(!llvm.ptr, i64, i64) -> i64
  llvm.func @pt_copy(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @hello("hello world")
  llvm.mlir.global internal constant @big("big ")
  llvm.mlir.global internal constant @want1("hello big world")
  llvm.mlir.global internal constant @want2("big world!!")

  // Text of pt equals m[0, n).
  func.func private @same(%pt: !llvm.ptr, %m: !llvm.ptr, %n: i64, %scratch: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %len = llvm.call @pt_len(%pt) : (!llvm.ptr) -> i64
    %samelen = arith.cmpi eq, %len, %n : i64
    %r = scf.if %samelen -> (i1) {
      %k = llvm.call @pt_copy(%pt, %c0, %n, %scratch) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %c = llvm.call @memcmp(%scratch, %m, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      %ok = arith.cmpi eq, %k, %n : i64
      %b = arith.andi %eq, %ok : i1
      scf.yield %b : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @test_piecetab_basic() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %bang = arith.constant 33 : i8
    %pt = llvm.call @pt_create() : () -> !llvm.ptr
    %scratch = llvm.call @alloc(%c64) : (i64) -> !llvm.ptr
    %src = llvm.call @alloc(%c11) : (i64) -> !llvm.ptr
    %h = llvm.mlir.addressof @hello : !llvm.ptr
    %x = llvm.call @memcpy(%src, %h, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @pt_load(%pt, %src, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %ok1 = func.call @same(%pt, %h, %c11, %scratch) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %bg = llvm.mlir.addressof @big : !llvm.ptr
    %i = llvm.call @pt_insert(%pt, %c6, %bg, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %w1 = llvm.mlir.addressof @want1 : !llvm.ptr
    %ok2a = func.call @same(%pt, %w1, %c15, %scratch) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %ok2b = arith.cmpi eq, %i, %c0 : i64
    %ok2 = arith.andi %ok2a, %ok2b : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // Delete "hello " (inside the first piece and up to the insertion).
    %d = llvm.call @pt_delete(%pt, %c0, %c6) : (!llvm.ptr, i64, i64) -> i64
    %bp = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    llvm.store %bang, %bp : i8, !llvm.ptr
    %c9e = llvm.call @pt_len(%pt) : (!llvm.ptr) -> i64
    %t1 = llvm.call @pt_insert(%pt, %c9e, %bp, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c10 = arith.addi %c9e, %c1 : i64
    %t2 = llvm.call @pt_insert(%pt, %c10, %bp, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %w2 = llvm.mlir.addressof @want2 : !llvm.ptr
    %ok3a = func.call @same(%pt, %w2, %c11, %scratch) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    %dt = arith.ori %d, %t1 : i64
    %dt2 = arith.ori %dt, %t2 : i64
    %ok3b = arith.cmpi eq, %dt2, %c0 : i64
    %ok3 = arith.andi %ok3a, %ok3b : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // The two '!' typed in a row share one piece: big|world|!! (3 pieces).
    %count = layout.load %pt, @piecetab::@count : !llvm.ptr -> i64
    %ok4a = arith.cmpi eq, %count, %c3 : i64
    %same_src = llvm.call @memcmp(%src, %h, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %ok4b = arith.cmpi eq, %same_src, %z32 : i32
    %ok4 = arith.andi %ok4a, %ok4b : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %c12 = arith.constant 12 : i64
    %b1 = llvm.call @pt_insert(%pt, %c12, %bp, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %b2 = llvm.call @pt_delete(%pt, %c9, %c5) : (!llvm.ptr, i64, i64) -> i64
    %ok5a = arith.cmpi eq, %b1, %einval : i64
    %ok5b = arith.cmpi eq, %b2, %einval : i64
    %ok5 = arith.andi %ok5a, %ok5b : i1
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    llvm.call @pt_destroy(%pt) : (!llvm.ptr) -> ()
    llvm.call @free(%scratch) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    return %e5 : i64
  }

  func.func private @rand(%x: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %s1 = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %s1 : i64
    %s2 = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %s2 : i64
    %s3 = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %s3 : i64
    return %x3 : i64
  }

  func.func @test_piecetab_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c41 = arith.constant 41 : i64
    %c100 = arith.constant 100 : i64
    %c250 = arith.constant 250 : i64
    %c400 = arith.constant 400 : i64
    %cap = arith.constant 8192 : i64
    %limit = arith.constant 6000 : i64
    %rounds = arith.constant 20000 : i64
    %seed = arith.constant 88172645463325252 : i64
    %max = layout.constant @PT_PIECES_MAX
    %bound = arith.addi %max, %c2 : i64
    %pt = llvm.call @pt_create() : () -> !llvm.ptr
    %model = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %scratch = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %src = llvm.call @alloc(%c400) : (i64) -> !llvm.ptr
    %bytes = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    // (rng, model length, failures)
    %res:3 = scf.for %r = %c0 to %rounds step %c1 iter_args(%x = %seed, %n = %c0, %bad = %c0) -> (i64, i64, i64) : i64 {
      %x1 = func.call @rand(%x) : (i64) -> i64
      %x2 = func.call @rand(%x1) : (i64) -> i64
      %x3 = func.call @rand(%x2) : (i64) -> i64
      %op = arith.remui %x1, %c100 : i64
      %n1 = arith.addi %n, %c1 : i64
      %pos = arith.remui %x2, %n1 : i64
      %isload = arith.cmpi eq, %op, %c0 : i64
      %isdel = arith.cmpi ult, %op, %c41 : i64
      %full = arith.cmpi uge, %n, %limit : i64
      %del = arith.ori %isdel, %full : i1
      %o:2 = scf.if %isload -> (i64, i64) {
        // A fresh source of up to 399 bytes, by reference.
        %k = arith.remui %x3, %c400 : i64
        scf.for %j = %c0 to %k step %c1 : i64 {
          %v = arith.addi %x3, %j : i64
          %b = arith.trunci %v : i64 to i8
          %sp = llvm.getelementptr %src[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %b, %sp : i8, !llvm.ptr
        }
        llvm.call @pt_load(%pt, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %y = llvm.call @memcpy(%model, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %k, %c0 : i64, i64
      } else {
        %o2:2 = scf.if %del -> (i64, i64) {
          %room = arith.subi %n, %pos : i64
          %r41 = arith.remui %x3, %c41 : i64
          %k = arith.minui %r41, %room : i64
          %e = llvm.call @pt_delete(%pt, %pos, %k) : (!llvm.ptr, i64, i64) -> i64
          %at = llvm.getelementptr %model[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %end = arith.addi %pos, %k : i64
          %from = llvm.getelementptr %model[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %tail = arith.subi %n, %end : i64
          %y = llvm.call @memmove(%at, %from, %tail) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %nn = arith.subi %n, %k : i64
          scf.yield %nn, %e : i64, i64
        } else {
          %r8 = arith.remui %x3, %c8 : i64
          %k = arith.addi %r8, %c1 : i64
          scf.for %j = %c0 to %k step %c1 : i64 {
            %v = arith.addi %x2, %j : i64
            %b = arith.trunci %v : i64 to i8
            %bp = llvm.getelementptr %bytes[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.store %b, %bp : i8, !llvm.ptr
          }
          %e = llvm.call @pt_insert(%pt, %pos, %bytes, %k) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %at = llvm.getelementptr %model[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %to = arith.addi %pos, %k : i64
          %dst = llvm.getelementptr %model[%to] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %tail = arith.subi %n, %pos : i64
          %y = llvm.call @memmove(%dst, %at, %tail) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %z = llvm.call @memcpy(%at, %bytes, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %nn = arith.addi %n, %k : i64
          scf.yield %nn, %e : i64, i64
        }
        scf.yield %o2#0, %o2#1 : i64, i64
      }
      %count = layout.load %pt, @piecetab::@count : !llvm.ptr -> i64
      %over = arith.cmpi ugt, %count, %bound : i64
      %err = arith.cmpi ne, %o#1, %c0 : i64
      %r1 = arith.addi %r, %c1 : i64
      %rm = arith.remui %r1, %c250 : i64
      %check = arith.cmpi eq, %rm, %c0 : i64
      %mismatch = scf.if %check -> (i1) {
        %s = func.call @same(%pt, %model, %o#0, %scratch) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
        %t = arith.constant true
        %ns = arith.xori %s, %t : i1
        scf.yield %ns : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %b1 = arith.ori %over, %err : i1
      %b2 = arith.ori %b1, %mismatch : i1
      %inc = arith.extui %b2 : i1 to i64
      %bad2 = arith.addi %bad, %inc : i64
      scf.yield %x3, %o#0, %bad2 : i64, i64, i64
    }
    %okend = func.call @same(%pt, %model, %res#1, %scratch) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i1
    llvm.call @pt_destroy(%pt) : (!llvm.ptr) -> ()
    llvm.call @free(%model) : (!llvm.ptr) -> ()
    llvm.call @free(%scratch) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    %ok1 = arith.cmpi eq, %res#2, %c0 : i64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %okend, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }
}
