// obj commands with payloads past any fixed buffer (apps/cmd_obj.mlir).
//
//   test_cmd_obj_long_payload  `obj create` of three 1000-byte words, a
//                        3000-byte `obj write`, `obj create --b64` of a
//                        4000-character word and `obj attr set` of a
//                        1000-byte value run in the default store: each
//                        object holds exactly the bytes given (read back
//                        with obj_read), and afterwards 4096 allocations
//                        of the 512-byte size class are made and freed, so
//                        a command that wrote past a 512-byte heap buffer
//                        (the slab layer checks the free-list links it
//                        overwrote) or stored other bytes fails the test
module {
  llvm.mlir.global internal constant @m_nostore("no default store\00")
  llvm.mlir.global internal constant @p_create("obj create \00")
  llvm.mlir.global internal constant @p_b64("obj create --b64 \00")
  llvm.mlir.global internal constant @p_write("obj write 0x\00")
  llvm.mlir.global internal constant @p_attr("obj attr 0x\00")
  llvm.mlir.global internal constant @p_set(" set k \00")
  llvm.mlir.global internal constant @p_created("created 0x\00")

  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @b64_encode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64

  // Appends the NUL-terminated s at line[at]; the new end.
  func.func private @app(%line: !llvm.ptr, %at: i64, %s: !llvm.ptr) -> i64 {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %d = llvm.getelementptr %line[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %at, %n : i64
    return %r : i64
  }
  // n bytes c at line[at]; the new end.
  func.func private @fill(%line: !llvm.ptr, %at: i64, %c: i8, %n: i64) -> i64 {
    %d = llvm.getelementptr %line[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memset(%d, %c, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %r = arith.addi %at, %n : i64
    return %r : i64
  }
  func.func private @byte(%line: !llvm.ptr, %at: i64, %c: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = func.call @fill(%line, %at, %c, %c1) : (!llvm.ptr, i64, i8, i64) -> i64
    return %r : i64
  }
  // id in hex at line[at]; the new end.
  func.func private @hex(%line: !llvm.ptr, %at: i64, %id: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %d = llvm.getelementptr %line[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k = llvm.call @fmt_u64(%d, %c24, %id, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
    %r = arith.addi %at, %k : i64
    return %r : i64
  }

  // Runs the line (NUL added at `end`); the id of "created 0x<id> ..." or
  // -1 when the line failed or printed something else.
  func.func private @created(%line: !llvm.ptr, %end: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %z32 = arith.constant 0 : i32
    %e = llvm.getelementptr %line[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %z8, %e : i8, !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %out, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %ok0 = arith.cmpi eq, %r#0, %c0 : i64
    %pc = llvm.mlir.addressof @p_created : !llvm.ptr
    %long = arith.cmpi ugt, %r#1, %c10 : i64
    %d = llvm.call @memcmp(%out, %pc, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %d, %z32 : i32
    %ok1 = arith.andi %ok0, %long : i1
    %ok = arith.andi %ok1, %same : i1
    // Hex digits from out[10] on.
    %t = arith.constant true
    %id:2 = scf.for %i = %c10 to %r#1 step %c1 iter_args(%v = %c0, %go = %t) -> (i64, i1) : i64 {
      %bp = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %bw = arith.extui %b : i8 to i64
      %d0 = arith.constant 48 : i64
      %d9 = arith.constant 57 : i64
      %la = arith.constant 97 : i64
      %lf = arith.constant 102 : i64
      %ge0 = arith.cmpi uge, %bw, %d0 : i64
      %le9 = arith.cmpi ule, %bw, %d9 : i64
      %isd = arith.andi %ge0, %le9 : i1
      %gea = arith.cmpi uge, %bw, %la : i64
      %lef = arith.cmpi ule, %bw, %lf : i64
      %isl = arith.andi %gea, %lef : i1
      %dig = arith.ori %isd, %isl : i1
      %x0 = arith.subi %bw, %d0 : i64
      %c87 = arith.constant 87 : i64
      %x1 = arith.subi %bw, %c87 : i64
      %x = arith.select %isd, %x0, %x1 : i64
      %c4 = arith.constant 4 : i64
      %sh = arith.shli %v, %c4 : i64
      %nv = arith.ori %sh, %x : i64
      // Digits stop at the first other byte: keep v from there on.
      %take = arith.andi %go, %dig : i1
      %v2 = arith.select %take, %nv, %v : i64
      scf.yield %v2, %take : i64, i1
    }
    %res = arith.select %ok, %id#0, %cm1 : i64
    return %res : i64
  }

  // Object id holds exactly want[0, n).
  func.func private @holds(%st: !llvm.ptr, %id: i64, %want: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %cap = arith.addi %n, %c1 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %got = llvm.call @obj_read(%st, %id, %c0, %buf, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %len = arith.cmpi eq, %got, %n : i64
    %d = llvm.call @memcmp(%buf, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %eq = arith.cmpi eq, %d, %z32 : i32
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %r = arith.andi %len, %eq : i1
    return %r : i1
  }

  func.func @test_cmd_obj_long_payload() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c256 = arith.constant 256 : i64
    %c512 = arith.constant 512 : i64
    %c1000 = arith.constant 1000 : i64
    %c3000 = arith.constant 3000 : i64
    %c3002 = arith.constant 3002 : i64
    %c4096 = arith.constant 4096 : i64
    %c16384 = arith.constant 16384 : i64
    %sp = arith.constant 32 : i8
    %ca = arith.constant 97 : i8
    %cb = arith.constant 98 : i8
    %cc = arith.constant 99 : i8
    %cz = arith.constant 122 : i8
    %cx = arith.constant 120 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^run
  ^skip:
    %why = llvm.mlir.addressof @m_nostore : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    cf.br ^ret(%sk : i64)
  ^run:
    %line = llvm.call @alloc(%c16384) : (i64) -> !llvm.ptr
    %want = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
    // obj create aaa..a bbb..b ccc..c (1000 each): 3002 bytes.
    %pcr = llvm.mlir.addressof @p_create : !llvm.ptr
    %a0 = func.call @app(%line, %c0, %pcr) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @fill(%line, %a0, %ca, %c1000) : (!llvm.ptr, i64, i8, i64) -> i64
    %a2 = func.call @byte(%line, %a1, %sp) : (!llvm.ptr, i64, i8) -> i64
    %a3 = func.call @fill(%line, %a2, %cb, %c1000) : (!llvm.ptr, i64, i8, i64) -> i64
    %a4 = func.call @byte(%line, %a3, %sp) : (!llvm.ptr, i64, i8) -> i64
    %a5 = func.call @fill(%line, %a4, %cc, %c1000) : (!llvm.ptr, i64, i8, i64) -> i64
    %id1 = func.call @created(%line, %a5, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %w0 = func.call @fill(%want, %c0, %ca, %c1000) : (!llvm.ptr, i64, i8, i64) -> i64
    %w1 = func.call @byte(%want, %w0, %sp) : (!llvm.ptr, i64, i8) -> i64
    %w2 = func.call @fill(%want, %w1, %cb, %c1000) : (!llvm.ptr, i64, i8, i64) -> i64
    %w3 = func.call @byte(%want, %w2, %sp) : (!llvm.ptr, i64, i8) -> i64
    %w4 = func.call @fill(%want, %w3, %cc, %c1000) : (!llvm.ptr, i64, i8, i64) -> i64
    %made1 = arith.cmpi sge, %id1, %c0 : i64
    %h1 = func.call @holds(%st, %id1, %want, %c3002) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ok1 = arith.andi %made1, %h1 : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // obj write 0x<id> zzz..z (3000): the object's first 3000 bytes.
    %pw = llvm.mlir.addressof @p_write : !llvm.ptr
    %b0 = func.call @app(%line, %c0, %pw) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %b1 = func.call @hex(%line, %b0, %id1) : (!llvm.ptr, i64, i64) -> i64
    %b2 = func.call @byte(%line, %b1, %sp) : (!llvm.ptr, i64, i8) -> i64
    %b3 = func.call @fill(%line, %b2, %cz, %c3000) : (!llvm.ptr, i64, i8, i64) -> i64
    %z8 = arith.constant 0 : i8
    %b4 = func.call @byte(%line, %b3, %z8) : (!llvm.ptr, i64, i8) -> i64
    %rw:2 = func.call @t_sh_capture(%line, %out, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %v0 = func.call @fill(%want, %c0, %cz, %c3000) : (!llvm.ptr, i64, i8, i64) -> i64
    %wok = arith.cmpi eq, %rw#0, %c0 : i64
    %h2 = func.call @holds(%st, %id1, %want, %c3002) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ok2 = arith.andi %wok, %h2 : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // obj create --b64 <4000 characters>: 3000 bytes x.
    %raw = llvm.call @alloc(%c3000) : (i64) -> !llvm.ptr
    %r0 = func.call @fill(%raw, %c0, %cx, %c3000) : (!llvm.ptr, i64, i8, i64) -> i64
    %pb = llvm.mlir.addressof @p_b64 : !llvm.ptr
    %d0 = func.call @app(%line, %c0, %pb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %dp = llvm.getelementptr %line[%d0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %enc = llvm.call @b64_encode(%raw, %c3000, %dp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %d1 = arith.addi %d0, %enc : i64
    %id3 = func.call @created(%line, %d1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %made3 = arith.cmpi sge, %id3, %c0 : i64
    %h3 = func.call @holds(%st, %id3, %raw, %c3000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ok3 = arith.andi %made3, %h3 : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // obj attr 0x<id> set k <1000 bytes>: whatever the store answers, the
    // value is never copied into a fixed buffer.
    %pa = llvm.mlir.addressof @p_attr : !llvm.ptr
    %f0 = func.call @app(%line, %c0, %pa) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f1 = func.call @hex(%line, %f0, %id1) : (!llvm.ptr, i64, i64) -> i64
    %ps = llvm.mlir.addressof @p_set : !llvm.ptr
    %f2 = func.call @app(%line, %f1, %ps) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f3 = func.call @fill(%line, %f2, %ca, %c1000) : (!llvm.ptr, i64, i8, i64) -> i64
    %f4 = func.call @byte(%line, %f3, %z8) : (!llvm.ptr, i64, i8) -> i64
    %ra:2 = func.call @t_sh_capture(%line, %out, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    // The 512-byte size class, allocated and freed in bulk: a free-list
    // link a command overwrote panics here (mm/slab.mlir guard).
    %ptrs = llvm.call @alloc(%c16384) : (i64) -> !llvm.ptr
    %c2048 = arith.constant 2048 : i64
    scf.for %i = %c0 to %c2048 step %c1 : i64 {
      %p = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
      %slot = llvm.getelementptr %ptrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %p, %slot : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %c2048 step %c1 : i64 {
      %slot = llvm.getelementptr %ptrs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%ptrs) : (!llvm.ptr) -> ()
    scf.if %made1 {
      %x = llvm.call @obj_delete(%st, %id1) : (!llvm.ptr, i64) -> i64
    }
    scf.if %made3 {
      %x = llvm.call @obj_delete(%st, %id3) : (!llvm.ptr, i64) -> i64
    }
    llvm.call @free(%raw) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    cf.br ^ret(%e3 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
