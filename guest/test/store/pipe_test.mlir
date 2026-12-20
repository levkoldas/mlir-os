// `obj create -` and `obj frontier` (apps/cmd_objp.mlir) on the default
// store (case store).
//
// test_store_pipe_create: `obj read <src> | obj create -` copies a 2.5 MiB
//   text object (32768 lines of 80 bytes) through the pipeline into a new
//   object in three 1 MiB windows, waiting twice for the previous window
//   to become durable (`created 0x<id> (2621440 bytes, 3 windows, 2
//   durability waits)`); the copy reads back byte for byte; `echo` input
//   makes a small object of its line and newline; `obj frontier` reports a
//   nonzero durable frontier for the copy's shard.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_frontier(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)

  llvm.mlir.global internal constant @m_fail("pipe test: failed check \00")
  llvm.mlir.global internal constant @m_nostore("pipe test: no default store\0A\00")
  llvm.mlir.global internal constant @l_read("obj read \00")
  llvm.mlir.global internal constant @l_tail(" | obj create -\00")
  llvm.mlir.global internal constant @l_echo("echo one two | obj create -\00")
  llvm.mlir.global internal constant @l_frontier("obj frontier\00")
  llvm.mlir.global internal constant @p_created("created 0x\00")
  llvm.mlir.global internal constant @p_big(" (2621440 bytes, 3 windows, 2 durability waits)\0A\00")
  llvm.mlir.global internal constant @p_small(" (8 bytes, 1 windows, 0 durability waits)\0A\00")
  llvm.mlir.global internal constant @p_shard("shard 0 durable \00")
  llvm.mlir.global internal constant @s_small("one two\0A\00")

  // "0x" and the hex digits of v at p; the length.
  func.func private @hex(%p: !llvm.ptr, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c87 = arith.constant 87 : i64
    %zero = arith.constant 48 : i8
    %x = arith.constant 120 : i8
    llvm.store %zero, %p : i8, !llvm.ptr
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %x, %p1 : i8, !llvm.ptr
    // Digits: 16 nibbles, leading zeros skipped (at least one digit).
    %n = scf.for %i = %c0 to %c16 step %c1 iter_args(%len = %c2) -> (i64) : i64 {
      %sh0 = arith.subi %c15, %i : i64
      %sh = arith.muli %sh0, %c4 : i64
      %d0 = arith.shrui %v, %sh : i64
      %d = arith.andi %d0, %c15 : i64
      %last = arith.cmpi eq, %i, %c15 : i64
      %nz = arith.cmpi ne, %d, %c0 : i64
      %started = arith.cmpi ugt, %len, %c2 : i64
      %e0 = arith.ori %nz, %started : i1
      %emit = arith.ori %e0, %last : i1
      %l2 = scf.if %emit -> (i64) {
        %dig = arith.cmpi ult, %d, %c10 : i64
        %base = arith.select %dig, %c48, %c87 : i64
        %ch = arith.addi %d, %base : i64
        %c8 = arith.trunci %ch : i64 to i8
        %q = llvm.getelementptr %p[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %c8, %q : i8, !llvm.ptr
        %l1 = arith.addi %len, %c1 : i64
        scf.yield %l1 : i64
      } else {
        scf.yield %len : i64
      }
      scf.yield %l2 : i64
    }
    return %n : i64
  }
  // Runs a create line: (status, object id | -1) from
  // `created 0x<id><suffix>` when the output after the id is exactly
  // suffix.
  func.func private @create(%line: !llvm.ptr, %suffix: !llvm.ptr, %out: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %c256 = arith.constant 256 : i64
    %sp = arith.constant 32 : i8
    %z32 = arith.constant 0 : i32
    %r:2 = func.call @t_sh_capture(%line, %out, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %pc = llvm.mlir.addressof @p_created : !llvm.ptr
    %mc = llvm.call @memcmp(%out, %pc, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %pre = arith.cmpi eq, %mc, %z32 : i32
    // The id word: "0x..." up to the space.
    %w = llvm.getelementptr %out[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %rest = arith.subi %r#1, %c8 : i64
    %len = scf.while (%i = %c0) : (i64) -> i64 {
      %in = arith.cmpi slt, %i, %rest : i64
      %go = scf.if %in -> (i1) {
        %p = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch = llvm.load %p : !llvm.ptr -> i8
        %ne = arith.cmpi ne, %ch, %sp : i8
        scf.yield %ne : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%j: i64):
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pe = llvm.call @sh_parse_u64(%w, %len, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %id0 = llvm.load %idp : !llvm.ptr -> i64
    %sfx = llvm.getelementptr %w[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %sl = llvm.call @strlen(%suffix) : (!llvm.ptr) -> i64
    %used = arith.addi %len, %c8 : i64
    %tail = arith.subi %r#1, %used : i64
    %samel = arith.cmpi eq, %tail, %sl : i64
    %ms = llvm.call @memcmp(%sfx, %suffix, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %ms, %z32 : i32
    %pok = arith.cmpi eq, %pe, %c0 : i64
    %ok0 = arith.andi %pre, %pok : i1
    %ok1 = arith.andi %samel, %same : i1
    %ok = arith.andi %ok0, %ok1 : i1
    %id = arith.select %ok, %id0, %cm1 : i64
    %st = arith.select %ok, %r#0, %c1 : i64
    return %st, %id : i64, i64
  }
  // obj_read of the whole object equals want[0, n).
  func.func private @holds(%st: !llvm.ptr, %id: i64, %want: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %n1 = arith.addi %n, %c1 : i64
    %b = llvm.call @alloc(%n1) : (i64) -> !llvm.ptr
    %got = llvm.call @obj_read(%st, %id, %c0, %b, %n1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %m = llvm.call @memcmp(%b, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    %e1 = arith.cmpi eq, %got, %n : i64
    %e2 = arith.cmpi eq, %m, %z32 : i32
    %e = arith.andi %e1, %e2 : i1
    return %e : i1
  }

  func.func @test_store_pipe_create() -> i64 attributes {test.cases = "store", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c56 = arith.constant 56 : i64
    %c80 = arith.constant 80 : i64
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %nost -> (i64) {
      %m = llvm.mlir.addressof @m_nostore : !llvm.ptr
      llvm.call @stt_say(%m, %c0) : (!llvm.ptr, i64) -> ()
      scf.yield %c1 : i64
    } else {
      // 32768 lines of 79 letters and a newline.
      %nl = arith.constant 32768 : i64
      %n = arith.muli %nl, %c80 : i64
      %src = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %col = arith.remui %i, %c80 : i64
        %c79 = arith.constant 79 : i64
        %isnl = arith.cmpi eq, %col, %c79 : i64
        %row = arith.divui %i, %c80 : i64
        %mix = arith.addi %row, %col : i64
        %c26 = arith.constant 26 : i64
        %c97 = arith.constant 97 : i64
        %l = arith.remui %mix, %c26 : i64
        %ch = arith.addi %l, %c97 : i64
        %c10 = arith.constant 10 : i64
        %v = arith.select %isnl, %c10, %ch : i64
        %b = arith.trunci %v : i64 to i8
        %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %p : i8, !llvm.ptr
      }
      %kb = layout.constant @ASSET_BYTES
      %sid = llvm.call @obj_create_kind(%st, %c0, %kb, %src, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %sok = arith.cmpi sge, %sid, %c0 : i64
      %a0 = llvm.call @t_expect(%c0, %sok, %c1) : (i64, i1, i64) -> i64
      // "obj read 0x<sid> | obj create -"
      %line = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
      %lr = llvm.mlir.addressof @l_read : !llvm.ptr
      %lt = llvm.mlir.addressof @l_tail : !llvm.ptr
      %c9 = arith.constant 9 : i64
      %m1 = llvm.call @memcpy(%line, %lr, %c9) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %hp = llvm.getelementptr %line[%c9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hl = func.call @hex(%hp, %sid) : (!llvm.ptr, i64) -> i64
      %tp = llvm.getelementptr %hp[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m2 = llvm.call @memcpy(%tp, %lt, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %out = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
      %pb = llvm.mlir.addressof @p_big : !llvm.ptr
      %cr:2 = func.call @create(%line, %pb, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %a1 = llvm.call @t_expect_eq(%a0, %cr#0, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %got = arith.cmpi sge, %cr#1, %c0 : i64
      %same = scf.if %got -> (i1) {
        %h = func.call @holds(%st, %cr#1, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        scf.yield %h : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %a2 = llvm.call @t_expect(%a1, %same, %c3) : (i64, i1, i64) -> i64
      // A small object from a text line.
      %le = llvm.mlir.addressof @l_echo : !llvm.ptr
      %ps = llvm.mlir.addressof @p_small : !llvm.ptr
      %ce:2 = func.call @create(%le, %ps, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %a3 = llvm.call @t_expect_eq(%a2, %ce#0, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %egot = arith.cmpi sge, %ce#1, %c0 : i64
      %esame = scf.if %egot -> (i1) {
        %ss = llvm.mlir.addressof @s_small : !llvm.ptr
        %h = func.call @holds(%st, %ce#1, %ss, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        scf.yield %h : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %a4 = llvm.call @t_expect(%a3, %esame, %c5) : (i64, i1, i64) -> i64
      // The frontier: the shell lists shard 0 first; the copy's shard is
      // durable past group 0.
      %lf = llvm.mlir.addressof @l_frontier : !llvm.ptr
      %fr:2 = func.call @t_sh_capture(%lf, %out, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %psh = llvm.mlir.addressof @p_shard : !llvm.ptr
      %mf = llvm.call @memcmp(%out, %psh, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %fok0 = arith.cmpi eq, %mf, %z32 : i32
      %fok1 = arith.cmpi eq, %fr#0, %c0 : i64
      %kmax = layout.constant @STORE_MAX_SHARDS
      %fv = llvm.alloca %kmax x i64 : (i64) -> !llvm.ptr
      %nsh = llvm.call @store_frontier(%st, %fv, %kmax) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %shard = arith.shrui %cr#1, %c56 : i64
      %inr = arith.cmpi ult, %shard, %nsh : i64
      %durable = scf.if %inr -> (i1) {
        %fp = llvm.getelementptr %fv[%shard] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %d = llvm.load %fp : !llvm.ptr -> i64
        %pos = arith.cmpi sgt, %d, %c0 : i64
        scf.yield %pos : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %fok01 = arith.andi %fok0, %fok1 : i1
      %fok = arith.andi %fok01, %durable : i1
      %a5 = llvm.call @t_expect(%a4, %fok, %c6) : (i64, i1, i64) -> i64
      // The objects go again.
      %d1 = llvm.call @obj_delete(%st, %sid) : (!llvm.ptr, i64) -> i64
      scf.if %got {
        %d2 = llvm.call @obj_delete(%st, %cr#1) : (!llvm.ptr, i64) -> i64
      }
      scf.if %egot {
        %d3 = llvm.call @obj_delete(%st, %ce#1) : (!llvm.ptr, i64) -> i64
      }
      llvm.call @free(%src) : (!llvm.ptr) -> ()
      llvm.call @free(%line) : (!llvm.ptr) -> ()
      llvm.call @free(%out) : (!llvm.ptr) -> ()
      %bad = arith.cmpi ne, %a5, %c0 : i64
      scf.if %bad {
        %mfl = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mfl, %a5) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a5 : i64
    }
    return %r : i64
  }
}
