// Shell history object (apps/shhist.mlir) on the scratch store disk
// "r0store" (store case).
//
//   test_shell_history_object  two lines appended to the console's object
//       of a fresh store load into an editor's ring in order, and a line
//       appended to the window object loads alone from it (the session
//       kinds' histories are separate); after a remount (power loss: no
//       unmount, appends commit) both load again; 400 lines of 200 bytes
//       keep the object within SHHIST_MAX with the newest line last
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("history test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @l_one("echo one")
  llvm.mlir.global internal constant @l_two("obj ls | head 2")
  llvm.mlir.global internal constant @l_win("echo win")

  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @le_create(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @le_destroy(!llvm.ptr)
  llvm.func @le_history(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @shh_load(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @shh_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64

  // The k-th newest entry of le equals s[0, n).
  func.func private @hist_is(%le: !llvm.ptr, %k: i64, %s: !llvm.ptr, %n: i64) -> i1 {
    %z32 = arith.constant 0 : i32
    %c256 = arith.constant 256 : i64
    %buf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %l = llvm.call @le_history(%le, %k, %buf, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %same = arith.cmpi eq, %l, %n : i64
    %r = scf.if %same -> (i1) {
      %c = llvm.call @memcmp(%buf, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Loads the console history into a fresh editor: (entries, newest two
  // ok, and the window history holds its one line alone).
  func.func private @check(%st: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kc = layout.constant @SH_SESSION_CONSOLE
    %kw = layout.constant @SH_SESSION_WINDOW
    %le = llvm.call @le_create(%null, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %n = llvm.call @shh_load(%st, %kc, %le) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %one = llvm.mlir.addressof @l_one : !llvm.ptr
    %two = llvm.mlir.addressof @l_two : !llvm.ptr
    %a = func.call @hist_is(%le, %c0, %two, %c15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %b = func.call @hist_is(%le, %c1, %one, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ab = arith.andi %a, %b : i1
    llvm.call @le_destroy(%le) : (!llvm.ptr) -> ()
    %lw = llvm.call @le_create(%null, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %nw = llvm.call @shh_load(%st, %kw, %lw) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %win = llvm.mlir.addressof @l_win : !llvm.ptr
    %w = func.call @hist_is(%lw, %c0, %win, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %alone = arith.cmpi eq, %nw, %c1 : i64
    llvm.call @le_destroy(%lw) : (!llvm.ptr) -> ()
    %wok = arith.andi %w, %alone : i1
    %ok = arith.andi %ab, %wok : i1
    return %n, %ok : i64, i1
  }

  func.func @test_shell_history_object() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c200 = arith.constant 200 : i64
    %c400 = arith.constant 400 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^run
  ^skip:
    %why = llvm.mlir.addressof @m_none : !llvm.ptr
    %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    cf.br ^ret(%s : i64)
  ^run:
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %fok = arith.cmpi eq, %f, %c0 : i64
    %e0 = func.call @t_expect(%c0, %fok, %c1) : (i64, i1, i64) -> i64
    cf.cond_br %fok, ^body(%e0 : i64), ^ret(%e0 : i64)
  ^body(%eb: i64):
    %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %one = llvm.mlir.addressof @l_one : !llvm.ptr
    %two = llvm.mlir.addressof @l_two : !llvm.ptr
    %win = llvm.mlir.addressof @l_win : !llvm.ptr
    %kc = layout.constant @SH_SESSION_CONSOLE
    %kw = layout.constant @SH_SESSION_WINDOW
    %a1 = llvm.call @shh_append(%st, %kc, %one, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a3 = llvm.call @shh_append(%st, %kw, %win, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = llvm.call @shh_append(%st, %kc, %two, %c15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a12o = arith.ori %a1, %a2 : i64
    %a12 = arith.ori %a12o, %a3 : i64
    %r1:2 = func.call @check(%st) : (!llvm.ptr) -> (i64, i1)
    %ok1a = arith.cmpi eq, %a12, %c0 : i64
    %ok1b = arith.cmpi eq, %r1#0, %c2 : i64
    %ok1c = arith.andi %ok1a, %ok1b : i1
    %ok1 = arith.andi %ok1c, %r1#1 : i1
    %e1 = func.call @t_expect(%eb, %ok1, %c2) : (i64, i1, i64) -> i64
    // Power loss: the appends were committed.
    %fl = arith.constant false
    %m = llvm.call @stt_remount(%st, %fl, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
    %mok = arith.cmpi eq, %m, %c0 : i64
    %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %r2:2 = scf.if %mok -> (i64, i1) {
      %x:2 = func.call @check(%st2) : (!llvm.ptr) -> (i64, i1)
      scf.yield %x#0, %x#1 : i64, i1
    } else {
      %f2 = arith.constant false
      scf.yield %c0, %f2 : i64, i1
    }
    %ok2a = arith.cmpi eq, %r2#0, %c2 : i64
    %ok2 = arith.andi %ok2a, %r2#1 : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c3) : (i64, i1, i64) -> i64
    cf.cond_br %mok, ^bound(%e2 : i64), ^ret(%e2 : i64)
  ^bound(%e3: i64):
    // 400 lines of 200 bytes (80 KB): compacted, bounded, newest last.
    %line = llvm.call @alloc(%c200) : (i64) -> !llvm.ptr
    %errs = scf.for %i = %c0 to %c400 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = arith.trunci %i : i64 to i8
      %a = arith.constant 65 : i8
      %ch = arith.addi %b, %a : i8
      %x = llvm.call @memset(%line, %ch, %c200) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %w = llvm.call @shh_append(%st2, %kc, %line, %c200) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi ne, %w, %c0 : i64
      %inc = arith.extui %bad : i1 to i64
      %acc2 = arith.addi %acc, %inc : i64
      scf.yield %acc2 : i64
    }
    %coll = layout.constant @SHHIST_COLL
    %oid = llvm.call @coll_get(%st2, %c0, %coll, %kc) : (!llvm.ptr, i64, i64, i64) -> i64
    %size = llvm.call @obj_size(%st2, %oid) : (!llvm.ptr, i64) -> i64
    %max = layout.constant @SHHIST_MAX
    %le = llvm.call @le_create(%null, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %n = llvm.call @shh_load(%st2, %kc, %le) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    // Line 399 (the newest) is all 'A' + 399 mod 256.
    %c399 = arith.constant 399 : i64
    %b399 = arith.trunci %c399 : i64 to i8
    %a65 = arith.constant 65 : i8
    %last = arith.addi %b399, %a65 : i8
    %y = llvm.call @memset(%line, %last, %c200) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %newest = func.call @hist_is(%le, %c0, %line, %c200) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    // Only the newest LE_HIST entries are loaded, the oldest of them line
    // 399 - (LE_HIST - 1).
    %ring = layout.constant @LE_HIST
    %kold = arith.subi %ring, %c1 : i64
    %iold = arith.subi %c399, %kold : i64
    %bold = arith.trunci %iold : i64 to i8
    %cold = arith.addi %bold, %a65 : i8
    %y2 = llvm.call @memset(%line, %cold, %c200) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %oldest = func.call @hist_is(%le, %kold, %line, %c200) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %ends = arith.andi %newest, %oldest : i1
    llvm.call @le_destroy(%le) : (!llvm.ptr) -> ()
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    %t = arith.constant true
    %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
    %ok3a = arith.cmpi eq, %errs, %c0 : i64
    %ok3b = arith.cmpi ule, %size, %max : i64
    %ok3c = arith.cmpi sgt, %size, %c0 : i64
    %ok3d = arith.cmpi eq, %n, %ring : i64
    %ok3e = arith.andi %ok3a, %ok3b : i1
    %ok3f = arith.andi %ok3c, %ok3d : i1
    %ok3g = arith.andi %ok3e, %ok3f : i1
    %ok3 = arith.andi %ok3g, %ends : i1
    %e4 = func.call @t_expect(%e3, %ok3, %c4) : (i64, i1, i64) -> i64
    cf.br ^ret(%e4 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
