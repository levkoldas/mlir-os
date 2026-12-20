// Launcher search model (desktop/launcher.mlir).
//   test_launcher_index     every shell command in commands.txt order with
//                           its label, synopsis and detail (r0-gen mph's
//                           synopsis rule, checked against the help text),
//                           spot checks, then the registered actions (with
//                           synopsis) and the apps.
//   test_launcher_exec      the registry (duplicate, invalid and overflowing
//                           registrations), running a line without a runner
//                           (-ENODEV) and through one, an action's fn, an
//                           unknown action (-ENOENT), bad arguments.
//   test_launcher_query     ranking examples: an exact name above the same
//                           label of an action (index order), a use moving
//                           the action first, a synopsis-only match and its
//                           positions, label match positions, the literal
//                           command line (first after a command word, last
//                           otherwise, replacing the k-th result, trimmed,
//                           not duplicating a recent line), the empty query
//                           listing recent uses, argument errors.
//   test_launcher_frecency  the boost per frecency bucket (hour, day, week)
//                           and per use, zoxide aging (an old entry dropped,
//                           ranks scaled by 0.9 * LR_MAXAGE / sum), the
//                           LR_MAX least-recently-used bound, record errors.
//   test_launcher_persist   encode / decode round trip and every malformed
//                           encoding rejected with the table unchanged.
//   test_launcher_bench     typing words a character at a time over the
//                           real index (every shell command, two actions,
//                           an app): each query extending the previous one
//                           rescores only its matches, and its results
//                           equal those of the same query from scratch;
//                           prints the ns per query both ways, of the
//                           fastest of 20 rounds ("launcher: query from
//                           scratch N ns, incremental M ns").
// Each test returns 0 or the number of the first failed check.
module {
  func.func private @launcher_new() -> !llvm.ptr
  func.func private @launcher_free(!llvm.ptr)
  func.func private @launcher_index_build(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @launcher_registry_add(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @launcher_registry_runner(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  func.func private @launcher_exec(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  func.func private @launcher_query(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @launcher_record_use(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @launcher_recent_encode(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @launcher_recent_decode(!llvm.ptr, !llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global external constant @sh_cmd_count() : i64
  llvm.mlir.global external constant @sh_cmd_table() : !llvm.array<0 x struct<(ptr, i64, ptr, ptr)>>
  llvm.mlir.global external constant @sh_cmd_order() : !llvm.array<0 x i8>

  llvm.mlir.global internal constant @q_head("head")
  llvm.mlir.global internal constant @q_head_syn("head [n]")
  llvm.mlir.global internal constant @q_head_det("first n input lines (default 10)")
  llvm.mlir.global internal constant @q_help("help")
  llvm.mlir.global internal constant @q_help_det("list commands")
  llvm.mlir.global internal constant @q_lock("lock")
  llvm.mlir.global internal constant @q_lock_label("Lock Screen")
  llvm.mlir.global internal constant @q_lock_c("lock\00")
  llvm.mlir.global internal constant @q_lock_label_c("Lock Screen\00")
  llvm.mlir.global internal constant @q_lock_syn_c("Super+L\00")
  llvm.mlir.global internal constant @q_reboot_c("reboot\00")
  llvm.mlir.global internal constant @q_reboot_label_c("Reboot\00")
  llvm.mlir.global internal constant @q_syn("Super+L")
  llvm.mlir.global internal constant @q_viewer("viewer\00")
  llvm.mlir.global internal constant @q_viewer_name("Image Viewer\00")
  llvm.mlir.global internal constant @q_empty("\00")
  llvm.mlir.global internal constant @q_reboot("reboot")
  llvm.mlir.global internal constant @q_jobs("jobs")
  llvm.mlir.global internal constant @q_ping("ping")
  llvm.mlir.global internal constant @q_ps("ps")
  llvm.mlir.global internal constant @q_objline("obj read 5")
  llvm.mlir.global internal constant @q_zz(" zz top ")
  llvm.mlir.global internal constant @q_nosuch("nosuchcmd")
  // Words typed by the bench, NUL-separated, then an empty one.
  llvm.mlir.global internal constant @bench_words("lock\00theme\00obj read 5\00ping\00settings\00store\00nosuchcmd\00rb\00\00")
  llvm.mlir.global internal constant @bench_reset("~")
  llvm.mlir.global internal constant @m_bench("launcher: query from scratch \00")
  llvm.mlir.global internal constant @m_bench2(" ns, incremental \00")
  llvm.mlir.global internal constant @m_bench3(" ns\0A\00")

  func.func private @res(%out: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @lx_result
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @item(%lx: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %base = layout.load %lx, @launcher::@items : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @lx_item
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  }
  func.func private @b(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  // a (al bytes) equals b (bl bytes).
  func.func private @eq(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i1 {
    %same = arith.cmpi eq, %al, %bl : i64
    %r = scf.if %same -> (i1) {
      %m = func.call @t_memeq(%a, %b, %al) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // Result r's label equals s (n bytes).
  func.func private @label_is(%r: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i1 {
    %l = layout.load %r, @lx_result::@label : !llvm.ptr -> !llvm.ptr
    %ll = layout.load %r, @lx_result::@llen : !llvm.ptr -> i64
    %e = func.call @eq(%l, %ll, %s, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    return %e : i1
  }
  // Counts an action's runs in ctx (an i64).
  func.func private @act_fn(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = llvm.load %ctx : !llvm.ptr -> i64
    %v1 = arith.addi %v, %c1 : i64
    llvm.store %v1, %ctx : i64, !llvm.ptr
    %r = arith.constant 7 : i64
    return %r : i64
  }
  // Records the line's length in ctx; returns 5.
  func.func private @run_fn(%ctx: !llvm.ptr, %line: !llvm.ptr, %len: i64) -> i64 {
    llvm.store %len, %ctx : i64, !llvm.ptr
    %r = arith.constant 5 : i64
    return %r : i64
  }

  // A registry with the actions lock ("Lock Screen", "Super+L") and
  // reboot ("Reboot"), and one app record ("viewer", "Image Viewer").
  func.func private @fixtures() -> (!llvm.ptr, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @la_registry
    %reg = llvm.call @alloc_zeroed(%rsz) : (i64) -> !llvm.ptr
    %fn = work.fn_addr @act_fn
    %id0 = llvm.mlir.addressof @q_lock_c : !llvm.ptr
    %lb0 = llvm.mlir.addressof @q_lock_label_c : !llvm.ptr
    %sy0 = llvm.mlir.addressof @q_lock_syn_c : !llvm.ptr
    %id1 = llvm.mlir.addressof @q_reboot_c : !llvm.ptr
    %lb1 = llvm.mlir.addressof @q_reboot_label_c : !llvm.ptr
    %r0 = func.call @launcher_registry_add(%reg, %id0, %lb0, %sy0, %fn, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %r1 = func.call @launcher_registry_add(%reg, %id1, %lb1, %null, %fn, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %asz = layout.size @desk_app
    %app = llvm.call @alloc_zeroed(%asz) : (i64) -> !llvm.ptr
    %aid = layout.addr %app, @desk_app::@id : !llvm.ptr
    %anm = layout.addr %app, @desk_app::@name : !llvm.ptr
    %vi = llvm.mlir.addressof @q_viewer : !llvm.ptr
    %vn = llvm.mlir.addressof @q_viewer_name : !llvm.ptr
    %x0 = llvm.call @memcpy(%aid, %vi, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %x1 = llvm.call @memcpy(%anm, %vn, %c13) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %reg, %app : !llvm.ptr, !llvm.ptr
  }
  func.func private @fresh() -> (!llvm.ptr, !llvm.ptr, !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %reg, %app = func.call @fixtures() : () -> (!llvm.ptr, !llvm.ptr)
    %lx = func.call @launcher_new() : () -> !llvm.ptr
    %n = func.call @launcher_index_build(%lx, %reg, %app, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %lx, %reg, %app : !llvm.ptr, !llvm.ptr, !llvm.ptr
  }
  func.func private @done(%lx: !llvm.ptr, %reg: !llvm.ptr, %app: !llvm.ptr) {
    func.call @launcher_free(%lx) : (!llvm.ptr) -> ()
    llvm.call @free(%reg) : (!llvm.ptr) -> ()
    llvm.call @free(%app) : (!llvm.ptr) -> ()
    return
  }

  //===-- index -------------------------------------------------------------===//

  // Command j of the index against table entry order[j]: codes k + 0..3.
  func.func private @check_cmd(%acc: i64, %lx: !llvm.ptr, %j: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %c58 = arith.constant 58 : i64
    %true_c = arith.constant true
    %ord = llvm.mlir.addressof @sh_cmd_order : !llvm.ptr
    %i = func.call @b(%ord, %j) : (!llvm.ptr, i64) -> i64
    %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    %np = llvm.getelementptr %tbl[%i, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
    %lp = llvm.getelementptr %tbl[%i, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
    %hp = llvm.getelementptr %tbl[%i, 3] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
    %name = llvm.load %np : !llvm.ptr -> !llvm.ptr
    %len = llvm.load %lp : !llvm.ptr -> i64
    %help = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    %hl = llvm.call @strlen(%help) : (!llvm.ptr) -> i64
    %it = func.call @item(%lx, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    %kind = layout.load %it, @lx_item::@kind : !llvm.ptr -> i64
    %id = layout.load %it, @lx_item::@id : !llvm.ptr -> i64
    %lab = layout.load %it, @lx_item::@label : !llvm.ptr -> !llvm.ptr
    %ll = layout.load %it, @lx_item::@llen : !llvm.ptr -> i64
    %syn = layout.load %it, @lx_item::@syn : !llvm.ptr -> !llvm.ptr
    %sl = layout.load %it, @lx_item::@slen : !llvm.ptr -> i64
    %det = layout.load %it, @lx_item::@detail : !llvm.ptr -> !llvm.ptr
    %dl = layout.load %it, @lx_item::@dlen : !llvm.ptr -> i64
    %lkc = layout.constant @LK_CMD
    %a0 = func.call @t_expect_eq(%acc, %kind, %lkc, %k) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %id, %i, %k) : (i64, i64, i64, i64) -> i64
    %lok = func.call @eq(%lab, %ll, %name, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %k1 = arith.addi %k, %c1 : i64
    %a2 = func.call @t_expect(%a1, %lok, %k1) : (i64, i1, i64) -> i64
    // Synopsis: the help starts with name + (space | ':' | end).
    %long = arith.cmpi sge, %hl, %len : i64
    %has = scf.if %long -> (i1) {
      %pre = func.call @t_memeq(%help, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %end = arith.cmpi eq, %hl, %len : i64
      %r = scf.if %end -> (i1) {
        scf.yield %pre : i1
      } else {
        %x = func.call @b(%help, %len) : (!llvm.ptr, i64) -> i64
        %sp = arith.cmpi eq, %x, %c32 : i64
        %co = arith.cmpi eq, %x, %c58 : i64
        %sep = arith.ori %sp, %co : i1
        %ok = arith.andi %pre, %sep : i1
        scf.yield %ok : i1
      }
      scf.yield %r : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %k2 = arith.addi %k, %c2 : i64
    %k3 = arith.addi %k, %c3 : i64
    %a5 = scf.if %has -> (i64) {
      // syn = help[0, sl), then ": " and the detail, or the whole help.
      %pre = llvm.icmp "eq" %syn, %help : !llvm.ptr
      %inside = arith.cmpi sge, %sl, %len : i64
      %ok0 = arith.andi %pre, %inside : i1
      %whole = arith.cmpi eq, %sl, %hl : i64
      %rest = scf.if %whole -> (i1) {
        %z = arith.cmpi eq, %dl, %c0 : i64
        scf.yield %z : i1
      } else {
        %x = func.call @b(%help, %sl) : (!llvm.ptr, i64) -> i64
        %sl1 = arith.addi %sl, %c1 : i64
        %y = func.call @b(%help, %sl1) : (!llvm.ptr, i64) -> i64
        %isc = arith.cmpi eq, %x, %c58 : i64
        %iss = arith.cmpi eq, %y, %c32 : i64
        %sl2 = arith.addi %sl, %c2 : i64
        %dp = func.call @at(%help, %sl2) : (!llvm.ptr, i64) -> !llvm.ptr
        %dlw = arith.subi %hl, %sl2 : i64
        %dok = func.call @eq(%det, %dl, %dp, %dlw) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %s1 = arith.andi %isc, %iss : i1
        %s2 = arith.andi %s1, %dok : i1
        scf.yield %s2 : i1
      }
      // No ": " before the synopsis' end.
      %first = scf.for %b = %c0 to %sl step %c1 iter_args(%f = %true_c) -> (i1) : i64 {
        %x = func.call @b(%help, %b) : (!llvm.ptr, i64) -> i64
        %b1 = arith.addi %b, %c1 : i64
        %y = func.call @b(%help, %b1) : (!llvm.ptr, i64) -> i64
        %isc = arith.cmpi eq, %x, %c58 : i64
        %iss = arith.cmpi eq, %y, %c32 : i64
        %bad0 = arith.andi %isc, %iss : i1
        %t = arith.constant true
        %good = arith.xori %bad0, %t : i1
        %nf = arith.andi %f, %good : i1
        scf.yield %nf : i1
      }
      %x0 = func.call @t_expect(%a2, %ok0, %k2) : (i64, i1, i64) -> i64
      %x1 = func.call @t_expect(%x0, %rest, %k3) : (i64, i1, i64) -> i64
      %x2 = func.call @t_expect(%x1, %first, %k3) : (i64, i1, i64) -> i64
      scf.yield %x2 : i64
    } else {
      %z = arith.cmpi eq, %sl, %c0 : i64
      %dok = func.call @eq(%det, %dl, %help, %hl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %x0 = func.call @t_expect(%a2, %z, %k2) : (i64, i1, i64) -> i64
      %x1 = func.call @t_expect(%x0, %dok, %k3) : (i64, i1, i64) -> i64
      scf.yield %x1 : i64
    }
    return %a5 : i64
  }

  func.func @test_launcher_index() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %reg, %app = func.call @fixtures() : () -> (!llvm.ptr, !llvm.ptr)
    %lx = func.call @launcher_new() : () -> !llvm.ptr
    %n = func.call @launcher_index_build(%lx, %reg, %app, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %cg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
    %ncmd = llvm.load %cg : !llvm.ptr -> i64
    %c3x = arith.constant 3 : i64
    %want = arith.addi %ncmd, %c3x : i64
    %a0 = func.call @t_expect_eq(%c0, %n, %want, %c1) : (i64, i64, i64, i64) -> i64
    %many = arith.cmpi sge, %ncmd, %c32 : i64
    %a1 = func.call @t_expect(%a0, %many, %c1) : (i64, i1, i64) -> i64
    // Every command (codes 10 + 4 j ..).
    %a2 = scf.for %j = %c0 to %ncmd step %c1 iter_args(%a = %a1) -> (i64) : i64 {
      %k0 = arith.muli %j, %c4 : i64
      %k = arith.addi %k0, %c32 : i64
      %x = func.call @check_cmd(%a, %lx, %j, %k) : (i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    // Spot checks: "head [n]" / "first n input lines (default 10)"; help
    // has no synopsis.
    %hn = llvm.mlir.addressof @q_head : !llvm.ptr
    %hs = llvm.mlir.addressof @q_head_syn : !llvm.ptr
    %hd = llvm.mlir.addressof @q_head_det : !llvm.ptr
    %hp = llvm.mlir.addressof @q_help : !llvm.ptr
    %hpd = llvm.mlir.addressof @q_help_det : !llvm.ptr
    %spot:2 = scf.for %j = %c0 to %ncmd step %c1 iter_args(%h = %c0, %p = %c0) -> (i64, i64) : i64 {
      %it = func.call @item(%lx, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %lab = layout.load %it, @lx_item::@label : !llvm.ptr -> !llvm.ptr
      %ll = layout.load %it, @lx_item::@llen : !llvm.ptr -> i64
      %syn = layout.load %it, @lx_item::@syn : !llvm.ptr -> !llvm.ptr
      %sl = layout.load %it, @lx_item::@slen : !llvm.ptr -> i64
      %det = layout.load %it, @lx_item::@detail : !llvm.ptr -> !llvm.ptr
      %dl = layout.load %it, @lx_item::@dlen : !llvm.ptr -> i64
      %ish = func.call @eq(%lab, %ll, %hn, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %s1 = func.call @eq(%syn, %sl, %hs, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %c32b = arith.constant 32 : i64
      %d1 = func.call @eq(%det, %dl, %hd, %c32b) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %hok = arith.andi %s1, %d1 : i1
      %hgood = arith.andi %ish, %hok : i1
      %isp = func.call @eq(%lab, %ll, %hp, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %c13b = arith.constant 13 : i64
      %d2 = func.call @eq(%det, %dl, %hpd, %c13b) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %z = arith.cmpi eq, %sl, %c0 : i64
      %pok = arith.andi %d2, %z : i1
      %pgood = arith.andi %isp, %pok : i1
      %h1 = arith.extui %hgood : i1 to i64
      %p1 = arith.extui %pgood : i1 to i64
      %h2 = arith.addi %h, %h1 : i64
      %p2 = arith.addi %p, %p1 : i64
      scf.yield %h2, %p2 : i64, i64
    }
    %a3 = func.call @t_expect_eq(%a2, %spot#0, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %spot#1, %c1, %c6) : (i64, i64, i64, i64) -> i64
    // Actions after the commands (lock first, with its synopsis), then the
    // app.
    %ia = func.call @item(%lx, %ncmd) : (!llvm.ptr, i64) -> !llvm.ptr
    %ka = layout.load %ia, @lx_item::@kind : !llvm.ptr -> i64
    %ida = layout.load %ia, @lx_item::@id : !llvm.ptr -> i64
    %keya = layout.load %ia, @lx_item::@key : !llvm.ptr -> !llvm.ptr
    %kla = layout.load %ia, @lx_item::@klen : !llvm.ptr -> i64
    %laba = layout.load %ia, @lx_item::@label : !llvm.ptr -> !llvm.ptr
    %lla = layout.load %ia, @lx_item::@llen : !llvm.ptr -> i64
    %syna = layout.load %ia, @lx_item::@syn : !llvm.ptr -> !llvm.ptr
    %sla = layout.load %ia, @lx_item::@slen : !llvm.ptr -> i64
    %lka = layout.constant @LK_ACTION
    %a5 = func.call @t_expect_eq(%a4, %ka, %lka, %c8) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %ida, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %lk = llvm.mlir.addressof @q_lock : !llvm.ptr
    %ll2 = llvm.mlir.addressof @q_lock_label : !llvm.ptr
    %sy = llvm.mlir.addressof @q_syn : !llvm.ptr
    %c7x = arith.constant 7 : i64
    %e1 = func.call @eq(%keya, %kla, %lk, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e2 = func.call @eq(%laba, %lla, %ll2, %c11) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e2s = func.call @eq(%syna, %sla, %sy, %c7x) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a7 = func.call @t_expect(%a6, %e1, %c8) : (i64, i1, i64) -> i64
    %a8a = func.call @t_expect(%a7, %e2, %c8) : (i64, i1, i64) -> i64
    %a8 = func.call @t_expect(%a8a, %e2s, %c8) : (i64, i1, i64) -> i64
    %nm1 = arith.subi %n, %c1 : i64
    %iz = func.call @item(%lx, %nm1) : (!llvm.ptr, i64) -> !llvm.ptr
    %kz = layout.load %iz, @lx_item::@kind : !llvm.ptr -> i64
    %keyz = layout.load %iz, @lx_item::@key : !llvm.ptr -> !llvm.ptr
    %klz = layout.load %iz, @lx_item::@klen : !llvm.ptr -> i64
    %labz = layout.load %iz, @lx_item::@label : !llvm.ptr -> !llvm.ptr
    %llz = layout.load %iz, @lx_item::@llen : !llvm.ptr -> i64
    %lkp = layout.constant @LK_APP
    %a9 = func.call @t_expect_eq(%a8, %kz, %lkp, %c13) : (i64, i64, i64, i64) -> i64
    %vi = llvm.mlir.addressof @q_viewer : !llvm.ptr
    %vn = llvm.mlir.addressof @q_viewer_name : !llvm.ptr
    %c12x = arith.constant 12 : i64
    %e3 = func.call @eq(%keyz, %klz, %vi, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e4 = func.call @eq(%labz, %llz, %vn, %c12x) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a10a = func.call @t_expect(%a9, %e3, %c13) : (i64, i1, i64) -> i64
    %a10 = func.call @t_expect(%a10a, %e4, %c13) : (i64, i1, i64) -> i64
    // Rebuilding replaces the index.
    %n2 = func.call @launcher_index_build(%lx, %reg, %app, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %n2, %n, %c14) : (i64, i64, i64, i64) -> i64
    %cm1x = arith.constant -1 : i64
    %ebad = func.call @launcher_index_build(%lx, %reg, %app, %cm1x) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %einvx = arith.constant -22 : i64
    %a11b = func.call @t_expect_eq(%a11, %ebad, %einvx, %c14) : (i64, i64, i64, i64) -> i64
    func.call @done(%lx, %reg, %app) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %a11b : i64
  }

  //===-- query -------------------------------------------------------------===//

  func.func @test_launcher_query() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %k = arith.constant 9 : i64
    %t0 = arith.constant 1000 : i64
    %true0 = arith.constant true
    %lx, %reg, %app = func.call @fresh() : () -> (!llvm.ptr, !llvm.ptr, !llvm.ptr)
    %rsz = layout.size @lx_result
    %obytes = arith.muli %rsz, %k : i64
    %out = llvm.call @alloc(%obytes) : (i64) -> !llvm.ptr
    %lkc = layout.constant @LK_CMD
    %lka = layout.constant @LK_ACTION
    %lkl = layout.constant @LK_LINE
    %r0 = func.call @res(%out, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %r1 = func.call @res(%out, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    // "reboot": the command, then the action of the same label length.
    %qr = llvm.mlir.addressof @q_reboot : !llvm.ptr
    %n1 = func.call @launcher_query(%lx, %qr, %c6, %t0, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %two = arith.cmpi sge, %n1, %c2 : i64
    %a0 = func.call @t_expect(%c0, %two, %c1) : (i64, i1, i64) -> i64
    %k0 = layout.load %r0, @lx_result::@kind : !llvm.ptr -> i64
    %k1 = layout.load %r1, @lx_result::@kind : !llvm.ptr -> i64
    %s0 = layout.load %r0, @lx_result::@score : !llvm.ptr -> i64
    %s1 = layout.load %r1, @lx_result::@score : !llvm.ptr -> i64
    %a1 = func.call @t_expect_eq(%a0, %k0, %lkc, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %k1, %lka, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %s1, %s0, %c2) : (i64, i64, i64, i64) -> i64
    %np0 = layout.load %r0, @lx_result::@npos : !llvm.ptr -> i64
    %a4 = func.call @t_expect_eq(%a3, %np0, %c6, %c2) : (i64, i64, i64, i64) -> i64
    // Results are sorted: tier, then score, descending.
    %sorted = scf.for %i = %c1 to %n1 step %c1 iter_args(%ok = %true0) -> (i1) : i64 {
      %im1 = arith.subi %i, %c1 : i64
      %ra = func.call @res(%out, %im1) : (!llvm.ptr, i64) -> !llvm.ptr
      %rb = func.call @res(%out, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %ta = layout.load %ra, @lx_result::@tier : !llvm.ptr -> i64
      %tb = layout.load %rb, @lx_result::@tier : !llvm.ptr -> i64
      %sa = layout.load %ra, @lx_result::@score : !llvm.ptr -> i64
      %sb = layout.load %rb, @lx_result::@score : !llvm.ptr -> i64
      %tg = arith.cmpi sgt, %ta, %tb : i64
      %te = arith.cmpi eq, %ta, %tb : i64
      %se = arith.cmpi sge, %sa, %sb : i64
      %x = arith.andi %te, %se : i1
      %y = arith.ori %tg, %x : i1
      %z = arith.andi %ok, %y : i1
      scf.yield %z : i1
    }
    %a5 = func.call @t_expect(%a4, %sorted, %c3) : (i64, i1, i64) -> i64
    // A use of the action puts it first.
    %rbk = llvm.mlir.addressof @q_reboot : !llvm.ptr
    %u0 = func.call @launcher_record_use(%lx, %lka, %rbk, %c6, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %u0, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %n2 = func.call @launcher_query(%lx, %qr, %c6, %t0, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %k2 = layout.load %r0, @lx_result::@kind : !llvm.ptr -> i64
    %a7 = func.call @t_expect_eq(%a6, %k2, %lka, %c4) : (i64, i64, i64, i64) -> i64
    // "jobs": the label match's positions 0..3.
    %qj = llvm.mlir.addressof @q_jobs : !llvm.ptr
    %n3 = func.call @launcher_query(%lx, %qj, %c4, %t0, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %f3 = layout.load %r0, @lx_result::@field : !llvm.ptr -> i64
    %np3 = layout.load %r0, @lx_result::@npos : !llvm.ptr -> i64
    %lq = layout.constant @LQ_LABEL
    %a8 = func.call @t_expect_eq(%a7, %f3, %lq, %c5) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %np3, %c4, %c5) : (i64, i64, i64, i64) -> i64
    %jl = func.call @label_is(%r0, %qj, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a10 = func.call @t_expect(%a9, %jl, %c5) : (i64, i1, i64) -> i64
    %a11 = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %a10) -> (i64) : i64 {
      %p = layout.load %r0, @lx_result::@pos[%i] : !llvm.ptr -> i32
      %p64 = arith.extsi %p : i32 to i64
      %x = func.call @t_expect_eq(%a, %p64, %i, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    // "ping" names no command: the best match is in a synopsis, and its
    // positions spell "ping" in it.
    %qp = llvm.mlir.addressof @q_ping : !llvm.ptr
    %n4 = func.call @launcher_query(%lx, %qp, %c4, %t0, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %some4 = arith.cmpi sge, %n4, %c1 : i64
    %a12 = func.call @t_expect(%a11, %some4, %c6) : (i64, i1, i64) -> i64
    %f4 = layout.load %r0, @lx_result::@field : !llvm.ptr -> i64
    %t4 = layout.load %r0, @lx_result::@tier : !llvm.ptr -> i64
    %lqs = layout.constant @LQ_SYNOPSIS
    %a13 = func.call @t_expect_eq(%a12, %f4, %lqs, %c6) : (i64, i64, i64, i64) -> i64
    %a14 = func.call @t_expect_eq(%a13, %t4, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %syn4 = layout.load %r0, @lx_result::@syn : !llvm.ptr -> !llvm.ptr
    %a15 = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %a14) -> (i64) : i64 {
      %p = layout.load %r0, @lx_result::@pos[%i] : !llvm.ptr -> i32
      %p64 = arith.extsi %p : i32 to i64
      %ch = func.call @b(%syn4, %p64) : (!llvm.ptr, i64) -> i64
      %w = func.call @b(%qp, %i) : (!llvm.ptr, i64) -> i64
      %x = func.call @t_expect_eq(%a, %ch, %w, %c8) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    // A command line: offered first after a command word.
    %qo = llvm.mlir.addressof @q_objline : !llvm.ptr
    %n5 = func.call @launcher_query(%lx, %qo, %c10, %t0, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %some5 = arith.cmpi sge, %n5, %c1 : i64
    %a16 = func.call @t_expect(%a15, %some5, %c10) : (i64, i1, i64) -> i64
    %k5 = layout.load %r0, @lx_result::@kind : !llvm.ptr -> i64
    %i5 = layout.load %r0, @lx_result::@item : !llvm.ptr -> i64
    %a17 = func.call @t_expect_eq(%a16, %k5, %lkl, %c10) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @t_expect_eq(%a17, %i5, %cm1, %c10) : (i64, i64, i64, i64) -> i64
    %ol = func.call @label_is(%r0, %qo, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a19 = func.call @t_expect(%a18, %ol, %c10) : (i64, i1, i64) -> i64
    // Not a command word: last, trimmed; with k = 1 it replaces the best.
    %qz = llvm.mlir.addressof @q_zz : !llvm.ptr
    %c8b = arith.constant 8 : i64
    %n6 = func.call @launcher_query(%lx, %qz, %c8b, %t0, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %some6 = arith.cmpi sge, %n6, %c1 : i64
    %a20 = func.call @t_expect(%a19, %some6, %c32) : (i64, i1, i64) -> i64
    %last6 = arith.subi %n6, %c1 : i64
    %rl = func.call @res(%out, %last6) : (!llvm.ptr, i64) -> !llvm.ptr
    %kl6 = layout.load %rl, @lx_result::@kind : !llvm.ptr -> i64
    %il6 = layout.load %rl, @lx_result::@item : !llvm.ptr -> i64
    %a21 = func.call @t_expect_eq(%a20, %kl6, %lkl, %c32) : (i64, i64, i64, i64) -> i64
    %a22 = func.call @t_expect_eq(%a21, %il6, %cm1, %c32) : (i64, i64, i64, i64) -> i64
    %qz1 = func.call @at(%qz, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %zl = func.call @label_is(%rl, %qz1, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a23 = func.call @t_expect(%a22, %zl, %c32) : (i64, i1, i64) -> i64
    %n7 = func.call @launcher_query(%lx, %qz, %c8b, %t0, %out, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %i7 = layout.load %r0, @lx_result::@item : !llvm.ptr -> i64
    %a24 = func.call @t_expect_eq(%a23, %n7, %c1, %c32) : (i64, i64, i64, i64) -> i64
    %a25 = func.call @t_expect_eq(%a24, %i7, %cm1, %c32) : (i64, i64, i64, i64) -> i64
    // No space, no command line.
    %n3b = func.call @launcher_query(%lx, %qj, %c4, %t0, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %nl2 = scf.for %i = %c0 to %n3b step %c1 iter_args(%c = %c0) -> (i64) : i64 {
      %r = func.call @res(%out, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kk = layout.load %r, @lx_result::@kind : !llvm.ptr -> i64
      %isl = arith.cmpi eq, %kk, %lkl : i64
      %one = arith.extui %isl : i1 to i64
      %c2x = arith.addi %c, %one : i64
      scf.yield %c2x : i64
    }
    %c33 = arith.constant 33 : i64
    %a26 = func.call @t_expect_eq(%a25, %nl2, %c0, %c33) : (i64, i64, i64, i64) -> i64
    // Empty query: the recent uses, most recent first.
    %psk = llvm.mlir.addressof @q_ps : !llvm.ptr
    %lockk = llvm.mlir.addressof @q_lock : !llvm.ptr
    %t1 = arith.constant 1001 : i64
    %t2 = arith.constant 1002 : i64
    %t3 = arith.constant 1003 : i64
    %u1 = func.call @launcher_record_use(%lx, %lkc, %psk, %c2, %t1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %u2 = func.call @launcher_record_use(%lx, %lkl, %qo, %c10, %t2) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %u3 = func.call @launcher_record_use(%lx, %lka, %lockk, %c4, %t3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %u12 = arith.ori %u1, %u2 : i64
    %u123 = arith.ori %u12, %u3 : i64
    %c34 = arith.constant 34 : i64
    %a27 = func.call @t_expect_eq(%a26, %u123, %c0, %c34) : (i64, i64, i64, i64) -> i64
    %n8 = func.call @launcher_query(%lx, %qo, %c0, %t3, %out, %c5) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %c35 = arith.constant 35 : i64
    %c4b = arith.constant 4 : i64
    // lock, obj read 5, ps, reboot (the action, used first).
    %a28 = func.call @t_expect_eq(%a27, %n8, %c4b, %c35) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @res(%out, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %r3 = func.call @res(%out, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %ll2 = llvm.mlir.addressof @q_lock_label : !llvm.ptr
    %c11 = arith.constant 11 : i64
    %e0 = func.call @label_is(%r0, %ll2, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e1 = func.call @label_is(%r1, %qo, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e2 = func.call @label_is(%r2, %psk, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %kr3 = layout.load %r3, @lx_result::@kind : !llvm.ptr -> i64
    %e3 = arith.cmpi eq, %kr3, %lka : i64
    %kr1 = layout.load %r1, @lx_result::@kind : !llvm.ptr -> i64
    %e4 = arith.cmpi eq, %kr1, %lkl : i64
    %e01 = arith.andi %e0, %e1 : i1
    %e23 = arith.andi %e2, %e3 : i1
    %e0123 = arith.andi %e01, %e23 : i1
    %eall = arith.andi %e0123, %e4 : i1
    %a29 = func.call @t_expect(%a28, %eall, %c35) : (i64, i1, i64) -> i64
    %n9 = func.call @launcher_query(%lx, %qo, %c0, %t3, %out, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a30 = func.call @t_expect_eq(%a29, %n9, %c2, %c35) : (i64, i64, i64, i64) -> i64
    // The recent line equal to the query is not offered twice.
    %n10 = func.call @launcher_query(%lx, %qo, %c10, %t3, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %lines = scf.for %i = %c0 to %n10 step %c1 iter_args(%c = %c0) -> (i64) : i64 {
      %r = func.call @res(%out, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kk = layout.load %r, @lx_result::@kind : !llvm.ptr -> i64
      %isl = arith.cmpi eq, %kk, %lkl : i64
      %one = arith.extui %isl : i1 to i64
      %c2x = arith.addi %c, %one : i64
      scf.yield %c2x : i64
    }
    %c36 = arith.constant 36 : i64
    %a31 = func.call @t_expect_eq(%a30, %lines, %c1, %c36) : (i64, i64, i64, i64) -> i64
    %i10 = layout.load %r0, @lx_result::@item : !llvm.ptr -> i64
    %a32 = func.call @t_expect_eq(%a31, %i10, %cm1, %c36) : (i64, i64, i64, i64) -> i64
    // Arguments.
    %c37 = arith.constant 37 : i64
    %e5 = func.call @launcher_query(%lx, %qo, %cm1, %t3, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e6 = func.call @launcher_query(%lx, %qo, %c10, %t3, %out, %cm1) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %e7 = func.call @launcher_query(%lx, %qo, %c10, %t3, %out, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a33 = func.call @t_expect_eq(%a32, %e5, %einval, %c37) : (i64, i64, i64, i64) -> i64
    %a34 = func.call @t_expect_eq(%a33, %e6, %einval, %c37) : (i64, i64, i64, i64) -> i64
    %a35 = func.call @t_expect_eq(%a34, %e7, %c0, %c37) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    func.call @done(%lx, %reg, %app) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %a35 : i64
  }

  //===-- frecency ----------------------------------------------------------===//

  // Score of the best result for "ps" at now.
  func.func private @ps_score(%lx: !llvm.ptr, %out: !llvm.ptr, %now: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %q = llvm.mlir.addressof @q_ps : !llvm.ptr
    %n = func.call @launcher_query(%lx, %q, %c2, %now, %out, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %s = layout.load %out, @lx_result::@score : !llvm.ptr -> i64
    return %s : i64
  }

  // Line key "l<tens><units>" for i < 100 into buf (3 bytes).
  func.func private @line_key(%buf: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %l = arith.constant 108 : i8
    %p0 = llvm.getelementptr %buf[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %l, %p0 : i8, !llvm.ptr
    %t = arith.divui %i, %c10 : i64
    %u = arith.remui %i, %c10 : i64
    %ta = arith.addi %t, %c48 : i64
    %ua = arith.addi %u, %c48 : i64
    %t8 = arith.trunci %ta : i64 to i8
    %u8 = arith.trunci %ua : i64 to i8
    %p1 = llvm.getelementptr %buf[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %buf[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %t8, %p1 : i8, !llvm.ptr
    llvm.store %u8, %p2 : i8, !llvm.ptr
    return
  }

  func.func @test_launcher_frecency() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %t0 = arith.constant 1000 : i64
    %lx, %reg, %app = func.call @fresh() : () -> (!llvm.ptr, !llvm.ptr, !llvm.ptr)
    %rsz = layout.size @lx_result
    %out = llvm.call @alloc(%rsz) : (i64) -> !llvm.ptr
    %lkc = layout.constant @LK_CMD
    %lkl = layout.constant @LK_LINE
    %psk = llvm.mlir.addressof @q_ps : !llvm.ptr
    %base = func.call @ps_score(%lx, %out, %t0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %u0 = func.call @launcher_record_use(%lx, %lkc, %psk, %c2, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %u0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    // One use: x4 within the hour (frecency 4: +3 * LR_BOOST), x2 within
    // the day (2: +2 * 2), x1/2 within the week and x1/4 after (0 whole
    // uses: no boost).
    %h1 = arith.constant 4599 : i64
    %h2 = arith.constant 4600 : i64
    %d2 = arith.constant 87400 : i64
    %w2 = arith.constant 605800 : i64
    %s1 = func.call @ps_score(%lx, %out, %t0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s2 = func.call @ps_score(%lx, %out, %h1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s3 = func.call @ps_score(%lx, %out, %h2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s4 = func.call @ps_score(%lx, %out, %d2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s5 = func.call @ps_score(%lx, %out, %w2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %b1 = arith.subi %s1, %base : i64
    %b2 = arith.subi %s2, %base : i64
    %b3 = arith.subi %s3, %base : i64
    %b4 = arith.subi %s4, %base : i64
    %b5 = arith.subi %s5, %base : i64
    %a1 = func.call @t_expect_eq(%a0, %b1, %c6, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %b2, %c6, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %b3, %c4, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %b4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %b5, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // Five uses within the hour: frecency 20 (5 bits): +10; a clock behind
    // the last use counts as no time passed.
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %u = func.call @launcher_record_use(%lx, %lkc, %psk, %c2, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    }
    %s6 = func.call @ps_score(%lx, %out, %t0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %s7 = func.call @ps_score(%lx, %out, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %b6 = arith.subi %s6, %base : i64
    %b7 = arith.subi %s7, %base : i64
    %a6 = func.call @t_expect_eq(%a5, %b6, %c10, %c5) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %b7, %c10, %c5) : (i64, i64, i64, i64) -> i64
    %n1 = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %a8 = func.call @t_expect_eq(%a7, %n1, %c1, %c6) : (i64, i64, i64, i64) -> i64
    // Aging: line "l00" once, then "l01" 1000 times: the sum passes 1000
    // uses at the last one; every rank is scaled by 0.9 * 1000 / 1001:
    // "l00" falls below one use and is dropped, "ps" (5 uses) stays.
    %key = llvm.alloca %c3 x i8 : (i64) -> !llvm.ptr
    func.call @line_key(%key, %c0) : (!llvm.ptr, i64) -> ()
    %ua = func.call @launcher_record_use(%lx, %lkl, %key, %c3, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    func.call @line_key(%key, %c1) : (!llvm.ptr, i64) -> ()
    %c994 = arith.constant 994 : i64
    scf.for %i = %c0 to %c994 step %c1 : i64 {
      %u = func.call @launcher_record_use(%lx, %lkl, %key, %c3, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    }
    // 5 (ps) + 1 (l00) + 994 = 1000 uses: no aging yet.
    %n2 = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %a9 = func.call @t_expect_eq(%a8, %n2, %c3, %c7) : (i64, i64, i64, i64) -> i64
    %ub = func.call @launcher_record_use(%lx, %lkl, %key, %c3, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %n3 = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %a10 = func.call @t_expect_eq(%a9, %n3, %c2, %c8) : (i64, i64, i64, i64) -> i64
    %e0 = layout.addr %lx, @launcher::@recent[%c0] : !llvm.ptr
    %rank = layout.load %e0, @lr_entry::@rank : !llvm.ptr -> i32
    %rank64 = arith.extsi %rank : i32 to i64
    // 995 * 256 * (9 * 256000) / (10 * 1001 * 256)
    %want = arith.constant 229018 : i64
    %a11 = func.call @t_expect_eq(%a10, %rank64, %want, %c9) : (i64, i64, i64, i64) -> i64
    %k0 = layout.addr %e0, @lr_entry::@key : !llvm.ptr
    %same = func.call @t_memeq(%k0, %key, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a12 = func.call @t_expect(%a11, %same, %c9) : (i64, i1, i64) -> i64
    // LR_MAX entries, least recently used dropped: l00 .. l40 leave l09 ..
    // l40, most recent first.
    %c41 = arith.constant 41 : i64
    scf.for %i = %c0 to %c41 step %c1 : i64 {
      func.call @line_key(%key, %i) : (!llvm.ptr, i64) -> ()
      %u = func.call @launcher_record_use(%lx, %lkl, %key, %c3, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    }
    %max = layout.constant @LR_MAX
    %n4 = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %a13 = func.call @t_expect_eq(%a12, %n4, %max, %c10) : (i64, i64, i64, i64) -> i64
    %c31 = arith.constant 31 : i64
    %c40 = arith.constant 40 : i64
    %e31 = layout.addr %lx, @launcher::@recent[%c31] : !llvm.ptr
    %k31 = layout.addr %e31, @lr_entry::@key : !llvm.ptr
    func.call @line_key(%key, %c9) : (!llvm.ptr, i64) -> ()
    %m31 = func.call @t_memeq(%k31, %key, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k00 = layout.addr %e0, @lr_entry::@key : !llvm.ptr
    func.call @line_key(%key, %c40) : (!llvm.ptr, i64) -> ()
    %m0 = func.call @t_memeq(%k00, %key, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a14 = func.call @t_expect(%a13, %m31, %c11) : (i64, i1, i64) -> i64
    %a15 = func.call @t_expect(%a14, %m0, %c11) : (i64, i1, i64) -> i64
    // Errors.
    %einval = arith.constant -22 : i64
    %e2big = arith.constant -7 : i64
    %enoent = arith.constant -2 : i64
    %big = arith.constant 233 : i64
    %c9b = arith.constant 9 : i64
    %buf = llvm.call @alloc(%big) : (i64) -> !llvm.ptr
    %r0 = func.call @launcher_record_use(%lx, %c0, %psk, %c2, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r1 = func.call @launcher_record_use(%lx, %lkl, %psk, %c0, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %r2 = func.call @launcher_record_use(%lx, %lkl, %buf, %big, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ns = llvm.mlir.addressof @q_nosuch : !llvm.ptr
    %r3 = func.call @launcher_record_use(%lx, %lkc, %ns, %c9b, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a16 = func.call @t_expect_eq(%a15, %r0, %einval, %c12) : (i64, i64, i64, i64) -> i64
    %a17 = func.call @t_expect_eq(%a16, %r1, %einval, %c12) : (i64, i64, i64, i64) -> i64
    %a18 = func.call @t_expect_eq(%a17, %r2, %e2big, %c12) : (i64, i64, i64, i64) -> i64
    %a19 = func.call @t_expect_eq(%a18, %r3, %enoent, %c12) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    func.call @done(%lx, %reg, %app) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %a19 : i64
  }

  //===-- persistence -------------------------------------------------------===//

  func.func @test_launcher_persist() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %einval = arith.constant -22 : i64
    %emsg = arith.constant -90 : i64
    %t0 = arith.constant 1000 : i64
    %lx, %reg, %app = func.call @fresh() : () -> (!llvm.ptr, !llvm.ptr, !llvm.ptr)
    %lkc = layout.constant @LK_CMD
    %lkl = layout.constant @LK_LINE
    %lka = layout.constant @LK_ACTION
    %psk = llvm.mlir.addressof @q_ps : !llvm.ptr
    %qo = llvm.mlir.addressof @q_objline : !llvm.ptr
    %lockk = llvm.mlir.addressof @q_lock : !llvm.ptr
    %t1 = arith.constant 1700000000 : i64
    %u1 = func.call @launcher_record_use(%lx, %lkc, %psk, %c2, %t0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %u2 = func.call @launcher_record_use(%lx, %lkl, %qo, %c10, %t1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %u3 = func.call @launcher_record_use(%lx, %lka, %lockk, %c4, %t1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %u4 = func.call @launcher_record_use(%lx, %lkc, %psk, %c2, %t1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %cap = layout.constant @LR_ENC_MAX
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %buf2 = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %n = func.call @launcher_recent_encode(%lx, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    // 1 + (14 + 2) + (14 + 4) + (14 + 10)
    %want = arith.constant 59 : i64
    %a0 = func.call @t_expect_eq(%c0, %n, %want, %c1) : (i64, i64, i64, i64) -> i64
    %small = func.call @launcher_recent_encode(%lx, %buf2, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %small, %emsg, %c2) : (i64, i64, i64, i64) -> i64
    // Round trip into a fresh launcher: the same bytes again, and the same
    // empty-query order.
    %lx2, %reg2, %app2 = func.call @fresh() : () -> (!llvm.ptr, !llvm.ptr, !llvm.ptr)
    %d = func.call @launcher_recent_decode(%lx2, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %d, %c3, %c3) : (i64, i64, i64, i64) -> i64
    %n2 = func.call @launcher_recent_encode(%lx2, %buf2, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %n2, %n, %c3) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%buf, %buf2, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %same, %c3) : (i64, i1, i64) -> i64
    %rsz = layout.size @lx_result
    %k = arith.constant 4 : i64
    %ob = arith.muli %rsz, %k : i64
    %out = llvm.call @alloc(%ob) : (i64) -> !llvm.ptr
    %q = func.call @launcher_query(%lx2, %psk, %c0, %t1, %out, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %q, %c3, %c4) : (i64, i64, i64, i64) -> i64
    %ok0 = layout.load %out, @lx_result::@kind : !llvm.ptr -> i64
    %ok0i = layout.load %out, @lx_result::@item : !llvm.ptr -> i64
    %a6 = func.call @t_expect_eq(%a5, %ok0, %lkc, %c4) : (i64, i64, i64, i64) -> i64
    %nonneg = arith.cmpi sge, %ok0i, %c0 : i64
    %a7 = func.call @t_expect(%a6, %nonneg, %c4) : (i64, i1, i64) -> i64
    // Malformed: truncated, trailing byte, count over LR_MAX, bad kind, key
    // length 0, rank 0; the table stays.
    %nm1 = arith.subi %n, %c1 : i64
    %np1 = arith.addi %n, %c1 : i64
    %m0 = func.call @launcher_recent_decode(%lx2, %buf, %nm1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %m1 = func.call @launcher_recent_decode(%lx2, %buf, %np1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %m2 = func.call @launcher_recent_decode(%lx2, %buf, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %m0, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %m1, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a9, %m2, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %p0 = llvm.getelementptr %buf[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p1 = llvm.getelementptr %buf[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %buf[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p3 = llvm.getelementptr %buf[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v33 = arith.constant 33 : i8
    %v9 = arith.constant 9 : i8
    %v0 = arith.constant 0 : i8
    %v3 = arith.constant 3 : i8
    %v1 = arith.constant 1 : i8
    %v2 = arith.constant 2 : i8
    %z32 = arith.constant 0 : i32
    llvm.store %v33, %p0 : i8, !llvm.ptr
    %m3 = func.call @launcher_recent_decode(%lx2, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.store %v3, %p0 : i8, !llvm.ptr
    %first = llvm.load %p1 : !llvm.ptr -> i8
    llvm.store %v9, %p1 : i8, !llvm.ptr
    %m4 = func.call @launcher_recent_decode(%lx2, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.store %first, %p1 : i8, !llvm.ptr
    %klen = llvm.load %p2 : !llvm.ptr -> i8
    llvm.store %v0, %p2 : i8, !llvm.ptr
    %m5 = func.call @launcher_recent_decode(%lx2, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.store %klen, %p2 : i8, !llvm.ptr
    %rank = llvm.load %p3 {alignment = 1 : i64} : !llvm.ptr -> i32
    llvm.store %z32, %p3 {alignment = 1 : i64} : i32, !llvm.ptr
    %m6 = func.call @launcher_recent_decode(%lx2, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.store %rank, %p3 {alignment = 1 : i64} : i32, !llvm.ptr
    %a11 = func.call @t_expect_eq(%a10, %m3, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %m4, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %a13 = func.call @t_expect_eq(%a12, %m5, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %a14 = func.call @t_expect_eq(%a13, %m6, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %n3 = func.call @launcher_recent_encode(%lx2, %buf2, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %same2 = func.call @t_memeq(%buf, %buf2, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a15 = func.call @t_expect_eq(%a14, %n3, %n, %c7) : (i64, i64, i64, i64) -> i64
    %a16 = func.call @t_expect(%a15, %same2, %c7) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%buf2) : (!llvm.ptr) -> ()
    func.call @done(%lx, %reg, %app) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    func.call @done(%lx2, %reg2, %app2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return %a16 : i64
  }

  //===-- running -----------------------------------------------------------===//

  func.func @test_launcher_exec() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %eexist = arith.constant -17 : i64
    %enospc = arith.constant -28 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %reg, %app = func.call @fixtures() : () -> (!llvm.ptr, !llvm.ptr)
    %lkl = layout.constant @LK_LINE
    %lkc = layout.constant @LK_CMD
    %lka = layout.constant @LK_ACTION
    %line = llvm.mlir.addressof @q_objline : !llvm.ptr
    // No runner: a line or command cannot run.
    %r0 = func.call @launcher_exec(%reg, %lkl, %line, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ps = llvm.mlir.addressof @q_ps : !llvm.ptr
    %r1 = func.call @launcher_exec(%reg, %lkc, %ps, %c2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %enodev, %c1) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %enodev, %c1) : (i64, i64, i64, i64) -> i64
    // A runner gets the line; its result is returned.
    %cell = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %cell : i64, !llvm.ptr
    %rfn = work.fn_addr @run_fn
    func.call @launcher_registry_runner(%reg, %rfn, %cell) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    %r2 = func.call @launcher_exec(%reg, %lkl, %line, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %got = llvm.load %cell : !llvm.ptr -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %c5, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %got, %c10, %c2) : (i64, i64, i64, i64) -> i64
    // An action's fn with its ctx; an unknown one.
    %cnt = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %cnt : i64, !llvm.ptr
    %fn = work.fn_addr @act_fn
    %idx = llvm.mlir.addressof @q_jobs : !llvm.ptr
    %idc = llvm.mlir.addressof @q_viewer : !llvm.ptr
    %lb = llvm.mlir.addressof @q_viewer_name : !llvm.ptr
    %ra = func.call @launcher_registry_add(%reg, %idc, %lb, %null, %fn, %cnt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a4 = func.call @t_expect_eq(%a3, %ra, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @launcher_exec(%reg, %lka, %idc, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %n3 = llvm.load %cnt : !llvm.ptr -> i64
    %a5 = func.call @t_expect_eq(%a4, %r3, %c7, %c3) : (i64, i64, i64, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %n3, %c1, %c3) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @launcher_exec(%reg, %lka, %idx, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %r4, %enoent, %c4) : (i64, i64, i64, i64) -> i64
    %r5 = func.call @launcher_exec(%reg, %lka, %idc, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %c9k = arith.constant 9 : i64
    %r6 = func.call @launcher_exec(%reg, %c9k, %idc, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %r5, %einval, %c4) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %r6, %einval, %c4) : (i64, i64, i64, i64) -> i64
    // Registration errors: duplicate id, empty id, null fn, the 17th.
    %d0 = func.call @launcher_registry_add(%reg, %idc, %lb, %null, %fn, %cnt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %em = llvm.mlir.addressof @q_empty : !llvm.ptr
    %d1 = func.call @launcher_registry_add(%reg, %em, %lb, %null, %fn, %cnt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ids = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
    %zch = arith.constant 122 : i8
    %z0 = arith.constant 0 : i8
    %ip1 = llvm.getelementptr %ids[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %zch, %ids : i8, !llvm.ptr
    llvm.store %z0, %ip1 : i8, !llvm.ptr
    %d2 = func.call @launcher_registry_add(%reg, %ids, %lb, %null, %null, %cnt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %a10 = func.call @t_expect_eq(%a9, %d0, %eexist, %c5) : (i64, i64, i64, i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %d1, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %d2, %einval, %c5) : (i64, i64, i64, i64) -> i64
    // Fill to LA_MAX with ids "a", "b", ...: 13 more fit, then -ENOSPC.
    %last = scf.for %i = %c0 to %c16 step %c1 iter_args(%l = %c0) -> (i64) : i64 {
      %ch0 = arith.constant 97 : i64
      %ch = arith.addi %ch0, %i : i64
      %ch8 = arith.trunci %ch : i64 to i8
      llvm.store %ch8, %ids : i8, !llvm.ptr
      %r = func.call @launcher_registry_add(%reg, %ids, %lb, %null, %fn, %cnt) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %c13 = arith.constant 13 : i64
      %is = arith.cmpi eq, %i, %c13 : i64
      %nl = arith.select %is, %r, %l : i64
      scf.yield %nl : i64
    }
    %cnt2 = layout.load %reg, @la_registry::@count : !llvm.ptr -> i64
    %a13 = func.call @t_expect_eq(%a12, %last, %enospc, %c6) : (i64, i64, i64, i64) -> i64
    %a14 = func.call @t_expect_eq(%a13, %cnt2, %c16, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%reg) : (!llvm.ptr) -> ()
    llvm.call @free(%app) : (!llvm.ptr) -> ()
    return %a14 : i64
  }

  //===-- incremental query bench ------------------------------------------===//

  // Results a (na) and b (nb) list the same entries with the same scores.
  func.func private @same_results(%a: !llvm.ptr, %na: i64, %b: !llvm.ptr, %nb: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eqn = arith.cmpi eq, %na, %nb : i64
    %r = scf.for %i = %c0 to %na step %c1 iter_args(%ok = %eqn) -> (i1) : i64 {
      %ra = func.call @res(%a, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %rb = func.call @res(%b, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %k1 = layout.load %ra, @lx_result::@kind : !llvm.ptr -> i64
      %k2 = layout.load %rb, @lx_result::@kind : !llvm.ptr -> i64
      %i1 = layout.load %ra, @lx_result::@item : !llvm.ptr -> i64
      %i2 = layout.load %rb, @lx_result::@item : !llvm.ptr -> i64
      %s1 = layout.load %ra, @lx_result::@score : !llvm.ptr -> i64
      %s2 = layout.load %rb, @lx_result::@score : !llvm.ptr -> i64
      %f1 = layout.load %ra, @lx_result::@field : !llvm.ptr -> i64
      %f2 = layout.load %rb, @lx_result::@field : !llvm.ptr -> i64
      %e1 = arith.cmpi eq, %k1, %k2 : i64
      %e2 = arith.cmpi eq, %i1, %i2 : i64
      %e3 = arith.cmpi eq, %s1, %s2 : i64
      %e4 = arith.cmpi eq, %f1, %f2 : i64
      %e12 = arith.andi %e1, %e2 : i1
      %e34 = arith.andi %e3, %e4 : i1
      %e = arith.andi %e12, %e34 : i1
      %ok2 = arith.andi %ok, %e : i1
      scf.yield %ok2 : i1
    }
    return %r : i1
  }

  func.func @test_launcher_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = arith.constant 8 : i64
    %rounds = arith.constant 20 : i64
    %now = arith.constant 1000 : i64
    %lx, %reg, %app = func.call @fresh() : () -> (!llvm.ptr, !llvm.ptr, !llvm.ptr)
    %c1b = arith.constant 1 : i64
    %lx2 = func.call @launcher_new() : () -> !llvm.ptr
    %n2 = func.call @launcher_index_build(%lx2, %reg, %app, %c1b) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %rsz = layout.size @lx_result
    %obytes = arith.muli %rsz, %k : i64
    %outa = llvm.call @alloc(%obytes) : (i64) -> !llvm.ptr
    %outb = llvm.call @alloc(%obytes) : (i64) -> !llvm.ptr
    %words = llvm.mlir.addressof @bench_words : !llvm.ptr
    %reset = llvm.mlir.addressof @bench_reset : !llvm.ptr
    // (fastest round incremental ns, from scratch ns, queries per round,
    // first failing round + 1): the fastest of the rounds, as a loaded
    // host's preemptions only ever add time.
    %big = arith.constant 9223372036854775807 : i64
    %tot:4 = scf.for %r = %c0 to %rounds step %c1 iter_args(%bi = %big, %bf = %big, %nqr = %c0, %bad = %c0) -> (i64, i64, i64, i64) : i64 {
      %ti = arith.constant 0 : i64
      %tf = arith.constant 0 : i64
      %nq = arith.constant 0 : i64
      %w:5 = scf.while (%off = %c0, %ti1 = %ti, %tf1 = %tf, %nq1 = %nq, %bad1 = %bad) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64) {
        %wp = func.call @at(%words, %off) : (!llvm.ptr, i64) -> !llvm.ptr
        %wl = llvm.call @strlen(%wp) : (!llvm.ptr) -> i64
        %more = arith.cmpi sgt, %wl, %c0 : i64
        scf.condition(%more) %off, %ti1, %tf1, %nq1, %bad1 : i64, i64, i64, i64, i64
      } do {
      ^bb0(%off: i64, %ti1: i64, %tf1: i64, %nq1: i64, %bad1: i64):
        %wp = func.call @at(%words, %off) : (!llvm.ptr, i64) -> !llvm.ptr
        %wl = llvm.call @strlen(%wp) : (!llvm.ptr) -> i64
        %wl1 = arith.addi %wl, %c1 : i64
        // Each prefix: lx incremental (the previous query was the
        // shorter prefix), lx2 from scratch (after a query it does not
        // extend).
        %acc:4 = scf.for %j = %c1 to %wl1 step %c1 iter_args(%a = %ti1, %b = %tf1, %q = %nq1, %e = %bad1) -> (i64, i64, i64, i64) : i64 {
          %t0 = llvm.call @monotonic_ns() : () -> i64
          %na = func.call @launcher_query(%lx, %wp, %j, %now, %outa, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %t1 = llvm.call @monotonic_ns() : () -> i64
          %nr = func.call @launcher_query(%lx2, %reset, %c1, %now, %outb, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %t2 = llvm.call @monotonic_ns() : () -> i64
          %nb = func.call @launcher_query(%lx2, %wp, %j, %now, %outb, %k) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %t3 = llvm.call @monotonic_ns() : () -> i64
          %di = arith.subi %t1, %t0 : i64
          %df = arith.subi %t3, %t2 : i64
          %a2 = arith.addi %a, %di : i64
          %b2 = arith.addi %b, %df : i64
          %q2 = arith.addi %q, %c1 : i64
          %same = func.call @same_results(%outa, %na, %outb, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
          %first = arith.cmpi eq, %e, %c0 : i64
          %t = arith.constant true
          %diff = arith.xori %same, %t : i1
          %mark = arith.andi %first, %diff : i1
          %r1 = arith.addi %r, %c1 : i64
          %e2 = arith.select %mark, %r1, %e : i64
          scf.yield %a2, %b2, %q2, %e2 : i64, i64, i64, i64
        }
        %noff = arith.addi %off, %wl1 : i64
        scf.yield %noff, %acc#0, %acc#1, %acc#2, %acc#3 : i64, i64, i64, i64, i64
      }
      %bi2 = arith.minsi %bi, %w#1 : i64
      %bf2 = arith.minsi %bf, %w#2 : i64
      scf.yield %bi2, %bf2, %w#3, %w#4 : i64, i64, i64, i64
    }
    %mi = arith.divui %tot#0, %tot#2 : i64
    %mf = arith.divui %tot#1, %tot#2 : i64
    %m0 = llvm.mlir.addressof @m_bench : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_bench2 : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_bench3 : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mf) : (i64) -> ()
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mi) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @free(%outa) : (!llvm.ptr) -> ()
    llvm.call @free(%outb) : (!llvm.ptr) -> ()
    func.call @launcher_free(%lx2) : (!llvm.ptr) -> ()
    func.call @done(%lx, %reg, %app) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    // 0, or 1 + the round whose incremental results differed.
    return %tot#3 : i64
  }
}
