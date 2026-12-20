// Shell history objects (spec §17.2): the command lines of the shell's
// sessions, kept in the default object store as append objects, so history
// survives reboots.  There is one object per interactive session kind:
// collection SHHIST_COLL of shard 0 maps key SH_SESSION_CONSOLE to the
// serial console's and key SH_SESSION_WINDOW to the on-screen shells'
// (guest/layout/shell.mlir); its bytes are entries {u16 length
// (little-endian), line}, oldest first.  SCRIPT sessions keep no history.
//
// Why per kind.  The console is the boot-log and automation channel
// (verify drivers type scripted lines into it) while windows are where the
// owner works; one shared file would fill a window's recall with scripted
// lines and make the console's transcript depend on window use.  Context-
// scoped recall is what current history tools converge on (Atuin's
// session / directory / host filter modes, https://docs.atuin.sh/latest/
// guide/advanced-usage; zsh's per-file HISTFILE).  Windows of
// the same kind share their object as parallel zsh sessions share a file
// with INC_APPEND_HISTORY (zshoptions(1)): each session's recall ring is
// loaded from the object when the session starts and is its own after
// that (lines of a concurrent window do not appear in it), while every
// session appends its lines to the object at once, so the next session
// of that kind recalls them all, in the order they ran.
//
// A session loads its kind's object into its line editor's recall ring
// when it is made (shh_open) and appends each new line (shh_add: what the
// editor accepts as new, i.e. not empty and not the newest again),
// committing shard 0 so the line is durable when it runs.  The object is
// bounded: an append that would take it past SHHIST_MAX bytes first
// compacts it to the newest entries that fill at most half of it (a new
// object, the collection entry repointed, the old object deleted, one
// commit), so appends cost O(line) amortised and the object O(SHHIST_MAX)
// space.  Loads and appends of every session are serialised by one mutex
// (@hist_lock: an append is read-size-write, and a compaction retires the
// object a load may be reading).  `history` lists the object of its
// session's kind, numbered from 1 (without a store, the session editor's
// ring).  Errors of the object are reported in the session's text.
//
// API (errors negative errno):
//   shh_load(st, key, le) -> entries loaded | err  into the editor's ring
//   shh_append(st, key, line, n) -> 0 | err        one entry, committed
//   shh_open(session)                  loads the session's editor
//   shh_add(session, line, n)          editor ring + object (no-op: SCRIPT)
//   sh_cmd_history(ctx) -> status
module {
  // Serialises history object loads and appends (@mutex; zero is unlocked).
  llvm.mlir.global internal @hist_lock(dense<0> : tensor<7xi64>) {alignment = 16 : i64} : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @s_name("history\00")
  llvm.mlir.global internal constant @m_fail("history object\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @le_hist_add(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @le_history(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_putpad(!llvm.ptr, i64, i64, i8) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_session_fail(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)

  // Entry length at b + off (u16 little-endian).
  func.func private @elen(%b: !llvm.ptr, %off: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %p = llvm.getelementptr %b[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %q = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %lo = llvm.load %p : !llvm.ptr -> i8
    %hi = llvm.load %q : !llvm.ptr -> i8
    %l = arith.extui %lo : i8 to i64
    %h = arith.extui %hi : i8 to i64
    %hs = arith.shli %h, %c8 : i64
    %v = arith.ori %l, %hs : i64
    return %v : i64
  }

  // The bytes (heap, caller frees) and size of history object `key`; size
  // -ENOENT when there is no such object, or an error.  Lock held.
  func.func private @read_all(%st: !llvm.ptr, %key: i64, %oid_out: !llvm.ptr, %buf_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %coll = layout.constant @SHHIST_COLL
    llvm.store %null, %buf_out : !llvm.ptr, !llvm.ptr
    %oid = llvm.call @coll_get(%st, %c0, %coll, %key) : (!llvm.ptr, i64, i64, i64) -> i64
    llvm.store %oid, %oid_out : i64, !llvm.ptr
    %none = arith.cmpi slt, %oid, %c0 : i64
    cf.cond_br %none, ^ret(%oid : i64), ^size
  ^size:
    %size = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %size, %c0 : i64
    cf.cond_br %bad, ^ret(%size : i64), ^read
  ^read:
    %cap = arith.maxui %size, %c1 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^copy
  ^copy:
    %got = llvm.call @obj_read(%st, %oid, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %short = arith.cmpi ne, %got, %size : i64
    cf.cond_br %short, ^fail, ^ok
  ^fail:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %neg = arith.cmpi slt, %got, %c0 : i64
    %e = arith.select %neg, %got, %eio : i64
    cf.br ^ret(%e : i64)
  ^ok:
    llvm.store %buf, %buf_out : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%size : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Calls fn(arg, line, len, number) for every entry numbered above skip
  // (unsigned: -1 calls it for none); stops at a torn entry (an entry
  // running past the end is not a line).  The count of entries.
  func.func private @walk(%b: !llvm.ptr, %size: i64, %skip: i64, %fn: !llvm.ptr, %arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r:2 = scf.while (%off = %c0, %k = %c0) : (i64, i64) -> (i64, i64) {
      %h = arith.addi %off, %c2 : i64
      %hdr = arith.cmpi ule, %h, %size : i64
      %go = scf.if %hdr -> (i1) {
        %l = func.call @elen(%b, %off) : (!llvm.ptr, i64) -> i64
        %end = arith.addi %h, %l : i64
        %fits = arith.cmpi ule, %end, %size : i64
        scf.yield %fits : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %off, %k : i64, i64
    } do {
    ^bb0(%off2: i64, %k2: i64):
      %l = func.call @elen(%b, %off2) : (!llvm.ptr, i64) -> i64
      %h = arith.addi %off2, %c2 : i64
      %p = llvm.getelementptr %b[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k3 = arith.addi %k2, %c1 : i64
      %want = arith.cmpi ugt, %k3, %skip : i64
      scf.if %want {
        llvm.call %fn(%arg, %p, %l, %k3) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      }
      %next = arith.addi %h, %l : i64
      scf.yield %next, %k3 : i64, i64
    }
    return %r#1 : i64
  }

  func.func private @load_one(%le: !llvm.ptr, %p: !llvm.ptr, %n: i64, %k: i64) {
    %a = llvm.call @le_hist_add(%le, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  func.func @shh_load(%st: !llvm.ptr, %key: i64, %le: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %op = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %hl = llvm.mlir.addressof @hist_lock : !llvm.ptr
    llvm.call @mutex_lock(%hl) : (!llvm.ptr) -> ()
    %size = func.call @read_all(%st, %key, %op, %bp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @mutex_unlock(%hl) : (!llvm.ptr) -> ()
    %none = arith.cmpi eq, %size, %enoent : i64
    %bad = arith.cmpi slt, %size, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %r2 = scf.if %bad -> (i64) {
        scf.yield %size : i64
      } else {
        // Only the newest LE_HIST entries reach the ring: count, then
        // load from there (no copies of entries the ring would drop).
        %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %fn = work.fn_addr @load_one
        %cm1 = arith.constant -1 : i64
        %null = llvm.mlir.zero : !llvm.ptr
        %all = func.call @walk(%b, %size, %cm1, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %ring = layout.constant @LE_HIST
        %old = arith.subi %all, %ring : i64
        %skip = arith.maxsi %old, %c0 : i64
        %n = func.call @walk(%b, %size, %skip, %fn, %le) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %k = arith.subi %n, %skip : i64
        llvm.call @free(%b) : (!llvm.ptr) -> ()
        scf.yield %k : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Offset of the first entry to keep so that the kept entries and `add`
  // more bytes fit in SHHIST_MAX / 2.
  func.func private @keep_from(%b: !llvm.ptr, %size: i64, %add: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %max = layout.constant @SHHIST_MAX
    %half = arith.divui %max, %c2 : i64
    %r = scf.while (%off = %c0) : (i64) -> i64 {
      %h = arith.addi %off, %c2 : i64
      %hdr = arith.cmpi ule, %h, %size : i64
      %left = arith.subi %size, %off : i64
      %need = arith.addi %left, %add : i64
      %over = arith.cmpi ugt, %need, %half : i64
      %go = arith.andi %hdr, %over : i1
      scf.condition(%go) %off : i64
    } do {
    ^bb0(%o: i64):
      %l = func.call @elen(%b, %o) : (!llvm.ptr, i64) -> i64
      %h = arith.addi %o, %c2 : i64
      %n = arith.addi %h, %l : i64
      %next = arith.minui %n, %size : i64
      scf.yield %next : i64
    }
    return %r : i64
  }

  // Replaces the object with its entries from `from` on and the record;
  // returns the result of the swap.
  func.func private @compact(%st: !llvm.ptr, %key: i64, %old: i64, %b: !llvm.ptr, %size: i64, %from: i64, %rec: !llvm.ptr, %rn: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %coll = layout.constant @SHHIST_COLL
    %kept = arith.subi %size, %from : i64
    %tot = arith.addi %kept, %rn : i64
    %nb = llvm.call @alloc(%tot) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %nb, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^fill
  ^fill:
    %src = llvm.getelementptr %b[%from] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%nb, %src, %kept) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %dst = llvm.getelementptr %nb[%kept] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %y = llvm.call @memcpy(%dst, %rec, %rn) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %oid = llvm.call @obj_create(%st, %c0, %nb, %tot) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%nb) : (!llvm.ptr) -> ()
    %cbad = arith.cmpi slt, %oid, %c0 : i64
    cf.cond_br %cbad, ^ret(%oid : i64), ^link
  ^link:
    %p = llvm.call @coll_put(%st, %c0, %coll, %key, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %pbad = arith.cmpi slt, %p, %c0 : i64
    cf.cond_br %pbad, ^unmake(%p : i64), ^retire
  ^unmake(%pe: i64):
    %d0 = llvm.call @obj_delete(%st, %oid) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%pe : i64)
  ^retire:
    %d1 = llvm.call @obj_delete(%st, %old) : (!llvm.ptr, i64) -> i64
    %dneg = arith.cmpi slt, %d1, %c0 : i64
    %dr = arith.select %dneg, %d1, %c0 : i64
    cf.br ^ret(%dr : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @shh_append(%st: !llvm.ptr, %key: i64, %line: !llvm.ptr, %n: i64) -> i64 {
    %hl = llvm.mlir.addressof @hist_lock : !llvm.ptr
    llvm.call @mutex_lock(%hl) : (!llvm.ptr) -> ()
    %r = func.call @append_locked(%st, %key, %line, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @mutex_unlock(%hl) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func private @append_locked(%st: !llvm.ptr, %key: i64, %line: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %enoent = arith.constant -2 : i64
    %e2big = arith.constant -7 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %coll = layout.constant @SHHIST_COLL
    %max = layout.constant @SHHIST_MAX
    %c65535 = arith.constant 65535 : i64
    %big = arith.cmpi ugt, %n, %c65535 : i64
    cf.cond_br %big, ^ret(%e2big : i64), ^rec
  ^rec:
    %rn = arith.addi %n, %c2 : i64
    %rec = llvm.call @alloc(%rn) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %rec, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^fill
  ^fill:
    %lo = arith.trunci %n : i64 to i8
    %hs = arith.shrui %n, %c8 : i64
    %hi = arith.trunci %hs : i64 to i8
    llvm.store %lo, %rec : i8, !llvm.ptr
    %r1 = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %hi, %r1 : i8, !llvm.ptr
    %r2 = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%r2, %line, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %oid = llvm.call @coll_get(%st, %c0, %coll, %key) : (!llvm.ptr, i64, i64, i64) -> i64
    %none = arith.cmpi eq, %oid, %enoent : i64
    %gbad = arith.cmpi slt, %oid, %c0 : i64
    cf.cond_br %none, ^create, ^have
  ^create:
    %nid = llvm.call @obj_create(%st, %c0, %rec, %rn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nbad = arith.cmpi slt, %nid, %c0 : i64
    cf.cond_br %nbad, ^done(%nid : i64), ^link(%nid : i64)
  ^link(%lid: i64):
    %p = llvm.call @coll_put(%st, %c0, %coll, %key, %lid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %pbad = arith.cmpi slt, %p, %c0 : i64
    %pr = arith.select %pbad, %p, %c0 : i64
    cf.br ^done(%pr : i64)
  ^have:
    cf.cond_br %gbad, ^done(%oid : i64), ^size
  ^size:
    %size = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %sbad = arith.cmpi slt, %size, %c0 : i64
    cf.cond_br %sbad, ^done(%size : i64), ^fit
  ^fit:
    %after = arith.addi %size, %rn : i64
    %over = arith.cmpi ugt, %after, %max : i64
    cf.cond_br %over, ^compact, ^append
  ^append:
    %w = llvm.call @obj_write(%st, %oid, %size, %rec, %rn) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %wbad = arith.cmpi slt, %w, %c0 : i64
    %wr = arith.select %wbad, %w, %c0 : i64
    cf.br ^done(%wr : i64)
  ^compact:
    %op = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %all = func.call @read_all(%st, %key, %op, %bp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %abad = arith.cmpi slt, %all, %c0 : i64
    cf.cond_br %abad, ^done(%all : i64), ^swap
  ^swap:
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %from = func.call @keep_from(%b, %all, %rn) : (!llvm.ptr, i64, i64) -> i64
    %cr = func.call @compact(%st, %key, %oid, %b, %all, %from, %rec, %rn) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    cf.br ^done(%cr : i64)
  ^done(%e: i64):
    llvm.call @free(%rec) : (!llvm.ptr) -> ()
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^commit, ^ret(%e : i64)
  ^commit:
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%cm : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // "history object: <errno name>" in the session's text (err < 0).
  func.func private @report(%s: !llvm.ptr, %err: i64) {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %err, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @sh_session_fail(%s, %m, %err) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return
  }

  // Loads the history object of the session's kind into its editor (a
  // session with an editor: CONSOLE or WINDOW).
  func.func @shh_open(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %le = layout.load %s, @sh_session::@le : !llvm.ptr -> !llvm.ptr
    %kind = layout.load %s, @sh_session::@kind : !llvm.ptr -> i64
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %st, %null : !llvm.ptr
    %hasle = llvm.icmp "ne" %le, %null : !llvm.ptr
    %go = arith.andi %have, %hasle : i1
    scf.if %go {
      %r = func.call @shh_load(%st, %kind, %le) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      func.call @report(%s, %r) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // The line into the session editor's ring and, when it is new there, the
  // object of the session's kind (the editor was reset: le_hist_add).
  func.func @shh_add(%s: !llvm.ptr, %line: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %le = layout.load %s, @sh_session::@le : !llvm.ptr -> !llvm.ptr
    %hasle = llvm.icmp "ne" %le, %null : !llvm.ptr
    scf.if %hasle {
      %kind = layout.load %s, @sh_session::@kind : !llvm.ptr -> i64
      %added = llvm.call @le_hist_add(%le, %line, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %new = arith.cmpi ne, %added, %c0 : i64
      %st = llvm.call @store_default() : () -> !llvm.ptr
      %have = llvm.icmp "ne" %st, %null : !llvm.ptr
      %go = arith.andi %new, %have : i1
      scf.if %go {
        %r = func.call @shh_append(%st, %kind, %line, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        func.call @report(%s, %r) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  // One numbered line of `history`: "<n right-aligned in 4> <line>".
  func.func private @list_one(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64, %k: i64) {
    %c4 = arith.constant 4 : i64
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %a = llvm.call @sh_putpad(%ctx, %k, %c4, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
    %b = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
    %w = llvm.call @sh_write(%ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    return
  }

  // `history`: the lines of the history object of the session's kind,
  // oldest first, numbered from 1; without a store, the session editor's
  // ring (LE_HIST lines); nothing for a SCRIPT session.
  func.func @sh_cmd_history(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = layout.constant @LE_HIST
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fn = work.fn_addr @list_one
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    %le = layout.load %s, @sh_session::@le : !llvm.ptr -> !llvm.ptr
    %kind = layout.load %s, @sh_session::@kind : !llvm.ptr -> i64
    %hasle = llvm.icmp "ne" %le, %null : !llvm.ptr
    cf.cond_br %hasle, ^where, ^ret(%c0 : i64)
  ^where:
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %st, %null : !llvm.ptr
    cf.cond_br %have, ^object, ^walkring
  ^object:
    %op = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %hl = llvm.mlir.addressof @hist_lock : !llvm.ptr
    llvm.call @mutex_lock(%hl) : (!llvm.ptr) -> ()
    %size = func.call @read_all(%st, %kind, %op, %bp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @mutex_unlock(%hl) : (!llvm.ptr) -> ()
    %none = arith.cmpi eq, %size, %enoent : i64
    %bad = arith.cmpi slt, %size, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^check
  ^check:
    cf.cond_br %bad, ^fail(%size : i64), ^list
  ^fail(%err: i64):
    %nm = llvm.mlir.addressof @s_name : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %nm, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^list:
    %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %listed = func.call @walk(%b, %size, %c0, %fn, %ctx) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^walkring:
    %cap = arith.constant 65535 : i64
    %line = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %line, %null : !llvm.ptr
    %enomem = arith.constant -12 : i64
    cf.cond_br %oom, ^fail(%enomem : i64), ^count
  ^count:
    // The k-th newest exists for k < count.
    %count = scf.for %k = %c0 to %c32 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %l = llvm.call @le_history(%le, %k, %line, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sge, %l, %c0 : i64
      %k1 = arith.addi %k, %c1 : i64
      %n2 = arith.select %got, %k1, %n : i64
      scf.yield %n2 : i64
    }
    scf.for %i = %c0 to %count step %c1 : i64 {
      %km = arith.subi %count, %i : i64
      %k = arith.subi %km, %c1 : i64
      %l = llvm.call @le_history(%le, %k, %line, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      func.call @list_one(%ctx, %line, %l, %i1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    }
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
