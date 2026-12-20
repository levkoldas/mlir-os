// Launcher search model (the launcher overlay's data; docs/DESIGN.md Launcher):
// an index of everything launchable, the recent uses with their frecency,
// and the ranked query over both.
//
// Index.  launcher_index_build lists, in this order: every shell command
// in guest/apps/commands.txt order (@sh_cmd_order over @sh_cmd_table),
// then the registered actions in registration order (label, detail
// "Desktop action", synopsis), then the given apps (@desk_app: name,
// detail "Application").
// A command's label is its name; when its help starts with the name
// followed by a space, ':' or its end, the synopsis is the help up to the
// first ": " (r0-gen mph's rule, the shell's usage line) and the detail
// the rest after ": ", else it has no synopsis and the detail is the
// whole help.  Strings are not copied (they live in the command table,
// the registry's records and the caller's app records).
//
// Recent uses.  Up to LR_MAX entries {kind, key, rank, last use}, most
// recent first; kinds LK_CMD, LK_ACTION, LK_APP (the key names an index
// item) and LK_LINE (a command line).  Ranking is zoxide's frecency
// (A. D'Souza, ajeetdsouza/zoxide src/db/dir.rs Dir::score and
// src/db/mod.rs Database::age): a use adds 1 to the entry's rank; its
// frecency at time t is the rank times 4 when last used within an hour,
// 2 within a day, 1/2 within a week, 1/4 after that; when the ranks sum
// past LR_MAXAGE every rank is multiplied by 0.9 LR_MAXAGE / sum and the
// entries below 1 are dropped (the entry just used is kept: zoxide could
// drop it).  Ranks are integers in 1/LR_RANK_ONE, so the arithmetic is
// exact and deterministic.  Firefox's frecency (Firefox 147, source docs
// browser/urlbar/ranking: a sum of weighted visits under exponential decay
// with a 30-day half-life) needs exp() per visit sample or the
// decay-date encoding of Mozilla's "new frecency" (log2 on every update);
// with no libm and 32 entries the bucketed integer form ranks as well and
// costs a compare per entry.  The table keeps the LR_MAX most recently
// used entries (least recently used dropped), so its order is the
// recency order the empty query shows.  Time is a caller argument (unix
// seconds: the desktop's desk_time_s, frozen in pixel tests), so the
// model is a pure function of its inputs.
//
// Query.  Each index item's label, else (no label match) its synopsis,
// and each recent command line are scored by fuzzy_score (lib/text/
// fuzzy.mlir, fzf v2 scores, smart case); a match's score gets the boost
// LR_BOOST * bitlen(frecency) of its recent entry (one more step per
// doubling, so frecency reorders near-equal matches and never buries a
// clearly better one).  Results rank by tier (label matches above
// synopsis matches), then score, then shorter label, then index order
// (fzf's tiebreak "length", then input order).  Typing narrows: the
// model keeps the items the last query matched (at most LX_HQ_MAX query
// bytes), and a query that extends it (its bytes and more) scores only
// those, in index order: every pattern code point must match in order and
// an upper-case letter only narrows smart case, so nothing else can match
// (fzf's query cache, nucleo's incremental pattern).  Results are the same
// as from scratch; test_launcher_bench, typing 8 words over the real
// index (2026-12-20, 4 vCPUs, fastest of 20 rounds): 69-73 us per query
// from scratch, 51-52 us incremental (successful matches dominate: a
// rejected item costs a byte prefilter).  A query containing a
// space and a non-space is also offered as a literal command line (kind
// LK_LINE, item -1, label the query trimmed of spaces at both ends): first
// when its first word names a shell command (sh_cmd_lookup), else last
// (replacing the k-th result when k are full); a recent line equal to the
// query is then left out (the literal one stands for it).  The empty
// query lists the recent entries, most recent first (entries whose item
// left the index are skipped).
//
// API (lx: launcher_new's record; errors negative errno):
//   launcher_new() -> lx | null        empty index and table
//   launcher_free(lx)
//   launcher_index_build(lx, reg, apps, napps) -> items | -ENOMEM (the
//       old index stays) | -EINVAL (napps < 0): reg an @la_registry (the
//       actions published so far), apps napps @desk_app records that must
//       outlive the index.  O(commands * help length + items * LR_MAX)
//   launcher_query(lx, q, len, now, out, k) -> n | -EINVAL (len or k < 0)
//       writes the n <= k best @lx_result records to out (k records).
//       Result strings point into the index, the recent table (valid until
//       the next launcher_record_use or _recent_decode) or q itself (the
//       literal line).  A query longer than FZ_MAX_PATTERN code points
//       matches no item (fuzzy_score rejects it) but is still offered as a
//       literal line.  O(items * fuzzy match + n * k * record) time
//       (items: the last query's matches when q extends it), no heap.
//   launcher_record_use(lx, kind, key, len, now) -> 0 | -EINVAL (kind not
//       an LK_*, len < 1) | -E2BIG (len > LR_KEY_MAX) | -ENOENT (an
//       LK_CMD / LK_ACTION / LK_APP key the index lacks): one use at unix
//       second now (moves the entry to the front, ages the table).
//       O(LR_MAX * (LR_KEY_MAX + items))
//   launcher_recent_encode(lx, buf, cap) -> bytes | -EMSGSIZE: the table
//       as {count u8, then per entry kind u8, key length u8, rank u32 LE,
//       last use i64 LE, key}, at most LR_ENC_MAX bytes.  O(bytes)
//   launcher_recent_decode(lx, buf, len) -> entries | -EINVAL (malformed:
//       a bad count, kind, key length or rank, or trailing bytes; the
//       table is left unchanged).  O(len + LR_MAX * items)
//   launcher_recent_load(lx) -> entries | sysobj_get's error | -ENOMEM |
//       -EINVAL: the table from the named system object "launcher.recent"
//       (net/sysobj.mlir)
//   launcher_recent_save(lx) -> 0 | -ENOMEM | sysobj_put's error: the
//       table into it (durable on return: one shard-0 commit)
//
// Actions and running (the registry, @la_registry; launcher_registry() is
// the desktop's, which launcher_action_add / launcher_set_runner use):
//   launcher_registry_add(reg, id, label, synopsis, fn, ctx) -> 0 |
//       -EINVAL (id or label empty or not below LA_ID / LA_LABEL bytes,
//       synopsis (may be null) not below LA_SYN, fn null) | -EEXIST (id
//       registered) | -ENOSPC (LA_MAX): copies the strings; fn(ctx) -> 0 |
//       -errno.  Any task; O(LA_MAX)
//   launcher_action_add(id, label, synopsis, fn, ctx) -> the same, for
//       the desktop's registry
//   launcher_registry_runner(reg, fn, ctx), launcher_set_runner(fn, ctx):
//       the command-line runner fn(ctx, line, len) -> 0 | -errno (the
//       shell window registers itself; null: none)
//   launcher_exec(reg, kind, key, len) -> 0 | -EINVAL (len <= 0, kind not
//       an LK_*) | -ENODEV (LK_CMD / LK_LINE without a runner) | -ENOENT
//       (an action id not registered) | the runner's, the action's or
//       desk_app_launch's result: runs a result in the calling task (the
//       launcher's worker, never the hub task): a command or line through
//       the runner, an action's fn, an app by desk_app_launch
// One task uses a launcher record at a time.  State: @launcher
// (guest/layout/launcher.mlir); the index is a heap array of @lx_item.
module {
  llvm.mlir.global external constant @sh_cmd_count() : i64
  llvm.mlir.global external constant @sh_cmd_table() : !llvm.array<0 x struct<(ptr, i64, ptr, ptr)>>
  llvm.mlir.global external constant @sh_cmd_order() : !llvm.array<0 x i8>

  // The action registry (launcher_action_add, launcher_set_runner).
  llvm.mlir.global internal @launcher_reg(dense<0> : tensor<3232xi8>) {alignment = 64 : i64} : !llvm.array<3232 x i8>
  llvm.mlir.global internal constant @lx_action_detail("Desktop action")
  llvm.mlir.global internal constant @lx_app_detail("Application")
  llvm.mlir.global internal constant @lx_recent_detail("Recent command line")
  llvm.mlir.global internal constant @lx_line_detail("Run in a shell window")
  llvm.mlir.global internal constant @lr_name("launcher.recent")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @sh_cmd_lookup(!llvm.ptr, i64) -> i64
  llvm.func @sysobj_get(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sysobj_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @desk_hub_cstr_len(!llvm.ptr, i64) -> i64
  llvm.func @desk_app_launch(!llvm.ptr, i64) -> i64
  func.func private @fuzzy_score(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64

  //===-- access ------------------------------------------------------------===//

  func.func private @ld8u(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }
  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @at(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %q : !llvm.ptr
  }

  func.func private @item(%lx: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %base = layout.load %lx, @launcher::@items : !llvm.ptr -> !llvm.ptr
    %sz = layout.size @lx_item
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @res(%out: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @lx_result
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @ent(%lx: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %p = layout.addr %lx, @launcher::@recent[%s] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @ent_kind(%e: !llvm.ptr) -> i64 {
    %v = layout.load %e, @lr_entry::@kind : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @ent_len(%e: !llvm.ptr) -> i64 {
    %v = layout.load %e, @lr_entry::@len : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @ent_rank(%e: !llvm.ptr) -> i64 {
    %v = layout.load %e, @lr_entry::@rank : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }
  func.func private @ent_set_rank(%e: !llvm.ptr, %r: i64) {
    %v = arith.trunci %r : i64 to i32
    layout.store %v, %e, @lr_entry::@rank : i32, !llvm.ptr
    return
  }
  func.func private @ent_item(%e: !llvm.ptr) -> i64 {
    %v = layout.load %e, @lr_entry::@item : !llvm.ptr -> i32
    %r = arith.extsi %v : i32 to i64
    return %r : i64
  }

  // Equal byte strings.
  func.func private @same(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i1 {
    %z = arith.constant 0 : i32
    %eqlen = arith.cmpi eq, %al, %bl : i64
    %r = scf.if %eqlen -> (i1) {
      %d = llvm.call @memcmp(%a, %b, %al) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %d, %z : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  //===-- index -------------------------------------------------------------===//

  func.func private @set_item(%p: !llvm.ptr, %kind: i64, %id: i64, %key: !llvm.ptr, %klen: i64,
                              %label: !llvm.ptr, %llen: i64, %detail: !llvm.ptr, %dlen: i64,
                              %syn: !llvm.ptr, %slen: i64) {
    %cm1 = arith.constant -1 : i64
    layout.store %kind, %p, @lx_item::@kind : i64, !llvm.ptr
    layout.store %id, %p, @lx_item::@id : i64, !llvm.ptr
    layout.store %key, %p, @lx_item::@key : !llvm.ptr, !llvm.ptr
    layout.store %klen, %p, @lx_item::@klen : i64, !llvm.ptr
    layout.store %label, %p, @lx_item::@label : !llvm.ptr, !llvm.ptr
    layout.store %llen, %p, @lx_item::@llen : i64, !llvm.ptr
    layout.store %detail, %p, @lx_item::@detail : !llvm.ptr, !llvm.ptr
    layout.store %dlen, %p, @lx_item::@dlen : i64, !llvm.ptr
    layout.store %syn, %p, @lx_item::@syn : !llvm.ptr, !llvm.ptr
    layout.store %slen, %p, @lx_item::@slen : i64, !llvm.ptr
    layout.store %cm1, %p, @lx_item::@recent : i64, !llvm.ptr
    return
  }

  // Offset of the first ": " in s (len bytes), or len.
  func.func private @colon_sp(%s: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c58 = arith.constant 58 : i64
    %last = arith.subi %len, %c1 : i64
    %w:2 = scf.while (%b = %c0, %f = %len) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %b, %last : i64
      %open = arith.cmpi eq, %f, %len : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %b, %f : i64, i64
    } do {
    ^bb0(%b: i64, %f: i64):
      %x = func.call @ld8u(%s, %b) : (!llvm.ptr, i64) -> i64
      %b1 = arith.addi %b, %c1 : i64
      %y = func.call @ld8u(%s, %b1) : (!llvm.ptr, i64) -> i64
      %isc = arith.cmpi eq, %x, %c58 : i64
      %iss = arith.cmpi eq, %y, %c32 : i64
      %hit = arith.andi %isc, %iss : i1
      %nf = arith.select %hit, %b, %f : i64
      scf.yield %b1, %nf : i64, i64
    }
    return %w#1 : i64
  }

  // Item j of the index: command table entry i.
  func.func private @add_cmd(%lx: !llvm.ptr, %j: i64, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c58 = arith.constant 58 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %kind = layout.constant @LK_CMD
    %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    %np = llvm.getelementptr %tbl[%i, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
    %lp = llvm.getelementptr %tbl[%i, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
    %hp = llvm.getelementptr %tbl[%i, 3] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
    %name = llvm.load %np : !llvm.ptr -> !llvm.ptr
    %len = llvm.load %lp : !llvm.ptr -> i64
    %help = llvm.load %hp : !llvm.ptr -> !llvm.ptr
    %hl = llvm.call @strlen(%help) : (!llvm.ptr) -> i64
    // The help starts with the name followed by a space, ':' or its end.
    %long = arith.cmpi sge, %hl, %len : i64
    %has = scf.if %long -> (i1) {
      %d = llvm.call @memcmp(%help, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %pre = arith.cmpi eq, %d, %z32 : i32
      %end = arith.cmpi eq, %hl, %len : i64
      %r = scf.if %end -> (i1) {
        scf.yield %pre : i1
      } else {
        %x = func.call @ld8u(%help, %len) : (!llvm.ptr, i64) -> i64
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
    %p = func.call @item(%lx, %j) : (!llvm.ptr, i64) -> !llvm.ptr
    scf.if %has {
      %cut = func.call @colon_sp(%help, %hl) : (!llvm.ptr, i64) -> i64
      %more = arith.cmpi slt, %cut, %hl : i64
      %d0 = arith.addi %cut, %c2 : i64
      %ds = arith.select %more, %d0, %hl : i64
      %dl = arith.subi %hl, %ds : i64
      %dp = func.call @at(%help, %ds) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_item(%p, %kind, %i, %name, %len, %name, %len, %dp, %dl, %help, %cut) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    } else {
      func.call @set_item(%p, %kind, %i, %name, %len, %name, %len, %help, %hl, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    return
  }

  // The index item of kind with key, or -1.
  func.func private @find_item(%lx: !llvm.ptr, %kind: i64, %key: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.load %lx, @launcher::@nitems : !llvm.ptr -> i64
    %w:2 = scf.while (%i = %c0, %f = %cm1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %i, %n : i64
      %open = arith.cmpi slt, %f, %c0 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %i, %f : i64, i64
    } do {
    ^bb0(%i: i64, %f: i64):
      %p = func.call @item(%lx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = layout.load %p, @lx_item::@kind : !llvm.ptr -> i64
      %kp = layout.load %p, @lx_item::@key : !llvm.ptr -> !llvm.ptr
      %kl = layout.load %p, @lx_item::@klen : !llvm.ptr -> i64
      %sk = arith.cmpi eq, %k, %kind : i64
      %hit = scf.if %sk -> (i1) {
        %s = func.call @same(%kp, %kl, %key, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        scf.yield %s : i1
      } else {
        %f0 = arith.constant false
        scf.yield %f0 : i1
      }
      %nf = arith.select %hit, %i, %f : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1, %nf : i64, i64
    }
    return %w#1 : i64
  }

  // The recent slot of kind with key, or -1.
  func.func private @find_entry(%lx: !llvm.ptr, %kind: i64, %key: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %n = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %w:2 = scf.while (%s = %c0, %f = %cm1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi slt, %s, %n : i64
      %open = arith.cmpi slt, %f, %c0 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %s, %f : i64, i64
    } do {
    ^bb0(%s: i64, %f: i64):
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = func.call @ent_kind(%e) : (!llvm.ptr) -> i64
      %kl = func.call @ent_len(%e) : (!llvm.ptr) -> i64
      %kp = layout.addr %e, @lr_entry::@key : !llvm.ptr
      %sk = arith.cmpi eq, %k, %kind : i64
      %hit = scf.if %sk -> (i1) {
        %x = func.call @same(%kp, %kl, %key, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        scf.yield %x : i1
      } else {
        %f0 = arith.constant false
        scf.yield %f0 : i1
      }
      %nf = arith.select %hit, %s, %f : i64
      %s1 = arith.addi %s, %c1 : i64
      scf.yield %s1, %nf : i64, i64
    }
    return %w#1 : i64
  }

  // Resolves every recent entry to its index item and back.
  func.func private @relink(%lx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %line = layout.constant @LK_LINE
    %n = layout.load %lx, @launcher::@nitems : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = func.call @item(%lx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %cm1, %p, @lx_item::@recent : i64, !llvm.ptr
    }
    %nr = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    scf.for %s = %c0 to %nr step %c1 : i64 {
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = func.call @ent_kind(%e) : (!llvm.ptr) -> i64
      %isline = arith.cmpi eq, %k, %line : i64
      %it = scf.if %isline -> (i64) {
        scf.yield %cm1 : i64
      } else {
        %kl = func.call @ent_len(%e) : (!llvm.ptr) -> i64
        %kp = layout.addr %e, @lr_entry::@key : !llvm.ptr
        %x = func.call @find_item(%lx, %k, %kp, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      %it32 = arith.trunci %it : i64 to i32
      layout.store %it32, %e, @lr_entry::@item : i32, !llvm.ptr
      %found = arith.cmpi sge, %it, %c0 : i64
      scf.if %found {
        %p = func.call @item(%lx, %it) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %s, %p, @lx_item::@recent : i64, !llvm.ptr
      }
    }
    return
  }

  func.func @launcher_new() -> !llvm.ptr {
    %sz = layout.size @launcher
    %lx = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %lx : !llvm.ptr
  }

  func.func @launcher_free(%lx: !llvm.ptr) {
    %items = layout.load %lx, @launcher::@items : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%items) : (!llvm.ptr) -> ()
    %hits = layout.load %lx, @launcher::@hits : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%hits) : (!llvm.ptr) -> ()
    llvm.call @free(%lx) : (!llvm.ptr) -> ()
    return
  }

  func.func @launcher_index_build(%lx: !llvm.ptr, %reg: !llvm.ptr, %apps: !llvm.ptr, %napps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %neg = arith.cmpi slt, %napps, %c0 : i64
    cf.cond_br %neg, ^out(%einval : i64), ^size
  ^size:
    %cg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
    %ncmd = llvm.load %cg : !llvm.ptr -> i64
    %cp = layout.addr %reg, @la_registry::@count : !llvm.ptr
    %nact = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %n0 = arith.addi %ncmd, %nact : i64
    %n = arith.addi %n0, %napps : i64
    %isz = layout.size @lx_item
    %bytes = arith.muli %n, %isz : i64
    %items = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %items, %null : !llvm.ptr
    cf.cond_br %oom, ^out(%enomem : i64), ^hits
  ^hits:
    %c4 = arith.constant 4 : i64
    %n1 = arith.maxsi %n, %c1 : i64
    %hbytes = arith.muli %n1, %c4 : i64
    %hits = llvm.call @alloc(%hbytes) : (i64) -> !llvm.ptr
    %hoom = llvm.icmp "eq" %hits, %null : !llvm.ptr
    cf.cond_br %hoom, ^nohits, ^fill
  ^nohits:
    llvm.call @free(%items) : (!llvm.ptr) -> ()
    cf.br ^out(%enomem : i64)
  ^fill:
    %old = layout.load %lx, @launcher::@items : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    %oldh = layout.load %lx, @launcher::@hits : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%oldh) : (!llvm.ptr) -> ()
    layout.store %items, %lx, @launcher::@items : !llvm.ptr, !llvm.ptr
    layout.store %n, %lx, @launcher::@nitems : i64, !llvm.ptr
    layout.store %hits, %lx, @launcher::@hits : !llvm.ptr, !llvm.ptr
    layout.store %c0, %lx, @launcher::@hvalid : i64, !llvm.ptr
    %ord = llvm.mlir.addressof @sh_cmd_order : !llvm.ptr
    scf.for %j = %c0 to %ncmd step %c1 : i64 {
      %i = func.call @ld8u(%ord, %j) : (!llvm.ptr, i64) -> i64
      func.call @add_cmd(%lx, %j, %i) : (!llvm.ptr, i64, i64) -> ()
    }
    // Registered actions: id, label, "Desktop action", synopsis.
    %akind = layout.constant @LK_ACTION
    %adet = llvm.mlir.addressof @lx_action_detail : !llvm.ptr
    %adl = arith.constant 14 : i64
    scf.for %a = %c0 to %nact step %c1 : i64 {
      %r = layout.addr %reg, @la_registry::@acts[%a] : !llvm.ptr
      %id = layout.addr %r, @la_action::@id : !llvm.ptr
      %lab = layout.addr %r, @la_action::@label : !llvm.ptr
      %syn = layout.addr %r, @la_action::@syn : !llvm.ptr
      %il = layout.load %r, @la_action::@idlen : !llvm.ptr -> i64
      %ll = layout.load %r, @la_action::@llen : !llvm.ptr -> i64
      %sl = layout.load %r, @la_action::@slen : !llvm.ptr -> i64
      %slot = arith.addi %ncmd, %a : i64
      %p = func.call @item(%lx, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_item(%p, %akind, %a, %id, %il, %lab, %ll, %adet, %adl, %syn, %sl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    // Apps (@desk_app records): id, name, "Application".
    %pkind = layout.constant @LK_APP
    %pdet = llvm.mlir.addressof @lx_app_detail : !llvm.ptr
    %pdl = arith.constant 11 : i64
    %asz = layout.size @desk_app
    %idcap = layout.constant @DESK_APP_ID
    %nmcap = layout.constant @DESK_APP_NAME
    scf.for %k = %c0 to %napps step %c1 : i64 {
      %ao = arith.muli %k, %asz : i64
      %ar = llvm.getelementptr %apps[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %id = layout.addr %ar, @desk_app::@id : !llvm.ptr
      %nm = layout.addr %ar, @desk_app::@name : !llvm.ptr
      %il = llvm.call @desk_hub_cstr_len(%id, %idcap) : (!llvm.ptr, i64) -> i64
      %nl = llvm.call @desk_hub_cstr_len(%nm, %nmcap) : (!llvm.ptr, i64) -> i64
      %s0 = arith.addi %n0, %k : i64
      %p = func.call @item(%lx, %s0) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @set_item(%p, %pkind, %k, %id, %il, %nm, %nl, %pdet, %pdl, %null, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    func.call @relink(%lx) : (!llvm.ptr) -> ()
    cf.br ^out(%n : i64)
  ^out(%r: i64):
    return %r : i64
  }

  //===-- action registry and running -----------------------------------------===//

  func.func @launcher_registry() -> !llvm.ptr {
    %g = llvm.mlir.addressof @launcher_reg : !llvm.ptr
    return %g : !llvm.ptr
  }

  // Length of NUL-terminated s when below cap, else cap (too long).
  func.func private @cstr_len(%s: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = llvm.call @desk_hub_cstr_len(%s, %cap) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @launcher_registry_add(%reg: !llvm.ptr, %id: !llvm.ptr, %label: !llvm.ptr, %syn: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %eexist = arith.constant -17 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %idcap = layout.constant @LA_ID
    %lcap = layout.constant @LA_LABEL
    %scap = layout.constant @LA_SYN
    %il = func.call @cstr_len(%id, %idcap) : (!llvm.ptr, i64) -> i64
    %ll = func.call @cstr_len(%label, %lcap) : (!llvm.ptr, i64) -> i64
    %sl = func.call @cstr_len(%syn, %scap) : (!llvm.ptr, i64) -> i64
    %i0 = arith.cmpi sgt, %il, %c0 : i64
    %i1 = arith.cmpi slt, %il, %idcap : i64
    %l0 = arith.cmpi sgt, %ll, %c0 : i64
    %l1 = arith.cmpi slt, %ll, %lcap : i64
    %s1 = arith.cmpi slt, %sl, %scap : i64
    %f0 = llvm.icmp "ne" %fn, %null : !llvm.ptr
    %a = arith.andi %i0, %i1 : i1
    %b = arith.andi %l0, %l1 : i1
    %c = arith.andi %s1, %f0 : i1
    %ab = arith.andi %a, %b : i1
    %ok = arith.andi %ab, %c : i1
    cf.cond_br %ok, ^add, ^out(%einval : i64)
  ^add:
    %lk = layout.addr %reg, @la_registry::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %n = layout.load %reg, @la_registry::@count : !llvm.ptr -> i64
    %dup = scf.for %k = %c0 to %n step %c1 iter_args(%d = %c0) -> (i64) : i64 {
      %r = layout.addr %reg, @la_registry::@acts[%k] : !llvm.ptr
      %rid = layout.addr %r, @la_action::@id : !llvm.ptr
      %ril = layout.load %r, @la_action::@idlen : !llvm.ptr -> i64
      %same = func.call @same(%rid, %ril, %id, %il) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %one = arith.extui %same : i1 to i64
      %d1 = arith.ori %d, %one : i64
      scf.yield %d1 : i64
    }
    %max = layout.constant @LA_MAX
    %full = arith.cmpi sge, %n, %max : i64
    %isdup = arith.cmpi ne, %dup, %c0 : i64
    %e0 = arith.select %full, %enospc, %c0 : i64
    %e = arith.select %isdup, %eexist, %e0 : i64
    %go = arith.cmpi eq, %e, %c0 : i64
    scf.if %go {
      %r = layout.addr %reg, @la_registry::@acts[%n] : !llvm.ptr
      %rid = layout.addr %r, @la_action::@id : !llvm.ptr
      %rl = layout.addr %r, @la_action::@label : !llvm.ptr
      %rs = layout.addr %r, @la_action::@syn : !llvm.ptr
      %x0 = llvm.call @memcpy(%rid, %id, %il) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %x1 = llvm.call @memcpy(%rl, %label, %ll) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %x2 = llvm.call @memcpy(%rs, %syn, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %il, %r, @la_action::@idlen : i64, !llvm.ptr
      layout.store %ll, %r, @la_action::@llen : i64, !llvm.ptr
      layout.store %sl, %r, @la_action::@slen : i64, !llvm.ptr
      layout.store %fn, %r, @la_action::@fn : !llvm.ptr, !llvm.ptr
      layout.store %ctx, %r, @la_action::@ctx : !llvm.ptr, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      %cp = layout.addr %reg, @la_registry::@count : !llvm.ptr
      llvm.store %n1, %cp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    cf.br ^out(%e : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @launcher_action_add(%id: !llvm.ptr, %label: !llvm.ptr, %syn: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %reg = llvm.mlir.addressof @launcher_reg : !llvm.ptr
    %r = func.call @launcher_registry_add(%reg, %id, %label, %syn, %fn, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @launcher_registry_runner(%reg: !llvm.ptr, %fn: !llvm.ptr, %ctx: !llvm.ptr) {
    %lk = layout.addr %reg, @la_registry::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    layout.store %fn, %reg, @la_registry::@runner : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %reg, @la_registry::@runner_ctx : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return
  }

  func.func @launcher_set_runner(%fn: !llvm.ptr, %ctx: !llvm.ptr) {
    %reg = llvm.mlir.addressof @launcher_reg : !llvm.ptr
    func.call @launcher_registry_runner(%reg, %fn, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }



  func.func @launcher_exec(%reg: !llvm.ptr, %kind: i64, %key: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lcmd = layout.constant @LK_CMD
    %lact = layout.constant @LK_ACTION
    %lapp = layout.constant @LK_APP
    %lline = layout.constant @LK_LINE
    %pos = arith.cmpi sgt, %len, %c0 : i64
    cf.cond_br %pos, ^kind, ^out(%einval : i64)
  ^kind:
    %iscmd = arith.cmpi eq, %kind, %lcmd : i64
    %isline = arith.cmpi eq, %kind, %lline : i64
    %shell = arith.ori %iscmd, %isline : i1
    cf.cond_br %shell, ^run, ^other
  ^run:
    %lk = layout.addr %reg, @la_registry::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %fn = layout.load %reg, @la_registry::@runner : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %reg, @la_registry::@runner_ctx : !llvm.ptr -> !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %none = llvm.icmp "eq" %fn, %null : !llvm.ptr
    cf.cond_br %none, ^out(%enodev : i64), ^call
  ^call:
    %rr = llvm.call %fn(%ctx, %key, %len) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^out(%rr : i64)
  ^other:
    %isact = arith.cmpi eq, %kind, %lact : i64
    cf.cond_br %isact, ^act, ^app
  ^act:
    %cp = layout.addr %reg, @la_registry::@count : !llvm.ptr
    %n = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %f = scf.for %k = %c0 to %n step %c1 iter_args(%x = %cm1) -> (i64) : i64 {
      %r = layout.addr %reg, @la_registry::@acts[%k] : !llvm.ptr
      %rid = layout.addr %r, @la_action::@id : !llvm.ptr
      %ril = layout.load %r, @la_action::@idlen : !llvm.ptr -> i64
      %same = func.call @same(%rid, %ril, %key, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %y = arith.select %same, %k, %x : i64
      scf.yield %y : i64
    }
    %missing = arith.cmpi slt, %f, %c0 : i64
    cf.cond_br %missing, ^out(%enoent : i64), ^fire(%f : i64)
  ^fire(%k: i64):
    %rec = layout.addr %reg, @la_registry::@acts[%k] : !llvm.ptr
    %afn = layout.load %rec, @la_action::@fn : !llvm.ptr -> !llvm.ptr
    %actx = layout.load %rec, @la_action::@ctx : !llvm.ptr -> !llvm.ptr
    %ar = llvm.call %afn(%actx) : !llvm.ptr, (!llvm.ptr) -> i64
    cf.br ^out(%ar : i64)
  ^app:
    %isapp = arith.cmpi eq, %kind, %lapp : i64
    cf.cond_br %isapp, ^launch, ^out(%einval : i64)
  ^launch:
    %lr = llvm.call @desk_app_launch(%key, %len) : (!llvm.ptr, i64) -> i64
    cf.br ^out(%lr : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- frecency ----------------------------------------------------------===//

  // The entry's frecency at now, in 1/LR_RANK_ONE (zoxide Dir::score).
  func.func private @frecency(%e: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %hour = layout.constant @LR_HOUR
    %day = layout.constant @LR_DAY
    %week = layout.constant @LR_WEEK
    %rank = func.call @ent_rank(%e) : (!llvm.ptr) -> i64
    %last = layout.load %e, @lr_entry::@last : !llvm.ptr -> i64
    %d0 = arith.subi %now, %last : i64
    %age = arith.maxsi %d0, %c0 : i64
    %inw = arith.cmpi slt, %age, %week : i64
    %ind = arith.cmpi slt, %age, %day : i64
    %inh = arith.cmpi slt, %age, %hour : i64
    %m0 = arith.select %inw, %c2, %c1 : i64
    %m1 = arith.select %ind, %c8, %m0 : i64
    %m2 = arith.select %inh, %c16, %m1 : i64
    %x = arith.muli %rank, %m2 : i64
    %r = arith.divui %x, %c4 : i64
    return %r : i64
  }

  // Score boost of recent slot s (-1: none): LR_BOOST per bit of the
  // frecency in whole uses.
  func.func private @boost(%lx: !llvm.ptr, %s: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %has = arith.cmpi sge, %s, %c0 : i64
    %r = scf.if %has -> (i64) {
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %f = func.call @frecency(%e, %now) : (!llvm.ptr, i64) -> i64
      %one = layout.constant @LR_RANK_ONE
      %u = arith.divui %f, %one : i64
      %lz = math.ctlz %u : i64
      %bits = arith.subi %c64, %lz : i64
      %k = layout.constant @LR_BOOST
      %b = arith.muli %bits, %k : i64
      scf.yield %b : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // zoxide Database::age: when the ranks sum past LR_MAXAGE uses, every
  // rank times 0.9 LR_MAXAGE / sum; entries below one use dropped, except
  // the most recent (kept with a rank of at least 1).
  func.func private @age(%lx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %one = layout.constant @LR_RANK_ONE
    %maxage = layout.constant @LR_MAXAGE
    %lim = arith.muli %maxage, %one : i64
    %esz = layout.size @lr_entry
    %n = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %total = scf.for %s = %c0 to %n step %c1 iter_args(%t = %c0) -> (i64) : i64 {
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %r = func.call @ent_rank(%e) : (!llvm.ptr) -> i64
      %t1 = arith.addi %t, %r : i64
      scf.yield %t1 : i64
    }
    %over = arith.cmpi sgt, %total, %lim : i64
    scf.if %over {
      %num = arith.muli %lim, %c9 : i64
      %den = arith.muli %total, %c10 : i64
      %kept = scf.for %s = %c0 to %n step %c1 iter_args(%w = %c0) -> (i64) : i64 {
        %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
        %r = func.call @ent_rank(%e) : (!llvm.ptr) -> i64
        %x = arith.muli %r, %num : i64
        %r1 = arith.divui %x, %den : i64
        %first = arith.cmpi eq, %s, %c0 : i64
        %r2 = arith.maxsi %r1, %c1 : i64
        %rn = arith.select %first, %r2, %r1 : i64
        func.call @ent_set_rank(%e, %rn) : (!llvm.ptr, i64) -> ()
        %big = arith.cmpi sge, %rn, %one : i64
        %keep = arith.ori %first, %big : i1
        %moved = arith.cmpi ne, %w, %s : i64
        %mv = arith.andi %keep, %moved : i1
        scf.if %mv {
          %d = func.call @ent(%lx, %w) : (!llvm.ptr, i64) -> !llvm.ptr
          %cp = llvm.call @memcpy(%d, %e, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %w1 = arith.addi %w, %c1 : i64
        %nw = arith.select %keep, %w1, %w : i64
        scf.yield %nw : i64
      }
      layout.store %kept, %lx, @launcher::@nrecent : i64, !llvm.ptr
    }
    return
  }

  func.func @launcher_record_use(%lx: !llvm.ptr, %kind: i64, %key: !llvm.ptr, %len: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %e2big = arith.constant -7 : i64
    %enoent = arith.constant -2 : i64
    %lcmd = layout.constant @LK_CMD
    %lline = layout.constant @LK_LINE
    %kmax = layout.constant @LR_KEY_MAX
    %k0 = arith.cmpi sge, %kind, %lcmd : i64
    %k1 = arith.cmpi sle, %kind, %lline : i64
    %kok = arith.andi %k0, %k1 : i1
    %lok = arith.cmpi sge, %len, %c1 : i64
    %ok = arith.andi %kok, %lok : i1
    cf.cond_br %ok, ^size, ^out(%einval : i64)
  ^size:
    %long = arith.cmpi sgt, %len, %kmax : i64
    cf.cond_br %long, ^out(%e2big : i64), ^known
  ^known:
    %isline = arith.cmpi eq, %kind, %lline : i64
    %it = scf.if %isline -> (i64) {
      scf.yield %c0 : i64
    } else {
      %x = func.call @find_item(%lx, %kind, %key, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    %missing = arith.cmpi slt, %it, %c0 : i64
    cf.cond_br %missing, ^out(%enoent : i64), ^use
  ^use:
    %one = layout.constant @LR_RANK_ONE
    %max = layout.constant @LR_MAX
    %esz = layout.size @lr_entry
    %e0 = func.call @ent(%lx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %e1 = func.call @ent(%lx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %s = func.call @find_entry(%lx, %kind, %key, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %found = arith.cmpi sge, %s, %c0 : i64
    scf.if %found {
      // To the front with one more use.
      %tmp = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = llvm.call @memcpy(%tmp, %e, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %sh = arith.muli %s, %esz : i64
      %b = llvm.call @memmove(%e1, %e0, %sh) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %c = llvm.call @memcpy(%e0, %tmp, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %r = func.call @ent_rank(%e0) : (!llvm.ptr) -> i64
      %r1 = arith.addi %r, %one : i64
      func.call @ent_set_rank(%e0, %r1) : (!llvm.ptr, i64) -> ()
      layout.store %now, %e0, @lr_entry::@last : i64, !llvm.ptr
    } else {
      // A new front entry; the least recently used one goes when full.
      %n = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
      %maxm1 = arith.subi %max, %c1 : i64
      %keep = arith.minsi %n, %maxm1 : i64
      %sh = arith.muli %keep, %esz : i64
      %b = llvm.call @memmove(%e1, %e0, %sh) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %k32 = arith.trunci %kind : i64 to i32
      %l32 = arith.trunci %len : i64 to i32
      %cm1 = arith.constant -1 : i32
      layout.store %k32, %e0, @lr_entry::@kind : i32, !llvm.ptr
      layout.store %l32, %e0, @lr_entry::@len : i32, !llvm.ptr
      layout.store %cm1, %e0, @lr_entry::@item : i32, !llvm.ptr
      func.call @ent_set_rank(%e0, %one) : (!llvm.ptr, i64) -> ()
      layout.store %now, %e0, @lr_entry::@last : i64, !llvm.ptr
      %kp = layout.addr %e0, @lr_entry::@key : !llvm.ptr
      %c = llvm.call @memcpy(%kp, %key, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %n1 = arith.addi %keep, %c1 : i64
      layout.store %n1, %lx, @launcher::@nrecent : i64, !llvm.ptr
    }
    func.call @age(%lx) : (!llvm.ptr) -> ()
    func.call @relink(%lx) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- query -------------------------------------------------------------===//

  // Whether a candidate (tier, score, label length, order) ranks above
  // result r.
  func.func private @above(%tier: i64, %score: i64, %llen: i64, %order: i64, %r: !llvm.ptr) -> i1 {
    %rt = layout.load %r, @lx_result::@tier : !llvm.ptr -> i64
    %rs = layout.load %r, @lx_result::@score : !llvm.ptr -> i64
    %rl = layout.load %r, @lx_result::@llen : !llvm.ptr -> i64
    %ro = layout.load %r, @lx_result::@order : !llvm.ptr -> i64
    %t1 = arith.cmpi sgt, %tier, %rt : i64
    %t0 = arith.cmpi eq, %tier, %rt : i64
    %s1 = arith.cmpi sgt, %score, %rs : i64
    %s0 = arith.cmpi eq, %score, %rs : i64
    %l1 = arith.cmpi slt, %llen, %rl : i64
    %l0 = arith.cmpi eq, %llen, %rl : i64
    %o1 = arith.cmpi slt, %order, %ro : i64
    %a = arith.andi %l0, %o1 : i1
    %b = arith.ori %l1, %a : i1
    %c = arith.andi %s0, %b : i1
    %d = arith.ori %s1, %c : i1
    %e = arith.andi %t0, %d : i1
    %f = arith.ori %t1, %e : i1
    return %f : i1
  }

  // Opens slot p of the m results kept (at most k), moving the ones below
  // it down (the k-th falls off).  Returns the new count.
  func.func private @open_slot(%out: !llvm.ptr, %m: i64, %k: i64, %p: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %rsz = layout.size @lx_result
    %km1 = arith.subi %k, %c1 : i64
    %end = arith.minsi %m, %km1 : i64
    %cnt = arith.subi %end, %p : i64
    %c0 = arith.constant 0 : i64
    %some = arith.cmpi sgt, %cnt, %c0 : i64
    scf.if %some {
      %src = func.call @res(%out, %p) : (!llvm.ptr, i64) -> !llvm.ptr
      %p1 = arith.addi %p, %c1 : i64
      %dst = func.call @res(%out, %p1) : (!llvm.ptr, i64) -> !llvm.ptr
      %bytes = arith.muli %cnt, %rsz : i64
      %x = llvm.call @memmove(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %m1 = arith.addi %m, %c1 : i64
    %r = arith.minsi %m1, %k : i64
    return %r : i64
  }

  // The slot a candidate takes among m sorted results (>= k: none).
  func.func private @rank_of(%out: !llvm.ptr, %m: i64, %tier: i64, %score: i64, %llen: i64, %order: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = scf.for %j = %c0 to %m step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %r = func.call @res(%out, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %up = func.call @above(%tier, %score, %llen, %order, %r) : (i64, i64, i64, i64, !llvm.ptr) -> i1
      %a1 = arith.addi %a, %c1 : i64
      %na = arith.select %up, %a, %a1 : i64
      scf.yield %na : i64
    }
    return %p : i64
  }

  func.func private @fill(%r: !llvm.ptr, %kind: i64, %item: i64, %field: i64, %score: i64, %tier: i64, %order: i64,
                          %label: !llvm.ptr, %llen: i64, %detail: !llvm.ptr, %dlen: i64,
                          %syn: !llvm.ptr, %slen: i64, %key: !llvm.ptr, %klen: i64,
                          %pos: !llvm.ptr, %npos: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %kind, %r, @lx_result::@kind : i64, !llvm.ptr
    layout.store %item, %r, @lx_result::@item : i64, !llvm.ptr
    layout.store %field, %r, @lx_result::@field : i64, !llvm.ptr
    layout.store %score, %r, @lx_result::@score : i64, !llvm.ptr
    layout.store %tier, %r, @lx_result::@tier : i64, !llvm.ptr
    layout.store %order, %r, @lx_result::@order : i64, !llvm.ptr
    layout.store %label, %r, @lx_result::@label : !llvm.ptr, !llvm.ptr
    layout.store %llen, %r, @lx_result::@llen : i64, !llvm.ptr
    layout.store %detail, %r, @lx_result::@detail : !llvm.ptr, !llvm.ptr
    layout.store %dlen, %r, @lx_result::@dlen : i64, !llvm.ptr
    layout.store %syn, %r, @lx_result::@syn : !llvm.ptr, !llvm.ptr
    layout.store %slen, %r, @lx_result::@slen : i64, !llvm.ptr
    layout.store %key, %r, @lx_result::@key : !llvm.ptr, !llvm.ptr
    layout.store %klen, %r, @lx_result::@klen : i64, !llvm.ptr
    layout.store %npos, %r, @lx_result::@npos : i64, !llvm.ptr
    scf.for %i = %c0 to %npos step %c1 : i64 {
      %v = func.call @ld64(%pos, %i) : (!llvm.ptr, i64) -> i64
      %v32 = arith.trunci %v : i64 to i32
      layout.store %v32, %r, @lx_result::@pos[%i] : i32, !llvm.ptr
    }
    return
  }

  // Result from index item i (no match positions: npos 0).
  func.func private @fill_item(%lx: !llvm.ptr, %r: !llvm.ptr, %i: i64, %field: i64, %score: i64, %tier: i64,
                               %pos: !llvm.ptr, %npos: i64) {
    %p = func.call @item(%lx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %kind = layout.load %p, @lx_item::@kind : !llvm.ptr -> i64
    %key = layout.load %p, @lx_item::@key : !llvm.ptr -> !llvm.ptr
    %klen = layout.load %p, @lx_item::@klen : !llvm.ptr -> i64
    %label = layout.load %p, @lx_item::@label : !llvm.ptr -> !llvm.ptr
    %llen = layout.load %p, @lx_item::@llen : !llvm.ptr -> i64
    %detail = layout.load %p, @lx_item::@detail : !llvm.ptr -> !llvm.ptr
    %dlen = layout.load %p, @lx_item::@dlen : !llvm.ptr -> i64
    %syn = layout.load %p, @lx_item::@syn : !llvm.ptr -> !llvm.ptr
    %slen = layout.load %p, @lx_item::@slen : !llvm.ptr -> i64
    func.call @fill(%r, %kind, %i, %field, %score, %tier, %i, %label, %llen, %detail, %dlen, %syn, %slen, %key, %klen, %pos, %npos) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // Result from recent line slot s.
  func.func private @fill_line(%lx: !llvm.ptr, %r: !llvm.ptr, %s: i64, %score: i64, %pos: !llvm.ptr, %npos: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kind = layout.constant @LK_LINE
    %field = layout.constant @LQ_LABEL
    %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %kl = func.call @ent_len(%e) : (!llvm.ptr) -> i64
    %kp = layout.addr %e, @lr_entry::@key : !llvm.ptr
    %n = layout.load %lx, @launcher::@nitems : !llvm.ptr -> i64
    %order = arith.addi %n, %s : i64
    %dt = llvm.mlir.addressof @lx_recent_detail : !llvm.ptr
    %dl = arith.constant 19 : i64
    func.call @fill(%r, %kind, %s, %field, %score, %c1, %order, %kp, %kl, %dt, %dl, %null, %c0, %kp, %kl, %pos, %npos) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  // The empty query: recent entries, most recent first.
  func.func private @recents(%lx: !llvm.ptr, %out: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %line = layout.constant @LK_LINE
    %field = layout.constant @LQ_LABEL
    %n = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %m = scf.for %s = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %room = arith.cmpi slt, %m, %k : i64
      %m2 = scf.if %room -> (i64) {
        %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
        %kind = func.call @ent_kind(%e) : (!llvm.ptr) -> i64
        %it = func.call @ent_item(%e) : (!llvm.ptr) -> i64
        %r = func.call @res(%out, %m) : (!llvm.ptr, i64) -> !llvm.ptr
        %isline = arith.cmpi eq, %kind, %line : i64
        %hasit = arith.cmpi sge, %it, %c0 : i64
        %m1 = arith.addi %m, %c1 : i64
        %nm = scf.if %isline -> (i64) {
          func.call @fill_line(%lx, %r, %s, %c0, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
          scf.yield %m1 : i64
        } else {
          %nm2 = scf.if %hasit -> (i64) {
            func.call @fill_item(%lx, %r, %it, %field, %c0, %c1, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
            scf.yield %m1 : i64
          } else {
            scf.yield %m : i64
          }
          scf.yield %nm2 : i64
        }
        scf.yield %nm : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %m2 : i64
    }
    return %m : i64
  }

  func.func @launcher_query(%lx: !llvm.ptr, %q: !llvm.ptr, %len: i64, %now: i64, %out: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c192 = arith.constant 192 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lneg = arith.cmpi slt, %len, %c0 : i64
    %kneg = arith.cmpi slt, %k, %c0 : i64
    %bad = arith.ori %lneg, %kneg : i1
    cf.cond_br %bad, ^out(%einval : i64), ^some
  ^some:
    %none = arith.cmpi eq, %k, %c0 : i64
    cf.cond_br %none, ^out(%c0 : i64), ^empty
  ^empty:
    %isempty = arith.cmpi eq, %len, %c0 : i64
    cf.cond_br %isempty, ^recent, ^match
  ^recent:
    %rn = func.call @recents(%lx, %out, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^out(%rn : i64)
  ^match:
    %posmax = layout.constant @LX_POS_MAX
    %pos = llvm.alloca %posmax x i64 : (i64) -> !llvm.ptr
    // Pattern code points (bytes that are not continuation bytes), the
    // first spaced and non-space bytes (literal line: both found).
    %scan:4 = scf.for %b = %c0 to %len step %c1 iter_args(%cp = %c0, %sp = %c0, %lo = %cm1, %hi = %cm1) -> (i64, i64, i64, i64) : i64 {
      %x = func.call @ld8u(%q, %b) : (!llvm.ptr, i64) -> i64
      %top = arith.andi %x, %c192 : i64
      %cont = arith.cmpi eq, %top, %c128 : i64
      %cp1 = arith.addi %cp, %c1 : i64
      %ncp = arith.select %cont, %cp, %cp1 : i64
      %isp = arith.cmpi eq, %x, %c32 : i64
      %nsp = arith.select %isp, %c1, %sp : i64
      %first = arith.cmpi slt, %lo, %c0 : i64
      %t = arith.constant true
      %nonsp = arith.xori %isp, %t : i1
      %setlo = arith.andi %nonsp, %first : i1
      %nlo = arith.select %setlo, %b, %lo : i64
      %nhi = arith.select %nonsp, %b, %hi : i64
      scf.yield %ncp, %nsp, %nlo, %nhi : i64, i64, i64, i64
    }
    %npos = arith.minsi %scan#0, %posmax : i64
    %spaced = arith.cmpi ne, %scan#1, %c0 : i64
    %word = arith.cmpi sge, %scan#2, %c0 : i64
    %literal = arith.andi %spaced, %word : i1
    %labelf = layout.constant @LQ_LABEL
    %synf = layout.constant @LQ_SYNOPSIS
    // Index items: the label, else the synopsis.  A query extending the
    // last one (the same bytes and more) can only match items the last
    // one matched (every pattern code point is matched in order, and an
    // upper-case letter only narrows smart case), so only those are
    // scored again, in index order as a full scan would (fzf's query
    // cache, nucleo's incremental pattern update).
    %n = layout.load %lx, @launcher::@nitems : !llvm.ptr -> i64
    %hits = layout.load %lx, @launcher::@hits : !llvm.ptr -> !llvm.ptr
    %hv = layout.load %lx, @launcher::@hvalid : !llvm.ptr -> i64
    %hql = layout.load %lx, @launcher::@hqlen : !llvm.ptr -> i64
    %hq = layout.addr %lx, @launcher::@hq : !llvm.ptr
    %hvalid = arith.cmpi ne, %hv, %c0 : i64
    %hshort = arith.cmpi sle, %hql, %len : i64
    %hcan = arith.andi %hvalid, %hshort : i1
    %extends = scf.if %hcan -> (i1) {
      %d = llvm.call @memcmp(%q, %hq, %hql) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %e = arith.cmpi eq, %d, %z32 : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %nh = layout.load %lx, @launcher::@nhits : !llvm.ptr -> i64
    %count = arith.select %extends, %nh, %n : i64
    %ms:2 = scf.for %j = %c0 to %count step %c1 iter_args(%m = %c0, %wh = %c0) -> (i64, i64) : i64 {
      %i = scf.if %extends -> (i64) {
        %hp = llvm.getelementptr %hits[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %h32 = llvm.load %hp : !llvm.ptr -> i32
        %h = arith.extui %h32 : i32 to i64
        scf.yield %h : i64
      } else {
        scf.yield %j : i64
      }
      %it = func.call @item(%lx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %lp = layout.load %it, @lx_item::@label : !llvm.ptr -> !llvm.ptr
      %ll = layout.load %it, @lx_item::@llen : !llvm.ptr -> i64
      %sp = layout.load %it, @lx_item::@syn : !llvm.ptr -> !llvm.ptr
      %sl = layout.load %it, @lx_item::@slen : !llvm.ptr -> i64
      %s0 = func.call @fuzzy_score(%q, %len, %lp, %ll, %pos, %posmax) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %hit0 = arith.cmpi sge, %s0, %c0 : i64
      %hassyn = arith.cmpi sgt, %sl, %c0 : i64
      %miss = arith.cmpi slt, %s0, %c0 : i64
      %trysyn = arith.andi %miss, %hassyn : i1
      %s1 = scf.if %trysyn -> (i64) {
        %x = func.call @fuzzy_score(%q, %len, %sp, %sl, %pos, %posmax) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %s0 : i64
      }
      %tier = arith.select %hit0, %c1, %c0 : i64
      %field = arith.select %hit0, %labelf, %synf : i64
      %hit = arith.cmpi sge, %s1, %c0 : i64
      // Kept for the next query (written at or before the slot read).
      scf.if %hit {
        %wp = llvm.getelementptr %hits[%wh] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %i32 = arith.trunci %i : i64 to i32
        llvm.store %i32, %wp : i32, !llvm.ptr
      }
      %hone = arith.extui %hit : i1 to i64
      %wh1 = arith.addi %wh, %hone : i64
      %nm = scf.if %hit -> (i64) {
        %rs = layout.load %it, @lx_item::@recent : !llvm.ptr -> i64
        %bst = func.call @boost(%lx, %rs, %now) : (!llvm.ptr, i64, i64) -> i64
        %score = arith.addi %s1, %bst : i64
        %p = func.call @rank_of(%out, %m, %tier, %score, %ll, %i) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %in = arith.cmpi slt, %p, %k : i64
        %m2 = scf.if %in -> (i64) {
          %m3 = func.call @open_slot(%out, %m, %k, %p) : (!llvm.ptr, i64, i64, i64) -> i64
          %r = func.call @res(%out, %p) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @fill_item(%lx, %r, %i, %field, %score, %tier, %pos, %npos) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
          scf.yield %m3 : i64
        } else {
          scf.yield %m : i64
        }
        scf.yield %m2 : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %nm, %wh1 : i64, i64
    }
    %hmax = layout.constant @LX_HQ_MAX
    %keep = arith.cmpi sle, %len, %hmax : i64
    %kv = arith.extui %keep : i1 to i64
    layout.store %kv, %lx, @launcher::@hvalid : i64, !llvm.ptr
    layout.store %ms#1, %lx, @launcher::@nhits : i64, !llvm.ptr
    scf.if %keep {
      %cp = llvm.call @memcpy(%hq, %q, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %len, %lx, @launcher::@hqlen : i64, !llvm.ptr
    }
    // Recent command lines.
    %tl0 = arith.subi %scan#3, %scan#2 : i64
    %tlen = arith.addi %tl0, %c1 : i64
    %tq = func.call @at(%q, %scan#2) : (!llvm.ptr, i64) -> !llvm.ptr
    %line = layout.constant @LK_LINE
    %nr = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %m4 = scf.for %s = %c0 to %nr step %c1 iter_args(%m = %ms#0) -> (i64) : i64 {
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = func.call @ent_kind(%e) : (!llvm.ptr) -> i64
      %kl = func.call @ent_len(%e) : (!llvm.ptr) -> i64
      %kp = layout.addr %e, @lr_entry::@key : !llvm.ptr
      %isline = arith.cmpi eq, %kind, %line : i64
      %dup = scf.if %literal -> (i1) {
        %x = func.call @same(%kp, %kl, %tq, %tlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        scf.yield %x : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %t = arith.constant true
      %ndup = arith.xori %dup, %t : i1
      %use = arith.andi %isline, %ndup : i1
      %nm = scf.if %use -> (i64) {
        %s0 = func.call @fuzzy_score(%q, %len, %kp, %kl, %pos, %posmax) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %hit = arith.cmpi sge, %s0, %c0 : i64
        %m2 = scf.if %hit -> (i64) {
          %bst = func.call @boost(%lx, %s, %now) : (!llvm.ptr, i64, i64) -> i64
          %score = arith.addi %s0, %bst : i64
          %order = arith.addi %n, %s : i64
          %p = func.call @rank_of(%out, %m, %c1, %score, %kl, %order) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
          %in = arith.cmpi slt, %p, %k : i64
          %m3 = scf.if %in -> (i64) {
            %m5 = func.call @open_slot(%out, %m, %k, %p) : (!llvm.ptr, i64, i64, i64) -> i64
            %r = func.call @res(%out, %p) : (!llvm.ptr, i64) -> !llvm.ptr
            func.call @fill_line(%lx, %r, %s, %score, %pos, %npos) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
            scf.yield %m5 : i64
          } else {
            scf.yield %m : i64
          }
          scf.yield %m3 : i64
        } else {
          scf.yield %m : i64
        }
        scf.yield %m2 : i64
      } else {
        scf.yield %m : i64
      }
      scf.yield %nm : i64
    }
    // The literal command line: first when its first word is a command.
    %mf = scf.if %literal -> (i64) {
      %wend = scf.while (%b = %scan#2) : (i64) -> (i64) {
        %more = arith.cmpi slt, %b, %len : i64
        %x = scf.if %more -> (i1) {
          %ch = func.call @ld8u(%q, %b) : (!llvm.ptr, i64) -> i64
          %ns = arith.cmpi ne, %ch, %c32 : i64
          scf.yield %ns : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%x) %b : i64
      } do {
      ^bb0(%b: i64):
        %b1 = arith.addi %b, %c1 : i64
        scf.yield %b1 : i64
      }
      %wl = arith.subi %wend, %scan#2 : i64
      %ci = llvm.call @sh_cmd_lookup(%tq, %wl) : (!llvm.ptr, i64) -> i64
      %known = arith.cmpi sge, %ci, %c0 : i64
      %km1 = arith.subi %k, %c1 : i64
      %full = arith.cmpi sge, %m4, %k : i64
      %tail = arith.select %full, %km1, %m4 : i64
      %p = arith.select %known, %c0, %tail : i64
      %m6 = scf.if %known -> (i64) {
        %x = func.call @open_slot(%out, %m4, %k, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        %m7 = arith.addi %m4, %c1 : i64
        %x = arith.minsi %m7, %k : i64
        scf.yield %x : i64
      }
      %r = func.call @res(%out, %p) : (!llvm.ptr, i64) -> !llvm.ptr
      %dt = llvm.mlir.addressof @lx_line_detail : !llvm.ptr
      %dl = arith.constant 21 : i64
      func.call @fill(%r, %line, %cm1, %labelf, %c0, %c1, %cm1, %tq, %tlen, %dt, %dl, %null, %c0, %tq, %tlen, %null, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      scf.yield %m6 : i64
    } else {
      scf.yield %m4 : i64
    }
    cf.br ^out(%mf : i64)
  ^out(%res: i64):
    return %res : i64
  }

  //===-- persistence -------------------------------------------------------===//

  func.func @launcher_recent_encode(%lx: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %emsgsize = arith.constant -90 : i64
    %head = layout.constant @LR_ENC_HEAD
    %n = layout.load %lx, @launcher::@nrecent : !llvm.ptr -> i64
    %need = scf.for %s = %c0 to %n step %c1 iter_args(%t = %c1) -> (i64) : i64 {
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %kl = func.call @ent_len(%e) : (!llvm.ptr) -> i64
      %a = arith.addi %t, %head : i64
      %b = arith.addi %a, %kl : i64
      scf.yield %b : i64
    }
    %fits = arith.cmpi sle, %need, %cap : i64
    cf.cond_br %fits, ^write, ^out(%emsgsize : i64)
  ^write:
    func.call @st8(%buf, %c0, %n) : (!llvm.ptr, i64, i64) -> ()
    %end = scf.for %s = %c0 to %n step %c1 iter_args(%o = %c1) -> (i64) : i64 {
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = func.call @ent_kind(%e) : (!llvm.ptr) -> i64
      %kl = func.call @ent_len(%e) : (!llvm.ptr) -> i64
      %rank = layout.load %e, @lr_entry::@rank : !llvm.ptr -> i32
      %last = layout.load %e, @lr_entry::@last : !llvm.ptr -> i64
      %kp = layout.addr %e, @lr_entry::@key : !llvm.ptr
      func.call @st8(%buf, %o, %kind) : (!llvm.ptr, i64, i64) -> ()
      %o1 = arith.addi %o, %c1 : i64
      func.call @st8(%buf, %o1, %kl) : (!llvm.ptr, i64, i64) -> ()
      %o2 = arith.addi %o, %c2 : i64
      %rp = func.call @at(%buf, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %rank, %rp {alignment = 1 : i64} : i32, !llvm.ptr
      %o6 = arith.addi %o, %c6 : i64
      %tp = func.call @at(%buf, %o6) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %last, %tp {alignment = 1 : i64} : i64, !llvm.ptr
      %ok = arith.addi %o, %head : i64
      %kd = func.call @at(%buf, %ok) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @memcpy(%kd, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %on = arith.addi %ok, %kl : i64
      scf.yield %on : i64
    }
    cf.br ^out(%end : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @launcher_recent_decode(%lx: !llvm.ptr, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %z32 = arith.constant 0 : i32
    %cm1 = arith.constant -1 : i32
    %einval = arith.constant -22 : i64
    %true = arith.constant true
    %head = layout.constant @LR_ENC_HEAD
    %max = layout.constant @LR_MAX
    %kmax = layout.constant @LR_KEY_MAX
    %lcmd = layout.constant @LK_CMD
    %lline = layout.constant @LK_LINE
    %has = arith.cmpi sge, %len, %c1 : i64
    cf.cond_br %has, ^count, ^out(%einval : i64)
  ^count:
    %n = func.call @ld8u(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %nok = arith.cmpi sle, %n, %max : i64
    cf.cond_br %nok, ^check, ^out(%einval : i64)
  ^check:
    // Every entry well-formed and the bytes used exactly.
    %v:2 = scf.for %s = %c0 to %n step %c1 iter_args(%o = %c1, %ok = %true) -> (i64, i1) : i64 {
      %oh = arith.addi %o, %head : i64
      %room = arith.cmpi sle, %oh, %len : i64
      %go = arith.andi %ok, %room : i1
      %r:2 = scf.if %go -> (i64, i1) {
        %kind = func.call @ld8u(%buf, %o) : (!llvm.ptr, i64) -> i64
        %o1 = arith.addi %o, %c1 : i64
        %kl = func.call @ld8u(%buf, %o1) : (!llvm.ptr, i64) -> i64
        %o2 = arith.addi %o, %c2 : i64
        %rp = func.call @at(%buf, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
        %rank = llvm.load %rp {alignment = 1 : i64} : !llvm.ptr -> i32
        %k0 = arith.cmpi sge, %kind, %lcmd : i64
        %k1 = arith.cmpi sle, %kind, %lline : i64
        %l0 = arith.cmpi sge, %kl, %c1 : i64
        %l1 = arith.cmpi sle, %kl, %kmax : i64
        %rk = arith.cmpi sgt, %rank, %z32 : i32
        %on = arith.addi %oh, %kl : i64
        %fit = arith.cmpi sle, %on, %len : i64
        %a = arith.andi %k0, %k1 : i1
        %b = arith.andi %l0, %l1 : i1
        %c = arith.andi %rk, %fit : i1
        %d = arith.andi %a, %b : i1
        %f = arith.andi %c, %d : i1
        scf.yield %on, %f : i64, i1
      } else {
        %f = arith.constant false
        scf.yield %o, %f : i64, i1
      }
      scf.yield %r#0, %r#1 : i64, i1
    }
    %exact = arith.cmpi eq, %v#0, %len : i64
    %good = arith.andi %v#1, %exact : i1
    cf.cond_br %good, ^copy, ^out(%einval : i64)
  ^copy:
    %end = scf.for %s = %c0 to %n step %c1 iter_args(%o = %c1) -> (i64) : i64 {
      %e = func.call @ent(%lx, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = func.call @ld8u(%buf, %o) : (!llvm.ptr, i64) -> i64
      %o1 = arith.addi %o, %c1 : i64
      %kl = func.call @ld8u(%buf, %o1) : (!llvm.ptr, i64) -> i64
      %o2 = arith.addi %o, %c2 : i64
      %rp = func.call @at(%buf, %o2) : (!llvm.ptr, i64) -> !llvm.ptr
      %rank = llvm.load %rp {alignment = 1 : i64} : !llvm.ptr -> i32
      %o6 = arith.addi %o, %c6 : i64
      %tp = func.call @at(%buf, %o6) : (!llvm.ptr, i64) -> !llvm.ptr
      %last = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i64
      %k32 = arith.trunci %kind : i64 to i32
      %l32 = arith.trunci %kl : i64 to i32
      layout.store %k32, %e, @lr_entry::@kind : i32, !llvm.ptr
      layout.store %l32, %e, @lr_entry::@len : i32, !llvm.ptr
      layout.store %rank, %e, @lr_entry::@rank : i32, !llvm.ptr
      layout.store %cm1, %e, @lr_entry::@item : i32, !llvm.ptr
      layout.store %last, %e, @lr_entry::@last : i64, !llvm.ptr
      %ok = arith.addi %o, %head : i64
      %ks = func.call @at(%buf, %ok) : (!llvm.ptr, i64) -> !llvm.ptr
      %kp = layout.addr %e, @lr_entry::@key : !llvm.ptr
      %x = llvm.call @memcpy(%kp, %ks, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %on = arith.addi %ok, %kl : i64
      scf.yield %on : i64
    }
    layout.store %n, %lx, @launcher::@nrecent : i64, !llvm.ptr
    func.call @relink(%lx) : (!llvm.ptr) -> ()
    cf.br ^out(%n : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @launcher_recent_load(%lx: !llvm.ptr) -> i64 {
    %enomem = arith.constant -12 : i64
    %c0 = arith.constant 0 : i64
    %c15 = arith.constant 15 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cap = layout.constant @LR_ENC_MAX
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %oom, ^out(%enomem : i64), ^get
  ^get:
    %name = llvm.mlir.addressof @lr_name : !llvm.ptr
    %n = llvm.call @sysobj_get(%name, %c15, %buf, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %got = arith.cmpi sge, %n, %c0 : i64
    %r = scf.if %got -> (i64) {
      %d = func.call @launcher_recent_decode(%lx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %n : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @launcher_recent_save(%lx: !llvm.ptr) -> i64 {
    %enomem = arith.constant -12 : i64
    %c0 = arith.constant 0 : i64
    %c15 = arith.constant 15 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cap = layout.constant @LR_ENC_MAX
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %oom, ^out(%enomem : i64), ^put
  ^put:
    %n = func.call @launcher_recent_encode(%lx, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %enc = arith.cmpi sge, %n, %c0 : i64
    %r = scf.if %enc -> (i64) {
      %name = llvm.mlir.addressof @lr_name : !llvm.ptr
      %x = llvm.call @sysobj_put(%name, %c15, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %n : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }
}
