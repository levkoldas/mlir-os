// Shell tab completion (spec §17.1, §17.2): suggestions come from a task
// of their own and stream to the caller through a record pipe, so the
// caller shows the first ones while the query still runs and stops the
// query (closing the pipe) once it has enough.
//
// The word before the cursor is completed: in command position (the
// first word of a pipeline stage) against the command registry
// (apps/commands.txt, the r0-gen mph table); a word starting with `%`
// elsewhere against the session's jobs ("%<n>", for fg, bg and kill);
// any other word against the ids of the default store's objects,
// "0x<hex>" as the shell prints and parses them (an object query in id
// order, store/object.mlir obj_next: the hex digits typed so far bound the
// ids to one range per id length, so only matching ids are looked up).
// Every candidate starting with the word is one REC_LINE record.
//
// API (layout @sh_completion, kinds SH_COMPLETE_*, guest/layout/shell.mlir):
//   sh_session_complete(session, line, len, cursor, c) -> 0 | -ENOMEM
//       completes line[0, len) at the byte offset cursor: c gets the
//       candidate pipe, the query task, the word start (the word is
//       line[start, cursor)) and the kind; the caller reads candidates
//       with pipe_get (REC_LINE, each starting with the word) until end
//       of stream or as many as it wants, then calls sh_completion_end
//   sh_completion_end(c)    closes the read end (stopping the query) and
//       joins the task
//   sh_complete_word(line, len, cur, start_out) -> 0 command | 1 argument
//       the word is line[*start_out, cur)
//   sh_complete_start(kind, word, n, jobs, task_out) -> pipe | null
//       starts the query task (*task_out, joined by the caller after it
//       closed its read end); jobs: bit k - 1 set for job number k
// Costs: word scan O(cur); command query O(commands); job query
// O(SH_JOBS_MAX); object query O((matches + 16) log objects) for a word
// with hex digits, O(objects log objects) for "", "0" or "0x", nothing
// for any other word; each candidate O(1) to send.
module {
  llvm.mlir.global external constant @sh_cmd_table() : !llvm.array<0 x struct<(ptr, i64, ptr, ptr)>>
  llvm.mlir.global external constant @sh_cmd_order() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_cmd_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_next(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_session_jobs(!llvm.ptr, !llvm.ptr, i64) -> i64

  func.func private @blank(%b: i8) -> i1 {
    %sp = arith.constant 32 : i8
    %tab = arith.constant 9 : i8
    %a = arith.cmpi eq, %b, %sp : i8
    %t = arith.cmpi eq, %b, %tab : i8
    %r = arith.ori %a, %t : i1
    return %r : i1
  }

  func.func private @byte(%p: !llvm.ptr, %i: i64) -> i8 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    return %b : i8
  }

  func.func @sh_complete_word(%line: !llvm.ptr, %len: i64, %cur: i64, %start_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %bar = arith.constant 124 : i8
    %t = arith.constant true
    // Back over the word: up to a blank or `|`.
    %start = scf.while (%i = %cur) : (i64) -> i64 {
      %more = arith.cmpi ugt, %i, %c0 : i64
      %go = scf.if %more -> (i1) {
        %im1 = arith.subi %i, %c1 : i64
        %b = func.call @byte(%line, %im1) : (!llvm.ptr, i64) -> i8
        %bl = func.call @blank(%b) : (i8) -> i1
        %isbar = arith.cmpi eq, %b, %bar : i8
        %stop = arith.ori %bl, %isbar : i1
        %g = arith.xori %stop, %t : i1
        scf.yield %g : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %i3 = arith.subi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    llvm.store %start, %start_out : i64, !llvm.ptr
    // Back over blanks: the line start or a `|` means command position.
    %before = scf.while (%i = %start) : (i64) -> i64 {
      %more = arith.cmpi ugt, %i, %c0 : i64
      %go = scf.if %more -> (i1) {
        %im1 = arith.subi %i, %c1 : i64
        %b = func.call @byte(%line, %im1) : (!llvm.ptr, i64) -> i8
        %bl = func.call @blank(%b) : (i8) -> i1
        scf.yield %bl : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i2: i64):
      %i3 = arith.subi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    %atstart = arith.cmpi eq, %before, %c0 : i64
    %cmd = scf.if %atstart -> (i1) {
      scf.yield %t : i1
    } else {
      %bm1 = arith.subi %before, %c1 : i64
      %b = func.call @byte(%line, %bm1) : (!llvm.ptr, i64) -> i8
      %isbar = arith.cmpi eq, %b, %bar : i8
      scf.yield %isbar : i1
    }
    %kind = arith.select %cmd, %c0, %c1 : i64
    return %kind : i64
  }

  // Sends cand[0, n) when it starts with word[0, m); false once the reader
  // is gone.
  func.func private @offer(%out: !llvm.ptr, %cand: !llvm.ptr, %n: i64, %word: !llvm.ptr, %m: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %t = arith.constant true
    %tline = layout.constant @REC_LINE
    %long = arith.cmpi uge, %n, %m : i64
    %r = scf.if %long -> (i1) {
      %c = llvm.call @memcmp(%cand, %word, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %match = arith.cmpi eq, %c, %z32 : i32
      %r2 = scf.if %match -> (i1) {
        %w = llvm.call @pipe_put(%out, %tline, %cand, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %w, %c0 : i64
        scf.yield %ok : i1
      } else {
        scf.yield %t : i1
      }
      scf.yield %r2 : i1
    } else {
      scf.yield %t : i1
    }
    return %r : i1
  }

  // Offers "0x<id>" for every live object id in [lo, hi] (ascending, an
  // obj_next walk); false once the reader is gone.
  func.func private @offer_range(%out: !llvm.ptr, %st: !llvm.ptr, %lo: i64, %hi: i64, %word: !llvm.ptr, %m: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %cmax = arith.constant -1 : i64
    %t = arith.constant true
    %f = arith.constant false
    %zero = arith.constant 48 : i8
    %xx = arith.constant 120 : i8
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %text = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    llvm.store %zero, %text : i8, !llvm.ptr
    %t1 = llvm.getelementptr %text[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %xx, %t1 : i8, !llvm.ptr
    %t2 = llvm.getelementptr %text[2] : (!llvm.ptr) -> !llvm.ptr, i8
    // (next id to look up, reader still there, more ids possible)
    %r:3 = scf.while (%from = %lo, %live = %t, %more = %t) : (i64, i1, i1) -> (i64, i1, i1) {
      %go = arith.andi %live, %more : i1
      scf.condition(%go) %from, %live, %more : i64, i1, i1
    } do {
    ^bb0(%fr: i64, %lv: i1, %mo: i1):
      %e = llvm.call @obj_next(%st, %fr, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %id = llvm.load %idp : !llvm.ptr -> i64
      %found = arith.cmpi eq, %e, %c0 : i64
      %inr = arith.cmpi ule, %id, %hi : i64
      %take = arith.andi %found, %inr : i1
      %o:2 = scf.if %take -> (i1, i1) {
        %h = llvm.call @fmt_u64(%t2, %c24, %id, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
        %n = arith.addi %h, %c2 : i64
        %ok = func.call @offer(%out, %text, %n, %word, %m) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %last = arith.cmpi eq, %id, %cmax : i64
        %nl = arith.xori %last, %t : i1
        scf.yield %ok, %nl : i1, i1
      } else {
        scf.yield %t, %f : i1, i1
      }
      %next = arith.addi %id, %c1 : i64
      scf.yield %next, %o#0, %o#1 : i64, i1, i1
    }
    return %r#1 : i1
  }

  // Object ids completing word[0, m): every candidate is "0x" and the
  // id's lower-case hex digits.  A word that is a prefix of "0x" matches
  // every object; "0x" and digits P (L of them) match the ids whose hex
  // starts with P, i.e. the ranges [P * 16^k, (P + 1) * 16^k) for k = 0
  // .. 16 - L (only k = 0 when P has a leading zero), visited in
  // ascending order with obj_next: O(matches + ranges) lookups instead of
  // a walk over every object.  Anything else matches nothing.
  func.func private @offer_ids(%out: !llvm.ptr, %st: !llvm.ptr, %word: !llvm.ptr, %m: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %cmax = arith.constant -1 : i64
    %t = arith.constant true
    %d0 = arith.constant 48 : i8
    %d9 = arith.constant 57 : i8
    %la = arith.constant 97 : i8
    %lf = arith.constant 102 : i8
    %xx = arith.constant 120 : i8
    // The "0x" part: as much of it as the word has.
    %b0 = func.call @byte(%word, %c0) : (!llvm.ptr, i64) -> i8
    %has0 = arith.cmpi uge, %m, %c1 : i64
    %is0 = arith.cmpi eq, %b0, %d0 : i8
    %first0 = arith.andi %has0, %is0 : i1
    %none0 = arith.xori %has0, %t : i1
    %p0 = arith.ori %none0, %first0 : i1
    %has1 = arith.cmpi uge, %m, %c2 : i64
    %b1 = scf.if %has1 -> (i8) {
      %v = func.call @byte(%word, %c1) : (!llvm.ptr, i64) -> i8
      scf.yield %v : i8
    } else {
      scf.yield %xx : i8
    }
    %isx = arith.cmpi eq, %b1, %xx : i8
    %prefix = arith.andi %p0, %isx : i1
    %digits = arith.cmpi ugt, %m, %c2 : i64
    %short = arith.cmpi ule, %m, %c18 : i64
    %all = arith.xori %digits, %t : i1
    cf.cond_br %prefix, ^which, ^ret
  ^which:
    cf.cond_br %all, ^every, ^hex
  ^every:
    %x = func.call @offer_range(%out, %st, %c0, %cmax, %word, %m) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
    cf.br ^ret
  ^hex:
    cf.cond_br %short, ^parse, ^ret
  ^parse:
    // (value, all digits valid)
    %pv:2 = scf.for %i = %c2 to %m step %c1 iter_args(%v = %c0, %okd = %t) -> (i64, i1) : i64 {
      %b = func.call @byte(%word, %i) : (!llvm.ptr, i64) -> i8
      %ge0 = arith.cmpi uge, %b, %d0 : i8
      %le9 = arith.cmpi ule, %b, %d9 : i8
      %isd = arith.andi %ge0, %le9 : i1
      %gea = arith.cmpi uge, %b, %la : i8
      %lef = arith.cmpi ule, %b, %lf : i8
      %isl = arith.andi %gea, %lef : i1
      %bw = arith.extui %b : i8 to i64
      %d48 = arith.constant 48 : i64
      %d87 = arith.constant 87 : i64
      %dv0 = arith.subi %bw, %d48 : i64
      %dv1 = arith.subi %bw, %d87 : i64
      %dv = arith.select %isd, %dv0, %dv1 : i64
      %valid = arith.ori %isd, %isl : i1
      %sh = arith.shli %v, %c4 : i64
      %nv = arith.ori %sh, %dv : i64
      %ok2 = arith.andi %okd, %valid : i1
      scf.yield %nv, %ok2 : i64, i1
    }
    cf.cond_br %pv#1, ^ranges, ^ret
  ^ranges:
    %l = arith.subi %m, %c2 : i64
    %b2 = func.call @byte(%word, %c2) : (!llvm.ptr, i64) -> i8
    %lead0 = arith.cmpi eq, %b2, %d0 : i8
    %kall = arith.subi %c16, %l : i64
    %kmax = arith.select %lead0, %c0, %kall : i64
    %kend = arith.addi %kmax, %c1 : i64
    %y:2 = scf.while (%k = %c0, %live = %t) : (i64, i1) -> (i64, i1) {
      %more = arith.cmpi ult, %k, %kend : i64
      %go = arith.andi %more, %live : i1
      scf.condition(%go) %k, %live : i64, i1
    } do {
    ^bb0(%k2: i64, %lv: i1):
      %bits = arith.muli %k2, %c4 : i64
      %lo = arith.shli %pv#0, %bits : i64
      %span = arith.shli %c1, %bits : i64
      %spm1 = arith.subi %span, %c1 : i64
      %hi = arith.addi %lo, %spm1 : i64
      %ok = func.call @offer_range(%out, %st, %lo, %hi, %word, %m) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %k3, %ok : i64, i1
    }
    cf.br ^ret
  ^ret:
    return
  }

  func.func private @query(%req: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kind = layout.load %req, @sh_complete_req::@kind : !llvm.ptr -> i64
    %word = layout.load %req, @sh_complete_req::@word : !llvm.ptr -> !llvm.ptr
    %m = layout.load %req, @sh_complete_req::@len : !llvm.ptr -> i64
    %out = layout.load %req, @sh_complete_req::@out : !llvm.ptr -> !llvm.ptr
    %kcmd = layout.constant @SH_COMPLETE_COMMAND
    %kjob = layout.constant @SH_COMPLETE_JOB
    %iscmd = arith.cmpi eq, %kind, %kcmd : i64
    %isjob = arith.cmpi eq, %kind, %kjob : i64
    cf.cond_br %isjob, ^jobs, ^other
  ^jobs:
    // "%<n>" for every job number in the mask, ascending.
    %c4 = arith.constant 4 : i64
    %mask = layout.load %req, @sh_complete_req::@jobs : !llvm.ptr -> i64
    %max = layout.constant @SH_JOBS_MAX
    %jt = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %pct = arith.constant 37 : i8
    llvm.store %pct, %jt : i8, !llvm.ptr
    %jd = llvm.getelementptr %jt[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %c10 = arith.constant 10 : i64
    %jx = scf.while (%k = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %k, %max : i64
      %go = scf.if %more -> (i1) {
        %bit = arith.shrui %mask, %k : i64
        %b1 = arith.andi %bit, %c1 : i64
        %set = arith.cmpi ne, %b1, %c0 : i64
        %ok = scf.if %set -> (i1) {
          %num = arith.addi %k, %c1 : i64
          %dl = llvm.call @fmt_u64(%jd, %c16, %num, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
          %tl = arith.addi %dl, %c1 : i64
          %v = func.call @offer(%out, %jt, %tl, %word, %m) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
          scf.yield %v : i1
        } else {
          %t = arith.constant true
          scf.yield %t : i1
        }
        scf.yield %ok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k2: i64):
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %k3 : i64
    }
    cf.br ^end
  ^other:
    scf.if %iscmd {
      %nkg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
      %nk = llvm.load %nkg : !llvm.ptr -> i64
      %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
      // commands.txt order; the table itself is in perfect hash order.
      %ord = llvm.mlir.addressof @sh_cmd_order : !llvm.ptr
      %x = scf.while (%j = %c0) : (i64) -> i64 {
        %more = arith.cmpi ult, %j, %nk : i64
        %go = scf.if %more -> (i1) {
          %op = llvm.getelementptr %ord[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %o8 = llvm.load %op : !llvm.ptr -> i8
          %i = arith.extui %o8 : i8 to i64
          %np = llvm.getelementptr %tbl[%i, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
          %lp = llvm.getelementptr %tbl[%i, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
          %name = llvm.load %np : !llvm.ptr -> !llvm.ptr
          %len = llvm.load %lp : !llvm.ptr -> i64
          %ok = func.call @offer(%out, %name, %len, %word, %m) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i1
          scf.yield %ok : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%go) %j : i64
      } do {
      ^bb0(%j2: i64):
        %j3 = arith.addi %j2, %c1 : i64
        scf.yield %j3 : i64
      }
    } else {
      %st = llvm.call @store_default() : () -> !llvm.ptr
      %have = llvm.icmp "ne" %st, %null : !llvm.ptr
      scf.if %have {
        func.call @offer_ids(%out, %st, %word, %m) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    cf.br ^end
  ^end:
    llvm.call @pipe_close_write(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%word) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @sh_complete_start(%kind: i64, %word: !llvm.ptr, %n: i64, %jobs: i64, %task_out: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c1024 = arith.constant 1024 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %null, %task_out : !llvm.ptr, !llvm.ptr
    %out = llvm.call @pipe_create(%c1024) : (i64) -> !llvm.ptr
    %rsz = layout.size @sh_complete_req
    %req = llvm.call @alloc(%rsz) : (i64) -> !llvm.ptr
    %cap = arith.maxui %n, %c1 : i64
    %copy = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %o1 = llvm.icmp "ne" %out, %null : !llvm.ptr
    %o2 = llvm.icmp "ne" %req, %null : !llvm.ptr
    %o3 = llvm.icmp "ne" %copy, %null : !llvm.ptr
    %o12 = arith.andi %o1, %o2 : i1
    %ok = arith.andi %o12, %o3 : i1
    cf.cond_br %ok, ^fill, ^fail
  ^fill:
    %x = llvm.call @memcpy(%copy, %word, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %kind, %req, @sh_complete_req::@kind : i64, !llvm.ptr
    layout.store %copy, %req, @sh_complete_req::@word : !llvm.ptr, !llvm.ptr
    layout.store %n, %req, @sh_complete_req::@len : i64, !llvm.ptr
    layout.store %out, %req, @sh_complete_req::@out : !llvm.ptr, !llvm.ptr
    layout.store %jobs, %req, @sh_complete_req::@jobs : i64, !llvm.ptr
    %t = work.spawn @query(%req) interactive
    llvm.store %t, %task_out : !llvm.ptr, !llvm.ptr
    %spawned = llvm.icmp "ne" %t, %null : !llvm.ptr
    cf.cond_br %spawned, ^ret(%out : !llvm.ptr), ^nospawn
  ^nospawn:
    llvm.call @pipe_close_write(%out) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_read(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%copy) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^fail:
    scf.if %o1 {
      llvm.call @pipe_close_write(%out) : (!llvm.ptr) -> ()
      llvm.call @pipe_close_read(%out) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%copy) : (!llvm.ptr) -> ()
    llvm.call @free(%req) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // Bit k - 1 set for each job number k of the session.
  func.func private @job_mask(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @SH_JOBS_MAX
    %isz = layout.size @sh_job_info
    %bytes = arith.muli %isz, %max : i64
    %info = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %n = llvm.call @sh_session_jobs(%s, %info, %max) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %mask = scf.for %i = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %off = arith.muli %i, %isz : i64
      %rec = llvm.getelementptr %info[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %num = layout.load %rec, @sh_job_info::@num : !llvm.ptr -> i64
      %k = arith.subi %num, %c1 : i64
      %bit = arith.shli %c1, %k : i64
      %m2 = arith.ori %m, %bit : i64
      scf.yield %m2 : i64
    }
    return %mask : i64
  }

  func.func @sh_session_complete(%s: !llvm.ptr, %line: !llvm.ptr, %len: i64, %cur: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %pct = arith.constant 37 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %karg = layout.constant @SH_COMPLETE_OBJECT
    %kjob = layout.constant @SH_COMPLETE_JOB
    %sp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %k0 = func.call @sh_complete_word(%line, %len, %cur, %sp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %start = llvm.load %sp : !llvm.ptr -> i64
    %wl = arith.subi %cur, %start : i64
    %w = llvm.getelementptr %line[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %isarg = arith.cmpi eq, %k0, %karg : i64
    %some = arith.cmpi ugt, %wl, %c0 : i64
    %cand = arith.andi %isarg, %some : i1
    %isjob = scf.if %cand -> (i1) {
      %b = llvm.load %w : !llvm.ptr -> i8
      %p = arith.cmpi eq, %b, %pct : i8
      scf.yield %p : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %kind = arith.select %isjob, %kjob, %k0 : i64
    %mask = scf.if %isjob -> (i64) {
      %m = func.call @job_mask(%s) : (!llvm.ptr) -> i64
      scf.yield %m : i64
    } else {
      scf.yield %c0 : i64
    }
    %pipe = func.call @sh_complete_start(%kind, %w, %wl, %mask, %tp) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
    %nopipe = llvm.icmp "eq" %pipe, %null : !llvm.ptr
    cf.cond_br %nopipe, ^ret(%enomem : i64), ^fill
  ^fill:
    %task = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    layout.store %pipe, %c, @sh_completion::@pipe : !llvm.ptr, !llvm.ptr
    layout.store %task, %c, @sh_completion::@task : !llvm.ptr, !llvm.ptr
    layout.store %start, %c, @sh_completion::@start : i64, !llvm.ptr
    layout.store %kind, %c, @sh_completion::@kind : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @sh_completion_end(%c: !llvm.ptr) {
    %p = layout.load %c, @sh_completion::@pipe : !llvm.ptr -> !llvm.ptr
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %t = layout.load %c, @sh_completion::@task : !llvm.ptr -> !llvm.ptr
    %j = work.join %t
    return
  }
}
