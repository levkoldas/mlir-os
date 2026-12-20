// Text filters for shell pipelines, written as synchronous record
// transforms (apps/shell.mlir sh_xf): adjacent ones in a pipeline run fused
// in one task, each record passed by a direct call.  They read the stage's
// records as text lines (sh_lines: REC_TEXT pieces joined to their line,
// integers and object references as their text, object spans as the lines
// of the object's bytes) and keep the record type where they pass a record
// on unchanged.
//   grep <pattern>   records whose text line contains pattern (Two-Way
//                    substring search, lib/text/twoway.mlir); a matching
//                    integer or object record passes on as itself; status
//                    0 if a line matched
//   grep -E <regex>  ... whose line matches the RE2-syntax regular
//                    expression (lib/text/regex.mlir: lazy DFA, linear
//                    time); a bad expression fails with EINVAL or E2BIG
//   grep -F <string>...  ... whose line contains any of the strings
//                    (lib/text/ahocorasick.mlir); an empty string fails
//                    with EINVAL
//   head [n]         the first n records (default 10; a span counts its
//                    lines), then no more input (the writer gets -EPIPE)
//   wc [-l]          "lines words bytes" of the text (words: maximal runs
//                    of non-blank bytes; blanks are space, \t, \n, \v, \f,
//                    \r); with -l only the line count, as an integer record
// Lines are kept whole however long they are (sh_lines assembles them).
// On an object span grep and wc work on 1 MiB windows of the object and
// handle runs of complete lines in parallel (see "object spans in
// parallel" below); the output is the line-by-line result.
// Each is O(input) (grep: O(line + pattern) per line; -E O(line) once the
// DFA states it needs are built; -F O(line) after an O(total string
// length * byte classes) automaton build).
module {
  // Usage lines generated from guest/apps/commands.txt by `r0-gen mph` (commands with a synopsis).
  llvm.mlir.global external constant @sh_usage_grep() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_head() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_wc() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_name("grep\00")
  llvm.mlir.global internal constant @s_wc("wc\00")
  llvm.mlir.global internal constant @s_l("-l\00")
  llvm.mlir.global internal constant @s_E("-E\00")
  llvm.mlir.global internal constant @s_F("-F\00")

  llvm.func @mem_find_byte(!llvm.ptr, i64, i64, i8) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_emit(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sh_emit_int(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_xf(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_xf_state(!llvm.ptr) -> !llvm.ptr
  llvm.func @sh_lines(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_lines_end(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @twoway_search(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @re_compile(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @re_match(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @re_free(!llvm.ptr)
  llvm.func @ac_build(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @ac_next(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ac_free(!llvm.ptr)
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64

  // Transform state, one heap block per stage: 10 words.
  func.func private @get(%s: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @set(%s: !llvm.ptr, %i: i64, %v: i64) {
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    return
  }
  func.func private @state() -> !llvm.ptr {
    %c80 = arith.constant 80 : i64
    %p = llvm.call @alloc_zeroed(%c80) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @nomem(%ctx: !llvm.ptr, %name: !llvm.ptr) -> i64 {
    %enomem = arith.constant -12 : i64
    %v = llvm.call @sh_fail(%ctx, %name, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %v : i64
  }

  //===-- object spans in parallel ---------------------------------------------===//
  //
  // grep and wc read a REC_SPAN record's bytes themselves, in windows of
  // 1 MiB, instead of line by line through sh_lines: the span's first line
  // (joined to any text pending from earlier records) and its last line go
  // through the transform's line function as sh_lines would pass them,
  // and every run of complete lines between them is a region handled in
  // parallel: grep matches 256 KiB chunks cut at newlines in parallel and
  // emits each chunk's matching lines serially in order; wc sums lines and
  // words as reductions (a word starts at a non-blank byte after a blank
  // one or the region start).  Streamed records keep the sh_lines path.

  // First '\n' in p[from, n), or n. (vectorised, lib/text/swarscan.mlir)
  func.func private @find_nl(%p: !llvm.ptr, %from: i64, %n: i64) -> i64 {
    %nl = arith.constant 10 : i8
    %r = llvm.call @mem_find_byte(%p, %from, %n, %nl) : (!llvm.ptr, i64, i64, i8) -> i64
    return %r : i64
  }

  // Last '\n' in p[from, n), or n.
  func.func private @find_last_nl(%p: !llvm.ptr, %from: i64, %n: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %r = scf.while (%i = %n) : (i64) -> i64 {
      %more = arith.cmpi ugt, %i, %from : i64
      %go = scf.if %more -> (i1) {
        %im1 = arith.subi %i, %c1 : i64
        %bp = llvm.getelementptr %p[%im1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %ne = arith.cmpi ne, %b, %nl : i8
        scf.yield %ne : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.subi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %found = arith.cmpi ugt, %r, %from : i64
    %rm1 = arith.subi %r, %c1 : i64
    %v = arith.select %found, %rm1, %n : i64
    return %v : i64
  }

  // Carry buffer {ptr, length, capacity} (3 words): append p[0, n).
  // 0 or -ENOMEM.
  func.func private @carry_add(%cy: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bufv = func.call @get(%cy, %c0) : (!llvm.ptr, i64) -> i64
    %buf = llvm.inttoptr %bufv : i64 to !llvm.ptr
    %len = func.call @get(%cy, %c1) : (!llvm.ptr, i64) -> i64
    %cap = func.call @get(%cy, %c2) : (!llvm.ptr, i64) -> i64
    %need = arith.addi %len, %n : i64
    %grow = arith.cmpi ugt, %need, %cap : i64
    %r = scf.if %grow -> (i64) {
      %d = arith.muli %need, %c2 : i64
      %ncap = arith.maxui %d, %c4096 : i64
      %nb = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
      %bad = llvm.icmp "eq" %nb, %null : !llvm.ptr
      %rr = scf.if %bad -> (i64) {
        scf.yield %enomem : i64
      } else {
        "llvm.intr.memcpy"(%nb, %buf, %len) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %nv = llvm.ptrtoint %nb : !llvm.ptr to i64
        func.call @set(%cy, %c0, %nv) : (!llvm.ptr, i64, i64) -> ()
        func.call @set(%cy, %c2, %ncap) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %c0 : i64
    }
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %bv2 = func.call @get(%cy, %c0) : (!llvm.ptr, i64) -> i64
      %b2 = llvm.inttoptr %bv2 : i64 to !llvm.ptr
      %dst = llvm.getelementptr %b2[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%dst, %p, %n) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @set(%cy, %c1, %need) : (!llvm.ptr, i64, i64) -> ()
    }
    return %r : i64
  }

  // The lines of span {id, off, len}: first and last lines through
  // line(s, ctx, p, n, 0), the complete lines between them through
  // region(s, ctx, p, n) (n bytes ending with '\n').  0 or the first
  // nonzero status.
  func.func private @span_par(%ctx: !llvm.ptr, %data: !llvm.ptr, %line: !llvm.ptr, %region: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %win = arith.constant 1048576 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %tline = layout.constant @REC_LINE
    %ttext = layout.constant @REC_TEXT
    %id = llvm.load %data : !llvm.ptr -> i64
    %op = llvm.getelementptr %data[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %off = llvm.load %op : !llvm.ptr -> i64
    %lp = llvm.getelementptr %data[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %len = llvm.load %lp : !llvm.ptr -> i64
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^ret(%enodev : i64), ^buf
  ^buf:
    %wb = llvm.call @alloc(%win) : (i64) -> !llvm.ptr
    %nowb = llvm.icmp "eq" %wb, %null : !llvm.ptr
    %cy = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    func.call @set(%cy, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%cy, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%cy, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()
    cf.cond_br %nowb, ^ret(%enomem : i64), ^read(%c0, %c0, %c0 : i64, i64, i64)
  ^read(%done: i64, %head: i64, %err: i64):
    %left = arith.subi %len, %done : i64
    %more = arith.cmpi ugt, %left, %c0 : i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %go = arith.andi %more, %ok : i1
    cf.cond_br %go, ^chunk, ^tail(%head, %err : i64, i64)
  ^chunk:
    %k = arith.minui %left, %win : i64
    %at = arith.addi %off, %done : i64
    %got = llvm.call @obj_read(%st, %id, %at, %wb, %k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %some = arith.cmpi sgt, %got, %c0 : i64
    %neg = arith.cmpi slt, %got, %c0 : i64
    %e2 = arith.select %neg, %got, %c0 : i64
    %d2 = arith.addi %done, %got : i64
    cf.cond_br %some, ^headline, ^tail(%head, %e2 : i64, i64)
  ^headline:
    %hd = arith.cmpi ne, %head, %c0 : i64
    cf.cond_br %hd, ^body(%c0 : i64), ^findhead
  ^findhead:
    %i = func.call @find_nl(%wb, %c0, %got) : (!llvm.ptr, i64, i64) -> i64
    %hf = arith.cmpi ult, %i, %got : i64
    cf.cond_br %hf, ^headdone, ^headtext
  ^headtext:
    %rt = llvm.call @sh_lines(%ctx, %ttext, %wb, %got, %line, %s) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^read(%d2, %c0, %rt : i64, i64, i64)
  ^headdone:
    %rl = llvm.call @sh_lines(%ctx, %tline, %wb, %i, %line, %s) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %rlok = arith.cmpi eq, %rl, %c0 : i64
    cf.cond_br %rlok, ^body(%i1 : i64), ^read(%d2, %c1, %rl : i64, i64, i64)
  ^body(%p: i64):
    %j = func.call @find_last_nl(%wb, %p, %got) : (!llvm.ptr, i64, i64) -> i64
    %has = arith.cmpi ult, %j, %got : i64
    %sp = llvm.getelementptr %wb[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.cond_br %has, ^lines, ^nolines
  ^nolines:
    %rest0 = arith.subi %got, %p : i64
    %ra = func.call @carry_add(%cy, %sp, %rest0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^read(%d2, %c1, %ra : i64, i64, i64)
  ^lines:
    // Complete lines: the carry and wb[p, j], or wb[p, j] alone.
    %j1 = arith.addi %j, %c1 : i64
    %rn = arith.subi %j1, %p : i64
    %clen = func.call @get(%cy, %c1) : (!llvm.ptr, i64) -> i64
    %hascy = arith.cmpi ne, %clen, %c0 : i64
    %reg:3 = scf.if %hascy -> (!llvm.ptr, i64, i64) {
      %r = func.call @carry_add(%cy, %sp, %rn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %bv = func.call @get(%cy, %c0) : (!llvm.ptr, i64) -> i64
      %b = llvm.inttoptr %bv : i64 to !llvm.ptr
      %n = func.call @get(%cy, %c1) : (!llvm.ptr, i64) -> i64
      scf.yield %b, %n, %r : !llvm.ptr, i64, i64
    } else {
      scf.yield %sp, %rn, %c0 : !llvm.ptr, i64, i64
    }
    %cok = arith.cmpi eq, %reg#2, %c0 : i64
    %rr = scf.if %cok -> (i64) {
      %v = llvm.call %region(%s, %ctx, %reg#0, %reg#1) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %reg#2 : i64
    }
    // The rest after the last newline is the new carry.
    func.call @set(%cy, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
    %tp = llvm.getelementptr %wb[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tn = arith.subi %got, %j1 : i64
    %rc = func.call @carry_add(%cy, %tp, %tn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rok = arith.cmpi eq, %rr, %c0 : i64
    %rf = arith.select %rok, %rc, %rr : i64
    cf.br ^read(%d2, %c1, %rf : i64, i64, i64)
  ^tail(%th: i64, %te: i64):
    llvm.call @free(%wb) : (!llvm.ptr) -> ()
    %tok = arith.cmpi eq, %te, %c0 : i64
    %hd2 = arith.cmpi ne, %th, %c0 : i64
    // The span's last line ends it even without a newline: the carry, or
    // (no newline at all) the pending text line.
    %cbv = func.call @get(%cy, %c0) : (!llvm.ptr, i64) -> i64
    %cb = llvm.inttoptr %cbv : i64 to !llvm.ptr
    %cl = func.call @get(%cy, %c1) : (!llvm.ptr, i64) -> i64
    %pending = layout.load %ctx, @shell_ctx::@llen : !llvm.ptr -> i64
    %lb = layout.load %ctx, @shell_ctx::@lbuf : !llvm.ptr -> !llvm.ptr
    %lastp = arith.select %hd2, %cb, %lb : !llvm.ptr
    %lastn = arith.select %hd2, %cl, %pending : i64
    %hasl = arith.cmpi ne, %lastn, %c0 : i64
    %last = arith.andi %tok, %hasl : i1
    %res = scf.if %last -> (i64) {
      %nh = arith.cmpi eq, %th, %c0 : i64
      scf.if %nh {
        layout.store %c0, %ctx, @shell_ctx::@llen : i64, !llvm.ptr
      }
      %v = llvm.call %line(%s, %ctx, %lastp, %lastn, %c0) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %te : i64
    }
    llvm.call @free(%cb) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

  // Region of grep: matching lines of buf[0, n) (complete lines) emitted
  // in order.  Chunk k of about 256 KiB runs from just after the first
  // newline at or past k * 256 Ki - 1 (0 for chunk 0) to the same point of
  // chunk k + 1; it collects its matches as (offset, length) pairs into its
  // own growing list, with its own compiled regex past chunk 0 (a regex's
  // DFA cache serves one search at a time).  0 or -ENOMEM.
  func.func private @grep_chunk(%s: !llvm.ptr, %buf: !llvm.ptr, %n: i64, %k: i64, %lists: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %chunk = arith.constant 262144 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %first = arith.cmpi eq, %k, %c0 : i64
    %b0 = arith.muli %k, %chunk : i64
    %b0m1 = arith.subi %b0, %c1 : i64
    %b0c = arith.select %first, %c0, %b0m1 : i64
    %nl0 = func.call @find_nl(%buf, %b0c, %n) : (!llvm.ptr, i64, i64) -> i64
    %s0a = arith.addi %nl0, %c1 : i64
    %s0b = arith.minui %s0a, %n : i64
    %start = arith.select %first, %c0, %s0b : i64
    %k1 = arith.addi %k, %c1 : i64
    %b1 = arith.muli %k1, %chunk : i64
    %b1m1 = arith.subi %b1, %c1 : i64
    %inr = arith.cmpi ult, %b1m1, %n : i64
    %b1c = arith.select %inr, %b1m1, %n : i64
    %nl1 = func.call @find_nl(%buf, %b1c, %n) : (!llvm.ptr, i64, i64) -> i64
    %e0 = arith.addi %nl1, %c1 : i64
    %end = arith.minui %e0, %n : i64
    %mode = func.call @get(%s, %c6) : (!llvm.ptr, i64) -> i64
    %isre = arith.cmpi eq, %mode, %c1 : i64
    %notfirst = arith.cmpi ne, %k, %c0 : i64
    %own = arith.andi %isre, %notfirst : i1
    %mv = func.call @get(%s, %c7) : (!llvm.ptr, i64) -> i64
    %shared = llvm.inttoptr %mv : i64 to !llvm.ptr
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %mx = scf.if %own -> (!llvm.ptr) {
      %pv = func.call @get(%s, %c8) : (!llvm.ptr, i64) -> i64
      %pat = llvm.inttoptr %pv : i64 to !llvm.ptr
      %pl = func.call @get(%s, %c9) : (!llvm.ptr, i64) -> i64
      %re = llvm.call @re_compile(%pat, %pl, %errp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      scf.yield %re : !llvm.ptr
    } else {
      scf.yield %shared : !llvm.ptr
    }
    %nomx = llvm.icmp "eq" %mx, %null : !llvm.ptr
    %mfail = arith.andi %own, %nomx : i1
    %list0 = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %nol = llvm.icmp "eq" %list0, %null : !llvm.ptr
    %bad = arith.ori %mfail, %nol : i1
    cf.cond_br %bad, ^fail, ^scan
  ^fail:
    llvm.call @free(%list0) : (!llvm.ptr) -> ()
    scf.if %own {
      llvm.call @re_free(%mx) : (!llvm.ptr) -> ()
    }
    return %enomem : i64
  ^scan:
    // (line start, list, list capacity in pairs, matches, status)
    %w:5 = scf.while (%p = %start, %l = %list0, %cap = %c64, %cnt = %c0, %st = %c0) : (i64, !llvm.ptr, i64, i64, i64) -> (i64, !llvm.ptr, i64, i64, i64) {
      %in = arith.cmpi ult, %p, %end : i64
      %ok = arith.cmpi eq, %st, %c0 : i64
      %go = arith.andi %in, %ok : i1
      scf.condition(%go) %p, %l, %cap, %cnt, %st : i64, !llvm.ptr, i64, i64, i64
    } do {
    ^bb0(%p: i64, %l: !llvm.ptr, %cap: i64, %cnt: i64, %st: i64):
      %nl = func.call @find_nl(%buf, %p, %end) : (!llvm.ptr, i64, i64) -> i64
      %ln = arith.subi %nl, %p : i64
      %lp = llvm.getelementptr %buf[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hit = func.call @grep_hit(%s, %mx, %lp, %ln) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
      %r:4 = scf.if %hit -> (!llvm.ptr, i64, i64, i64) {
        %full = arith.cmpi eq, %cnt, %cap : i64
        %g:3 = scf.if %full -> (!llvm.ptr, i64, i64) {
          %ncap = arith.muli %cap, %c2 : i64
          %nb = arith.muli %ncap, %c16 : i64
          %nl2 = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
          %bad2 = llvm.icmp "eq" %nl2, %null : !llvm.ptr
          %gg:3 = scf.if %bad2 -> (!llvm.ptr, i64, i64) {
            scf.yield %l, %cap, %enomem : !llvm.ptr, i64, i64
          } else {
            %ob = arith.muli %cap, %c16 : i64
            "llvm.intr.memcpy"(%nl2, %l, %ob) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
            llvm.call @free(%l) : (!llvm.ptr) -> ()
            scf.yield %nl2, %ncap, %c0 : !llvm.ptr, i64, i64
          }
          scf.yield %gg#0, %gg#1, %gg#2 : !llvm.ptr, i64, i64
        } else {
          scf.yield %l, %cap, %c0 : !llvm.ptr, i64, i64
        }
        %gok = arith.cmpi eq, %g#2, %c0 : i64
        %cnt1 = scf.if %gok -> (i64) {
          %i2 = arith.muli %cnt, %c2 : i64
          func.call @set(%g#0, %i2, %p) : (!llvm.ptr, i64, i64) -> ()
          %i3 = arith.addi %i2, %c1 : i64
          func.call @set(%g#0, %i3, %ln) : (!llvm.ptr, i64, i64) -> ()
          %c1n = arith.addi %cnt, %c1 : i64
          scf.yield %c1n : i64
        } else {
          scf.yield %cnt : i64
        }
        scf.yield %g#0, %g#1, %cnt1, %g#2 : !llvm.ptr, i64, i64, i64
      } else {
        scf.yield %l, %cap, %cnt, %c0 : !llvm.ptr, i64, i64, i64
      }
      %p1 = arith.addi %nl, %c1 : i64
      scf.yield %p1, %r#0, %r#1, %r#2, %r#3 : i64, !llvm.ptr, i64, i64, i64
    }
    scf.if %own {
      llvm.call @re_free(%mx) : (!llvm.ptr) -> ()
    }
    %k2 = arith.muli %k, %c2 : i64
    %lv = llvm.ptrtoint %w#1 : !llvm.ptr to i64
    func.call @set(%lists, %k2, %lv) : (!llvm.ptr, i64, i64) -> ()
    %k3 = arith.addi %k2, %c1 : i64
    func.call @set(%lists, %k3, %w#3) : (!llvm.ptr, i64, i64) -> ()
    return %w#4 : i64
  }

  func.func private @grep_region(%s: !llvm.ptr, %ctx: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %chunk = arith.constant 262144 : i64
    %chunk1 = arith.constant 262143 : i64
    %enomem = arith.constant -12 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %tline = layout.constant @REC_LINE
    %n1 = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    %lb = arith.shli %nch, %c4 : i64
    %lists = llvm.call @alloc(%lb) : (i64) -> !llvm.ptr
    %nol = llvm.icmp "eq" %lists, %null : !llvm.ptr
    cf.cond_br %nol, ^ret(%enomem : i64), ^match
  ^match:
    "llvm.intr.memset"(%lists, %z8, %lb) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %err = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %err : i64, !llvm.ptr
    work.parallel_for %c0 to %nch {
    ^bb0(%k: i64):
      %r = func.call @grep_chunk(%s, %buf, %n, %k, %lists) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      scf.if %bad {
        llvm.store %r, %err atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    %e = llvm.load %err atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    // Matches emitted in order (stopping at the first failed emit).
    %st = scf.for %k = %c0 to %nch step %c1 iter_args(%a = %e) -> (i64) : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %lv = func.call @get(%lists, %k2) : (!llvm.ptr, i64) -> i64
      %l = llvm.inttoptr %lv : i64 to !llvm.ptr
      %k3 = arith.addi %k2, %c1 : i64
      %cnt = func.call @get(%lists, %k3) : (!llvm.ptr, i64) -> i64
      %a2 = scf.for %j = %c0 to %cnt step %c1 iter_args(%b = %a) -> (i64) : i64 {
        %ok = arith.cmpi eq, %b, %c0 : i64
        %b2 = scf.if %ok -> (i64) {
          %j2 = arith.muli %j, %c2 : i64
          %off = func.call @get(%l, %j2) : (!llvm.ptr, i64) -> i64
          %j3 = arith.addi %j2, %c1 : i64
          %ln = func.call @get(%l, %j3) : (!llvm.ptr, i64) -> i64
          func.call @set(%s, %c2, %c1) : (!llvm.ptr, i64, i64) -> ()
          %lp = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.call @sh_emit(%ctx, %tline, %lp, %ln) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          scf.yield %b : i64
        }
        scf.yield %b2 : i64
      }
      llvm.call @free(%l) : (!llvm.ptr) -> ()
      scf.yield %a2 : i64
    }
    llvm.call @free(%lists) : (!llvm.ptr) -> ()
    cf.br ^ret(%st : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Blank bytes: space and \t \n \v \f \r.
  func.func private @blank(%c: i8) -> i1 {
    %sp = arith.constant 32 : i8
    %tab = arith.constant 9 : i8
    %cr = arith.constant 13 : i8
    %issp = arith.cmpi eq, %c, %sp : i8
    %ge9 = arith.cmpi uge, %c, %tab : i8
    %le13 = arith.cmpi ule, %c, %cr : i8
    %ctl = arith.andi %ge9, %le13 : i1
    %b = arith.ori %issp, %ctl : i1
    return %b : i1
  }

  // Region of wc: newlines and word starts of buf[0, n) as sums over
  // 256 KiB chunks.
  func.func private @wc_region(%s: !llvm.ptr, %ctx: !llvm.ptr, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %nlc = arith.constant 10 : i8
    %chunk = arith.constant 262144 : i64
    %chunk1 = arith.constant 262143 : i64
    %t = arith.constant true
    %n1 = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %n1, %chunk : i64
    %lines = work.parallel_reduce addi %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      %v = scf.for %i = %lo to %hi step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %isnl = arith.cmpi eq, %b, %nlc : i8
        %z = arith.extui %isnl : i1 to i64
        %a1 = arith.addi %a, %z : i64
        scf.yield %a1 : i64
      }
      work.reduce_yield %v
    }
    %words = work.parallel_reduce addi %c0 to %nch {
    ^bb0(%k: i64):
      %lo = arith.muli %k, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      %v = scf.for %i = %lo to %hi step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %bp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %bl = func.call @blank(%b) : (i8) -> i1
        %word = arith.xori %bl, %t : i1
        %at0 = arith.cmpi eq, %i, %c0 : i64
        %im1 = arith.subi %i, %c1 : i64
        %pi = arith.select %at0, %c0, %im1 : i64
        %pp = llvm.getelementptr %buf[%pi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.load %pp : !llvm.ptr -> i8
        %pbl = func.call @blank(%pb) : (i8) -> i1
        %after = arith.ori %at0, %pbl : i1
        %starts = arith.andi %word, %after : i1
        %z = arith.extui %starts : i1 to i64
        %a1 = arith.addi %a, %z : i64
        scf.yield %a1 : i64
      }
      work.reduce_yield %v
    }
    %l = func.call @get(%s, %c0) : (!llvm.ptr, i64) -> i64
    %wd = func.call @get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %b = func.call @get(%s, %c2) : (!llvm.ptr, i64) -> i64
    %l2 = arith.addi %l, %lines : i64
    %wd2 = arith.addi %wd, %words : i64
    %b2 = arith.addi %b, %n : i64
    func.call @set(%s, %c0, %l2) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%s, %c1, %wd2) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%s, %c2, %b2) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }


  //===-- grep -----------------------------------------------------------------===//
  // State: 0 pattern, 1 pattern length, 2 matched, 3 record type, 4 record
  // data, 5 record length (the record whose lines are being matched), 6
  // mode (0 substring, 1 regex, 2 fixed strings), 7 the compiled regex or
  // Aho-Corasick automaton, 8 and 9 the regex text (span chunks compile
  // their own).

  // Whether line[0, n) matches: mx is the compiled regex or automaton.
  func.func private @grep_hit(%s: !llvm.ptr, %mx: !llvm.ptr, %line: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c24 = arith.constant 24 : i64
    %c0i8 = arith.constant 0 : i8
    %pv = func.call @get(%s, %c0) : (!llvm.ptr, i64) -> i64
    %pat = llvm.inttoptr %pv : i64 to !llvm.ptr
    %m = func.call @get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %mode = func.call @get(%s, %c6) : (!llvm.ptr, i64) -> i64
    %isre = arith.cmpi eq, %mode, %c1 : i64
    %isac = arith.cmpi eq, %mode, %c2 : i64
    %hit = scf.if %isre -> (i1) {
      %x = llvm.call @re_match(%mx, %line, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %h = arith.cmpi ne, %x, %c0 : i64
      scf.yield %h : i1
    } else {
      %h2 = scf.if %isac -> (i1) {
        %cur = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
        "llvm.intr.memset"(%cur, %c0i8, %c24) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
        %x = llvm.call @ac_next(%mx, %line, %n, %cur) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %h = arith.cmpi sge, %x, %c0 : i64
        scf.yield %h : i1
      } else {
        %at = llvm.call @twoway_search(%line, %n, %pat, %m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %h = arith.cmpi sge, %at, %c0 : i64
        scf.yield %h : i1
      }
      scf.yield %h2 : i1
    }
    return %hit : i1
  }

  func.func private @grep_line(%s: !llvm.ptr, %ctx: !llvm.ptr, %line: !llvm.ptr, %n: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %tline = layout.constant @REC_LINE
    %mv = func.call @get(%s, %c7) : (!llvm.ptr, i64) -> i64
    %mx = llvm.inttoptr %mv : i64 to !llvm.ptr
    %hit = func.call @grep_hit(%s, %mx, %line, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i1
    %r = scf.if %hit -> (i64) {
      func.call @set(%s, %c2, %c1) : (!llvm.ptr, i64, i64) -> ()
      %typed = arith.cmpi eq, %kind, %c1 : i64
      %e = scf.if %typed -> (i64) {
        %t = func.call @get(%s, %c3) : (!llvm.ptr, i64) -> i64
        %dv = func.call @get(%s, %c4) : (!llvm.ptr, i64) -> i64
        %d = llvm.inttoptr %dv : i64 to !llvm.ptr
        %dn = func.call @get(%s, %c5) : (!llvm.ptr, i64) -> i64
        %v = llvm.call @sh_emit(%ctx, %t, %d, %dn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        %v = llvm.call @sh_emit(%ctx, %tline, %line, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      }
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func private @grep_step(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %s = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    func.call @set(%s, %c3, %type) : (!llvm.ptr, i64, i64) -> ()
    %dv = llvm.ptrtoint %data : !llvm.ptr to i64
    func.call @set(%s, %c4, %dv) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%s, %c5, %n) : (!llvm.ptr, i64, i64) -> ()
    %fn = work.fn_addr @grep_line
    %tspan = layout.constant @REC_SPAN
    %isspan = arith.cmpi eq, %type, %tspan : i64
    %r = scf.if %isspan -> (i64) {
      %rg = work.fn_addr @grep_region
      %v = func.call @span_par(%ctx, %data, %fn, %rg, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %v = llvm.call @sh_lines(%ctx, %type, %data, %n, %fn, %s) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @grep_end(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %s = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %fn = work.fn_addr @grep_line
    %r = llvm.call @sh_lines_end(%ctx, %fn, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %any = func.call @get(%s, %c2) : (!llvm.ptr, i64) -> i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %mode = func.call @get(%s, %c6) : (!llvm.ptr, i64) -> i64
    %mv = func.call @get(%s, %c7) : (!llvm.ptr, i64) -> i64
    %mx = llvm.inttoptr %mv : i64 to !llvm.ptr
    %isre = arith.cmpi eq, %mode, %c1 : i64
    %isac = arith.cmpi eq, %mode, %c2 : i64
    scf.if %isre {
      llvm.call @re_free(%mx) : (!llvm.ptr) -> ()
    }
    scf.if %isac {
      llvm.call @ac_free(%mx) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    %hit = arith.cmpi ne, %any, %c0 : i64
    %st = arith.select %hit, %c0, %c1 : i64
    return %st : i64
  }

  // The matcher for `grep -E re` (mode 1) or `grep -F s...` (mode 2)
  // from argument `first` on: (matcher, 0) or (null, -errno).
  func.func private @grep_matcher(%ctx: !llvm.ptr, %mode: i64, %first: i64, %argc: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %errp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %errp : i64, !llvm.ptr
    %isre = arith.cmpi eq, %mode, %c1 : i64
    %m = scf.if %isre -> (!llvm.ptr) {
      %p = llvm.call @sh_arg(%ctx, %first) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = llvm.call @sh_arglen(%ctx, %first) : (!llvm.ptr, i64) -> i64
      %re = llvm.call @re_compile(%p, %l, %errp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      scf.yield %re : !llvm.ptr
    } else {
      %k = arith.subi %argc, %first : i64
      %bytes = arith.muli %k, %c8 : i64
      %pats = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %lens = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %n0 = llvm.icmp "eq" %pats, %null : !llvm.ptr
      %n1 = llvm.icmp "eq" %lens, %null : !llvm.ptr
      %oom = arith.ori %n0, %n1 : i1
      %ac = scf.if %oom -> (!llvm.ptr) {
        llvm.store %enomem, %errp : i64, !llvm.ptr
        scf.yield %null : !llvm.ptr
      } else {
        scf.for %i = %c0 to %k step %c1 : i64 {
          %a = arith.addi %first, %i : i64
          %p = llvm.call @sh_arg(%ctx, %a) : (!llvm.ptr, i64) -> !llvm.ptr
          %l = llvm.call @sh_arglen(%ctx, %a) : (!llvm.ptr, i64) -> i64
          %pp = llvm.getelementptr %pats[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %p, %pp : !llvm.ptr, !llvm.ptr
          %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %l, %lp : i64, !llvm.ptr
        }
        %a = llvm.call @ac_build(%pats, %lens, %k, %errp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
        scf.yield %a : !llvm.ptr
      }
      llvm.call @free(%pats) : (!llvm.ptr) -> ()
      llvm.call @free(%lens) : (!llvm.ptr) -> ()
      scf.yield %ac : !llvm.ptr
    }
    %e = llvm.load %errp : !llvm.ptr -> i64
    return %m, %e : !llvm.ptr, i64
  }

  func.func @sh_cmd_grep(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sE = llvm.mlir.addressof @s_E : !llvm.ptr
    %sF = llvm.mlir.addressof @s_F : !llvm.ptr
    %ise0 = llvm.call @sh_arg_is(%ctx, %c1, %sE) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isf0 = llvm.call @sh_arg_is(%ctx, %c1, %sF) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %three = arith.cmpi eq, %argc, %c3 : i64
    %many = arith.cmpi uge, %argc, %c3 : i64
    %ise = arith.andi %ise0, %three : i1
    %isf = arith.andi %isf0, %many : i1
    %flag = arith.ori %ise0, %isf0 : i1
    %two = arith.cmpi eq, %argc, %c2 : i64
    %t = arith.constant true
    %noflag = arith.xori %flag, %t : i1
    %plain = arith.andi %two, %noflag : i1
    %opt = arith.ori %ise, %isf : i1
    %ok = arith.ori %plain, %opt : i1
    cf.cond_br %ok, ^setup, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_grep : !llvm.ptr
    %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%v : i64)
  ^setup:
    %s = func.call @state() : () -> !llvm.ptr
    %oom = llvm.icmp "eq" %s, %null : !llvm.ptr
    %nm = llvm.mlir.addressof @s_name : !llvm.ptr
    cf.cond_br %oom, ^oom, ^mode
  ^oom:
    %f = func.call @nomem(%ctx, %nm) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%f : i64)
  ^mode:
    %m1 = arith.select %ise, %c1, %c0 : i64
    %mode = arith.select %isf, %c2, %m1 : i64
    func.call @set(%s, %c6, %mode) : (!llvm.ptr, i64, i64) -> ()
    cf.cond_br %opt, ^build, ^run
  ^build:
    %mt:2 = func.call @grep_matcher(%ctx, %mode, %c2, %argc) : (!llvm.ptr, i64, i64, i64) -> (!llvm.ptr, i64)
    %bad = arith.cmpi ne, %mt#1, %c0 : i64
    cf.cond_br %bad, ^badpat, ^keep
  ^badpat:
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    %fe = llvm.call @sh_fail(%ctx, %nm, %mt#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%fe : i64)
  ^keep:
    %mv = llvm.ptrtoint %mt#0 : !llvm.ptr to i64
    func.call @set(%s, %c7, %mv) : (!llvm.ptr, i64, i64) -> ()
    %rp = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %rl = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %rpv = llvm.ptrtoint %rp : !llvm.ptr to i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    func.call @set(%s, %c8, %rpv) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%s, %c9, %rl) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^run
  ^run:
    %pat = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
    %pv = llvm.ptrtoint %pat : !llvm.ptr to i64
    func.call @set(%s, %c0, %pv) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%s, %c1, %m) : (!llvm.ptr, i64, i64) -> ()
    %step = work.fn_addr @grep_step
    %end = work.fn_addr @grep_end
    %st = llvm.call @sh_xf(%ctx, %step, %end, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%st : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- head -----------------------------------------------------------------===//
  // State: 0 limit, 1 records passed.

  // One line of a span: emitted as a text line, counted.
  func.func private @head_line(%s: !llvm.ptr, %ctx: !llvm.ptr, %line: !llvm.ptr, %n: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tline = layout.constant @REC_LINE
    %limit = func.call @get(%s, %c0) : (!llvm.ptr, i64) -> i64
    %count = func.call @get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %open = arith.cmpi ult, %count, %limit : i64
    %r = scf.if %open -> (i64) {
      %e = llvm.call @sh_emit(%ctx, %tline, %line, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %c2 = arith.addi %count, %c1 : i64
      func.call @set(%s, %c1, %c2) : (!llvm.ptr, i64, i64) -> ()
      %full = arith.cmpi uge, %c2, %limit : i64
      %stop = arith.extui %full : i1 to i64
      %bad = arith.cmpi ne, %e, %c0 : i64
      %v = arith.select %bad, %c1, %stop : i64
      scf.yield %v : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func private @head_step(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ttext = layout.constant @REC_TEXT
    %tspan = layout.constant @REC_SPAN
    %s = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %limit = func.call @get(%s, %c0) : (!llvm.ptr, i64) -> i64
    %count = func.call @get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %full = arith.cmpi uge, %count, %limit : i64
    cf.cond_br %full, ^ret(%c1 : i64), ^take
  ^take:
    %isspan = arith.cmpi eq, %type, %tspan : i64
    cf.cond_br %isspan, ^span, ^record
  ^span:
    %fn = work.fn_addr @head_line
    %r = llvm.call @sh_lines(%ctx, %type, %data, %n, %fn, %s) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%r : i64)
  ^record:
    // A REC_TEXT piece belongs to the line after it: not counted.
    %e = llvm.call @sh_emit(%ctx, %type, %data, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %istext = arith.cmpi eq, %type, %ttext : i64
    %inc = arith.select %istext, %c0, %c1 : i64
    %count2 = arith.addi %count, %inc : i64
    func.call @set(%s, %c1, %count2) : (!llvm.ptr, i64, i64) -> ()
    %reached = arith.cmpi uge, %count2, %limit : i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %stop = arith.ori %reached, %bad : i1
    %v = arith.extui %stop : i1 to i64
    cf.br ^ret(%v : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

  func.func private @head_end(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  func.func @sh_cmd_head(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c10, %np : i64, !llvm.ptr
    %given = arith.cmpi eq, %argc, %c2 : i64
    %pe = scf.if %given -> (i64) {
      %a = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
      %e = llvm.call @sh_parse_u64(%a, %al, %np) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %c0 : i64
    }
    %toomany = arith.cmpi ugt, %argc, %c2 : i64
    %badp = arith.cmpi ne, %pe, %c0 : i64
    %bad = arith.ori %toomany, %badp : i1
    cf.cond_br %bad, ^usage, ^setup
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_head : !llvm.ptr
    %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%v : i64)
  ^setup:
    %s = func.call @state() : () -> !llvm.ptr
    %oom = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %oom, ^oom, ^run
  ^oom:
    %nm = llvm.mlir.addressof @s_name : !llvm.ptr
    %f = func.call @nomem(%ctx, %nm) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%f : i64)
  ^run:
    %limit = llvm.load %np : !llvm.ptr -> i64
    func.call @set(%s, %c0, %limit) : (!llvm.ptr, i64, i64) -> ()
    %step = work.fn_addr @head_step
    %end = work.fn_addr @head_end
    %st = llvm.call @sh_xf(%ctx, %step, %end, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%st : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- wc -------------------------------------------------------------------===//
  // State: 0 lines, 1 words, 2 bytes, 3 lines only (-l).

  func.func private @wc_line(%s: !llvm.ptr, %ctx: !llvm.ptr, %line: !llvm.ptr, %n: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sp = arith.constant 32 : i8
    %tab = arith.constant 9 : i8
    %cr = arith.constant 13 : i8
    %t = arith.constant true
    %f = arith.constant false
    %w:2 = scf.for %i = %c0 to %n step %c1 iter_args(%words = %c0, %in = %f) -> (i64, i1) : i64 {
      %bp = llvm.getelementptr %line[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = llvm.load %bp : !llvm.ptr -> i8
      %issp = arith.cmpi eq, %c, %sp : i8
      // \t \n \v \f \r are 9..13.
      %ge9 = arith.cmpi uge, %c, %tab : i8
      %le13 = arith.cmpi ule, %c, %cr : i8
      %ctl = arith.andi %ge9, %le13 : i1
      %blank = arith.ori %issp, %ctl : i1
      %word = arith.xori %blank, %t : i1
      %notin = arith.xori %in, %t : i1
      %starts = arith.andi %word, %notin : i1
      %wi = arith.extui %starts : i1 to i64
      %w1 = arith.addi %words, %wi : i64
      scf.yield %w1, %word : i64, i1
    }
    // A line read with its newline counts it as a byte and a line.
    %partial = arith.cmpi eq, %kind, %c2 : i64
    %nl = arith.select %partial, %c0, %c1 : i64
    %l = func.call @get(%s, %c0) : (!llvm.ptr, i64) -> i64
    %wd = func.call @get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %b = func.call @get(%s, %c2) : (!llvm.ptr, i64) -> i64
    %l2 = arith.addi %l, %nl : i64
    %wd2 = arith.addi %wd, %w#0 : i64
    %b1 = arith.addi %b, %n : i64
    %b2 = arith.addi %b1, %nl : i64
    func.call @set(%s, %c0, %l2) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%s, %c1, %wd2) : (!llvm.ptr, i64, i64) -> ()
    func.call @set(%s, %c2, %b2) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }

  func.func private @wc_step(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %s = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %fn = work.fn_addr @wc_line
    %tspan = layout.constant @REC_SPAN
    %isspan = arith.cmpi eq, %type, %tspan : i64
    %r = scf.if %isspan -> (i64) {
      %rg = work.fn_addr @wc_region
      %v = func.call @span_par(%ctx, %data, %fn, %rg, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %v = llvm.call @sh_lines(%ctx, %type, %data, %n, %fn, %s) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @wc_end(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %s = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %fn = work.fn_addr @wc_line
    %r = llvm.call @sh_lines_end(%ctx, %fn, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %l = func.call @get(%s, %c0) : (!llvm.ptr, i64) -> i64
    %w = func.call @get(%s, %c1) : (!llvm.ptr, i64) -> i64
    %b = func.call @get(%s, %c2) : (!llvm.ptr, i64) -> i64
    %lo = func.call @get(%s, %c3) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    %only = arith.cmpi ne, %lo, %c0 : i64
    scf.if %only {
      %e = llvm.call @sh_emit_int(%ctx, %l) : (!llvm.ptr, i64) -> i64
    } else {
      %a = llvm.call @sh_putu(%ctx, %l) : (!llvm.ptr, i64) -> i64
      %x = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      %bb = llvm.call @sh_putu(%ctx, %w) : (!llvm.ptr, i64) -> i64
      %y = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      %d = llvm.call @sh_putu(%ctx, %b) : (!llvm.ptr, i64) -> i64
      %z = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    }
    return %c0 : i64
  }

  func.func @sh_cmd_wc(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %ls = llvm.mlir.addressof @s_l : !llvm.ptr
    %isl = llvm.call @sh_arg_is(%ctx, %c1, %ls) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %bare = arith.cmpi eq, %argc, %c1 : i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    %lonly = arith.andi %two, %isl : i1
    %ok = arith.ori %bare, %lonly : i1
    cf.cond_br %ok, ^setup, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_wc : !llvm.ptr
    %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%v : i64)
  ^setup:
    %s = func.call @state() : () -> !llvm.ptr
    %oom = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %oom, ^oom, ^run
  ^oom:
    %nm = llvm.mlir.addressof @s_wc : !llvm.ptr
    %f = func.call @nomem(%ctx, %nm) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%f : i64)
  ^run:
    %lv = arith.extui %lonly : i1 to i64
    func.call @set(%s, %c3, %lv) : (!llvm.ptr, i64, i64) -> ()
    %step = work.fn_addr @wc_step
    %end = work.fn_addr @wc_end
    %st = llvm.call @sh_xf(%ctx, %step, %end, %s) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%st : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
