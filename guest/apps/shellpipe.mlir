// Shell command-line parser: words, `|`-separated pipeline stages and a
// trailing `&`.
//
// Syntax (a small subset of POSIX sh token recognition, XCU §2.3, and
// asynchronous lists, XCU §2.9.3):
//   blanks (space, tab) separate words; `|` outside quotes ends a stage;
//   `&` outside quotes, followed by nothing but blanks, runs the line in
//   the background;
//   '...' quotes literally; "..." quotes with \" and \\ as escapes;
//   outside quotes a backslash takes the next byte literally.
//   Quotes may join a word ("a"'b'c is one word abc); "" is an empty word.
// Errors: -EINVAL for an unterminated quote, an empty stage (a leading,
// trailing or doubled `|`), `&` with nothing before it or anything but
// blanks after it; -E2BIG for a line over LE_MAX (65535) bytes, more than
// 8 stages or more than 16 words in a stage; -ENOMEM.  An empty or blank
// line is 0 stages.
//
// Pipeline: layout.struct @sp_pipeline (guest/layout/shell.mlir; sp_new
// zeroes one): the stage count, SP_STAGES (8) @sp_stage records {argc,
// argv[SP_WORDS] (pointers into the word buffer), lens[SP_WORDS]}, the
// word buffer (2 len + 2 bytes, sized per line: words are at most the
// line's bytes plus a NUL each) and the background flag.  The parser's
// state is an @sp_parse record on its stack.  Words are NUL-terminated
// copies with the quoting removed, so they stay valid while the line
// buffer is reused.
//
// API:
//   sp_new() -> pipeline (zeroed; release with sp_free)
//   sp_free(pl)
//   sp_parse(line, len, pl) -> stages | -EINVAL | -E2BIG | -ENOMEM
//   sp_argc(pl, s) -> words in stage s
//   sp_argv(pl, s) -> ptr to stage s's word pointers
//   sp_lens(pl, s) -> ptr to stage s's word lengths
//   sp_background(pl) -> i1     the line ended with `&`
// One pass over the line: O(len).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  func.func private @stage_ptr(%pl: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %p = layout.addr %pl, @sp_pipeline::@stages[%s] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @sp_new() -> !llvm.ptr {
    %size = layout.size @sp_pipeline
    %p = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @words(%pl: !llvm.ptr) -> !llvm.ptr {
    %w = layout.load %pl, @sp_pipeline::@words : !llvm.ptr -> !llvm.ptr
    return %w : !llvm.ptr
  }

  func.func @sp_free(%pl: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %pl, %null : !llvm.ptr
    scf.if %has {
      %w = func.call @words(%pl) : (!llvm.ptr) -> !llvm.ptr
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      llvm.call @free(%pl) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @sp_argc(%pl: !llvm.ptr, %s: i64) -> i64 {
    %st = func.call @stage_ptr(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = layout.load %st, @sp_stage::@argc : !llvm.ptr -> i64
    return %v : i64
  }
  func.func @sp_argv(%pl: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %st = func.call @stage_ptr(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %p = layout.addr %st, @sp_stage::@argv : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @bg_ptr(%pl: !llvm.ptr) -> !llvm.ptr {
    %p = layout.addr %pl, @sp_pipeline::@bg : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func @sp_background(%pl: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %p = func.call @bg_ptr(%pl) : (!llvm.ptr) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i64
    %b = arith.cmpi ne, %v, %c0 : i64
    return %b : i1
  }
  func.func @sp_lens(%pl: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %st = func.call @stage_ptr(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %p = layout.addr %st, @sp_stage::@lens : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Appends one byte to the current word.
  func.func private @emit(%pl: !llvm.ptr, %s: !llvm.ptr, %c: i8) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %o = layout.load %s, @sp_parse::@fill : !llvm.ptr -> i64
    %wb = func.call @words(%pl) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %wb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %c, %p : i8, !llvm.ptr
    %o1 = arith.addi %o, %c1 : i64
    layout.store %o1, %s, @sp_parse::@fill : i64, !llvm.ptr
    return
  }

  // Opens a word at the buffer position unless one is open.
  func.func private @word_start(%pl: !llvm.ptr, %s: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c0 = arith.constant 0 : i64
    %e2big = arith.constant -7 : i64
    %in = layout.load %s, @sp_parse::@inword : !llvm.ptr -> i64
    %closed = arith.cmpi eq, %in, %c0 : i64
    scf.if %closed {
      %argc = layout.load %s, @sp_parse::@argc : !llvm.ptr -> i64
      %words = layout.constant @SP_WORDS
      %full = arith.cmpi uge, %argc, %words : i64
      scf.if %full {
        layout.store %e2big, %s, @sp_parse::@err : i64, !llvm.ptr
      } else {
        %stage = layout.load %s, @sp_parse::@stage : !llvm.ptr -> i64
        %o = layout.load %s, @sp_parse::@fill : !llvm.ptr -> i64
        %argv = func.call @sp_argv(%pl, %stage) : (!llvm.ptr, i64) -> !llvm.ptr
        %slot = llvm.getelementptr %argv[%argc] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %wb = func.call @words(%pl) : (!llvm.ptr) -> !llvm.ptr
        %w = llvm.getelementptr %wb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %w, %slot : !llvm.ptr, !llvm.ptr
        layout.store %o, %s, @sp_parse::@wstart : i64, !llvm.ptr
        layout.store %c1, %s, @sp_parse::@inword : i64, !llvm.ptr
      }
    }
    return
  }

  // Closes the open word, if any: NUL, length, argc + 1.
  func.func private @word_end(%pl: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %in = layout.load %s, @sp_parse::@inword : !llvm.ptr -> i64
    %open = arith.cmpi ne, %in, %c0 : i64
    scf.if %open {
      %o = layout.load %s, @sp_parse::@fill : !llvm.ptr -> i64
      %start = layout.load %s, @sp_parse::@wstart : !llvm.ptr -> i64
      %len = arith.subi %o, %start : i64
      %nul = arith.constant 0 : i8
      func.call @emit(%pl, %s, %nul) : (!llvm.ptr, !llvm.ptr, i8) -> ()
      %stage = layout.load %s, @sp_parse::@stage : !llvm.ptr -> i64
      %argc = layout.load %s, @sp_parse::@argc : !llvm.ptr -> i64
      %lens = func.call @sp_lens(%pl, %stage) : (!llvm.ptr, i64) -> !llvm.ptr
      %lp = llvm.getelementptr %lens[%argc] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %len, %lp : i64, !llvm.ptr
      %argc1 = arith.addi %argc, %c1 : i64
      layout.store %argc1, %s, @sp_parse::@argc : i64, !llvm.ptr
      %stp = func.call @stage_ptr(%pl, %stage) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %argc1, %stp, @sp_stage::@argc : i64, !llvm.ptr
      layout.store %c0, %s, @sp_parse::@inword : i64, !llvm.ptr
    }
    return
  }

  // `|` outside quotes: the current stage must have a word.
  func.func private @stage_end(%pl: !llvm.ptr, %s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %e2big = arith.constant -7 : i64
    func.call @word_end(%pl, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    %argc = layout.load %s, @sp_parse::@argc : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %argc, %c0 : i64
    scf.if %empty {
      layout.store %einval, %s, @sp_parse::@err : i64, !llvm.ptr
    } else {
      %stage = layout.load %s, @sp_parse::@stage : !llvm.ptr -> i64
      %next = arith.addi %stage, %c1 : i64
      %stages = layout.constant @SP_STAGES
      %over = arith.cmpi uge, %next, %stages : i64
      scf.if %over {
        layout.store %e2big, %s, @sp_parse::@err : i64, !llvm.ptr
      } else {
        layout.store %next, %s, @sp_parse::@stage : i64, !llvm.ptr
        layout.store %c0, %s, @sp_parse::@argc : i64, !llvm.ptr
      }
    }
    return
  }

  // Consumes line[pos] (and the escaped byte after a backslash).
  func.func private @step(%pl: !llvm.ptr, %s: !llvm.ptr, %line: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %sq = arith.constant 39 : i8
    %dq = arith.constant 34 : i8
    %bs = arith.constant 92 : i8
    %bar = arith.constant 124 : i8
    %sp = arith.constant 32 : i8
    %tab = arith.constant 9 : i8
    %amp = arith.constant 38 : i8
    %pos = layout.load %s, @sp_parse::@pos : !llvm.ptr -> i64
    %cp = llvm.getelementptr %line[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c = llvm.load %cp : !llvm.ptr -> i8
    %pos1 = arith.addi %pos, %c1 : i64
    %hasnext = arith.cmpi ult, %pos1, %len : i64
    %q = layout.load %s, @sp_parse::@quote : !llvm.ptr -> i64
    %insq = arith.cmpi eq, %q, %c1 : i64
    %indq = arith.cmpi eq, %q, %c2 : i64
    %isbs = arith.cmpi eq, %c, %bs : i8
    // Bytes consumed by this step.
    %used = scf.if %insq -> (i64) {
      %close = arith.cmpi eq, %c, %sq : i8
      scf.if %close {
        layout.store %c0, %s, @sp_parse::@quote : i64, !llvm.ptr
      } else {
        func.call @emit(%pl, %s, %c) : (!llvm.ptr, !llvm.ptr, i8) -> ()
      }
      scf.yield %c1 : i64
    } else {
      %u = scf.if %indq -> (i64) {
        %close = arith.cmpi eq, %c, %dq : i8
        %u2 = scf.if %close -> (i64) {
          layout.store %c0, %s, @sp_parse::@quote : i64, !llvm.ptr
          scf.yield %c1 : i64
        } else {
          %esc = arith.andi %isbs, %hasnext : i1
          %u3 = scf.if %esc -> (i64) {
            %np = llvm.getelementptr %line[%pos1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %n = llvm.load %np : !llvm.ptr -> i8
            %nq = arith.cmpi eq, %n, %dq : i8
            %nb = arith.cmpi eq, %n, %bs : i8
            %special = arith.ori %nq, %nb : i1
            %u4 = scf.if %special -> (i64) {
              func.call @emit(%pl, %s, %n) : (!llvm.ptr, !llvm.ptr, i8) -> ()
              scf.yield %c2 : i64
            } else {
              func.call @emit(%pl, %s, %c) : (!llvm.ptr, !llvm.ptr, i8) -> ()
              scf.yield %c1 : i64
            }
            scf.yield %u4 : i64
          } else {
            func.call @emit(%pl, %s, %c) : (!llvm.ptr, !llvm.ptr, i8) -> ()
            scf.yield %c1 : i64
          }
          scf.yield %u3 : i64
        }
        scf.yield %u2 : i64
      } else {
        %isblank0 = arith.cmpi eq, %c, %sp : i8
        %istab = arith.cmpi eq, %c, %tab : i8
        %isblank = arith.ori %isblank0, %istab : i1
        %isbar = arith.cmpi eq, %c, %bar : i8
        %issq = arith.cmpi eq, %c, %sq : i8
        %isdq = arith.cmpi eq, %c, %dq : i8
        %isamp = arith.cmpi eq, %c, %amp : i8
        %bgp = func.call @bg_ptr(%pl) : (!llvm.ptr) -> !llvm.ptr
        %bgv = llvm.load %bgp : !llvm.ptr -> i64
        %afterbg = arith.cmpi ne, %bgv, %c0 : i64
        %t1 = arith.constant true
        %notblank = arith.xori %isblank, %t1 : i1
        %trailing = arith.andi %afterbg, %notblank : i1
        scf.if %trailing {
          %c6e = arith.constant 6 : i64
          %einv = arith.constant -22 : i64
          layout.store %einv, %s, @sp_parse::@err : i64, !llvm.ptr
        }
        scf.if %isamp {
          func.call @word_end(%pl, %s) : (!llvm.ptr, !llvm.ptr) -> ()
          llvm.store %c1, %bgp : i64, !llvm.ptr
        } else {
        scf.if %isblank {
          func.call @word_end(%pl, %s) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          scf.if %isbar {
            func.call @stage_end(%pl, %s) : (!llvm.ptr, !llvm.ptr) -> ()
          } else {
            func.call @word_start(%pl, %s) : (!llvm.ptr, !llvm.ptr) -> ()
            scf.if %issq {
              layout.store %c1, %s, @sp_parse::@quote : i64, !llvm.ptr
            } else {
              scf.if %isdq {
                layout.store %c2, %s, @sp_parse::@quote : i64, !llvm.ptr
              } else {
                %esc = arith.andi %isbs, %hasnext : i1
                scf.if %esc {
                  %np = llvm.getelementptr %line[%pos1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %n = llvm.load %np : !llvm.ptr -> i8
                  func.call @emit(%pl, %s, %n) : (!llvm.ptr, !llvm.ptr, i8) -> ()
                } else {
                  func.call @emit(%pl, %s, %c) : (!llvm.ptr, !llvm.ptr, i8) -> ()
                }
              }
            }
          }
        }
        }
        %two = arith.andi %isbs, %hasnext : i1
        %u5 = arith.select %two, %c2, %c1 : i64
        scf.yield %u5 : i64
      }
      scf.yield %u : i64
    }
    %next = arith.addi %pos, %used : i64
    layout.store %next, %s, @sp_parse::@pos : i64, !llvm.ptr
    return
  }

  func.func @sp_parse(%line: !llvm.ptr, %len: i64, %pl: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %max = layout.constant @LE_MAX
    %einval = arith.constant -22 : i64
    %e2big = arith.constant -7 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %toolong = arith.cmpi ugt, %len, %max : i64
    // A word buffer for this line.
    %old = func.call @words(%pl) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    %len2 = arith.addi %len, %len : i64
    %wcap = arith.addi %len2, %c2 : i64
    %nw = scf.if %toolong -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %b = llvm.call @alloc(%wcap) : (i64) -> !llvm.ptr
      scf.yield %b : !llvm.ptr
    }
    layout.store %nw, %pl, @sp_pipeline::@words : !llvm.ptr, !llvm.ptr
    %nobuf = llvm.icmp "eq" %nw, %null : !llvm.ptr
    %r = scf.if %nobuf -> (i64) {
      %e = arith.select %toolong, %e2big, %enomem : i64
      scf.yield %e : i64
    } else {
      %ssz = layout.size @sp_parse
      %s = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      "llvm.intr.memset"(%s, %z8, %ssz) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      layout.store %c0, %pl, @sp_pipeline::@nstages : i64, !llvm.ptr
      %bgp = func.call @bg_ptr(%pl) : (!llvm.ptr) -> !llvm.ptr
      llvm.store %c0, %bgp : i64, !llvm.ptr
      %st0 = func.call @stage_ptr(%pl, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %c0, %st0, @sp_stage::@argc : i64, !llvm.ptr
      scf.while : () -> () {
        %pos = layout.load %s, @sp_parse::@pos : !llvm.ptr -> i64
        %err = layout.load %s, @sp_parse::@err : !llvm.ptr -> i64
        %more = arith.cmpi ult, %pos, %len : i64
        %ok = arith.cmpi eq, %err, %c0 : i64
        %go = arith.andi %more, %ok : i1
        scf.condition(%go)
      } do {
        func.call @step(%pl, %s, %line, %len) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        scf.yield
      }
      %err = layout.load %s, @sp_parse::@err : !llvm.ptr -> i64
      %q = layout.load %s, @sp_parse::@quote : !llvm.ptr -> i64
      %quoted = arith.cmpi ne, %q, %c0 : i64
      %bad = arith.cmpi ne, %err, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        scf.yield %err : i64
      } else {
        %r3 = scf.if %quoted -> (i64) {
          scf.yield %einval : i64
        } else {
          func.call @word_end(%pl, %s) : (!llvm.ptr, !llvm.ptr) -> ()
          %stage = layout.load %s, @sp_parse::@stage : !llvm.ptr -> i64
          %argc = layout.load %s, @sp_parse::@argc : !llvm.ptr -> i64
          %emptylast = arith.cmpi eq, %argc, %c0 : i64
          %first = arith.cmpi eq, %stage, %c0 : i64
          // An empty final stage: a blank line (0 stages) or a trailing |.
          %bg = func.call @sp_background(%pl) : (!llvm.ptr) -> i1
          %r4 = scf.if %emptylast -> (i64) {
            %v0 = arith.select %first, %c0, %einval : i64
            %v = arith.select %bg, %einval, %v0 : i64
            scf.yield %v : i64
          } else {
            %n = arith.addi %stage, %c1 : i64
            scf.yield %n : i64
          }
          scf.yield %r4 : i64
        }
        scf.yield %r3 : i64
      }
      %pos = arith.maxsi %r2, %c0 : i64
      layout.store %pos, %pl, @sp_pipeline::@nstages : i64, !llvm.ptr
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
