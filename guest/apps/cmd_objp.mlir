// `obj` input from a pipeline and the durable frontier:
//   obj create [--as image|audio|video] -
//                            a new object holding the pipeline's input
//                            (text lines with their newlines; objects and
//                            spans as their bytes, numbers in decimal):
//                            `created 0x<id> (<n> bytes, <w> windows, <d>
//                            durability waits)` once all of it is durable
//   obj frontier             per shard `shard <i> durable <d> group <g>`:
//                            the durable frontier (groups below d are on
//                            storage) and the group installs join now
//                            (store/frontier.mlir)
// apps/cmd_obj.mlir starts `obj create ... -`; `obj frontier` reaches
// obj_durable from obj_col (apps/cmd_objc.mlir); anything else prints the
// usage.
//
// Storage backpressure (spec §34.4, §13.3): the input is collected into
// @OBJIN_WINDOW (1 MiB) windows; the first creates the object on the next
// shard in turn, every later one is appended (obj_append).  After writing
// window k the writer takes the shard's ticket (store_ticket) and waits
// until window k-1 is durable (store_wait_durable, which requests one
// commit of the shard when the frontier has not passed it): at most two
// windows are ever installed but not durable, and while the store is
// slower than the producer the transform does not return to take more
// input, so the bounded record pipe (or the fused producer's call) blocks
// the producer - the store's commit rate paces the pipeline.  The end
// waits for the last window, so the reply means durable, as `obj create
// <data>` (which commits) does.
// Complexity: O(input bytes) copying plus one install per window and at
// most one commit per window; space one window.
module {
  llvm.mlir.global external constant @sh_usage_obj() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_frontier("frontier\00")
  llvm.mlir.global internal constant @e_create("obj create\00")
  llvm.mlir.global internal constant @e_frontier("obj frontier\00")
  llvm.mlir.global internal constant @m_created("created 0x\00")
  llvm.mlir.global internal constant @m_open(" (\00")
  llvm.mlir.global internal constant @m_bytes(" bytes, \00")
  llvm.mlir.global internal constant @m_windows(" windows, \00")
  llvm.mlir.global internal constant @m_waits(" durability waits)\0A\00")
  llvm.mlir.global internal constant @m_shard("shard \00")
  llvm.mlir.global internal constant @m_durable(" durable \00")
  llvm.mlir.global internal constant @m_group(" group \00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_xf(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_xf_state(!llvm.ptr) -> !llvm.ptr
  llvm.func @sh_lines(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_lines_end(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @store_ticket(!llvm.ptr, i64) -> i64
  llvm.func @store_frontier(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_wait_durable(!llvm.ptr, i64, i64) -> i64

  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }

  // Writes the window (the first creates the object), then waits until the
  // previous window is durable.  0 | err (also kept in @err).
  func.func private @flush_window(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %st = layout.load %cx, @objin_cx::@st : !llvm.ptr -> !llvm.ptr
    %shard = layout.load %cx, @objin_cx::@shard : !llvm.ptr -> i64
    %buf = layout.load %cx, @objin_cx::@buf : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @objin_cx::@n : !llvm.ptr -> i64
    %id = layout.load %cx, @objin_cx::@id : !llvm.ptr -> i64
    %fresh = arith.cmpi slt, %id, %c0 : i64
    %w = scf.if %fresh -> (i64) {
      %class = layout.load %cx, @objin_cx::@class : !llvm.ptr -> i64
      %x = llvm.call @obj_create_kind(%st, %shard, %class, %buf, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %x, %c0 : i64
      scf.if %ok {
        layout.store %x, %cx, @objin_cx::@id : i64, !llvm.ptr
      }
      %e = arith.select %ok, %c0, %x : i64
      scf.yield %e : i64
    } else {
      %x = llvm.call @obj_append(%st, %id, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %x, %c0 : i64
      %e = arith.select %bad, %x, %c0 : i64
      scf.yield %e : i64
    }
    %wok = arith.cmpi eq, %w, %c0 : i64
    %r = scf.if %wok -> (i64) {
      %tot = layout.load %cx, @objin_cx::@total : !llvm.ptr -> i64
      %tot2 = arith.addi %tot, %n : i64
      layout.store %tot2, %cx, @objin_cx::@total : i64, !llvm.ptr
      layout.store %c0, %cx, @objin_cx::@n : i64, !llvm.ptr
      %nw = layout.load %cx, @objin_cx::@windows : !llvm.ptr -> i64
      %nw1 = arith.addi %nw, %c1 : i64
      layout.store %nw1, %cx, @objin_cx::@windows : i64, !llvm.ptr
      // The window is installed: its group, then the previous window's
      // durability.
      %prev = layout.load %cx, @objin_cx::@ticket : !llvm.ptr -> i64
      %t = llvm.call @store_ticket(%st, %shard) : (!llvm.ptr, i64) -> i64
      %tbad = arith.cmpi slt, %t, %c0 : i64
      %y = scf.if %tbad -> (i64) {
        scf.yield %t : i64
      } else {
        layout.store %t, %cx, @objin_cx::@ticket : i64, !llvm.ptr
        %had = arith.cmpi sge, %prev, %c0 : i64
        %z = scf.if %had -> (i64) {
          %nwt = layout.load %cx, @objin_cx::@waits : !llvm.ptr -> i64
          %nwt1 = arith.addi %nwt, %c1 : i64
          layout.store %nwt1, %cx, @objin_cx::@waits : i64, !llvm.ptr
          %d = llvm.call @store_wait_durable(%st, %shard, %prev) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %d : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %z : i64
      }
      scf.yield %y : i64
    } else {
      scf.yield %w : i64
    }
    layout.store %r, %cx, @objin_cx::@err : i64, !llvm.ptr
    return %r : i64
  }

  // Appends n bytes to the window, writing it out whenever it fills.
  // 0 | err.
  func.func private @put_bytes(%cx: !llvm.ptr, %p: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %win = layout.constant @OBJIN_WINDOW
    %buf = layout.load %cx, @objin_cx::@buf : !llvm.ptr -> !llvm.ptr
    %r:2 = scf.while (%off = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %off, %len : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %off, %err : i64, i64
    } do {
    ^bb0(%o: i64, %e: i64):
      %n = layout.load %cx, @objin_cx::@n : !llvm.ptr -> i64
      %room = arith.subi %win, %n : i64
      %left = arith.subi %len, %o : i64
      %k = arith.minui %room, %left : i64
      %dst = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%dst, %src, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %n2 = arith.addi %n, %k : i64
      layout.store %n2, %cx, @objin_cx::@n : i64, !llvm.ptr
      %full = arith.cmpi eq, %n2, %win : i64
      %e2 = scf.if %full -> (i64) {
        %f = func.call @flush_window(%cx) : (!llvm.ptr) -> i64
        scf.yield %f : i64
      } else {
        scf.yield %c0 : i64
      }
      %o2 = arith.addi %o, %k : i64
      scf.yield %o2, %e2 : i64, i64
    }
    return %r#1 : i64
  }

  // One input line (sh_lines): its bytes and, except for a final line
  // without one (kind 2), its newline.
  func.func private @objin_line(%cx: !llvm.ptr, %ctx: !llvm.ptr, %line: !llvm.ptr, %len: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %e = func.call @put_bytes(%cx, %line, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    %nl = arith.cmpi ne, %kind, %c2 : i64
    %go = arith.andi %ok, %nl : i1
    %r = scf.if %go -> (i64) {
      %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
      %ch = arith.constant 10 : i8
      llvm.store %ch, %b : i8, !llvm.ptr
      %x = func.call @put_bytes(%cx, %b, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e : i64
    }
    return %r : i64
  }
  func.func private @objin_step(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %cx = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %fn = work.fn_addr @objin_line
    %r = llvm.call @sh_lines(%ctx, %type, %data, %n, %fn, %cx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // End of input: the last (possibly empty) window, then its durability.
  func.func private @objin_end(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %cx = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %fn = work.fn_addr @objin_line
    %le = llvm.call @sh_lines_end(%ctx, %fn, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %e0 = layout.load %cx, @objin_cx::@err : !llvm.ptr -> i64
    %lbad = arith.cmpi slt, %le, %c0 : i64
    %e1 = arith.select %lbad, %le, %e0 : i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    // A last window when bytes are left, or the object when nothing came.
    %n = layout.load %cx, @objin_cx::@n : !llvm.ptr -> i64
    %id0 = layout.load %cx, @objin_cx::@id : !llvm.ptr -> i64
    %left = arith.cmpi ne, %n, %c0 : i64
    %none = arith.cmpi slt, %id0, %c0 : i64
    %need = arith.ori %left, %none : i1
    %wr = arith.andi %ok1, %need : i1
    %e2 = scf.if %wr -> (i64) {
      %f = func.call @flush_window(%cx) : (!llvm.ptr) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %e1 : i64
    }
    %ok2 = arith.cmpi eq, %e2, %c0 : i64
    %st = layout.load %cx, @objin_cx::@st : !llvm.ptr -> !llvm.ptr
    %shard = layout.load %cx, @objin_cx::@shard : !llvm.ptr -> i64
    %e3 = scf.if %ok2 -> (i64) {
      %t = layout.load %cx, @objin_cx::@ticket : !llvm.ptr -> i64
      %d = llvm.call @store_wait_durable(%st, %shard, %t) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %e2 : i64
    }
    %ok3 = arith.cmpi eq, %e3, %c0 : i64
    %r = scf.if %ok3 -> (i64) {
      %id = layout.load %cx, @objin_cx::@id : !llvm.ptr -> i64
      %tot = layout.load %cx, @objin_cx::@total : !llvm.ptr -> i64
      %nw = layout.load %cx, @objin_cx::@windows : !llvm.ptr -> i64
      %nwt = layout.load %cx, @objin_cx::@waits : !llvm.ptr -> i64
      %m0 = llvm.mlir.addressof @m_created : !llvm.ptr
      func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
      %a = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
      %m1 = llvm.mlir.addressof @m_open : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %b = llvm.call @sh_putu(%ctx, %tot) : (!llvm.ptr, i64) -> i64
      %m2 = llvm.mlir.addressof @m_bytes : !llvm.ptr
      func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
      %c = llvm.call @sh_putu(%ctx, %nw) : (!llvm.ptr, i64) -> i64
      %m3 = llvm.mlir.addressof @m_windows : !llvm.ptr
      func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
      %d = llvm.call @sh_putu(%ctx, %nwt) : (!llvm.ptr, i64) -> i64
      %m4 = llvm.mlir.addressof @m_waits : !llvm.ptr
      func.call @str(%ctx, %m4) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %m = llvm.mlir.addressof @e_create : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %e3) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    %buf = layout.load %cx, @objin_cx::@buf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // `obj create [--as <class>] -` on shard `shard`: runs as a record
  // transform over the pipeline input.
  func.func @obj_create_pipe(%ctx: !llvm.ptr, %st: !llvm.ptr, %shard: i64, %class: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %csz = layout.size @objin_cx
    %win = layout.constant @OBJIN_WINDOW
    %cx = llvm.call @alloc_zeroed(%csz) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%win) : (i64) -> !llvm.ptr
    %nocx = llvm.icmp "eq" %cx, %null : !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %bad = arith.ori %nocx, %nobuf : i1
    %r = scf.if %bad -> (i64) {
      scf.if %nocx {
      } else {
        llvm.call @free(%cx) : (!llvm.ptr) -> ()
      }
      scf.if %nobuf {
      } else {
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
      }
      %enomem = arith.constant -12 : i64
      %m = llvm.mlir.addressof @e_create : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      layout.store %st, %cx, @objin_cx::@st : !llvm.ptr, !llvm.ptr
      layout.store %shard, %cx, @objin_cx::@shard : i64, !llvm.ptr
      layout.store %class, %cx, @objin_cx::@class : i64, !llvm.ptr
      layout.store %cm1, %cx, @objin_cx::@id : i64, !llvm.ptr
      layout.store %buf, %cx, @objin_cx::@buf : !llvm.ptr, !llvm.ptr
      layout.store %cm1, %cx, @objin_cx::@ticket : i64, !llvm.ptr
      %step = work.fn_addr @objin_step
      %end = work.fn_addr @objin_end
      %v = llvm.call @sh_xf(%ctx, %step, %end, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // `obj frontier`; usage for anything else.
  func.func @obj_durable(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sf = llvm.mlir.addressof @s_frontier : !llvm.ptr
    %isf = llvm.call @sh_arg_is(%ctx, %c1, %sf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %two = arith.cmpi eq, %argc, %c2 : i64
    %go = arith.andi %isf, %two : i1
    %r = scf.if %go -> (i64) {
      %kmax = layout.constant @STORE_MAX_SHARDS
      %out = llvm.alloca %kmax x i64 : (i64) -> !llvm.ptr
      %n = llvm.call @store_frontier(%st, %out, %kmax) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %m = arith.minui %n, %kmax : i64
      %e = scf.for %i = %c0 to %m step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %d = llvm.load %p : !llvm.ptr -> i64
        %g = llvm.call @store_ticket(%st, %i) : (!llvm.ptr, i64) -> i64
        %m0 = llvm.mlir.addressof @m_shard : !llvm.ptr
        func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_putu(%ctx, %i) : (!llvm.ptr, i64) -> i64
        %m1 = llvm.mlir.addressof @m_durable : !llvm.ptr
        func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
        %b = llvm.call @sh_putu(%ctx, %d) : (!llvm.ptr, i64) -> i64
        %m2 = llvm.mlir.addressof @m_group : !llvm.ptr
        func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
        %c = llvm.call @sh_putu(%ctx, %g) : (!llvm.ptr, i64) -> i64
        %nl = arith.constant 10 : i8
        %x = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
        %gbad = arith.cmpi slt, %g, %c0 : i64
        %e2 = arith.select %gbad, %g, %err : i64
        scf.yield %e2 : i64
      }
      %ok = arith.cmpi eq, %e, %c0 : i64
      %y = scf.if %ok -> (i64) {
        scf.yield %c0 : i64
      } else {
        %mf = llvm.mlir.addressof @e_frontier : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %mf, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %y : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_obj : !llvm.ptr
      %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
