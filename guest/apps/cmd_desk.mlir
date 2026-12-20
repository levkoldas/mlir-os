// Desktop service commands (guest/apps/commands.txt).
//
//   notify [-u low|normal|critical] <title> [body]
//       posts EV_NOTICE on the system event bus (core/evbus.mlir): a = the
//       urgency (NOTICE_LOW / NORMAL / CRITICAL, normal by default), b =
//       the title's bytes, text = the title then the body.  What does not
//       fit EVBUS_TEXT bytes is cut at a UTF-8 character boundary, the
//       title first kept whole when it fits.  Prints "notify: event <seq>".
//   volume [0-100|mute|unmute]
//       sets the master output volume (media/volume.mlir: cubic law, 10 ms
//       ramp; a change posts EV_VOLUME) or mute, then prints "volume: <v>"
//       with " muted" while muted.
// O(text) and O(1).
module {
  llvm.mlir.global external constant @sh_usage_notify() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_volume() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @w_u("-u\00")
  llvm.mlir.global internal constant @w_low("low\00")
  llvm.mlir.global internal constant @w_normal("normal\00")
  llvm.mlir.global internal constant @w_critical("critical\00")
  llvm.mlir.global internal constant @w_mute("mute\00")
  llvm.mlir.global internal constant @w_unmute("unmute\00")
  llvm.mlir.global internal constant @e_notify("notify\00")
  llvm.mlir.global internal constant @m_event("notify: event \00")
  llvm.mlir.global internal constant @m_volume("volume: \00")
  llvm.mlir.global internal constant @m_muted(" muted\00")

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @audio_volume() -> i64
  llvm.func @audio_muted() -> i1
  llvm.func @audio_set_volume(i64) -> i64
  llvm.func @audio_set_mute(i1)

  // The longest prefix of p[0, n) of at most `max` bytes that ends on a
  // UTF-8 character boundary (no continuation byte 10xxxxxx after it).
  func.func private @utf8_fit(%p: !llvm.ptr, %n: i64, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %top = arith.constant -64 : i8
    %cont = arith.constant -128 : i8
    %fits = arith.cmpi ule, %n, %max : i64
    %r = scf.if %fits -> (i64) {
      scf.yield %n : i64
    } else {
      %cut = scf.while (%k = %max) : (i64) -> i64 {
        %pos = arith.cmpi sgt, %k, %c0 : i64
        %inside = scf.if %pos -> (i1) {
          %q = llvm.getelementptr %p[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %q : !llvm.ptr -> i8
          %hi = arith.andi %b, %top : i8
          %c = arith.cmpi eq, %hi, %cont : i8
          scf.yield %c : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%inside) %k : i64
      } do {
      ^bb0(%k: i64):
        %k1 = arith.subi %k, %c1 : i64
        scf.yield %k1 : i64
      }
      scf.yield %cut : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_notify(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wu = llvm.mlir.addressof @w_u : !llvm.ptr
    %flag = llvm.call @sh_arg_is(%ctx, %c1, %wu) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    // Urgency (-1: not a known word) and the title's word index.
    %urg = scf.if %flag -> (i64) {
      %has = arith.cmpi uge, %argc, %c3 : i64
      %u = scf.if %has -> (i64) {
        %wl = llvm.mlir.addressof @w_low : !llvm.ptr
        %wn = llvm.mlir.addressof @w_normal : !llvm.ptr
        %wc = llvm.mlir.addressof @w_critical : !llvm.ptr
        %il = llvm.call @sh_arg_is(%ctx, %c2, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %in = llvm.call @sh_arg_is(%ctx, %c2, %wn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %ic = llvm.call @sh_arg_is(%ctx, %c2, %wc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %kl = layout.constant @NOTICE_LOW
        %kn = layout.constant @NOTICE_NORMAL
        %kc = layout.constant @NOTICE_CRITICAL
        %v0 = arith.select %ic, %kc, %m1 : i64
        %v1 = arith.select %in, %kn, %v0 : i64
        %v2 = arith.select %il, %kl, %v1 : i64
        scf.yield %v2 : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %u : i64
    } else {
      %kn = layout.constant @NOTICE_NORMAL
      scf.yield %kn : i64
    }
    %ti = arith.select %flag, %c3, %c1 : i64
    %words = arith.subi %argc, %ti : i64
    %known = arith.cmpi sge, %urg, %c0 : i64
    %w1 = arith.cmpi uge, %words, %c1 : i64
    %w2 = arith.cmpi ule, %words, %c2 : i64
    %wok = arith.andi %w1, %w2 : i1
    %ok = arith.andi %known, %wok : i1
    %r = scf.if %ok -> (i64) {
      %max = layout.constant @EVBUS_TEXT
      %buf = llvm.alloca %max x i8 : (i64) -> !llvm.ptr
      %tp = llvm.call @sh_arg(%ctx, %ti) : (!llvm.ptr, i64) -> !llvm.ptr
      %tl0 = llvm.call @sh_arglen(%ctx, %ti) : (!llvm.ptr, i64) -> i64
      %tl = func.call @utf8_fit(%tp, %tl0, %max) : (!llvm.ptr, i64, i64) -> i64
      %x = llvm.call @memcpy(%buf, %tp, %tl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %hasbody = arith.cmpi eq, %words, %c2 : i64
      %bl = scf.if %hasbody -> (i64) {
        %bi = arith.addi %ti, %c1 : i64
        %bp = llvm.call @sh_arg(%ctx, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
        %bl0 = llvm.call @sh_arglen(%ctx, %bi) : (!llvm.ptr, i64) -> i64
        %room = arith.subi %max, %tl : i64
        %n = func.call @utf8_fit(%bp, %bl0, %room) : (!llvm.ptr, i64, i64) -> i64
        %dst = llvm.getelementptr %buf[%tl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %y = llvm.call @memcpy(%dst, %bp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %n : i64
      } else {
        scf.yield %c0 : i64
      }
      %len = arith.addi %tl, %bl : i64
      %k = layout.constant @EV_NOTICE
      %seq = llvm.call @evbus_post(%k, %urg, %tl, %buf, %len) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %seq, %c0 : i64
      %v = scf.if %bad -> (i64) {
        %e = llvm.mlir.addressof @e_notify : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %e, %seq) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %m = llvm.mlir.addressof @m_event : !llvm.ptr
        %a = llvm.call @sh_puts(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> i64
        %b = llvm.call @sh_putu(%ctx, %seq) : (!llvm.ptr, i64) -> i64
        %nl = arith.constant 10 : i8
        %c = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_notify : !llvm.ptr
      %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_volume(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c100 = arith.constant 100 : i64
    %true = arith.constant true
    %false = arith.constant false
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %show = arith.cmpi eq, %argc, %c1 : i64
    %one = arith.cmpi eq, %argc, %c2 : i64
    // Applies the argument: true when it was valid (or absent).
    %ok = scf.if %one -> (i1) {
      %wm = llvm.mlir.addressof @w_mute : !llvm.ptr
      %wu = llvm.mlir.addressof @w_unmute : !llvm.ptr
      %im = llvm.call @sh_arg_is(%ctx, %c1, %wm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %iu = llvm.call @sh_arg_is(%ctx, %c1, %wu) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %word = arith.ori %im, %iu : i1
      %v = scf.if %word -> (i1) {
        llvm.call @audio_set_mute(%im) : (i1) -> ()
        scf.yield %true : i1
      } else {
        %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %a = llvm.call @sh_arg(%ctx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
        %al = llvm.call @sh_arglen(%ctx, %c1) : (!llvm.ptr, i64) -> i64
        %pe = llvm.call @sh_parse_u64(%a, %al, %np) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %num = arith.cmpi eq, %pe, %c0 : i64
        %w = scf.if %num -> (i1) {
          %n = llvm.load %np : !llvm.ptr -> i64
          %s = llvm.call @audio_set_volume(%n) : (i64) -> i64
          %set = arith.cmpi eq, %s, %c0 : i64
          scf.yield %set : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %w : i1
      }
      scf.yield %v : i1
    } else {
      scf.yield %show : i1
    }
    %r = scf.if %ok -> (i64) {
      %m = llvm.mlir.addressof @m_volume : !llvm.ptr
      %a = llvm.call @sh_puts(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> i64
      %v = llvm.call @audio_volume() : () -> i64
      %b = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
      %mu = llvm.call @audio_muted() : () -> i1
      scf.if %mu {
        %ms = llvm.mlir.addressof @m_muted : !llvm.ptr
        %c = llvm.call @sh_puts(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> i64
      }
      %nl = arith.constant 10 : i8
      %d = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
      scf.yield %c0 : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_volume : !llvm.ptr
      %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
