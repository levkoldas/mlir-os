// `trace`: the trace rings, sampled latencies and stack samples of
// core/trace.mlir.
//   trace                       "trace: <kinds|off> period 1/<n>" and
//                               "cpu <c>: <n> events" per CPU with a ring
//   trace on <kind>[,<kind>...] [...]   enables kinds (names of
//       trace_kind_name; "lat" = the three latency kinds, "all" = every
//       kind, "sample" = stack samples at the scheduler tick), then
//       prints the status
//   trace off                   disables every kind (rings are kept)
//   trace period <n>            samples 1 in n latency operations
//   trace dump [cpu]            every record kept, oldest first:
//       "cpu <c> #<seq> <tsc> <kind> a=0x<a> b=0x<b>" (+ the callback's
//       symbol for a timer, core/ksyms.mlir); a stack sample (a sample
//       record and its stack records) is one line
//       "sample cpu=<c> tsc=<tsc> <rip> <return address>..." in hex,
//       innermost first (tools/symbolize.py folds them into a profile); a
//       sample any of whose records was overwritten is left out
//   trace lat                   "<kind>: n <samples> p50 <ns> ns p99 <ns>
//       ns max <ns> ns" per latency kind (DDSketch estimates within 1% of
//       the exact quantiles, the maximum exact)
//   trace lat <cpu>             the CPU's last sampled records:
//       "cpu <c> <kind> <ns> ns"
// Costs: dump O(CPUs * TRACE_RING * TRACE_SAMPLE_DEPTH), lat O(TRACE_LAT_KINDS * MAX_CPUS *
// DDS_BUCKETS).
module {
  llvm.mlir.global external constant @sh_usage_trace() : !llvm.array<0 x i8>
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @s_on("on\00")
  llvm.mlir.global internal constant @s_off("off\00")
  llvm.mlir.global internal constant @s_period("period\00")
  llvm.mlir.global internal constant @s_dump("dump\00")
  llvm.mlir.global internal constant @s_lat("lat\00")
  llvm.mlir.global internal constant @s_all("all\00")
  llvm.mlir.global internal constant @s_head("trace: \00")
  llvm.mlir.global internal constant @s_period1(" period 1/\00")
  llvm.mlir.global internal constant @s_samp("sample cpu=\00")
  llvm.mlir.global internal constant @s_tsc(" tsc=\00")
  llvm.mlir.global internal constant @s_cpu("cpu \00")
  llvm.mlir.global internal constant @s_events(" events\0A\00")
  llvm.mlir.global internal constant @s_colon(": \00")
  llvm.mlir.global internal constant @s_hash(" #\00")
  llvm.mlir.global internal constant @s_a(" a=0x\00")
  llvm.mlir.global internal constant @s_b(" b=0x\00")
  llvm.mlir.global internal constant @s_plus("+0x\00")
  llvm.mlir.global internal constant @s_n(": n \00")
  llvm.mlir.global internal constant @s_p50(" p50 \00")
  llvm.mlir.global internal constant @s_p99(" ns p99 \00")
  llvm.mlir.global internal constant @s_max(" ns max \00")
  llvm.mlir.global internal constant @s_ns(" ns\0A\00")
  llvm.mlir.global internal constant @e_trace("trace\00")

  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @clock_tsc_hz() -> i64
  llvm.func @ksym_lookup(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @trace_set_mask(i64) -> i64
  llvm.func @trace_mask_get() -> i64
  llvm.func @trace_set_period(i64) -> i64
  llvm.func @trace_period_get() -> i64
  llvm.func @trace_head(i64) -> i64
  llvm.func @trace_rec_read(i64, i64, !llvm.ptr) -> i1
  llvm.func @trace_kind_name(i64) -> !llvm.ptr
  llvm.func @trace_lat_count(i64) -> i64
  llvm.func @trace_lat_quantile(i64, i64) -> i64
  llvm.func @trace_lat_head(i64) -> i64
  llvm.func @trace_lat_read(i64, i64, !llvm.ptr) -> i1

  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @usage(%ctx: !llvm.ptr) -> i64 {
    %u = llvm.mlir.addressof @sh_usage_trace : !llvm.ptr
    %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %v : i64
  }


  // Mask bits of the kind name [p, p + n): a kind, "lat" or "all"; 0 when
  // unknown.
  func.func private @kind_bits(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %latbits = arith.constant 1792 : i64
    %nk = layout.constant @TRACE_KINDS
    // Bits 1 .. TRACE_KINDS - 1.
    %top = arith.shli %c1, %nk : i64
    %allbits = arith.subi %top, %c2 : i64
    %one = scf.for %k = %c1 to %nk step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %name = llvm.call @trace_kind_name(%k) : (i64) -> !llvm.ptr
      %b = func.call @named(%p, %n, %name) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %bit = arith.shli %c1, %k : i64
      %add = arith.select %b, %bit, %c0 : i64
      %a = arith.ori %acc, %add : i64
      scf.yield %a : i64
    }
    %sl = llvm.mlir.addressof @s_lat : !llvm.ptr
    %islat = func.call @named(%p, %n, %sl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %sa = llvm.mlir.addressof @s_all : !llvm.ptr
    %isall = func.call @named(%p, %n, %sa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r1 = arith.select %islat, %latbits, %one : i64
    %r = arith.select %isall, %allbits, %r1 : i64
    return %r : i64
  }

  // [p, p + n) equals the NUL-terminated name.
  func.func private @named(%p: !llvm.ptr, %n: i64, %name: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %m = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
    %same = arith.cmpi eq, %m, %n : i64
    %r = scf.if %same -> (i1) {
      %c = llvm.call @memcmp(%p, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Mask of arguments 2 .. argc-1, each a comma-separated kind list; 0
  // when a name is unknown or empty.
  func.func private @parse_kinds(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %comma = arith.constant 44 : i8
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    // acc = -1 once a name was bad.
    %acc = scf.for %i = %c2 to %argc step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
      %al1 = arith.addi %al, %c1 : i64
      // Tokens end at a comma or at the end (position al).
      %r:2 = scf.for %j = %c0 to %al1 step %c1 iter_args(%m2 = %m, %start = %c0) -> (i64, i64) : i64 {
        %atend = arith.cmpi eq, %j, %al : i64
        %iscomma = scf.if %atend -> (i1) {
          %t = arith.constant true
          scf.yield %t : i1
        } else {
          %cp = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ch = llvm.load %cp : !llvm.ptr -> i8
          %e = arith.cmpi eq, %ch, %comma : i8
          scf.yield %e : i1
        }
        %res:2 = scf.if %iscomma -> (i64, i64) {
          %tp = llvm.getelementptr %a[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %tl = arith.subi %j, %start : i64
          %bits = func.call @kind_bits(%tp, %tl) : (!llvm.ptr, i64) -> i64
          %bad = arith.cmpi eq, %bits, %c0 : i64
          %prevbad = arith.cmpi eq, %m2, %m1 : i64
          %anybad = arith.ori %bad, %prevbad : i1
          %or = arith.ori %m2, %bits : i64
          %nm = arith.select %anybad, %m1, %or : i64
          %ns = arith.addi %j, %c1 : i64
          scf.yield %nm, %ns : i64, i64
        } else {
          scf.yield %m2, %start : i64, i64
        }
        scf.yield %res#0, %res#1 : i64, i64
      }
      scf.yield %r#0 : i64
    }
    %bad = arith.cmpi eq, %acc, %m1 : i64
    %r = arith.select %bad, %c0, %acc : i64
    return %r : i64
  }

  func.func private @status(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %comma = arith.constant 44 : i8
    %nl = arith.constant 10 : i8
    %h = llvm.mlir.addressof @s_head : !llvm.ptr
    %x0 = llvm.call @sh_puts(%ctx, %h) : (!llvm.ptr, !llvm.ptr) -> i64
    %mask = llvm.call @trace_mask_get() : () -> i64
    %none = arith.cmpi eq, %mask, %c0 : i64
    scf.if %none {
      %so = llvm.mlir.addressof @s_off : !llvm.ptr
      %x = llvm.call @sh_puts(%ctx, %so) : (!llvm.ptr, !llvm.ptr) -> i64
    } else {
      %nk = layout.constant @TRACE_KINDS
      %f = scf.for %k = %c1 to %nk step %c1 iter_args(%first = %c1) -> (i64) : i64 {
        %s = arith.shrui %mask, %k : i64
        %b = arith.andi %s, %c1 : i64
        %on = arith.cmpi ne, %b, %c0 : i64
        %r = scf.if %on -> (i64) {
          %later = arith.cmpi eq, %first, %c0 : i64
          scf.if %later {
            %x = llvm.call @sh_putc(%ctx, %comma) : (!llvm.ptr, i8) -> i64
          }
          %name = llvm.call @trace_kind_name(%k) : (i64) -> !llvm.ptr
          %x = llvm.call @sh_puts(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %c0 : i64
        } else {
          scf.yield %first : i64
        }
        scf.yield %r : i64
      }
    }
    %ss = llvm.mlir.addressof @s_period1 : !llvm.ptr
    %x1 = llvm.call @sh_puts(%ctx, %ss) : (!llvm.ptr, !llvm.ptr) -> i64
    %per = llvm.call @trace_period_get() : () -> i64
    %x2 = llvm.call @sh_putu(%ctx, %per) : (!llvm.ptr, i64) -> i64
    %x3 = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    %ncp = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %ncp : !llvm.ptr -> i64
    scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
      %hd = llvm.call @trace_head(%cpu) : (i64) -> i64
      %any = arith.cmpi ne, %hd, %c0 : i64
      scf.if %any {
        %sc = llvm.mlir.addressof @s_cpu : !llvm.ptr
        %a = llvm.call @sh_puts(%ctx, %sc) : (!llvm.ptr, !llvm.ptr) -> i64
        %b = llvm.call @sh_putu(%ctx, %cpu) : (!llvm.ptr, i64) -> i64
        %sco = llvm.mlir.addressof @s_colon : !llvm.ptr
        %c = llvm.call @sh_puts(%ctx, %sco) : (!llvm.ptr, !llvm.ptr) -> i64
        %d = llvm.call @sh_putu(%ctx, %hd) : (!llvm.ptr, i64) -> i64
        %se = llvm.mlir.addressof @s_events : !llvm.ptr
        %e = llvm.call @sh_puts(%ctx, %se) : (!llvm.ptr, !llvm.ptr) -> i64
      }
    }
    return %c0 : i64
  }

  func.func private @set(%ctx: !llvm.ptr, %mask: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %e = llvm.call @trace_set_mask(%mask) : (i64) -> i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %m = llvm.mlir.addressof @e_trace : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %s = func.call @status(%ctx) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  // Writes the records of one CPU's ring.
  func.func private @dump_cpu(%ctx: !llvm.ptr, %cpu: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %sp = arith.constant 32 : i8
    %rsz = layout.size @trace_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ring = layout.constant @TRACE_RING
    %ktimer = layout.constant @TRACE_TIMER
    %ksample = layout.constant @TRACE_SAMPLE
    %kstack = layout.constant @TRACE_STACK
    %true = arith.constant true
    %h = llvm.call @trace_head(%cpu) : (i64) -> i64
    %few = arith.cmpi ult, %h, %ring : i64
    %back = arith.subi %h, %ring : i64
    %from = arith.select %few, %c0, %back : i64
    scf.for %seq = %from to %h step %c1 : i64 {
      %ok = llvm.call @trace_rec_read(%cpu, %seq, %rec) : (i64, i64, !llvm.ptr) -> i1
      %kr16 = layout.load %rec, @trace_rec::@kind : !llvm.ptr -> i16
      %kr = arith.extui %kr16 : i16 to i64
      %issample = arith.cmpi eq, %kr, %ksample : i64
      %isstack = arith.cmpi eq, %kr, %kstack : i64
      %part = arith.ori %issample, %isstack : i1
      %okp = arith.andi %ok, %part : i1
      // Stack records print with their sample.
      scf.if %okp {
        scf.if %issample {
          func.call @dump_sample(%ctx, %cpu, %seq, %rec) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
        }
      }
      %nonpart = arith.xori %part, %true : i1
      %okg = arith.andi %ok, %nonpart : i1
      scf.if %okg {
        %sc = llvm.mlir.addressof @s_cpu : !llvm.ptr
        %x0 = llvm.call @sh_puts(%ctx, %sc) : (!llvm.ptr, !llvm.ptr) -> i64
        %x1 = llvm.call @sh_putu(%ctx, %cpu) : (!llvm.ptr, i64) -> i64
        %sh = llvm.mlir.addressof @s_hash : !llvm.ptr
        %x2 = llvm.call @sh_puts(%ctx, %sh) : (!llvm.ptr, !llvm.ptr) -> i64
        %x3 = llvm.call @sh_putu(%ctx, %seq) : (!llvm.ptr, i64) -> i64
        %x4 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %t = layout.load %rec, @trace_rec::@tsc : !llvm.ptr -> i64
        %x5 = llvm.call @sh_putu(%ctx, %t) : (!llvm.ptr, i64) -> i64
        %x6 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %k16 = layout.load %rec, @trace_rec::@kind : !llvm.ptr -> i16
        %k = arith.extui %k16 : i16 to i64
        %kn = llvm.call @trace_kind_name(%k) : (i64) -> !llvm.ptr
        %x7 = llvm.call @sh_puts(%ctx, %kn) : (!llvm.ptr, !llvm.ptr) -> i64
        %sa = llvm.mlir.addressof @s_a : !llvm.ptr
        %x8 = llvm.call @sh_puts(%ctx, %sa) : (!llvm.ptr, !llvm.ptr) -> i64
        %a = layout.load %rec, @trace_rec::@a : !llvm.ptr -> i64
        %x9 = llvm.call @sh_puthex(%ctx, %a) : (!llvm.ptr, i64) -> i64
        %sb = llvm.mlir.addressof @s_b : !llvm.ptr
        %x10 = llvm.call @sh_puts(%ctx, %sb) : (!llvm.ptr, !llvm.ptr) -> i64
        %b = layout.load %rec, @trace_rec::@b : !llvm.ptr -> i64
        %x11 = llvm.call @sh_puthex(%ctx, %b) : (!llvm.ptr, i64) -> i64
        %istimer = arith.cmpi eq, %k, %ktimer : i64
        scf.if %istimer {
          %name = llvm.call @ksym_lookup(%a, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
          %z = llvm.mlir.zero : !llvm.ptr
          %has = llvm.icmp "ne" %name, %z : !llvm.ptr
          scf.if %has {
            %y0 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
            %y1 = llvm.call @sh_puts(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> i64
            %sx = llvm.mlir.addressof @s_plus : !llvm.ptr
            %y2 = llvm.call @sh_puts(%ctx, %sx) : (!llvm.ptr, !llvm.ptr) -> i64
            %off = llvm.load %offp : !llvm.ptr -> i64
            %y3 = llvm.call @sh_puthex(%ctx, %off) : (!llvm.ptr, i64) -> i64
          }
        }
        %x12 = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
      }
    }
    return
  }

  // The sample whose TRACE_SAMPLE record `rec` was read at `seq`: one line
  // when every TRACE_STACK record behind it is still in the ring.
  func.func private @dump_sample(%ctx: !llvm.ptr, %cpu: i64, %seq: i64, %rec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %depth = layout.constant @TRACE_SAMPLE_DEPTH
    %kstack = layout.constant @TRACE_STACK
    %rsz = layout.size @trace_rec
    %part = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ret = llvm.alloca %depth x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t = layout.load %rec, @trace_rec::@tsc : !llvm.ptr -> i64
    %rip = layout.load %rec, @trace_rec::@a : !llvm.ptr -> i64
    %n0 = layout.load %rec, @trace_rec::@b : !llvm.ptr -> i64
    %n = arith.minui %n0, %depth : i64
    %n1 = arith.addi %n, %c1 : i64
    %pairs = arith.divui %n1, %c2 : i64
    %whole = scf.for %i = %c0 to %pairs step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %s1 = arith.addi %seq, %c1 : i64
      %s = arith.addi %s1, %i : i64
      %got = llvm.call @trace_rec_read(%cpu, %s, %part) : (i64, i64, !llvm.ptr) -> i1
      %k16 = layout.load %part, @trace_rec::@kind : !llvm.ptr -> i16
      %k = arith.extui %k16 : i16 to i64
      %isst = arith.cmpi eq, %k, %kstack : i64
      %good = arith.andi %got, %isst : i1
      %a = layout.load %part, @trace_rec::@a : !llvm.ptr -> i64
      %b = layout.load %part, @trace_rec::@b : !llvm.ptr -> i64
      %j = arith.muli %i, %c2 : i64
      %pa = llvm.getelementptr %ret[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %a, %pa : i64, !llvm.ptr
      %j1 = arith.addi %j, %c1 : i64
      %pb = llvm.getelementptr %ret[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %b, %pb : i64, !llvm.ptr
      %acc1 = arith.andi %acc, %good : i1
      scf.yield %acc1 : i1
    }
    scf.if %whole {
      %m0 = llvm.mlir.addressof @s_samp : !llvm.ptr
      %x0 = llvm.call @sh_puts(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> i64
      %x1 = llvm.call @sh_putu(%ctx, %cpu) : (!llvm.ptr, i64) -> i64
      %m1 = llvm.mlir.addressof @s_tsc : !llvm.ptr
      %x2 = llvm.call @sh_puts(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> i64
      %x3 = llvm.call @sh_putu(%ctx, %t) : (!llvm.ptr, i64) -> i64
      %x4 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
      %x5 = llvm.call @sh_puthex(%ctx, %rip) : (!llvm.ptr, i64) -> i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %ret[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a = llvm.load %p : !llvm.ptr -> i64
        %y0 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %y1 = llvm.call @sh_puthex(%ctx, %a) : (!llvm.ptr, i64) -> i64
      }
      %x6 = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    }
    return
  }

  // TSC cycles to ns.
  func.func private @ns(%cycles: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %k = arith.constant 1000 : i64
    %m = arith.constant 1000000 : i64
    %hz = llvm.call @clock_tsc_hz() : () -> i64
    %khz0 = arith.divui %hz, %k : i64
    %khz = arith.maxui %khz0, %c1 : i64
    %p = arith.muli %cycles, %m : i64
    %r = arith.divui %p, %khz : i64
    return %r : i64
  }

  func.func private @lat_summary(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %p50 = arith.constant 500 : i64
    %p99 = arith.constant 990 : i64
    %pmax = arith.constant 1000 : i64
    %base = layout.constant @TRACE_LAT
    %nlk = layout.constant @TRACE_LAT_KINDS
    %err = scf.for %lk = %c0 to %nlk step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %kind = arith.addi %base, %lk : i64
      %name = llvm.call @trace_kind_name(%kind) : (i64) -> !llvm.ptr
      %x0 = llvm.call @sh_puts(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> i64
      %sn = llvm.mlir.addressof @s_n : !llvm.ptr
      %x1 = llvm.call @sh_puts(%ctx, %sn) : (!llvm.ptr, !llvm.ptr) -> i64
      %n = llvm.call @trace_lat_count(%lk) : (i64) -> i64
      %x2 = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
      %some = arith.cmpi ne, %n, %c0 : i64
      %q50 = llvm.call @trace_lat_quantile(%lk, %p50) : (i64, i64) -> i64
      %q99 = llvm.call @trace_lat_quantile(%lk, %p99) : (i64, i64) -> i64
      %qmx = llvm.call @trace_lat_quantile(%lk, %pmax) : (i64, i64) -> i64
      %m0 = arith.minsi %q50, %q99 : i64
      %qmin = arith.minsi %m0, %qmx : i64
      %valid = arith.cmpi sge, %qmin, %c0 : i64
      %show = arith.andi %some, %valid : i1
      scf.if %show {
        %s1 = llvm.mlir.addressof @s_p50 : !llvm.ptr
        %y0 = llvm.call @sh_puts(%ctx, %s1) : (!llvm.ptr, !llvm.ptr) -> i64
        %n50 = func.call @ns(%q50) : (i64) -> i64
        %y1 = llvm.call @sh_putu(%ctx, %n50) : (!llvm.ptr, i64) -> i64
        %s2 = llvm.mlir.addressof @s_p99 : !llvm.ptr
        %y2 = llvm.call @sh_puts(%ctx, %s2) : (!llvm.ptr, !llvm.ptr) -> i64
        %n99 = func.call @ns(%q99) : (i64) -> i64
        %y3 = llvm.call @sh_putu(%ctx, %n99) : (!llvm.ptr, i64) -> i64
        %s3 = llvm.mlir.addressof @s_max : !llvm.ptr
        %y4 = llvm.call @sh_puts(%ctx, %s3) : (!llvm.ptr, !llvm.ptr) -> i64
        %nmx = func.call @ns(%qmx) : (i64) -> i64
        %y5 = llvm.call @sh_putu(%ctx, %nmx) : (!llvm.ptr, i64) -> i64
        %s4 = llvm.mlir.addressof @s_ns : !llvm.ptr
        %y6 = llvm.call @sh_puts(%ctx, %s4) : (!llvm.ptr, !llvm.ptr) -> i64
      } else {
        %y = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
      }
      // No scratch sketch for a kind with samples: -ENOMEM.
      %enomem = arith.constant -12 : i64
      %oom = arith.cmpi eq, %qmin, %enomem : i64
      %acc1 = arith.select %oom, %enomem, %acc : i64
      scf.yield %acc1 : i64
    }
    %failed = arith.cmpi slt, %err, %c0 : i64
    %r = scf.if %failed -> (i64) {
      %nm = llvm.mlir.addressof @e_trace : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %nm, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func private @lat_cpu(%ctx: !llvm.ptr, %cpu: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sp = arith.constant 32 : i8
    %rsz = layout.size @trace_lat_rec
    %rec = llvm.alloca %rsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %last = layout.constant @TRACE_LAT_LAST
    %base = layout.constant @TRACE_LAT
    %h = llvm.call @trace_lat_head(%cpu) : (i64) -> i64
    %few = arith.cmpi ult, %h, %last : i64
    %back = arith.subi %h, %last : i64
    %from = arith.select %few, %c0, %back : i64
    scf.for %seq = %from to %h step %c1 : i64 {
      %ok = llvm.call @trace_lat_read(%cpu, %seq, %rec) : (i64, i64, !llvm.ptr) -> i1
      scf.if %ok {
        %sc = llvm.mlir.addressof @s_cpu : !llvm.ptr
        %x0 = llvm.call @sh_puts(%ctx, %sc) : (!llvm.ptr, !llvm.ptr) -> i64
        %x1 = llvm.call @sh_putu(%ctx, %cpu) : (!llvm.ptr, i64) -> i64
        %x2 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %lk32 = layout.load %rec, @trace_lat_rec::@kind : !llvm.ptr -> i32
        %lk = arith.extui %lk32 : i32 to i64
        %kind = arith.addi %base, %lk : i64
        %name = llvm.call @trace_kind_name(%kind) : (i64) -> !llvm.ptr
        %x3 = llvm.call @sh_puts(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> i64
        %x4 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        %cy = layout.load %rec, @trace_lat_rec::@cycles : !llvm.ptr -> i64
        %v = func.call @ns(%cy) : (i64) -> i64
        %x5 = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
        %s4 = llvm.mlir.addressof @s_ns : !llvm.ptr
        %x6 = llvm.call @sh_puts(%ctx, %s4) : (!llvm.ptr, !llvm.ptr) -> i64
      }
    }
    return %c0 : i64
  }

  func.func @sh_cmd_trace(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %np : i64, !llvm.ptr
    %ncp = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %ncp : !llvm.ptr -> i64
    %plain = arith.cmpi eq, %argc, %c1 : i64
    %two = arith.cmpi eq, %argc, %c2 : i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %many = arith.cmpi uge, %argc, %c3 : i64
    %s_on = llvm.mlir.addressof @s_on : !llvm.ptr
    %s_off = llvm.mlir.addressof @s_off : !llvm.ptr
    %s_period = llvm.mlir.addressof @s_period : !llvm.ptr
    %s_dump = llvm.mlir.addressof @s_dump : !llvm.ptr
    %s_lat = llvm.mlir.addressof @s_lat : !llvm.ptr
    %ison = llvm.call @sh_arg_is(%ctx, %c1, %s_on) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isoff = llvm.call @sh_arg_is(%ctx, %c1, %s_off) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isperiod = llvm.call @sh_arg_is(%ctx, %c1, %s_period) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isdump = llvm.call @sh_arg_is(%ctx, %c1, %s_dump) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %islat = llvm.call @sh_arg_is(%ctx, %c1, %s_lat) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %on = arith.andi %ison, %many : i1
    %off = arith.andi %isoff, %two : i1
    %period = arith.andi %isperiod, %three : i1
    %dumpall = arith.andi %isdump, %two : i1
    %dump1 = arith.andi %isdump, %three : i1
    %latall = arith.andi %islat, %two : i1
    %lat1 = arith.andi %islat, %three : i1
    %r = scf.if %plain -> (i64) {
      %v = func.call @status(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %r1 = scf.if %on -> (i64) {
        %bits = func.call @parse_kinds(%ctx) : (!llvm.ptr) -> i64
        %bad = arith.cmpi eq, %bits, %c0 : i64
        %v = scf.if %bad -> (i64) {
          %u = func.call @usage(%ctx) : (!llvm.ptr) -> i64
          scf.yield %u : i64
        } else {
          %old = llvm.call @trace_mask_get() : () -> i64
          %m = arith.ori %old, %bits : i64
          %s = func.call @set(%ctx, %m) : (!llvm.ptr, i64) -> i64
          scf.yield %s : i64
        }
        scf.yield %v : i64
      } else {
        %r2 = scf.if %off -> (i64) {
          %s = func.call @set(%ctx, %c0) : (!llvm.ptr, i64) -> i64
          scf.yield %s : i64
        } else {
          %r3 = scf.if %period -> (i64) {
            %ok_v, %ok_e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
            llvm.store %ok_v, %np : i64, !llvm.ptr
            %ok_z = arith.constant 0 : i64
            %ok = arith.cmpi eq, %ok_e, %ok_z : i64
            %v = scf.if %ok -> (i64) {
              %n = llvm.load %np : !llvm.ptr -> i64
              %e = llvm.call @trace_set_period(%n) : (i64) -> i64
              %bad = arith.cmpi slt, %e, %c0 : i64
              %w = scf.if %bad -> (i64) {
                %m = llvm.mlir.addressof @e_trace : !llvm.ptr
                %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
                scf.yield %f : i64
              } else {
                %s = func.call @status(%ctx) : (!llvm.ptr) -> i64
                scf.yield %s : i64
              }
              scf.yield %w : i64
            } else {
              %u = func.call @usage(%ctx) : (!llvm.ptr) -> i64
              scf.yield %u : i64
            }
            scf.yield %v : i64
          } else {
            %r4 = scf.if %dumpall -> (i64) {
              scf.for %cpu = %c0 to %ncpu step %c1 : i64 {
                func.call @dump_cpu(%ctx, %cpu) : (!llvm.ptr, i64) -> ()
              }
              scf.yield %c0 : i64
            } else {
              %r5 = scf.if %latall -> (i64) {
                %v = func.call @lat_summary(%ctx) : (!llvm.ptr) -> i64
                scf.yield %v : i64
              } else {
                %one = arith.ori %dump1, %lat1 : i1
                %ok0 = scf.if %one -> (i1) {
                  %w_v, %w_e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
                  llvm.store %w_v, %np : i64, !llvm.ptr
                  %w_z = arith.constant 0 : i64
                  %w = arith.cmpi eq, %w_e, %w_z : i64
                  scf.yield %w : i1
                } else {
                  %f = arith.constant false
                  scf.yield %f : i1
                }
                %cpu = llvm.load %np : !llvm.ptr -> i64
                %inr = arith.cmpi ult, %cpu, %ncpu : i64
                %ok = arith.andi %ok0, %inr : i1
                %r6 = scf.if %ok -> (i64) {
                  scf.if %dump1 {
                    func.call @dump_cpu(%ctx, %cpu) : (!llvm.ptr, i64) -> ()
                  } else {
                    %v = func.call @lat_cpu(%ctx, %cpu) : (!llvm.ptr, i64) -> i64
                  }
                  scf.yield %c0 : i64
                } else {
                  %u = func.call @usage(%ctx) : (!llvm.ptr) -> i64
                  scf.yield %u : i64
                }
                scf.yield %r6 : i64
              }
              scf.yield %r5 : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }
}
