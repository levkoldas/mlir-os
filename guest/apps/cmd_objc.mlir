// `obj col` subcommands: typed column objects (store/tcol.mlir; the
// subcommands neither apps/cmd_obj.mlir, apps/cmd_objx.mlir,
// apps/cmd_objm.mlir nor apps/cmd_objr.mlir take reach obj_col):
//   obj col create i64|f64 <values...>   a new column of those values on
//                                        the next shard in turn, committed:
//                                        `created 0x<id> (<n> values)`
//   obj col append <id> <values...>      appended and committed:
//                                        `appended <n> values, <m> total`
//   obj col scan <id> <lo> <hi>          positions whose value lies in
//                                        [lo, hi] (encoded scan):
//                                        `matches <k>` then ` at <p>...`
//                                        for the first 32, ` ...` beyond
//   obj col sum <id>                     `sum <v> (<n> values)`: i64 sums
//                                        wrap, f64 sums add in position
//                                        order
//   obj col table <k> <values...>        a new typed table (store/
//                                        tcoltab.mlir) of k i64 columns,
//                                        the values row after row, on the
//                                        next shard in turn, committed:
//                                        `created 0x<id> (<r> rows)`;
//                                        `obj col append` adds whole rows
//   obj col scan <id> <lo> <hi> <col>    rows of a table whose column col
//                                        lies in [lo, hi]: `matches <k>`
//                                        then ` at <row>...`
//   obj col sum <id> <col>               `sum <v> (<r> rows)` of a table
//                                        column
//   obj col dev [auto|cpu|gpu]           the device decoding i64 blocks
//                                        for scans and sums (spec §41.4;
//                                        set first when given):
//                                        `device <mode>: gpu <n> blocks in
//                                        <r> runs, cpu <n> blocks, <f> runs
//                                        left to the cpu` (runs that could
//                                        not start or passed their wait
//                                        bound), the
//                                        cost model's ns per block (`cpu
//                                        scan <ns> sum <ns>, gpu scan <ns>
//                                        sum <ns>`), then `gpu: submit
//                                        <ns> ns, calibrated <ns> ns/block,
//                                        shaderInt64 <0|1>` or `gpu: none`
//   obj col dev wait <ms>                bound of a GPU run's wait (0: the
//                                        default, 2 s); a run past it is
//                                        left running and its window
//                                        decoded on the CPU
// i64 values are decimal or 0x hex with an optional minus sign, in the i64
// range; f64 values are decimal numbers (lib/parse/decbin.mlir f64_parse)
// and print in shortest round-trip form (lib/format/float.mlir).  Ids parse
// as decimal or 0x hex.  Anything else goes to obj_durable
// (apps/cmd_objp.mlir).
// Complexity: O(values) parsing plus the store calls.
module {
  llvm.mlir.global internal constant @s_col("col\00")
  llvm.mlir.global internal constant @s_create("create\00")
  llvm.mlir.global internal constant @s_append("append\00")
  llvm.mlir.global internal constant @s_scan("scan\00")
  llvm.mlir.global internal constant @s_sum("sum\00")
  llvm.mlir.global internal constant @s_table("table\00")
  llvm.mlir.global internal constant @e_table("obj col table\00")
  llvm.mlir.global internal constant @m_rows(" rows)\0A\00")
  llvm.mlir.global internal constant @s_dev("dev\00")
  llvm.mlir.global internal constant @s_auto("auto\00")
  llvm.mlir.global internal constant @s_cpu("cpu\00")
  llvm.mlir.global internal constant @s_gpu("gpu\00")
  llvm.mlir.global internal constant @s_i64("i64\00")
  llvm.mlir.global internal constant @s_f64("f64\00")
  llvm.mlir.global internal constant @e_create("obj col create\00")
  llvm.mlir.global internal constant @e_append("obj col append\00")
  llvm.mlir.global internal constant @e_scan("obj col scan\00")
  llvm.mlir.global internal constant @e_sum("obj col sum\00")
  llvm.mlir.global internal constant @e_dev("obj col dev\00")
  llvm.mlir.global internal constant @m_created("created 0x\00")
  llvm.mlir.global internal constant @m_open(" (\00")
  llvm.mlir.global internal constant @m_values(" values)\0A\00")
  llvm.mlir.global internal constant @m_appended("appended \00")
  llvm.mlir.global internal constant @m_total(" values, \00")
  llvm.mlir.global internal constant @m_totalend(" total\0A\00")
  llvm.mlir.global internal constant @m_matches("matches \00")
  llvm.mlir.global internal constant @m_at(" at\00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_more(" ...\00")
  llvm.mlir.global internal constant @m_sum("sum \00")
  llvm.mlir.global internal constant @m_device("device \00")
  llvm.mlir.global internal constant @m_gpublk(": gpu \00")
  llvm.mlir.global internal constant @m_in(" blocks in \00")
  llvm.mlir.global internal constant @m_runs(" runs, cpu \00")
  llvm.mlir.global internal constant @m_blocks(" blocks, \00")
  llvm.mlir.global internal constant @m_left(" runs left to the cpu\0A\00")
  llvm.mlir.global internal constant @s_wait("wait\00")
  llvm.mlir.global internal constant @m_nsblk("ns/block: cpu scan \00")
  llvm.mlir.global internal constant @m_nsum(" sum \00")
  llvm.mlir.global internal constant @m_ngpu(", gpu scan \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @m_submit("gpu: submit \00")
  llvm.mlir.global internal constant @m_cal(" ns, calibrated \00")
  llvm.mlir.global internal constant @m_int64(" ns/block, shaderInt64 \00")
  llvm.mlir.global internal constant @m_nogpu("gpu: none\0A\00")
  // Columns are created on the shards in turn.
  llvm.mlir.global internal @next_shard(0 : i64) {alignment = 8 : i64} : i64

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puti(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @f64_parse(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @f64_to_shortest(!llvm.ptr, f64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_class(!llvm.ptr, i64) -> i64
  llvm.func @obj_col_scan(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_col_sum(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_create_table(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_tab_scan(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_tab_sum(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @obj_durable(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcol_device(i64) -> i64
  llvm.func @tcol_device_stat(i64) -> i64
  llvm.func @vkc_set_wait(i64) -> i64

  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %nl = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    return
  }
  // Status of a failed call (err < 0) under msg, else 0.
  func.func private @status(%ctx: !llvm.ptr, %msg: !llvm.ptr, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %err, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %msg, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Word i as a value of the column type (f64 or i64) into *out (its bit
  // pattern): 0 | -EINVAL.
  func.func private @value(%ctx: !llvm.ptr, %i: i64, %isf: i1, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %al = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %r = scf.if %isf -> (i64) {
      %e = llvm.call @f64_parse(%a, %al, %c0, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %x = arith.select %ok, %c0, %einval : i64
      scf.yield %x : i64
    } else {
      // [-] magnitude: at most 2^63 when negative, 2^63 - 1 otherwise.
      %some = arith.cmpi ugt, %al, %c0 : i64
      %ch = scf.if %some -> (i8) {
        %b = llvm.load %a : !llvm.ptr -> i8
        scf.yield %b : i8
      } else {
        %z = arith.constant 0 : i8
        scf.yield %z : i8
      }
      %minus = arith.constant 45 : i8
      %neg = arith.cmpi eq, %ch, %minus : i8
      %skip = arith.extui %neg : i1 to i64
      %d = llvm.getelementptr %a[%skip] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dl = arith.subi %al, %skip : i64
      %p = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %p : i64, !llvm.ptr
      %e = llvm.call @sh_parse_u64(%d, %dl, %p) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %m = llvm.load %p : !llvm.ptr -> i64
      %lim = arith.constant -9223372036854775808 : i64
      %le = arith.cmpi ule, %m, %lim : i64
      %lt = arith.cmpi ult, %m, %lim : i64
      %fits = arith.select %neg, %le, %lt : i1
      %pok = arith.cmpi eq, %e, %c0 : i64
      %ok = arith.andi %pok, %fits : i1
      %nm = arith.subi %c0, %m : i64
      %v = arith.select %neg, %nm, %m : i64
      scf.if %ok {
        llvm.store %v, %out : i64, !llvm.ptr
      }
      %x = arith.select %ok, %c0, %einval : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Words from..argc-1 as values into buf: count | -EINVAL.
  func.func private @values(%ctx: !llvm.ptr, %from: i64, %isf: i1, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %n0 = arith.subi %argc, %from : i64
    %e = scf.for %k = %c0 to %n0 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %x = scf.if %ok -> (i64) {
        %i = arith.addi %from, %k : i64
        %p = llvm.getelementptr %buf[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %y = func.call @value(%ctx, %i, %isf, %p) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %x : i64
    }
    %bad = arith.cmpi ne, %e, %c0 : i64
    %r = arith.select %bad, %e, %n0 : i64
    return %r : i64
  }
  // Value buffer for words from..argc-1 (at least one slot).
  func.func private @valbuf(%ctx: !llvm.ptr, %from: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %n0 = arith.subi %argc, %from : i64
    %n = arith.maxsi %n0, %c1 : i64
    %b = arith.muli %n, %c8 : i64
    %p = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }
  // Column type of object id: (is f64, 0) | (false, -EINVAL (not a column)
  // | err).
  func.func private @coltype(%st: !llvm.ptr, %id: i64) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %cl = llvm.call @obj_class(%st, %id) : (!llvm.ptr, i64) -> i64
    %ki = layout.constant @ASSET_COL_I64
    %kf = layout.constant @ASSET_COL_F64
    %isi = arith.cmpi eq, %cl, %ki : i64
    %isf = arith.cmpi eq, %cl, %kf : i64
    %col = arith.ori %isi, %isf : i1
    %bad = arith.cmpi slt, %cl, %c0 : i64
    %e0 = arith.select %col, %c0, %einval : i64
    %e = arith.select %bad, %cl, %e0 : i64
    return %isf, %e : i1, i64
  }
  // Prints value bits v of the column type.
  func.func private @putval(%ctx: !llvm.ptr, %isf: i1, %v: i64) {
    %c32 = arith.constant 32 : i64
    scf.if %isf {
      %b = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
      %f = arith.bitcast %v : i64 to f64
      %n = llvm.call @f64_to_shortest(%b, %f) : (!llvm.ptr, f64) -> i64
      func.call @str(%ctx, %b) : (!llvm.ptr, !llvm.ptr) -> ()
    } else {
      %r = llvm.call @sh_puti(%ctx, %v) : (!llvm.ptr, i64) -> i64
    }
    return
  }

  func.func private @do_create(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = llvm.mlir.addressof @e_create : !llvm.ptr
    %si = llvm.mlir.addressof @s_i64 : !llvm.ptr
    %sf = llvm.mlir.addressof @s_f64 : !llvm.ptr
    %isi = llvm.call @sh_arg_is(%ctx, %c3, %si) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isf = llvm.call @sh_arg_is(%ctx, %c3, %sf) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %typed = arith.ori %isi, %isf : i1
    %buf = func.call @valbuf(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %n = scf.if %nobuf -> (i64) {
      scf.yield %enomem : i64
    } else {
      %x = scf.if %typed -> (i64) {
        %y = func.call @values(%ctx, %c4, %isf, %buf) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %x : i64
    }
    %nok = arith.cmpi sge, %n, %c0 : i64
    %r = scf.if %nok -> (i64) {
      %ng = llvm.mlir.addressof @next_shard : !llvm.ptr
      %k = llvm.atomicrmw add %ng, %c1 monotonic : !llvm.ptr, i64
      %nsh = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
      %shard = arith.remui %k, %nsh : i64
      %ki = layout.constant @ASSET_COL_I64
      %kf = layout.constant @ASSET_COL_F64
      %class = arith.select %isf, %kf, %ki : i64
      %len = arith.muli %n, %c8 : i64
      %id = llvm.call @obj_create_kind(%st, %shard, %class, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %idok = arith.cmpi sge, %id, %c0 : i64
      %x = scf.if %idok -> (i64) {
        %c = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
        %cok = arith.cmpi eq, %c, %c0 : i64
        scf.if %cok {
          %m1 = llvm.mlir.addressof @m_created : !llvm.ptr
          func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
          %m2 = llvm.mlir.addressof @m_open : !llvm.ptr
          func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
          %b = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
          %m3 = llvm.mlir.addressof @m_values : !llvm.ptr
          func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        scf.yield %c : i64
      } else {
        scf.yield %id : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %n : i64
    }
    scf.if %nobuf {
    } else {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    %st2 = func.call @status(%ctx, %m, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st2 : i64
  }

  // `obj col table <k> <values...>`.
  func.func private @do_table(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %m = llvm.mlir.addressof @e_table : !llvm.ptr
    %k, %e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %buf = func.call @valbuf(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %eok = arith.cmpi eq, %e, %c0 : i64
    %n = scf.if %nobuf -> (i64) {
      scf.yield %enomem : i64
    } else {
      %x = scf.if %eok -> (i64) {
        %y = func.call @values(%ctx, %c4, %false, %buf) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %x : i64
    }
    %nok = arith.cmpi sge, %n, %c0 : i64
    %r = scf.if %nok -> (i64) {
      %ng = llvm.mlir.addressof @next_shard : !llvm.ptr
      %t = llvm.atomicrmw add %ng, %c1 monotonic : !llvm.ptr, i64
      %nsh = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
      %shard = arith.remui %t, %nsh : i64
      %len = arith.muli %n, %c8 : i64
      %id = llvm.call @obj_create_table(%st, %shard, %k, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %idok = arith.cmpi sge, %id, %c0 : i64
      %x = scf.if %idok -> (i64) {
        %c = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
        %cok = arith.cmpi eq, %c, %c0 : i64
        scf.if %cok {
          %m1 = llvm.mlir.addressof @m_created : !llvm.ptr
          func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
          %m2 = llvm.mlir.addressof @m_open : !llvm.ptr
          func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
          %rows = arith.divui %n, %k : i64
          %b = llvm.call @sh_putu(%ctx, %rows) : (!llvm.ptr, i64) -> i64
          %m3 = llvm.mlir.addressof @m_rows : !llvm.ptr
          func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        scf.yield %c : i64
      } else {
        scf.yield %id : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %n : i64
    }
    scf.if %nobuf {
    } else {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    %st2 = func.call @status(%ctx, %m, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st2 : i64
  }

  func.func private @do_append(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c56 = arith.constant 56 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = llvm.mlir.addressof @e_append : !llvm.ptr
    %id, %e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %eok = arith.cmpi eq, %e, %c0 : i64
    %ct:2 = scf.if %eok -> (i1, i64) {
      %x:2 = func.call @coltype(%st, %id) : (!llvm.ptr, i64) -> (i1, i64)
      scf.yield %x#0, %x#1 : i1, i64
    } else {
      %f = arith.constant false
      scf.yield %f, %e : i1, i64
    }
    %buf = func.call @valbuf(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %ctok = arith.cmpi eq, %ct#1, %c0 : i64
    %n = scf.if %nobuf -> (i64) {
      scf.yield %enomem : i64
    } else {
      %x = scf.if %ctok -> (i64) {
        %y = func.call @values(%ctx, %c4, %ct#0, %buf) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %ct#1 : i64
      }
      scf.yield %x : i64
    }
    %nok = arith.cmpi sge, %n, %c0 : i64
    %r = scf.if %nok -> (i64) {
      %len = arith.muli %n, %c8 : i64
      %sz = llvm.call @obj_append(%st, %id, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %szok = arith.cmpi sge, %sz, %c0 : i64
      %x = scf.if %szok -> (i64) {
        %shard = arith.shrui %id, %c56 : i64
        %c = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
        %cok = arith.cmpi eq, %c, %c0 : i64
        scf.if %cok {
          %m1 = llvm.mlir.addressof @m_appended : !llvm.ptr
          func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
          %m2 = llvm.mlir.addressof @m_total : !llvm.ptr
          func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
          %c3s = arith.constant 3 : i64
          %tot = arith.shrui %sz, %c3s : i64
          %b = llvm.call @sh_putu(%ctx, %tot) : (!llvm.ptr, i64) -> i64
          %m3 = llvm.mlir.addressof @m_totalend : !llvm.ptr
          func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        scf.yield %c : i64
      } else {
        scf.yield %sz : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %n : i64
    }
    scf.if %nobuf {
    } else {
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    }
    %st2 = func.call @status(%ctx, %m, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st2 : i64
  }

  // `obj col scan <id> <lo> <hi> [<col>]`: a table's column col when tab.
  func.func private @do_scan(%ctx: !llvm.ptr, %st: !llvm.ptr, %tab: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %m = llvm.mlir.addressof @e_scan : !llvm.ptr
    %id, %e0 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %col, %ec = scf.if %tab -> (i64, i64) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c6) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %e = arith.minsi %e0, %ec : i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    %ct:2 = scf.if %eok -> (i1, i64) {
      %x:2 = func.call @coltype(%st, %id) : (!llvm.ptr, i64) -> (i1, i64)
      scf.yield %x#0, %x#1 : i1, i64
    } else {
      %f = arith.constant false
      scf.yield %f, %e : i1, i64
    }
    %bounds = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %hp = llvm.getelementptr %bounds[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ctok = arith.cmpi eq, %ct#1, %c0 : i64
    %pe = scf.if %ctok -> (i64) {
      %a = func.call @value(%ctx, %c4, %ct#0, %bounds) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
      %b = func.call @value(%ctx, %c5, %ct#0, %hp) : (!llvm.ptr, i64, i1, !llvm.ptr) -> i64
      %x = arith.minsi %a, %b : i64
      scf.yield %x : i64
    } else {
      scf.yield %ct#1 : i64
    }
    %peok = arith.cmpi eq, %pe, %c0 : i64
    %sel = llvm.alloca %c32 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = scf.if %peok -> (i64) {
      %lo = llvm.load %bounds : !llvm.ptr -> i64
      %hi = llvm.load %hp : !llvm.ptr -> i64
      %k = scf.if %tab -> (i64) {
        %y = llvm.call @obj_tab_scan(%st, %id, %col, %lo, %hi, %sel, %c32) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %y = llvm.call @obj_col_scan(%st, %id, %lo, %hi, %sel, %c32) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      %kok = arith.cmpi sge, %k, %c0 : i64
      scf.if %kok {
        %m1 = llvm.mlir.addressof @m_matches : !llvm.ptr
        func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_putu(%ctx, %k) : (!llvm.ptr, i64) -> i64
        %some = arith.cmpi ugt, %k, %c0 : i64
        scf.if %some {
          %m2 = llvm.mlir.addressof @m_at : !llvm.ptr
          func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %shown = arith.minui %k, %c32 : i64
        scf.for %i = %c0 to %shown step %c1 : i64 {
          %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
          func.call @str(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
          %p = llvm.getelementptr %sel[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %p : !llvm.ptr -> i64
          %u = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
        }
        %more = arith.cmpi ugt, %k, %c32 : i64
        scf.if %more {
          %m3 = llvm.mlir.addressof @m_more : !llvm.ptr
          func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      scf.yield %k : i64
    } else {
      scf.yield %pe : i64
    }
    %st2 = func.call @status(%ctx, %m, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st2 : i64
  }

  // `obj col sum <id> [<col>]`: a table's column col when tab.
  func.func private @do_sum(%ctx: !llvm.ptr, %st: !llvm.ptr, %tab: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %m = llvm.mlir.addressof @e_sum : !llvm.ptr
    %id, %e0 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %col, %ec = scf.if %tab -> (i64, i64) {
      %x:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %e = arith.minsi %e0, %ec : i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    %ct:2 = scf.if %eok -> (i1, i64) {
      %x:2 = func.call @coltype(%st, %id) : (!llvm.ptr, i64) -> (i1, i64)
      scf.yield %x#0, %x#1 : i1, i64
    } else {
      %f = arith.constant false
      scf.yield %f, %e : i1, i64
    }
    %ctok = arith.cmpi eq, %ct#1, %c0 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = scf.if %ctok -> (i64) {
      %n = scf.if %tab -> (i64) {
        %y = llvm.call @obj_tab_sum(%st, %id, %col, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        scf.yield %y : i64
      } else {
        %y = llvm.call @obj_col_sum(%st, %id, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %y : i64
      }
      %nok = arith.cmpi sge, %n, %c0 : i64
      scf.if %nok {
        %v = llvm.load %out : !llvm.ptr -> i64
        %m1 = llvm.mlir.addressof @m_sum : !llvm.ptr
        func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @putval(%ctx, %ct#0, %v) : (!llvm.ptr, i1, i64) -> ()
        %m2 = llvm.mlir.addressof @m_open : !llvm.ptr
        func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
        %mv = llvm.mlir.addressof @m_values : !llvm.ptr
        %mr = llvm.mlir.addressof @m_rows : !llvm.ptr
        %m3 = llvm.select %tab, %mr, %mv : i1, !llvm.ptr
        func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield %n : i64
    } else {
      scf.yield %ct#1 : i64
    }
    %st2 = func.call @status(%ctx, %m, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st2 : i64
  }

  // `obj col dev [auto|cpu|gpu]` (header).
  func.func private @do_dev(%ctx: !llvm.ptr) -> i64 {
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
    %einval = arith.constant -22 : i64
    %m = llvm.mlir.addressof @e_dev : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %set = arith.cmpi eq, %argc, %c4 : i64
    %bound = arith.cmpi eq, %argc, %c5 : i64
    %sa = llvm.mlir.addressof @s_auto : !llvm.ptr
    %sc = llvm.mlir.addressof @s_cpu : !llvm.ptr
    %sg = llvm.mlir.addressof @s_gpu : !llvm.ptr
    %r0 = scf.if %set -> (i64) {
      %ia = llvm.call @sh_arg_is(%ctx, %c3, %sa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %ic = llvm.call @sh_arg_is(%ctx, %c3, %sc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %ig = llvm.call @sh_arg_is(%ctx, %c3, %sg) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %m2 = arith.select %ig, %c2, %einval : i64
      %m1 = arith.select %ic, %c1, %m2 : i64
      %mode = arith.select %ia, %c0, %m1 : i64
      %known = arith.cmpi sge, %mode, %c0 : i64
      %x = scf.if %known -> (i64) {
        %o = llvm.call @tcol_device(%mode) : (i64) -> i64
        scf.yield %o : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %x : i64
    } else {
      %w = scf.if %bound -> (i64) {
        %swt = llvm.mlir.addressof @s_wait : !llvm.ptr
        %iw = llvm.call @sh_arg_is(%ctx, %c3, %swt) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %ms, %e = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
        %eok = arith.cmpi eq, %e, %c0 : i64
        %good = arith.andi %iw, %eok : i1
        %y = scf.if %good -> (i64) {
          %mega = arith.constant 1000000 : i64
          %ns = arith.muli %ms, %mega : i64
          %o = llvm.call @vkc_set_wait(%ns) : (i64) -> i64
          scf.yield %c0 : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %w : i64
    }
    %ok = arith.cmpi sge, %r0, %c0 : i64
    scf.if %ok {
      %mode = llvm.call @tcol_device_stat(%c0) : (i64) -> i64
      %ma = llvm.mlir.addressof @m_device : !llvm.ptr
      func.call @str(%ctx, %ma) : (!llvm.ptr, !llvm.ptr) -> ()
      %isc = arith.cmpi eq, %mode, %c1 : i64
      %isg = arith.cmpi eq, %mode, %c2 : i64
      %n1 = arith.select %isg, %sg, %sa : !llvm.ptr
      %name = arith.select %isc, %sc, %n1 : !llvm.ptr
      func.call @str(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> ()
      %gb = llvm.call @tcol_device_stat(%c1) : (i64) -> i64
      %cb = llvm.call @tcol_device_stat(%c2) : (i64) -> i64
      %gr = llvm.call @tcol_device_stat(%c3) : (i64) -> i64
      %mg = llvm.mlir.addressof @m_gpublk : !llvm.ptr
      %mi = llvm.mlir.addressof @m_in : !llvm.ptr
      %mr = llvm.mlir.addressof @m_runs : !llvm.ptr
      %mb = llvm.mlir.addressof @m_blocks : !llvm.ptr
      func.call @str(%ctx, %mg) : (!llvm.ptr, !llvm.ptr) -> ()
      %a1 = llvm.call @sh_putu(%ctx, %gb) : (!llvm.ptr, i64) -> i64
      func.call @str(%ctx, %mi) : (!llvm.ptr, !llvm.ptr) -> ()
      %a2 = llvm.call @sh_putu(%ctx, %gr) : (!llvm.ptr, i64) -> i64
      func.call @str(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
      %a3 = llvm.call @sh_putu(%ctx, %cb) : (!llvm.ptr, i64) -> i64
      func.call @str(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
      %c11 = arith.constant 11 : i64
      %fb = llvm.call @tcol_device_stat(%c11) : (i64) -> i64
      %a4 = llvm.call @sh_putu(%ctx, %fb) : (!llvm.ptr, i64) -> i64
      %ml = llvm.mlir.addressof @m_left : !llvm.ptr
      func.call @str(%ctx, %ml) : (!llvm.ptr, !llvm.ptr) -> ()
      %cs = llvm.call @tcol_device_stat(%c4) : (i64) -> i64
      %cu = llvm.call @tcol_device_stat(%c5) : (i64) -> i64
      %gs = llvm.call @tcol_device_stat(%c6) : (i64) -> i64
      %gu = llvm.call @tcol_device_stat(%c7) : (i64) -> i64
      %mn = llvm.mlir.addressof @m_nsblk : !llvm.ptr
      %mu = llvm.mlir.addressof @m_nsum : !llvm.ptr
      %mgs = llvm.mlir.addressof @m_ngpu : !llvm.ptr
      %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
      func.call @str(%ctx, %mn) : (!llvm.ptr, !llvm.ptr) -> ()
      %b1 = llvm.call @sh_putu(%ctx, %cs) : (!llvm.ptr, i64) -> i64
      func.call @str(%ctx, %mu) : (!llvm.ptr, !llvm.ptr) -> ()
      %b2 = llvm.call @sh_putu(%ctx, %cu) : (!llvm.ptr, i64) -> i64
      func.call @str(%ctx, %mgs) : (!llvm.ptr, !llvm.ptr) -> ()
      %b3 = llvm.call @sh_putu(%ctx, %gs) : (!llvm.ptr, i64) -> i64
      func.call @str(%ctx, %mu) : (!llvm.ptr, !llvm.ptr) -> ()
      %b4 = llvm.call @sh_putu(%ctx, %gu) : (!llvm.ptr, i64) -> i64
      func.call @str(%ctx, %nl) : (!llvm.ptr, !llvm.ptr) -> ()
      %sub = llvm.call @tcol_device_stat(%c8) : (i64) -> i64
      %hasg = arith.cmpi sge, %sub, %c0 : i64
      scf.if %hasg {
        %cal = llvm.call @tcol_device_stat(%c9) : (i64) -> i64
        %i64f = llvm.call @tcol_device_stat(%c10) : (i64) -> i64
        %ms = llvm.mlir.addressof @m_submit : !llvm.ptr
        %mc = llvm.mlir.addressof @m_cal : !llvm.ptr
        %m6 = llvm.mlir.addressof @m_int64 : !llvm.ptr
        func.call @str(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
        %d1 = llvm.call @sh_putu(%ctx, %sub) : (!llvm.ptr, i64) -> i64
        func.call @str(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
        %d2 = llvm.call @sh_putu(%ctx, %cal) : (!llvm.ptr, i64) -> i64
        func.call @str(%ctx, %m6) : (!llvm.ptr, !llvm.ptr) -> ()
        %d3 = llvm.call @sh_putu(%ctx, %i64f) : (!llvm.ptr, i64) -> i64
        func.call @str(%ctx, %nl) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %mx = llvm.mlir.addressof @m_nogpu : !llvm.ptr
        func.call @str(%ctx, %mx) : (!llvm.ptr, !llvm.ptr) -> ()
      }
    }
    %st2 = func.call @status(%ctx, %m, %r0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st2 : i64
  }

  // `obj col <sub> ...` by word 2 and word count; obj_durable when none
  // matches.
  func.func @obj_col(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %scol = llvm.mlir.addressof @s_col : !llvm.ptr
    %iscol = llvm.call @sh_arg_is(%ctx, %c1, %scol) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %sc = llvm.mlir.addressof @s_create : !llvm.ptr
    %sa = llvm.mlir.addressof @s_append : !llvm.ptr
    %ss = llvm.mlir.addressof @s_scan : !llvm.ptr
    %su = llvm.mlir.addressof @s_sum : !llvm.ptr
    %isc = llvm.call @sh_arg_is(%ctx, %c2, %sc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isa = llvm.call @sh_arg_is(%ctx, %c2, %sa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iss = llvm.call @sh_arg_is(%ctx, %c2, %ss) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isu = llvm.call @sh_arg_is(%ctx, %c2, %su) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %st0 = llvm.mlir.addressof @s_table : !llvm.ptr
    %ist = llvm.call @sh_arg_is(%ctx, %c2, %st0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %sd = llvm.mlir.addressof @s_dev : !llvm.ptr
    %isd = llvm.call @sh_arg_is(%ctx, %c2, %sd) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %eq3 = arith.cmpi eq, %argc, %c3 : i64
    %ge4 = arith.cmpi uge, %argc, %c4 : i64
    %ge5 = arith.cmpi uge, %argc, %c5 : i64
    %eq6 = arith.cmpi eq, %argc, %c6 : i64
    %eq7 = arith.cmpi eq, %argc, %c7 : i64
    %eq4 = arith.cmpi eq, %argc, %c4 : i64
    %eq5 = arith.cmpi eq, %argc, %c5 : i64
    %k1 = arith.andi %isc, %ge4 : i1
    %k2 = arith.andi %isa, %ge4 : i1
    %k3 = arith.andi %iss, %eq6 : i1
    %k4 = arith.andi %isu, %eq4 : i1
    %n340 = arith.ori %eq3, %eq4 : i1
    %n34 = arith.ori %n340, %eq5 : i1
    %k8 = arith.andi %isd, %n34 : i1
    %k5 = arith.andi %ist, %ge5 : i1
    %k6 = arith.andi %iss, %eq7 : i1
    %k7 = arith.andi %isu, %eq5 : i1
    %c8 = arith.constant 8 : i64
    %s8 = arith.select %k8, %c8, %c0 : i64
    %s7 = arith.select %k7, %c7, %s8 : i64
    %s6 = arith.select %k6, %c6, %s7 : i64
    %s5 = arith.select %k5, %c5, %s6 : i64
    %s4 = arith.select %k4, %c4, %s5 : i64
    %s3 = arith.select %k3, %c3, %s4 : i64
    %s2 = arith.select %k2, %c2, %s3 : i64
    %s1 = arith.select %k1, %c1, %s2 : i64
    %sub = arith.select %iscol, %s1, %c0 : i64
    %si = arith.index_cast %sub : i64 to index
    %x = scf.index_switch %si -> i64
    case 1 {
      %v = func.call @do_create(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = func.call @do_append(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 3 {
      %f = arith.constant false
      %v = func.call @do_scan(%ctx, %st, %f) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      scf.yield %v : i64
    }
    case 4 {
      %f = arith.constant false
      %v = func.call @do_sum(%ctx, %st, %f) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      scf.yield %v : i64
    }
    case 5 {
      %v = func.call @do_table(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 6 {
      %t = arith.constant true
      %v = func.call @do_scan(%ctx, %st, %t) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      scf.yield %v : i64
    }
    case 7 {
      %t = arith.constant true
      %v = func.call @do_sum(%ctx, %st, %t) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      scf.yield %v : i64
    }
    case 8 {
      %v = func.call @do_dev(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    }
    default {
      %v = llvm.call @obj_durable(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %x : i64
  }
}
