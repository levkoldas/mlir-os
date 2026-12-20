// `obj` subcommands over the resident name index and collection ownership
// (the subcommands apps/cmd_objm.mlir does not take reach obj_resid; the
// rest go to obj_col, apps/cmd_objc.mlir):
//   obj ls <path> <prefix>   the entries of a directory whose names start
//                            with <prefix>, `<name> 0x<id>` each
//                            (store/view.mlir view_list_prefix)
//   obj coll policy <shard> <coll> [none|root|traced]
//                            set (committed) or show a collection's
//                            ownership policy (store/gc.mlir):
//                            `policy <name>`
//   obj gc                   run a tracing collection now:
//                            `gc: marked <n> deleted <n>`
// Numbers parse as decimal or 0x hex.
// Complexity: as the store calls.
module {
  llvm.mlir.global internal constant @s_ls("ls\00")
  llvm.mlir.global internal constant @s_coll("coll\00")
  llvm.mlir.global internal constant @s_policy("policy\00")
  llvm.mlir.global internal constant @s_gc("gc\00")
  // Policy names by @CPOL_* (NUL-separated).
  llvm.mlir.global internal constant @w_pol("none\00root\00traced\00")
  llvm.mlir.global internal constant @e_ls("obj ls\00")
  llvm.mlir.global internal constant @e_policy("obj coll policy\00")
  llvm.mlir.global internal constant @e_gc("obj gc\00")
  llvm.mlir.global internal constant @m_sphex(" 0x\00")
  llvm.mlir.global internal constant @m_policy("policy \00")
  llvm.mlir.global internal constant @m_marked("gc: marked \00")
  llvm.mlir.global internal constant @m_deleted(" deleted \00")

  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @obj_col(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @view_resolve(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @view_list_prefix(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @coll_set_policy(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_policy(!llvm.ptr, i64, i64) -> i64
  llvm.func @store_trace_gc(!llvm.ptr, !llvm.ptr) -> i64

  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @sh_word_nth(!llvm.ptr, i64) -> !llvm.ptr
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

  // view_list_prefix callback: `<name> 0x<id>`.
  func.func private @cb_entry(%ctx: !llvm.ptr, %oid: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %w = llvm.call @sh_write(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %m = llvm.mlir.addressof @m_sphex : !llvm.ptr
    func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    %a = llvm.call @sh_puthex(%ctx, %oid) : (!llvm.ptr, i64) -> i64
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
  // obj ls <path> <prefix>
  func.func private @do_ls(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m = llvm.mlir.addressof @e_ls : !llvm.ptr
    %p = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %pl = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %dir = llvm.call @view_resolve(%st, %p, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sge, %dir, %c0 : i64
    %x = scf.if %ok -> (i64) {
      %q = llvm.call @sh_arg(%ctx, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
      %ql = llvm.call @sh_arglen(%ctx, %c3) : (!llvm.ptr, i64) -> i64
      %fp = work.fn_addr @cb_entry
      %n = llvm.call @view_list_prefix(%st, %dir, %q, %ql, %fp, %ctx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %n : i64
    } else {
      scf.yield %dir : i64
    }
    %r = func.call @status(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // obj coll policy <shard> <coll> [none|root|traced]
  func.func private @do_policy(%ctx: !llvm.ptr, %st: !llvm.ptr, %set: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %m = llvm.mlir.addressof @e_policy : !llvm.ptr
    %shard, %e1 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %coll, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %e = arith.minsi %e1, %e2 : i64
    %names = llvm.mlir.addressof @w_pol : !llvm.ptr
    // The policy word: its index in @w_pol, -1 none matches.
    %pol = scf.if %set -> (i64) {
      %w = scf.for %k = %c0 to %c3 step %c1 iter_args(%f = %cm1) -> (i64) : i64 {
        %nm = func.call @sh_word_nth(%names, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %is = llvm.call @sh_arg_is(%ctx, %c5, %nm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %g = arith.select %is, %k, %f : i64
        scf.yield %g : i64
      }
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    %polok = arith.cmpi sge, %pol, %c0 : i64
    %e3 = arith.select %polok, %e, %einval : i64
    %go = arith.cmpi eq, %e3, %c0 : i64
    %x = scf.if %go -> (i64) {
      %y = scf.if %set -> (i64) {
        %r = llvm.call @coll_set_policy(%st, %shard, %coll, %pol) : (!llvm.ptr, i64, i64, i64) -> i64
        %rok = arith.cmpi eq, %r, %c0 : i64
        %v = arith.select %rok, %pol, %r : i64
        scf.yield %v : i64
      } else {
        %r = llvm.call @coll_policy(%st, %shard, %coll) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %r : i64
      }
      %yok = arith.cmpi sge, %y, %c0 : i64
      scf.if %yok {
        %mp = llvm.mlir.addressof @m_policy : !llvm.ptr
        func.call @str(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
        %nm = func.call @sh_word_nth(%names, %y) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @str(%ctx, %nm) : (!llvm.ptr, !llvm.ptr) -> ()
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      scf.yield %y : i64
    } else {
      scf.yield %e3 : i64
    }
    %r2 = func.call @status(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r2 : i64
  }
  // obj gc
  func.func private @do_gc(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = llvm.mlir.addressof @e_gc : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %x = llvm.call @store_trace_gc(%st, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %x, %c0 : i64
    scf.if %ok {
      %mk = llvm.load %out : !llvm.ptr -> i64
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %sw = llvm.load %o1 : !llvm.ptr -> i64
      %m1 = llvm.mlir.addressof @m_marked : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %a = llvm.call @sh_putu(%ctx, %mk) : (!llvm.ptr, i64) -> i64
      %m2 = llvm.mlir.addressof @m_deleted : !llvm.ptr
      func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
      %b = llvm.call @sh_putu(%ctx, %sw) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    %r = func.call @status(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Subcommand by word 1 and word count; usage when none matches.
  func.func @obj_resid(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sls = llvm.mlir.addressof @s_ls : !llvm.ptr
    %scoll = llvm.mlir.addressof @s_coll : !llvm.ptr
    %spol = llvm.mlir.addressof @s_policy : !llvm.ptr
    %sgc = llvm.mlir.addressof @s_gc : !llvm.ptr
    %isls = llvm.call @sh_arg_is(%ctx, %c1, %sls) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iscoll = llvm.call @sh_arg_is(%ctx, %c1, %scoll) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ispol = llvm.call @sh_arg_is(%ctx, %c2, %spol) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isgc = llvm.call @sh_arg_is(%ctx, %c1, %sgc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2 = arith.cmpi eq, %argc, %c2 : i64
    %a4 = arith.cmpi eq, %argc, %c4 : i64
    %a5 = arith.cmpi eq, %argc, %c5 : i64
    %a6 = arith.cmpi eq, %argc, %c6 : i64
    %k1 = arith.andi %isls, %a4 : i1
    %cp = arith.andi %iscoll, %ispol : i1
    %k2 = arith.andi %cp, %a5 : i1
    %k3 = arith.andi %cp, %a6 : i1
    %k4 = arith.andi %isgc, %a2 : i1
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %s1 = arith.select %k1, %c1, %c0 : i64
    %s2 = arith.select %k2, %c2, %s1 : i64
    %s3 = arith.select %k3, %c3, %s2 : i64
    %sub = arith.select %k4, %c4, %s3 : i64
    %si = arith.index_cast %sub : i64 to index
    %x = scf.index_switch %si -> i64
    case 1 {
      %v = func.call @do_ls(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 2 {
      %f = arith.constant false
      %v = func.call @do_policy(%ctx, %st, %f) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      scf.yield %v : i64
    }
    case 3 {
      %t = arith.constant true
      %v = func.call @do_policy(%ctx, %st, %t) : (!llvm.ptr, !llvm.ptr, i1) -> i64
      scf.yield %v : i64
    }
    case 4 {
      %v = func.call @do_gc(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    default {
      %v = llvm.call @obj_col(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %x : i64
  }
}
