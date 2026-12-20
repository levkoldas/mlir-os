// `obj` subcommands over object metadata (the subcommands neither
// apps/cmd_obj.mlir nor apps/cmd_objx.mlir take reach obj_meta; the rest
// go to obj_resid, apps/cmd_objr.mlir):
//   obj origin <id>          where the object came from (store/origin.mlir):
//                            `origin local`, or `origin volume 0x<vol> id
//                            0x<rid>` for an imported object
//   obj asset <id>           the object's asset class and chunk size and,
//                            for a typed asset, its descriptor
//                            (store/asset.mlir): `asset <class> chunk
//                            <KiB> KiB` then `fmt <f> <a> <b> <c>` or
//                            `descriptor none`
// Numbers parse as decimal or 0x hex.
// Complexity: as the store calls.
module {
  llvm.mlir.global internal constant @s_origin("origin\00")
  llvm.mlir.global internal constant @e_origin("obj origin\00")
  llvm.mlir.global internal constant @m_local("origin local\0A\00")
  llvm.mlir.global internal constant @m_vol("origin volume 0x\00")
  llvm.mlir.global internal constant @m_id(" id 0x\00")

  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @obj_resid(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @obj_origin(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_class(!llvm.ptr, i64) -> i64
  llvm.func @obj_asset_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @s_asset("asset\00")
  llvm.mlir.global internal constant @e_asset("obj asset\00")
  llvm.mlir.global internal constant @m_asset("asset \00")
  llvm.mlir.global internal constant @m_chunk(" chunk \00")
  llvm.mlir.global internal constant @m_kib(" KiB\0A\00")
  llvm.mlir.global internal constant @m_fmt("fmt \00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_nodesc("descriptor none\0A\00")
  // Asset class names by @ASSET_* (NUL-separated).
  llvm.mlir.global internal constant @w_class("bytes\00image\00audio\00video\00i64-column\00f64-column\00")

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

  func.func private @do_origin(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m = llvm.mlir.addressof @e_origin : !llvm.ptr
    %id, %e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %eok = arith.cmpi eq, %e, %c0 : i64
    %out = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
    %x = scf.if %eok -> (i64) {
      %g = llvm.call @obj_origin(%st, %id, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      scf.yield %e : i64
    }
    %imported = arith.cmpi eq, %x, %c1 : i64
    %local = arith.cmpi eq, %x, %c0 : i64
    scf.if %imported {
      %vol = llvm.load %out : !llvm.ptr -> i64
      %rp = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %rid = llvm.load %rp : !llvm.ptr -> i64
      %m1 = llvm.mlir.addressof @m_vol : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %a = llvm.call @sh_puthex(%ctx, %vol) : (!llvm.ptr, i64) -> i64
      %m2 = llvm.mlir.addressof @m_id : !llvm.ptr
      func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
      %b = llvm.call @sh_puthex(%ctx, %rid) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
    }
    scf.if %local {
      %m1 = llvm.mlir.addressof @m_local : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %r = func.call @status(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func private @do_asset(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m = llvm.mlir.addressof @e_asset : !llvm.ptr
    %id, %e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %eok = arith.cmpi eq, %e, %c0 : i64
    %cl = scf.if %eok -> (i64) {
      %x = llvm.call @obj_class(%st, %id) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %e : i64
    }
    %clok = arith.cmpi sge, %cl, %c0 : i64
    %r = scf.if %clok -> (i64) {
      // Chunk size: 64 KiB << (0 bytes and typed columns, 1 image, 2
      // audio and video); only media classes have descriptors.
      %kb = layout.constant @ASSET_BYTES
      %ki = layout.constant @ASSET_IMAGE
      %kcol = layout.constant @ASSET_COL_I64
      %isb0 = arith.cmpi eq, %cl, %kb : i64
      %iscol = arith.cmpi uge, %cl, %kcol : i64
      %isb = arith.ori %isb0, %iscol : i1
      %isi = arith.cmpi eq, %cl, %ki : i64
      %c64 = arith.constant 64 : i64
      %c128 = arith.constant 128 : i64
      %c256 = arith.constant 256 : i64
      %k0 = arith.select %isi, %c128, %c256 : i64
      %kib = arith.select %isb, %c64, %k0 : i64
      %m1 = llvm.mlir.addressof @m_asset : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %names = llvm.mlir.addressof @w_class : !llvm.ptr
      %nm = func.call @sh_word_nth(%names, %cl) : (!llvm.ptr, i64) -> !llvm.ptr
      func.call @str(%ctx, %nm) : (!llvm.ptr, !llvm.ptr) -> ()
      %m2 = llvm.mlir.addressof @m_chunk : !llvm.ptr
      func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
      %u = llvm.call @sh_putu(%ctx, %kib) : (!llvm.ptr, i64) -> i64
      %m3 = llvm.mlir.addressof @m_kib : !llvm.ptr
      func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
      %x = scf.if %isb -> (i64) {
        scf.yield %c0 : i64
      } else {
        %dsz = layout.size @asset_desc
        %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %g = llvm.call @obj_asset_get(%st, %id, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %has = arith.cmpi eq, %g, %c1 : i64
        %none = arith.cmpi eq, %g, %c0 : i64
        scf.if %has {
          %f = layout.load %d, @asset_desc::@fmt : !llvm.ptr -> i64
          %a = layout.load %d, @asset_desc::@a : !llvm.ptr -> i64
          %b = layout.load %d, @asset_desc::@b : !llvm.ptr -> i64
          %c = layout.load %d, @asset_desc::@c : !llvm.ptr -> i64
          %mf = llvm.mlir.addressof @m_fmt : !llvm.ptr
          func.call @str(%ctx, %mf) : (!llvm.ptr, !llvm.ptr) -> ()
          %u1 = llvm.call @sh_putu(%ctx, %f) : (!llvm.ptr, i64) -> i64
          %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
          func.call @str(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
          %u2 = llvm.call @sh_putu(%ctx, %a) : (!llvm.ptr, i64) -> i64
          func.call @str(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
          %u3 = llvm.call @sh_putu(%ctx, %b) : (!llvm.ptr, i64) -> i64
          func.call @str(%ctx, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
          %u4 = llvm.call @sh_putu(%ctx, %c) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        scf.if %none {
          %mn = llvm.mlir.addressof @m_nodesc : !llvm.ptr
          func.call @str(%ctx, %mn) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %gbad = arith.cmpi slt, %g, %c0 : i64
        %y = arith.select %gbad, %g, %c0 : i64
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %cl : i64
    }
    %st2 = func.call @status(%ctx, %m, %r) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %st2 : i64
  }

  // Subcommand by word 1 and word count; anything else goes to obj_resid.
  func.func @obj_meta(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %sor = llvm.mlir.addressof @s_origin : !llvm.ptr
    %isor = llvm.call @sh_arg_is(%ctx, %c1, %sor) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k1 = arith.andi %isor, %three : i1
    %sas = llvm.mlir.addressof @s_asset : !llvm.ptr
    %isas = llvm.call @sh_arg_is(%ctx, %c1, %sas) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k2 = arith.andi %isas, %three : i1
    %c2s = arith.constant 2 : i64
    %s1 = arith.select %k1, %c1, %c0 : i64
    %sub = arith.select %k2, %c2s, %s1 : i64
    %si = arith.index_cast %sub : i64 to index
    %x = scf.index_switch %si -> i64
    case 1 {
      %v = func.call @do_origin(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = func.call @do_asset(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    default {
      %v = llvm.call @obj_resid(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %x : i64
  }
}
