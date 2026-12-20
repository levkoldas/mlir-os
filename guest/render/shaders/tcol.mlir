// GPU decode of typed i64 column blocks fused with their consumers (spec
// §41.4, §14.1), authored in the MLIR `spirv` dialect and compiled at
// build time by `r0-gen spirv` into build/out/gen/spirv_tcol.mlir
// (@spv_tcol, @spv_tcol_words).  render/vkcompute.mlir makes the compute
// pipeline of it; store/tcol.mlir's obj_col_scan and obj_col_sum feed it.
// This file is not a guest module: build.sh prunes guest/render/shaders
// from the lowered sources.
//
// Input: one FastLanes frame-of-reference block of up to 1024 i64 values
// per workgroup (lib/compress/ffor.mlir, [F16]): code c = v - base in w
// bits (0..64), value i = row i / 16 of lane i mod 16, each lane's 64 rows
// packed LSB-first into w 64-bit lane words, lane word k of lane l at
// 64-bit word 16 k + l.  The kernel never materialises a decoded value
// outside registers: each invocation unpacks a code, adds it to its
// running code sum and compares it with the block's range predicate on
// the spot (the fused decode of [F08] ZipFlow and [F09] tile-based GPU
// decompression: decompression feeds the operator inside the same kernel,
// with the compressed tile staged in workgroup memory).
//
// Only 32-bit integer arithmetic is used: shaderInt64 is an optional
// Vulkan feature, and GPUs execute 64-bit integer operations as pairs of
// 32-bit ones anyway, so a 64-bit code is a (low, high) word pair, its
// extraction a funnel shift over three 32-bit lane-stream words, the sum
// an add with carry and the comparison lexicographic.

!u2 = vector<2xi32>
!v3 = vector<3xi32>
!inbuf = !spirv.struct<(!spirv.rtarray<!u2, stride=8> [0, NonWritable]), Block>
!outbuf = !spirv.struct<(!spirv.rtarray<i32, stride=4> [0]), Block>
!pin = !spirv.ptr<!inbuf, StorageBuffer>
!pout = !spirv.ptr<!outbuf, StorageBuffer>
!pk = !spirv.ptr<!spirv.array<2193 x i32>, Workgroup>
!w64 = !spirv.ptr<!spirv.array<64 x i32>, Workgroup>
!fi = !spirv.ptr<i32, Function>

spirv.module @tcol Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @lid built_in("LocalInvocationId") : !spirv.ptr<!v3, Input>
  spirv.GlobalVariable @wid built_in("WorkgroupId") : !spirv.ptr<!v3, Input>
  spirv.GlobalVariable @groups built_in("NumWorkgroups") : !spirv.ptr<!v3, Input>
  spirv.GlobalVariable @src bind(0, 0) : !pin
  spirv.GlobalVariable @dst bind(0, 1) : !pout
  spirv.GlobalVariable @pk : !pk
  spirv.GlobalVariable @bm : !w64
  spirv.GlobalVariable @slo : !w64
  spirv.GlobalVariable @shi : !w64

  //===-- memory accessors ------------------------------------------------===//

  spirv.func @rd(%i: i32) -> !u2 "None" {
    %k0 = spirv.Constant 0 : i32
    %b = spirv.mlir.addressof @src : !pin
    %p = spirv.AccessChain %b[%k0, %i] : !pin, i32, i32 -> !spirv.ptr<!u2, StorageBuffer>
    %v = spirv.Load "StorageBuffer" %p : !u2
    spirv.ReturnValue %v : !u2
  }
  spirv.func @wr(%i: i32, %v: i32) "None" {
    %k0 = spirv.Constant 0 : i32
    %b = spirv.mlir.addressof @dst : !pout
    %p = spirv.AccessChain %b[%k0, %i] : !pout, i32, i32 -> !spirv.ptr<i32, StorageBuffer>
    spirv.Store "StorageBuffer" %p, %v : i32
    spirv.Return
  }
  spirv.func @pk_ld(%i: i32) -> i32 "None" {
    %b = spirv.mlir.addressof @pk : !pk
    %p = spirv.AccessChain %b[%i] : !pk, i32 -> !spirv.ptr<i32, Workgroup>
    %v = spirv.Load "Workgroup" %p : i32
    spirv.ReturnValue %v : i32
  }
  spirv.func @pk_st(%i: i32, %v: i32) "None" {
    %b = spirv.mlir.addressof @pk : !pk
    %p = spirv.AccessChain %b[%i] : !pk, i32 -> !spirv.ptr<i32, Workgroup>
    spirv.Store "Workgroup" %p, %v : i32
    spirv.Return
  }
  spirv.func @bm_ld(%i: i32) -> i32 "None" {
    %b = spirv.mlir.addressof @bm : !w64
    %p = spirv.AccessChain %b[%i] : !w64, i32 -> !spirv.ptr<i32, Workgroup>
    %v = spirv.Load "Workgroup" %p : i32
    spirv.ReturnValue %v : i32
  }
  spirv.func @bm_st(%i: i32, %v: i32) "None" {
    %b = spirv.mlir.addressof @bm : !w64
    %p = spirv.AccessChain %b[%i] : !w64, i32 -> !spirv.ptr<i32, Workgroup>
    spirv.Store "Workgroup" %p, %v : i32
    spirv.Return
  }
  // The 64-bit partial sum of slot i of @slo / @shi.
  spirv.func @sum_ld(%i: i32) -> !u2 "None" {
    %l = spirv.mlir.addressof @slo : !w64
    %h = spirv.mlir.addressof @shi : !w64
    %pl = spirv.AccessChain %l[%i] : !w64, i32 -> !spirv.ptr<i32, Workgroup>
    %ph = spirv.AccessChain %h[%i] : !w64, i32 -> !spirv.ptr<i32, Workgroup>
    %vl = spirv.Load "Workgroup" %pl : i32
    %vh = spirv.Load "Workgroup" %ph : i32
    %r = spirv.CompositeConstruct %vl, %vh : (i32, i32) -> !u2
    spirv.ReturnValue %r : !u2
  }
  spirv.func @sum_st(%i: i32, %v: !u2) "None" {
    %l = spirv.mlir.addressof @slo : !w64
    %h = spirv.mlir.addressof @shi : !w64
    %pl = spirv.AccessChain %l[%i] : !w64, i32 -> !spirv.ptr<i32, Workgroup>
    %ph = spirv.AccessChain %h[%i] : !w64, i32 -> !spirv.ptr<i32, Workgroup>
    %vl = spirv.CompositeExtract %v[0 : i32] : !u2
    %vh = spirv.CompositeExtract %v[1 : i32] : !u2
    spirv.Store "Workgroup" %pl, %vl : i32
    spirv.Store "Workgroup" %ph, %vh : i32
    spirv.Return
  }

  //===-- 64-bit arithmetic on (low, high) pairs ---------------------------===//

  // a + b modulo 2^64.
  spirv.func @add64(%a: !u2, %b: !u2) -> !u2 "None" {
    %k0 = spirv.Constant 0 : i32
    %k1 = spirv.Constant 1 : i32
    %al = spirv.CompositeExtract %a[0 : i32] : !u2
    %ah = spirv.CompositeExtract %a[1 : i32] : !u2
    %bl = spirv.CompositeExtract %b[0 : i32] : !u2
    %bh = spirv.CompositeExtract %b[1 : i32] : !u2
    %l = spirv.IAdd %al, %bl : i32
    %wrap = spirv.ULessThan %l, %al : i32
    %c = spirv.Select %wrap, %k1, %k0 : i1, i32
    %h0 = spirv.IAdd %ah, %bh : i32
    %h = spirv.IAdd %h0, %c : i32
    %r = spirv.CompositeConstruct %l, %h : (i32, i32) -> !u2
    spirv.ReturnValue %r : !u2
  }
  // a >= b as unsigned 64-bit numbers.
  spirv.func @uge64(%a: !u2, %b: !u2) -> i1 "None" {
    %al = spirv.CompositeExtract %a[0 : i32] : !u2
    %ah = spirv.CompositeExtract %a[1 : i32] : !u2
    %bl = spirv.CompositeExtract %b[0 : i32] : !u2
    %bh = spirv.CompositeExtract %b[1 : i32] : !u2
    %gt = spirv.UGreaterThan %ah, %bh : i32
    %eq = spirv.IEqual %ah, %bh : i32
    %ge = spirv.UGreaterThanEqual %al, %bl : i32
    %e = spirv.LogicalAnd %eq, %ge : i1
    %r = spirv.LogicalOr %gt, %e : i1
    spirv.ReturnValue %r : i1
  }

  // The bits x contributes above a right shift by s of its lower
  // neighbour: x << (32 - s), 0 for s = 0 (a shift by 32 is undefined).
  spirv.func @spill(%x: i32, %s: i32) -> i32 "None" {
    %k0 = spirv.Constant 0 : i32
    %k32 = spirv.Constant 32 : i32
    %rs = spirv.ISub %k32, %s : i32
    %z = spirv.IEqual %s, %k0 : i32
    %rc = spirv.Select %z, %k0, %rs : i1, i32
    %v = spirv.ShiftLeftLogical %x, %rc : i32, i32
    %r = spirv.Select %z, %k0, %v : i1, i32
    spirv.ReturnValue %r : i32
  }
  spirv.func @fold4(%i: i32, %step: i32) -> !u2 "None" {
    %j = spirv.IAdd %i, %step : i32
    %k = spirv.IAdd %j, %step : i32
    %l = spirv.IAdd %k, %step : i32
    %a = spirv.FunctionCall @sum_ld(%i) : (i32) -> !u2
    %b = spirv.FunctionCall @sum_ld(%j) : (i32) -> !u2
    %c = spirv.FunctionCall @sum_ld(%k) : (i32) -> !u2
    %d = spirv.FunctionCall @sum_ld(%l) : (i32) -> !u2
    %ab = spirv.FunctionCall @add64(%a, %b) : (!u2, !u2) -> !u2
    %cd = spirv.FunctionCall @add64(%c, %d) : (!u2, !u2) -> !u2
    %total = spirv.FunctionCall @add64(%ab, %cd) : (!u2, !u2) -> !u2
    spirv.ReturnValue %total : !u2
  }
  spirv.func @fold8(%i: i32, %step: i32) -> !u2 "None" {
    %k4 = spirv.Constant 4 : i32
    %step4 = spirv.IMul %step, %k4 : i32
    %j = spirv.IAdd %i, %step4 : i32
    %a = spirv.FunctionCall @fold4(%i, %step) : (i32, i32) -> !u2
    %b = spirv.FunctionCall @fold4(%j, %step) : (i32, i32) -> !u2
    %total = spirv.FunctionCall @add64(%a, %b) : (!u2, !u2) -> !u2
    spirv.ReturnValue %total : !u2
  }

  spirv.func @ffor_block() "None" {
    %k0 = spirv.Constant 0 : i32
    %k1 = spirv.Constant 1 : i32
    %k2 = spirv.Constant 2 : i32
    %k3 = spirv.Constant 3 : i32
    %k4 = spirv.Constant 4 : i32
    %k5 = spirv.Constant 5 : i32
    %k8 = spirv.Constant 8 : i32
    %k15 = spirv.Constant 15 : i32
    %k16 = spirv.Constant 16 : i32
    %k17 = spirv.Constant 17 : i32
    %k31 = spirv.Constant 31 : i32
    %k32 = spirv.Constant 32 : i32
    %k34 = spirv.Constant 34 : i32
    %k64 = spirv.Constant 64 : i32
    %ones = spirv.Constant -1 : i32
    %z2 = spirv.Constant dense<0> : !u2
    %lidp = spirv.mlir.addressof @lid : !spirv.ptr<!v3, Input>
    %widp = spirv.mlir.addressof @wid : !spirv.ptr<!v3, Input>
    %lidv = spirv.Load "Input" %lidp : !v3
    %widv = spirv.Load "Input" %widp : !v3
    %t = spirv.CompositeExtract %lidv[0 : i32] : !v3
    %g = spirv.CompositeExtract %widv[0 : i32] : !v3
    %gp = spirv.mlir.addressof @groups : !spirv.ptr<!v3, Input>
    %gv = spirv.Load "Input" %gp : !v3
    %ng = spirv.CompositeExtract %gv[0 : i32] : !v3
    %db = spirv.IMul %g, %k4 : i32
    %i1 = spirv.IAdd %db, %k1 : i32
    %i2 = spirv.IAdd %db, %k2 : i32
    %i3 = spirv.IAdd %db, %k3 : i32
    %dw = spirv.FunctionCall @rd(%db) : (i32) -> !u2
    %dn = spirv.FunctionCall @rd(%i1) : (i32) -> !u2
    %run = spirv.FunctionCall @rd(%k1) : (i32) -> !u2
    %clo = spirv.FunctionCall @rd(%i2) : (i32) -> !u2
    %chi = spirv.FunctionCall @rd(%i3) : (i32) -> !u2
    %d0 = spirv.CompositeExtract %dw[0 : i32] : !u2
    %w = spirv.CompositeExtract %dw[1 : i32] : !u2
    %n = spirv.CompositeExtract %dn[0 : i32] : !u2
    %op = spirv.CompositeExtract %run[1 : i32] : !u2
    %scan = spirv.INotEqual %op, %k1 : i32
    %sum = spirv.INotEqual %op, %k0 : i32
    %words = spirv.IMul %w, %k16 : i32
    %last = spirv.IMul %w, %k34 : i32
    %iv = spirv.Variable : !fi
    spirv.Store "Function" %iv, %t : i32
    spirv.mlir.loop {
      spirv.Branch ^header
    ^header:
      %i = spirv.Load "Function" %iv : i32
      %more = spirv.ULessThan %i, %words : i32
      spirv.BranchConditional %more, ^body, ^merge
    ^body:
      %si = spirv.IAdd %d0, %i : i32
      %v = spirv.FunctionCall @rd(%si) : (i32) -> !u2
      %lo = spirv.CompositeExtract %v[0 : i32] : !u2
      %hi = spirv.CompositeExtract %v[1 : i32] : !u2
      %line = spirv.ShiftRightLogical %i, %k4 : i32, i32
      %lane = spirv.BitwiseAnd %i, %k15 : i32
      %start = spirv.IMul %line, %k34 : i32
      %a = spirv.IAdd %start, %lane : i32
      %b = spirv.IAdd %a, %k17 : i32
      spirv.FunctionCall @pk_st(%a, %lo) : (i32, i32) -> ()
      spirv.FunctionCall @pk_st(%b, %hi) : (i32, i32) -> ()
      spirv.Branch ^continue
    ^continue:
      %in = spirv.IAdd %i, %k64 : i32
      spirv.Store "Function" %iv, %in : i32
      spirv.Branch ^header
    ^merge:
      spirv.mlir.merge
    }
    %pad = spirv.ULessThan %t, %k16 : i32
    spirv.mlir.selection {
      spirv.BranchConditional %pad, ^zero, ^done
    ^zero:
      %end = spirv.IAdd %last, %t : i32
      spirv.FunctionCall @pk_st(%end, %k0) : (i32, i32) -> ()
      spirv.Branch ^done
    ^done:
      spirv.mlir.merge
    }
    spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>

    %base = spirv.IMul %t, %k16 : i32
    %left = spirv.ISub %n, %base : i32
    %count = spirv.GL.SClamp %left, %k0, %k16 : i32
    %p = spirv.IMul %t, %w : i32
    %q = spirv.ShiftRightLogical %p, %k5 : i32, i32
    %s = spirv.BitwiseAnd %p, %k31 : i32
    %r0 = spirv.IMul %q, %k17 : i32
    %next = spirv.IAdd %r0, %k17 : i32
    %after = spirv.IAdd %r0, %k34 : i32
    %r1 = spirv.GL.UMin %next, %last : i32
    %r2 = spirv.GL.UMin %after, %last : i32
    // Masks: low word (1 << w) - 1 below 32 bits, high word
    // (1 << (w - 32)) - 1 between 32 and 64 bits (0 up to 32), all ones
    // from 32 resp. 64.
    %wl = spirv.GL.UMin %w, %k31 : i32
    %ml0 = spirv.ShiftLeftLogical %k1, %wl : i32, i32
    %ml1 = spirv.ISub %ml0, %k1 : i32
    %wide = spirv.UGreaterThanEqual %w, %k32 : i32
    %ml = spirv.Select %wide, %ones, %ml1 : i1, i32
    %d = spirv.ISub %w, %k32 : i32
    %dc = spirv.GL.SClamp %d, %k0, %k31 : i32
    %mh0 = spirv.ShiftLeftLogical %k1, %dc : i32, i32
    %mh1 = spirv.ISub %mh0, %k1 : i32
    %full = spirv.UGreaterThanEqual %w, %k64 : i32
    %mh = spirv.Select %full, %ones, %mh1 : i1, i32
    %acc = spirv.Variable : !spirv.ptr<!u2, Function>
    %bits = spirv.Variable : !fi
    spirv.Store "Function" %acc, %z2 : !u2
    spirv.Store "Function" %bits, %k0 : i32
    spirv.Store "Function" %iv, %k0 : i32
    spirv.mlir.loop {
      spirv.Branch ^header
    ^header:
      %lane = spirv.Load "Function" %iv : i32
      %more = spirv.ULessThan %lane, %count : i32
      spirv.BranchConditional %more, ^body, ^merge
    ^body:
      %a = spirv.IAdd %r0, %lane : i32
      %b = spirv.IAdd %r1, %lane : i32
      %c = spirv.IAdd %r2, %lane : i32
      %x0 = spirv.FunctionCall @pk_ld(%a) : (i32) -> i32
      %x1 = spirv.FunctionCall @pk_ld(%b) : (i32) -> i32
      %x2 = spirv.FunctionCall @pk_ld(%c) : (i32) -> i32
      %a0 = spirv.ShiftRightLogical %x0, %s : i32, i32
      %a1 = spirv.FunctionCall @spill(%x1, %s) : (i32, i32) -> i32
      %lo = spirv.BitwiseOr %a0, %a1 : i32
      %b0 = spirv.ShiftRightLogical %x1, %s : i32, i32
      %b1 = spirv.FunctionCall @spill(%x2, %s) : (i32, i32) -> i32
      %hi = spirv.BitwiseOr %b0, %b1 : i32
      %rl = spirv.BitwiseAnd %lo, %ml : i32
      %rh = spirv.BitwiseAnd %hi, %mh : i32
      %code = spirv.CompositeConstruct %rl, %rh : (i32, i32) -> !u2
      spirv.mlir.selection {
        spirv.BranchConditional %sum, ^add, ^done
      ^add:
        %old = spirv.Load "Function" %acc : !u2
        %new = spirv.FunctionCall @add64(%old, %code) : (!u2, !u2) -> !u2
        spirv.Store "Function" %acc, %new : !u2
        spirv.Branch ^done
      ^done:
        spirv.mlir.merge
      }
      spirv.mlir.selection {
        spirv.BranchConditional %scan, ^match, ^done
      ^match:
        %ge = spirv.FunctionCall @uge64(%code, %clo) : (!u2, !u2) -> i1
        %le = spirv.FunctionCall @uge64(%chi, %code) : (!u2, !u2) -> i1
        %hit = spirv.LogicalAnd %ge, %le : i1
        %bit = spirv.Select %hit, %k1, %k0 : i1, i32
        %flag = spirv.ShiftLeftLogical %bit, %lane : i32, i32
        %old = spirv.Load "Function" %bits : i32
        %new = spirv.BitwiseOr %old, %flag : i32
        spirv.Store "Function" %bits, %new : i32
        spirv.Branch ^done
      ^done:
        spirv.mlir.merge
      }
      spirv.Branch ^continue
    ^continue:
      %ln = spirv.IAdd %lane, %k1 : i32
      spirv.Store "Function" %iv, %ln : i32
      spirv.Branch ^header
    ^merge:
      spirv.mlir.merge
    }
    spirv.mlir.selection {
      spirv.BranchConditional %scan, ^save, ^done
    ^save:
      %mask = spirv.Load "Function" %bits : i32
      spirv.FunctionCall @bm_st(%t, %mask) : (i32, i32) -> ()
      spirv.Branch ^done
    ^done:
      spirv.mlir.merge
    }
    spirv.mlir.selection {
      spirv.BranchConditional %sum, ^save, ^done
    ^save:
      %mine = spirv.Load "Function" %acc : !u2
      spirv.FunctionCall @sum_st(%t, %mine) : (i32, !u2) -> ()
      spirv.Branch ^done
    ^done:
      spirv.mlir.merge
    }
    spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>

    %bmwords = spirv.Select %scan, %k32, %k0 : i1, i32
    %sumwords = spirv.Select %sum, %k2, %k0 : i1, i32
    %stride = spirv.IAdd %bmwords, %sumwords : i32
    %ob = spirv.IMul %g, %stride : i32
    %low = spirv.ULessThan %t, %k32 : i32
    %emit = spirv.LogicalAnd %scan, %low : i1
    spirv.mlir.selection {
      spirv.BranchConditional %emit, ^out, ^done
    ^out:
      %even = spirv.IMul %t, %k2 : i32
      %odd = spirv.IAdd %even, %k1 : i32
      %l = spirv.FunctionCall @bm_ld(%even) : (i32) -> i32
      %h = spirv.FunctionCall @bm_ld(%odd) : (i32) -> i32
      %top = spirv.ShiftLeftLogical %h, %k16 : i32, i32
      %word = spirv.BitwiseOr %l, %top : i32
      %oi = spirv.IAdd %ob, %t : i32
      spirv.FunctionCall @wr(%oi, %word) : (i32, i32) -> ()
      spirv.Branch ^done
    ^done:
      spirv.mlir.merge
    }
    %first = spirv.IEqual %t, %k0 : i32
    spirv.mlir.selection {
      spirv.BranchConditional %sum, ^reduce, ^done
    ^reduce:
      %active = spirv.ULessThan %t, %k8 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %active, ^fold, ^folded
      ^fold:
        %partial = spirv.FunctionCall @fold8(%t, %k8) : (i32, i32) -> !u2
        spirv.FunctionCall @sum_st(%t, %partial) : (i32, !u2) -> ()
        spirv.Branch ^folded
      ^folded:
        spirv.mlir.merge
      }
      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
      spirv.mlir.selection {
        spirv.BranchConditional %first, ^total, ^written
      ^total:
        %tot = spirv.FunctionCall @fold8(%k0, %k1) : (i32, i32) -> !u2
        %tl = spirv.CompositeExtract %tot[0 : i32] : !u2
        %th = spirv.CompositeExtract %tot[1 : i32] : !u2
        %ol = spirv.IAdd %ob, %bmwords : i32
        %oh = spirv.IAdd %ol, %k1 : i32
        spirv.FunctionCall @wr(%ol, %tl) : (i32, i32) -> ()
        spirv.FunctionCall @wr(%oh, %th) : (i32, i32) -> ()
        spirv.Branch ^written
      ^written:
        spirv.mlir.merge
      }
      spirv.Branch ^done
    ^done:
      spirv.mlir.merge
    }
    spirv.mlir.selection {
      spirv.BranchConditional %first, ^complete, ^done
    ^complete:
      %end = spirv.IMul %ng, %stride : i32
      %stamp = spirv.IAdd %end, %g : i32
      %g1 = spirv.IAdd %g, %k1 : i32
      spirv.FunctionCall @wr(%stamp, %g1) : (i32, i32) -> ()
      spirv.Branch ^done
    ^done:
      spirv.mlir.merge
    }
    spirv.Return
  }

  spirv.EntryPoint "GLCompute" @ffor_block, @lid, @wid, @groups
  spirv.ExecutionMode @ffor_block "LocalSize", 64, 1, 1
}
