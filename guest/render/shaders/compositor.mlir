// The compositor's shaders for the Venus/Vulkan renderer (spec §16.2,
// §16.4), authored in the MLIR `spirv` dialect and compiled at build time
// by `r0-gen spirv` (compiler/tools/r0-gen: parse, verify, serialize with
// mlir::spirv::serialize, deserialize and re-verify the binary) into the
// guest data module build/out/gen/spirv.mlir (@spv_compositor, its word
// count @spv_compositor_words).  This file is not a guest module: build.sh
// prunes guest/render/shaders from the lowered sources.
//
// One SPIR-V 1.0 module (Vulkan 1.0 environment, capability Shader) holds
// every entry point; render/vkrender.mlir makes one VkShaderModule of it
// and one graphics pipeline per fragment entry point.  The interface is
// the GPU renderer's (render/gpurender.mlir, layout/virgl.mlir
// @gpur_vertex), so both backends draw the same vertex and draw lists:
//   vertex inputs (binding 0, stride 64, R32G32B32A32_SFLOAT each)
//     location 0 = (x, y, u, v): pixel position and texture coordinate
//     location 1 = colour: premultiplied, linear light
//     location 2, 3 = the draw's parameters a, b
//   push constant (vertex stage, 16 bytes): (2/W, 2/H, -1, -1), pixel to
//     clip space (Vulkan's y axis points down, so pixel row 0 is y = -1)
//   set 0 binding 0: uniform buffer (dynamic offset per draw) with the
//     draw's clip entry, 8 slots of 5 vec4 (layout/virgl.mlir
//     GPUR_CLIP_*): slot k is c[5k] = (lo, hi) of a rounded box, c[5k+1]
//     = (r + 1/2, box on, triangle on, slot active), c[5k+2..5k+4] = the
//     triangle's edges (n.x, n.y, c, 0)
//   set 1 bindings 0..2: combined image samplers (bindings 1, 2 only for
//     the Y'CbCr planes)
//   fragment output location 0 (and location 0 index 1, the second
//     colour of the dual-source blend, for lcd)
//
// Every fragment shader is the GPU form of a CPU coverage rule
// (render/canvas.mlir), evaluated at the pixel centre (the interpolated
// position of location 0), times the clip coverage (@clip_cov: the
// product over the active slots of the slot's anti-aliased rounded-box
// and triangle coverage, the nested clip masks of canvas_clip_shape):
//   fs_solid  rects and the background: colour x clip
//   fs_sdf    rounded rects and discs: clamp(r + 1/2 - |p - clamp(p, lo,
//             hi)|, 0, 1) with a = (lo, hi), b.x = r + 1/2: the box
//             filter of the Euclidean distance to the shape
//   fs_tri    triangles: min over the edges of clamp(n.p + c + 1/2, 0, 1),
//             edges (a.xy, a.z), (a.w, b.x, b.y), (b.z, b.w, u)
//   fs_line   Wu's split: 1 - |(p - a.xy) . a.zw|, the distance across
//             the line through the endpoint pixels' centres
//   fs_image  a premultiplied sRGB-encoded B8G8R8A8 texture, bilinear on
//             the encoded texels, then unpremultiplied, decoded and
//             premultiplied in linear light; with a.x = 1 a texture the
//             GPU drew through an sRGB view (encoded linear premultiplied
//             texels), bilinear on its encoded texels and decoded as
//             they are
//   fs_mask   colour x an R8 glyph-atlas texel (nearest)
//   fs_lcd    subpixel text: colour x per-channel coverage (an RGB atlas
//             texel), alpha x coverage as the second colour of the
//             dual-source blend (ONE, ONE_MINUS_SRC1_COLOR)
//   fs_ycbcr  planar Y'CbCr: a 4 x 4 grid of taps over the pixel's
//             footprint in the luma texture (the vertex colour's x, y:
//             luma texture coordinates per pixel, exact for the
//             axis-aligned image quads; the SPIR-V dialect has no
//             derivative instructions) averages each tap's nearest luma
//             sample with the chroma interpolated bilinearly at that
//             sample's centre (a = (luma w, h, 1 / (sx cw), 1 / (sy ch))),
//             then the BT.601 matrix of the range (b = (Y' offset, Y'
//             scale, chroma scale)), clamped and sRGB-decoded, opaque
// Colour policy (render/canvas.mlir): the target is a B8G8R8A8_SRGB
// image, so the blend unit decodes the destination, blends premultiplied
// source-over (ONE, ONE_MINUS_SRC_ALPHA) in linear light and re-encodes;
// texels are sRGB-encoded and decoded here (@srgb_dec, IEC 61966-2-1
// 5.2).  Texture lookups use an explicit level of detail 0 (no mipmaps),
// so none depends on derivatives.
// Cost: O(1) per vertex; per fragment O(active clip slots) plus O(1)
// (16 x 3 texture taps for fs_ycbcr).

!v2 = vector<2xf32>
!v3 = vector<3xf32>
!v4 = vector<4xf32>
!in4 = !spirv.ptr<vector<4xf32>, Input>
!out4 = !spirv.ptr<vector<4xf32>, Output>
!pcs = !spirv.struct<(vector<4xf32> [0]), Block>
!ubo = !spirv.struct<(!spirv.array<40 x vector<4xf32>, stride=16> [0]), Block>
!tex = !spirv.sampled_image<!spirv.image<f32, Dim2D, NoDepth, NonArrayed, SingleSampled, NeedSampler, Unknown>>

spirv.module @compositor Logical GLSL450 requires #spirv.vce<v1.0, [Shader], []> {
  // Vertex stage interface.
  spirv.GlobalVariable @a0 {location = 0 : i32} : !in4
  spirv.GlobalVariable @a1 {location = 1 : i32} : !in4
  spirv.GlobalVariable @a2 {location = 2 : i32} : !in4
  spirv.GlobalVariable @a3 {location = 3 : i32} : !in4
  spirv.GlobalVariable @pos built_in("Position") : !out4
  spirv.GlobalVariable @o0 {location = 0 : i32} : !out4
  spirv.GlobalVariable @o1 {location = 1 : i32} : !out4
  spirv.GlobalVariable @o2 {location = 2 : i32} : !out4
  spirv.GlobalVariable @o3 {location = 3 : i32} : !out4
  spirv.GlobalVariable @xf : !spirv.ptr<!pcs, PushConstant>

  // Fragment stage interface.
  spirv.GlobalVariable @i0 {location = 0 : i32} : !in4
  spirv.GlobalVariable @i1 {location = 1 : i32} : !in4
  spirv.GlobalVariable @i2 {location = 2 : i32} : !in4
  spirv.GlobalVariable @i3 {location = 3 : i32} : !in4
  spirv.GlobalVariable @col0 {location = 0 : i32} : !out4
  spirv.GlobalVariable @col1 {index = 1 : i32, location = 0 : i32} : !out4
  spirv.GlobalVariable @clip bind(0, 0) : !spirv.ptr<!ubo, Uniform>
  spirv.GlobalVariable @t0 bind(1, 0) : !spirv.ptr<!tex, UniformConstant>
  spirv.GlobalVariable @t1 bind(1, 1) : !spirv.ptr<!tex, UniformConstant>
  spirv.GlobalVariable @t2 bind(1, 2) : !spirv.ptr<!tex, UniformConstant>
  spirv.GlobalVariable @sg bind(2, 0) : !spirv.ptr<!tex, UniformConstant>

  //===-- vertex shader ---------------------------------------------------===//

  spirv.func @vs() "None" {
    %k0 = spirv.Constant 0 : i32
    %zero = spirv.Constant 0.0 : f32
    %one = spirv.Constant 1.0 : f32
    %a0p = spirv.mlir.addressof @a0 : !in4
    %a1p = spirv.mlir.addressof @a1 : !in4
    %a2p = spirv.mlir.addressof @a2 : !in4
    %a3p = spirv.mlir.addressof @a3 : !in4
    %a0 = spirv.Load "Input" %a0p : !v4
    %a1 = spirv.Load "Input" %a1p : !v4
    %a2 = spirv.Load "Input" %a2p : !v4
    %a3 = spirv.Load "Input" %a3p : !v4
    %xfp = spirv.mlir.addressof @xf : !spirv.ptr<!pcs, PushConstant>
    %xp = spirv.AccessChain %xfp[%k0] : !spirv.ptr<!pcs, PushConstant>, i32 -> !spirv.ptr<!v4, PushConstant>
    %x = spirv.Load "PushConstant" %xp : !v4
    %p = spirv.VectorShuffle [0 : i32, 1 : i32] %a0, %a0 : !v4, !v4 -> !v2
    %s = spirv.VectorShuffle [0 : i32, 1 : i32] %x, %x : !v4, !v4 -> !v2
    %o = spirv.VectorShuffle [2 : i32, 3 : i32] %x, %x : !v4, !v4 -> !v2
    %ps = spirv.FMul %p, %s : !v2
    %n = spirv.FAdd %ps, %o : !v2
    %nx = spirv.CompositeExtract %n[0 : i32] : !v2
    %ny = spirv.CompositeExtract %n[1 : i32] : !v2
    %clip = spirv.CompositeConstruct %nx, %ny, %zero, %one : (f32, f32, f32, f32) -> !v4
    %posp = spirv.mlir.addressof @pos : !out4
    spirv.Store "Output" %posp, %clip : !v4
    %o0p = spirv.mlir.addressof @o0 : !out4
    %o1p = spirv.mlir.addressof @o1 : !out4
    %o2p = spirv.mlir.addressof @o2 : !out4
    %o3p = spirv.mlir.addressof @o3 : !out4
    spirv.Store "Output" %o0p, %a0 : !v4
    spirv.Store "Output" %o1p, %a1 : !v4
    spirv.Store "Output" %o2p, %a2 : !v4
    spirv.Store "Output" %o3p, %a3 : !v4
    spirv.Return
  }

  //===-- fragment helpers ------------------------------------------------===//

  spirv.func @sat(%x: f32) -> f32 "None" {
    %zero = spirv.Constant 0.0 : f32
    %one = spirv.Constant 1.0 : f32
    %r = spirv.GL.FClamp %x, %zero, %one : f32
    spirv.ReturnValue %r : f32
  }

  // clamp(r - |p - clamp(p, lo, hi)|, 0, 1): the box-filter coverage of
  // the rounded box (lo, hi) widened by r - 1/2 at pixel centre p.
  spirv.func @box_cov(%p: !v2, %box: !v4, %r: f32) -> f32 "None" {
    %lo = spirv.VectorShuffle [0 : i32, 1 : i32] %box, %box : !v4, !v4 -> !v2
    %hi = spirv.VectorShuffle [2 : i32, 3 : i32] %box, %box : !v4, !v4 -> !v2
    %q = spirv.GL.FClamp %p, %lo, %hi : !v2
    %d = spirv.FSub %p, %q : !v2
    %dd = spirv.Dot %d, %d : !v2 -> f32
    %len = spirv.GL.Sqrt %dd : f32
    %e = spirv.FSub %r, %len : f32
    %c = spirv.FunctionCall @sat(%e) : (f32) -> f32
    spirv.ReturnValue %c : f32
  }

  // clamp(n.p + c + 1/2, 0, 1) of edge (n.x, n.y, c) at pixel centre p.
  spirv.func @edge_cov(%p: !v2, %nx: f32, %ny: f32, %c: f32) -> f32 "None" {
    %half = spirv.Constant 0.5 : f32
    %px = spirv.CompositeExtract %p[0 : i32] : !v2
    %py = spirv.CompositeExtract %p[1 : i32] : !v2
    %ax = spirv.FMul %px, %nx : f32
    %ay = spirv.FMul %py, %ny : f32
    %s0 = spirv.FAdd %ax, %ay : f32
    %s1 = spirv.FAdd %s0, %c : f32
    %s2 = spirv.FAdd %s1, %half : f32
    %r = spirv.FunctionCall @sat(%s2) : (f32) -> f32
    spirv.ReturnValue %r : f32
  }

  // Coverage of the triangle with edges e0, e1, e2 ((n.x, n.y, c, -)).
  spirv.func @tri_cov(%p: !v2, %e0: !v4, %e1: !v4, %e2: !v4) -> f32 "None" {
    %x0 = spirv.CompositeExtract %e0[0 : i32] : !v4
    %y0 = spirv.CompositeExtract %e0[1 : i32] : !v4
    %c0 = spirv.CompositeExtract %e0[2 : i32] : !v4
    %x1 = spirv.CompositeExtract %e1[0 : i32] : !v4
    %y1 = spirv.CompositeExtract %e1[1 : i32] : !v4
    %c1 = spirv.CompositeExtract %e1[2 : i32] : !v4
    %x2 = spirv.CompositeExtract %e2[0 : i32] : !v4
    %y2 = spirv.CompositeExtract %e2[1 : i32] : !v4
    %c2 = spirv.CompositeExtract %e2[2 : i32] : !v4
    %v0 = spirv.FunctionCall @edge_cov(%p, %x0, %y0, %c0) : (!v2, f32, f32, f32) -> f32
    %v1 = spirv.FunctionCall @edge_cov(%p, %x1, %y1, %c1) : (!v2, f32, f32, f32) -> f32
    %v2 = spirv.FunctionCall @edge_cov(%p, %x2, %y2, %c2) : (!v2, f32, f32, f32) -> f32
    %m0 = spirv.GL.FMin %v0, %v1 : f32
    %m1 = spirv.GL.FMin %m0, %v2 : f32
    spirv.ReturnValue %m1 : f32
  }

  // Slot entry c[i] of the draw's clip entry.
  spirv.func @clip_vec(%i: i32) -> !v4 "None" {
    %k0 = spirv.Constant 0 : i32
    %cp = spirv.mlir.addressof @clip : !spirv.ptr<!ubo, Uniform>
    %ep = spirv.AccessChain %cp[%k0, %i] : !spirv.ptr<!ubo, Uniform>, i32, i32 -> !spirv.ptr<!v4, Uniform>
    %v = spirv.Load "Uniform" %ep : !v4
    spirv.ReturnValue %v : !v4
  }

  // The product of the active clip slots' coverages at pixel centre p
  // (a uniform branch skips the inactive ones).
  spirv.func @clip_cov(%p: !v2) -> f32 "None" {
    %k0 = spirv.Constant 0 : i32
    %k1 = spirv.Constant 1 : i32
    %k2 = spirv.Constant 2 : i32
    %k3 = spirv.Constant 3 : i32
    %k4 = spirv.Constant 4 : i32
    %k5 = spirv.Constant 5 : i32
    %k8 = spirv.Constant 8 : i32
    %zero = spirv.Constant 0.0 : f32
    %one = spirv.Constant 1.0 : f32
    %acc = spirv.Variable init(%one) : !spirv.ptr<f32, Function>
    %kv = spirv.Variable init(%k0) : !spirv.ptr<i32, Function>
    spirv.mlir.loop {
      spirv.Branch ^header
    ^header:
      %k = spirv.Load "Function" %kv : i32
      %more = spirv.SLessThan %k, %k8 : i32
      spirv.BranchConditional %more, ^body, ^merge
    ^body:
      %b = spirv.IMul %k, %k5 : i32
      %b1 = spirv.IAdd %b, %k1 : i32
      %c1 = spirv.FunctionCall @clip_vec(%b1) : (i32) -> !v4
      %act = spirv.CompositeExtract %c1[3 : i32] : !v4
      %on = spirv.FOrdNotEqual %act, %zero : f32
      spirv.mlir.selection {
        spirv.BranchConditional %on, ^slot, ^done
      ^slot:
        %c0 = spirv.FunctionCall @clip_vec(%b) : (i32) -> !v4
        %b2 = spirv.IAdd %b, %k2 : i32
        %b3 = spirv.IAdd %b, %k3 : i32
        %b4 = spirv.IAdd %b, %k4 : i32
        %e0 = spirv.FunctionCall @clip_vec(%b2) : (i32) -> !v4
        %e1 = spirv.FunctionCall @clip_vec(%b3) : (i32) -> !v4
        %e2 = spirv.FunctionCall @clip_vec(%b4) : (i32) -> !v4
        %r = spirv.CompositeExtract %c1[0 : i32] : !v4
        %boxon = spirv.CompositeExtract %c1[1 : i32] : !v4
        %trion = spirv.CompositeExtract %c1[2 : i32] : !v4
        %bc = spirv.FunctionCall @box_cov(%p, %c0, %r) : (!v2, !v4, f32) -> f32
        %bm = spirv.GL.FMix %one : f32, %bc : f32, %boxon : f32 -> f32
        %tc = spirv.FunctionCall @tri_cov(%p, %e0, %e1, %e2) : (!v2, !v4, !v4, !v4) -> f32
        %tm = spirv.GL.FMix %one : f32, %tc : f32, %trion : f32 -> f32
        %a = spirv.Load "Function" %acc : f32
        %a1 = spirv.FMul %a, %bm : f32
        %a2 = spirv.FMul %a1, %tm : f32
        spirv.Store "Function" %acc, %a2 : f32
        spirv.Branch ^done
      ^done:
        spirv.mlir.merge
      }
      spirv.Branch ^continue
    ^continue:
      %kn = spirv.IAdd %k, %k1 : i32
      spirv.Store "Function" %kv, %kn : i32
      spirv.Branch ^header
    ^merge:
      spirv.mlir.merge
    }
    %res = spirv.Load "Function" %acc : f32
    spirv.ReturnValue %res : f32
  }

  // sRGB-encoded rgb to linear light (IEC 61966-2-1 5.2).
  spirv.func @srgb_dec(%c: !v3) -> !v3 "None" {
    %ks = spirv.Constant dense<0.9478673> : !v3
    %ko = spirv.Constant dense<0.0521327> : !v3
    %kg = spirv.Constant dense<2.4> : !v3
    %kl = spirv.Constant dense<0.0773994> : !v3
    %kt = spirv.Constant dense<0.04045> : !v3
    %m = spirv.FMul %c, %ks : !v3
    %b = spirv.FAdd %m, %ko : !v3
    %hi = spirv.GL.Pow %b, %kg : !v3
    %lo = spirv.FMul %c, %kl : !v3
    %sel = spirv.FOrdGreaterThan %c, %kt : !v3
    %r = spirv.Select %sel, %hi, %lo : vector<3xi1>, !v3
    spirv.ReturnValue %r : !v3
  }

  // The pixel centre (location 0's x, y).
  spirv.func @centre() -> !v2 "None" {
    %ip = spirv.mlir.addressof @i0 : !in4
    %i = spirv.Load "Input" %ip : !v4
    %p = spirv.VectorShuffle [0 : i32, 1 : i32] %i, %i : !v4, !v4 -> !v2
    spirv.ReturnValue %p : !v2
  }

  // Fragment inputs: location k.
  spirv.func @in0() -> !v4 "None" {
    %ip = spirv.mlir.addressof @i0 : !in4
    %v = spirv.Load "Input" %ip : !v4
    spirv.ReturnValue %v : !v4
  }

  spirv.func @in1() -> !v4 "None" {
    %ip = spirv.mlir.addressof @i1 : !in4
    %v = spirv.Load "Input" %ip : !v4
    spirv.ReturnValue %v : !v4
  }

  spirv.func @in2() -> !v4 "None" {
    %ip = spirv.mlir.addressof @i2 : !in4
    %v = spirv.Load "Input" %ip : !v4
    spirv.ReturnValue %v : !v4
  }

  spirv.func @in3() -> !v4 "None" {
    %ip = spirv.mlir.addressof @i3 : !in4
    %v = spirv.Load "Input" %ip : !v4
    spirv.ReturnValue %v : !v4
  }

  // Texture t of set 1 at uv, level 0.
  spirv.func @sample(%t: i32, %uv: !v2) -> !v4 "None" {
    %k0 = spirv.Constant 0 : i32
    %k1 = spirv.Constant 1 : i32
    %lod = spirv.Constant 0.0 : f32
    %p0 = spirv.mlir.addressof @t0 : !spirv.ptr<!tex, UniformConstant>
    %p1 = spirv.mlir.addressof @t1 : !spirv.ptr<!tex, UniformConstant>
    %p2 = spirv.mlir.addressof @t2 : !spirv.ptr<!tex, UniformConstant>
    %is0 = spirv.IEqual %t, %k0 : i32
    %is1 = spirv.IEqual %t, %k1 : i32
    %res = spirv.Variable : !spirv.ptr<!v4, Function>
    spirv.mlir.selection {
      spirv.BranchConditional %is0, ^s0, ^n0
    ^s0:
      %s0 = spirv.Load "UniformConstant" %p0 : !tex
      %v0 = spirv.ImageSampleExplicitLod %s0, %uv ["Lod"], %lod : !tex, !v2, f32 -> !v4
      spirv.Store "Function" %res, %v0 : !v4
      spirv.Branch ^done
    ^n0:
      spirv.mlir.selection {
        spirv.BranchConditional %is1, ^s1, ^s2
      ^s1:
        %s1 = spirv.Load "UniformConstant" %p1 : !tex
        %v1 = spirv.ImageSampleExplicitLod %s1, %uv ["Lod"], %lod : !tex, !v2, f32 -> !v4
        spirv.Store "Function" %res, %v1 : !v4
        spirv.Branch ^d1
      ^s2:
        %s2 = spirv.Load "UniformConstant" %p2 : !tex
        %v2 = spirv.ImageSampleExplicitLod %s2, %uv ["Lod"], %lod : !tex, !v2, f32 -> !v4
        spirv.Store "Function" %res, %v2 : !v4
        spirv.Branch ^d1
      ^d1:
        spirv.mlir.merge
      }
      spirv.Branch ^done
    ^done:
      spirv.mlir.merge
    }
    %r = spirv.Load "Function" %res : !v4
    spirv.ReturnValue %r : !v4
  }

  // Writes colour c times coverage k to location 0.
  spirv.func @emit(%c: !v4, %k: f32) "None" {
    %o = spirv.VectorTimesScalar %c, %k : (!v4, f32) -> !v4
    %op = spirv.mlir.addressof @col0 : !out4
    spirv.Store "Output" %op, %o : !v4
    spirv.Return
  }

  //===-- fragment shaders ------------------------------------------------===//

  spirv.func @fs_solid() "None" {
    %k1 = spirv.Constant 1 : i32
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %col = spirv.FunctionCall @in1() : () -> !v4
    spirv.FunctionCall @emit(%col, %cl) : (!v4, f32) -> ()
    spirv.Return
  }

  spirv.func @fs_sdf() "None" {
    %k1 = spirv.Constant 1 : i32
    %k2 = spirv.Constant 2 : i32
    %k3 = spirv.Constant 3 : i32
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %a = spirv.FunctionCall @in2() : () -> !v4
    %b = spirv.FunctionCall @in3() : () -> !v4
    %r = spirv.CompositeExtract %b[0 : i32] : !v4
    %cov = spirv.FunctionCall @box_cov(%p, %a, %r) : (!v2, !v4, f32) -> f32
    %k = spirv.FMul %cov, %cl : f32
    %col = spirv.FunctionCall @in1() : () -> !v4
    spirv.FunctionCall @emit(%col, %k) : (!v4, f32) -> ()
    spirv.Return
  }

  spirv.func @fs_tri() "None" {
    %k0 = spirv.Constant 0 : i32
    %k1 = spirv.Constant 1 : i32
    %k2 = spirv.Constant 2 : i32
    %k3 = spirv.Constant 3 : i32
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %a = spirv.FunctionCall @in2() : () -> !v4
    %b = spirv.FunctionCall @in3() : () -> !v4
    %ax = spirv.CompositeExtract %a[0 : i32] : !v4
    %ay = spirv.CompositeExtract %a[1 : i32] : !v4
    %az = spirv.CompositeExtract %a[2 : i32] : !v4
    %aw = spirv.CompositeExtract %a[3 : i32] : !v4
    %bx = spirv.CompositeExtract %b[0 : i32] : !v4
    %by = spirv.CompositeExtract %b[1 : i32] : !v4
    %bz = spirv.CompositeExtract %b[2 : i32] : !v4
    %bw = spirv.CompositeExtract %b[3 : i32] : !v4
    %u = spirv.CompositeExtract %i0[2 : i32] : !v4
    %v0 = spirv.FunctionCall @edge_cov(%p, %ax, %ay, %az) : (!v2, f32, f32, f32) -> f32
    %v1 = spirv.FunctionCall @edge_cov(%p, %aw, %bx, %by) : (!v2, f32, f32, f32) -> f32
    %v2 = spirv.FunctionCall @edge_cov(%p, %bz, %bw, %u) : (!v2, f32, f32, f32) -> f32
    %m0 = spirv.GL.FMin %v0, %v1 : f32
    %m1 = spirv.GL.FMin %m0, %v2 : f32
    %k = spirv.FMul %m1, %cl : f32
    %col = spirv.FunctionCall @in1() : () -> !v4
    spirv.FunctionCall @emit(%col, %k) : (!v4, f32) -> ()
    spirv.Return
  }

  spirv.func @fs_line() "None" {
    %k1 = spirv.Constant 1 : i32
    %k2 = spirv.Constant 2 : i32
    %one = spirv.Constant 1.0 : f32
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %a = spirv.FunctionCall @in2() : () -> !v4
    %o = spirv.VectorShuffle [0 : i32, 1 : i32] %a, %a : !v4, !v4 -> !v2
    %n = spirv.VectorShuffle [2 : i32, 3 : i32] %a, %a : !v4, !v4 -> !v2
    %d = spirv.FSub %p, %o : !v2
    %t = spirv.Dot %d, %n : !v2 -> f32
    %at = spirv.GL.FAbs %t : f32
    %e = spirv.FSub %one, %at : f32
    %cov = spirv.FunctionCall @sat(%e) : (f32) -> f32
    %k = spirv.FMul %cov, %cl : f32
    %col = spirv.FunctionCall @in1() : () -> !v4
    spirv.FunctionCall @emit(%col, %k) : (!v4, f32) -> ()
    spirv.Return
  }

  spirv.func @fs_image() "None" {
    %k0 = spirv.Constant 0 : i32
    %eps = spirv.Constant 0.000001 : f32
    %one = spirv.Constant 1.0 : f32
    %ones = spirv.Constant dense<1.0> : !v3
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %uv = spirv.VectorShuffle [2 : i32, 3 : i32] %i0, %i0 : !v4, !v4 -> !v2
    %t = spirv.FunctionCall @sample(%k0, %uv) : (i32, !v2) -> !v4
    %ta = spirv.CompositeExtract %t[3 : i32] : !v4
    // a.x = 1: the texels are encoded linear premultiplied values (a
    // texture the GPU drew), decoded as they are; else unpremultiplied
    // first.
    %i2 = spirv.FunctionCall @in2() : () -> !v4
    %gl = spirv.CompositeExtract %i2[0 : i32] : !v4
    %am0 = spirv.GL.FMax %ta, %eps : f32
    %am = spirv.GL.FMix %am0 : f32, %one : f32, %gl : f32 -> f32
    %ia = spirv.FDiv %one, %am : f32
    %rgb = spirv.VectorShuffle [0 : i32, 1 : i32, 2 : i32] %t, %t : !v4, !v4 -> !v3
    %un = spirv.VectorTimesScalar %rgb, %ia : (!v3, f32) -> !v3
    %uc = spirv.GL.FMin %un, %ones : !v3
    %lin = spirv.FunctionCall @srgb_dec(%uc) : (!v3) -> !v3
    %col = spirv.FunctionCall @in1() : () -> !v4
    %op = spirv.CompositeExtract %col[3 : i32] : !v4
    %k = spirv.FMul %cl, %op : f32
    %w = spirv.FMul %ta, %k : f32
    %cw = spirv.GL.FMix %w : f32, %k : f32, %gl : f32 -> f32
    %lw = spirv.VectorTimesScalar %lin, %cw : (!v3, f32) -> !v3
    %r = spirv.CompositeExtract %lw[0 : i32] : !v3
    %g = spirv.CompositeExtract %lw[1 : i32] : !v3
    %b = spirv.CompositeExtract %lw[2 : i32] : !v3
    %o = spirv.CompositeConstruct %r, %g, %b, %w : (f32, f32, f32, f32) -> !v4
    spirv.FunctionCall @emit(%o, %one) : (!v4, f32) -> ()
    spirv.Return
  }

  spirv.func @fs_mask() "None" {
    %k0 = spirv.Constant 0 : i32
    %k1 = spirv.Constant 1 : i32
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %uv = spirv.VectorShuffle [2 : i32, 3 : i32] %i0, %i0 : !v4, !v4 -> !v2
    %t = spirv.FunctionCall @sample(%k0, %uv) : (i32, !v2) -> !v4
    %m = spirv.CompositeExtract %t[0 : i32] : !v4
    %k = spirv.FMul %m, %cl : f32
    %col = spirv.FunctionCall @in1() : () -> !v4
    spirv.FunctionCall @emit(%col, %k) : (!v4, f32) -> ()
    spirv.Return
  }

  spirv.func @fs_lcd() "None" {
    %k0 = spirv.Constant 0 : i32
    %k1 = spirv.Constant 1 : i32
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %uv = spirv.VectorShuffle [2 : i32, 3 : i32] %i0, %i0 : !v4, !v4 -> !v2
    %t = spirv.FunctionCall @sample(%k0, %uv) : (i32, !v2) -> !v4
    %cov3 = spirv.VectorShuffle [0 : i32, 1 : i32, 2 : i32] %t, %t : !v4, !v4 -> !v3
    %cov = spirv.VectorTimesScalar %cov3, %cl : (!v3, f32) -> !v3
    %col = spirv.FunctionCall @in1() : () -> !v4
    %rgb = spirv.VectorShuffle [0 : i32, 1 : i32, 2 : i32] %col, %col : !v4, !v4 -> !v3
    %a = spirv.CompositeExtract %col[3 : i32] : !v4
    %c = spirv.FMul %rgb, %cov : !v3
    %w = spirv.VectorTimesScalar %cov, %a : (!v3, f32) -> !v3
    %cr = spirv.CompositeExtract %c[0 : i32] : !v3
    %cg = spirv.CompositeExtract %c[1 : i32] : !v3
    %cb = spirv.CompositeExtract %c[2 : i32] : !v3
    %wr = spirv.CompositeExtract %w[0 : i32] : !v3
    %wg = spirv.CompositeExtract %w[1 : i32] : !v3
    %wb = spirv.CompositeExtract %w[2 : i32] : !v3
    %o0 = spirv.CompositeConstruct %cr, %cg, %cb, %a : (f32, f32, f32, f32) -> !v4
    %o1 = spirv.CompositeConstruct %wr, %wg, %wb, %a : (f32, f32, f32, f32) -> !v4
    %op0 = spirv.mlir.addressof @col0 : !out4
    %op1 = spirv.mlir.addressof @col1 : !out4
    spirv.Store "Output" %op0, %o0 : !v4
    spirv.Store "Output" %op1, %o1 : !v4
    spirv.Return
  }

  spirv.func @fs_ycbcr() "None" {
    %k0 = spirv.Constant 0 : i32
    %k1 = spirv.Constant 1 : i32
    %k2 = spirv.Constant 2 : i32
    %k3 = spirv.Constant 3 : i32
    %k16 = spirv.Constant 16 : i32
    %zero = spirv.Constant 0.0 : f32
    %one = spirv.Constant 1.0 : f32
    %quarter = spirv.Constant 0.25 : f32
    %first = spirv.Constant -0.375 : f32
    %half2 = spirv.Constant dense<0.5> : !v2
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %fp = spirv.FunctionCall @in1() : () -> !v4
    %a = spirv.FunctionCall @in2() : () -> !v4
    %b = spirv.FunctionCall @in3() : () -> !v4
    %uv = spirv.VectorShuffle [2 : i32, 3 : i32] %i0, %i0 : !v4, !v4 -> !v2
    %foot = spirv.VectorShuffle [0 : i32, 1 : i32] %fp, %fp : !v4, !v4 -> !v2
    %lsize = spirv.VectorShuffle [0 : i32, 1 : i32] %a, %a : !v4, !v4 -> !v2
    %cscale = spirv.VectorShuffle [2 : i32, 3 : i32] %a, %a : !v4, !v4 -> !v2
    %zero3 = spirv.Constant dense<0.0> : !v3
    %sum = spirv.Variable init(%zero3) : !spirv.ptr<!v3, Function>
    %kv = spirv.Variable init(%k0) : !spirv.ptr<i32, Function>
    spirv.mlir.loop {
      spirv.Branch ^header
    ^header:
      %k = spirv.Load "Function" %kv : i32
      %more = spirv.SLessThan %k, %k16 : i32
      spirv.BranchConditional %more, ^body, ^merge
    ^body:
      // Tap (i, j) = (k / 4, k % 4) at offsets -3/8 + i / 4, -3/8 + j / 4
      // of the footprint.
      %i = spirv.ShiftRightArithmetic %k, %k2 : i32, i32
      %j = spirv.BitwiseAnd %k, %k3 : i32
      %fi = spirv.ConvertSToF %i : i32 to f32
      %fj = spirv.ConvertSToF %j : i32 to f32
      %oi0 = spirv.FMul %fi, %quarter : f32
      %oj0 = spirv.FMul %fj, %quarter : f32
      %oi = spirv.FAdd %oi0, %first : f32
      %oj = spirv.FAdd %oj0, %first : f32
      %off = spirv.CompositeConstruct %oi, %oj : (f32, f32) -> !v2
      %of = spirv.FMul %off, %foot : !v2
      %tc = spirv.FAdd %of, %uv : !v2
      %ly = spirv.FunctionCall @sample(%k0, %tc) : (i32, !v2) -> !v4
      // Chroma at the luma sample's centre.
      %tx = spirv.FMul %tc, %lsize : !v2
      %tf = spirv.GL.Floor %tx : !v2
      %th = spirv.FAdd %tf, %half2 : !v2
      %cc = spirv.FMul %th, %cscale : !v2
      %cbv = spirv.FunctionCall @sample(%k1, %cc) : (i32, !v2) -> !v4
      %crv = spirv.FunctionCall @sample(%k2, %cc) : (i32, !v2) -> !v4
      %y = spirv.CompositeExtract %ly[0 : i32] : !v4
      %cb = spirv.CompositeExtract %cbv[0 : i32] : !v4
      %cr = spirv.CompositeExtract %crv[0 : i32] : !v4
      %tap = spirv.CompositeConstruct %y, %cb, %cr : (f32, f32, f32) -> !v3
      %s = spirv.Load "Function" %sum : !v3
      %s1 = spirv.FAdd %s, %tap : !v3
      spirv.Store "Function" %sum, %s1 : !v3
      spirv.Branch ^continue
    ^continue:
      %kn = spirv.IAdd %k, %k1 : i32
      spirv.Store "Function" %kv, %kn : i32
      spirv.Branch ^header
    ^merge:
      spirv.mlir.merge
    }
    %tot = spirv.Load "Function" %sum : !v3
    %avg16 = spirv.Constant 0.0625 : f32
    %avg = spirv.VectorTimesScalar %tot, %avg16 : (!v3, f32) -> !v3
    %ya = spirv.CompositeExtract %avg[0 : i32] : !v3
    %cba = spirv.CompositeExtract %avg[1 : i32] : !v3
    %cra = spirv.CompositeExtract %avg[2 : i32] : !v3
    %yoff = spirv.CompositeExtract %b[0 : i32] : !v4
    %yscale = spirv.CompositeExtract %b[1 : i32] : !v4
    %cscl = spirv.CompositeExtract %b[2 : i32] : !v4
    %cmid = spirv.Constant 0.5019608 : f32
    %y0 = spirv.FSub %ya, %yoff : f32
    %yy = spirv.FMul %y0, %yscale : f32
    %cb0 = spirv.FSub %cba, %cmid : f32
    %cbb = spirv.FMul %cb0, %cscl : f32
    %cr0 = spirv.FSub %cra, %cmid : f32
    %crr = spirv.FMul %cr0, %cscl : f32
    // BT.601: R = Y + 1.402 Cr, G = Y - 0.344136 Cb - 0.714136 Cr,
    // B = Y + 1.772 Cb.
    %m0 = spirv.Constant 1.402 : f32
    %m1 = spirv.Constant -0.344136 : f32
    %m2 = spirv.Constant -0.714136 : f32
    %m3 = spirv.Constant 1.772 : f32
    %rr0 = spirv.FMul %crr, %m0 : f32
    %rr = spirv.FAdd %rr0, %yy : f32
    %gg0 = spirv.FMul %cbb, %m1 : f32
    %gg1 = spirv.FAdd %gg0, %yy : f32
    %gg2 = spirv.FMul %crr, %m2 : f32
    %gg = spirv.FAdd %gg2, %gg1 : f32
    %bb0 = spirv.FMul %cbb, %m3 : f32
    %bb = spirv.FAdd %bb0, %yy : f32
    %rgb = spirv.CompositeConstruct %rr, %gg, %bb : (f32, f32, f32) -> !v3
    %ones = spirv.Constant dense<1.0> : !v3
    %rgbc = spirv.GL.FClamp %rgb, %zero3, %ones : !v3
    %lin = spirv.FunctionCall @srgb_dec(%rgbc) : (!v3) -> !v3
    // The command's opacity (the vertex colour's alpha) scales the
    // coverage, as for fs_image.
    %opy = spirv.CompositeExtract %fp[3 : i32] : !v4
    %cw = spirv.FMul %cl, %opy : f32
    %lw = spirv.VectorTimesScalar %lin, %cw : (!v3, f32) -> !v3
    %r = spirv.CompositeExtract %lw[0 : i32] : !v3
    %g = spirv.CompositeExtract %lw[1 : i32] : !v3
    %bl = spirv.CompositeExtract %lw[2 : i32] : !v3
    %o = spirv.CompositeConstruct %r, %g, %bl, %cw : (f32, f32, f32, f32) -> !v4
    spirv.FunctionCall @emit(%o, %one) : (!v4, f32) -> ()
    spirv.Return
  }

  //===-- paths and effect groups -----------------------------------------===//

  // Segment texel at uv (set 2: the frame's segment texture, nearest).
  spirv.func @seg_at(%uv: !v2) -> !v4 "None" {
    %lod = spirv.Constant 0.0 : f32
    %sp = spirv.mlir.addressof @sg : !spirv.ptr<!tex, UniformConstant>
    %s = spirv.Load "UniformConstant" %sp : !tex
    %v = spirv.ImageSampleExplicitLod %s, %uv ["Lod"], %lod : !tex, !v2, f32 -> !v4
    spirv.ReturnValue %v : !v4
  }

  // Path coverage at pixel centre p from the tile's stored edge segments
  // (render/tilebin.mlir): a = (first segment, count, backdrop, even-odd
  // + 2 lin: @paint_lin),
  // b = (tile origin x, y, 1 / 4096, 1 / segment rows), segment k at
  // texel (k mod 4096, k div 4096) holding (x0, y0, x1, y1) tile-local.
  // Starting from the backdrop, each segment crossing the pixel's row
  // adds the exact area it covers to the right within the pixel times its
  // height across the row (Vello's fine rasteriser; the CPU's font-rs
  // sums); a segment with no height in the row is skipped, one under
  // 1e-4 pixel wide across it counts as vertical (coverage clamp(1 -
  // x)).  Non-zero min(|s|, 1), even-odd |s - 2 floor(s / 2 + 1/2)|.
  spirv.func @path_cov(%p: !v2) -> f32 "None" {
    %zero = spirv.Constant 0.0 : f32
    %half = spirv.Constant 0.5 : f32
    %one = spirv.Constant 1.0 : f32
    %two = spirv.Constant 2.0 : f32
    %mhalf = spirv.Constant -0.5 : f32
    %eps = spirv.Constant 0.000001 : f32
    %vert = spirv.Constant 0.0001 : f32
    %segw = spirv.Constant 4096.0 : f32
    %half2 = spirv.Constant dense<0.5> : !v2
    %a = spirv.FunctionCall @in2() : () -> !v4
    %b = spirv.FunctionCall @in3() : () -> !v4
    %org = spirv.VectorShuffle [0 : i32, 1 : i32] %b, %b : !v4, !v4 -> !v2
    %iw = spirv.CompositeExtract %b[2 : i32] : !v4
    %ir = spirv.CompositeExtract %b[3 : i32] : !v4
    %pc = spirv.FSub %p, %half2 : !v2
    %p8 = spirv.FSub %pc, %org : !v2
    %px = spirv.CompositeExtract %p8[0 : i32] : !v2
    %py = spirv.CompositeExtract %p8[1 : i32] : !v2
    %fa = spirv.CompositeExtract %a[0 : i32] : !v4
    %na = spirv.CompositeExtract %a[1 : i32] : !v4
    %ba = spirv.CompositeExtract %a[2 : i32] : !v4
    %fa5 = spirv.FAdd %fa, %half : f32
    %na5 = spirv.FAdd %na, %half : f32
    %ba5 = spirv.FAdd %ba, %half : f32
    %first = spirv.GL.Floor %fa5 : f32
    %count = spirv.GL.Floor %na5 : f32
    %back = spirv.GL.Floor %ba5 : f32
    %end = spirv.FAdd %first, %count : f32
    %acc = spirv.Variable : !spirv.ptr<f32, Function>
    %kv = spirv.Variable : !spirv.ptr<f32, Function>
    spirv.Store "Function" %acc, %back : f32
    spirv.Store "Function" %kv, %first : f32
    spirv.mlir.loop {
      spirv.Branch ^header
    ^header:
      %k = spirv.Load "Function" %kv : f32
      %more = spirv.FOrdLessThan %k, %end : f32
      spirv.BranchConditional %more, ^body, ^merge
    ^body:
      %ky = spirv.FMul %k, %iw : f32
      %ty = spirv.GL.Floor %ky : f32
      %tyw = spirv.FMul %ty, %segw : f32
      %tx = spirv.FSub %k, %tyw : f32
      %tx5 = spirv.FAdd %tx, %half : f32
      %ty5 = spirv.FAdd %ty, %half : f32
      %u = spirv.FMul %tx5, %iw : f32
      %v = spirv.FMul %ty5, %ir : f32
      %uv = spirv.CompositeConstruct %u, %v : (f32, f32) -> !v2
      %seg = spirv.FunctionCall @seg_at(%uv) : (!v2) -> !v4
      %x0 = spirv.CompositeExtract %seg[0 : i32] : !v4
      %y0 = spirv.CompositeExtract %seg[1 : i32] : !v4
      %x1 = spirv.CompositeExtract %seg[2 : i32] : !v4
      %y1 = spirv.CompositeExtract %seg[3 : i32] : !v4
      %dx = spirv.FSub %x1, %x0 : f32
      %dy = spirv.FSub %y1, %y0 : f32
      %rx = spirv.FSub %x0, %px : f32
      %ry = spirv.FSub %y0, %py : f32
      %ylo = spirv.FunctionCall @sat(%ry) : (f32) -> f32
      %ryd = spirv.FAdd %ry, %dy : f32
      %yhi = spirv.FunctionCall @sat(%ryd) : (f32) -> f32
      %h = spirv.FSub %yhi, %ylo : f32
      %has = spirv.FOrdNotEqual %h, %zero : f32
      spirv.mlir.selection {
        spirv.BranchConditional %has, ^seg, ^skip
      ^seg:
        %inv = spirv.FDiv %one, %dy : f32
        %tlo0 = spirv.FSub %ylo, %ry : f32
        %thi0 = spirv.FSub %yhi, %ry : f32
        %tlo = spirv.FMul %tlo0, %inv : f32
        %thi = spirv.FMul %thi0, %inv : f32
        %xlo0 = spirv.FMul %tlo, %dx : f32
        %xhi0 = spirv.FMul %thi, %dx : f32
        %xlo = spirv.FAdd %xlo0, %rx : f32
        %xhi = spirv.FAdd %xhi0, %rx : f32
        %xmin0 = spirv.GL.FMin %xlo, %xhi : f32
        %xmax = spirv.GL.FMax %xlo, %xhi : f32
        %xmin1 = spirv.GL.FMin %xmin0, %one : f32
        %xmin = spirv.FSub %xmin1, %eps : f32
        %bmin = spirv.GL.FMin %xmax, %one : f32
        %bb = spirv.GL.FMax %bmin, %zero : f32
        %aa = spirv.GL.FMax %xmin, %zero : f32
        %a2 = spirv.FMul %aa, %aa : f32
        %b2 = spirv.FMul %bb, %bb : f32
        %ab = spirv.FSub %a2, %b2 : f32
        %abh = spirv.FMul %ab, %half : f32
        %ar0 = spirv.FAdd %abh, %bmin : f32
        %ar1 = spirv.FSub %ar0, %xmin : f32
        %wd = spirv.FSub %xmax, %xmin : f32
        %wdm = spirv.GL.FMax %wd, %eps : f32
        %area = spirv.FDiv %ar1, %wdm : f32
        %xs = spirv.FAdd %xlo, %xhi : f32
        %xsh = spirv.FMul %xs, %mhalf : f32
        %vc0 = spirv.FAdd %xsh, %one : f32
        %vc = spirv.FunctionCall @sat(%vc0) : (f32) -> f32
        %isv = spirv.FOrdLessThan %wd, %vert : f32
        %cov = spirv.Select %isv, %vc, %area : i1, f32
        %ch = spirv.FMul %cov, %h : f32
        %s0 = spirv.Load "Function" %acc : f32
        %s1 = spirv.FAdd %s0, %ch : f32
        spirv.Store "Function" %acc, %s1 : f32
        spirv.Branch ^skip
      ^skip:
        spirv.mlir.merge
      }
      spirv.Branch ^continue
    ^continue:
      %kn = spirv.FAdd %k, %one : f32
      spirv.Store "Function" %kv, %kn : f32
      spirv.Branch ^header
    ^merge:
      spirv.mlir.merge
    }
    %sum = spirv.Load "Function" %acc : f32
    %as = spirv.GL.FAbs %sum : f32
    %nz = spirv.GL.FMin %as, %one : f32
    %hs0 = spirv.FMul %as, %half : f32
    %hs1 = spirv.FAdd %hs0, %half : f32
    %hf = spirv.GL.Floor %hs1 : f32
    %h2 = spirv.FMul %hf, %two : f32
    %eo0 = spirv.FSub %as, %h2 : f32
    %eo1 = spirv.GL.FAbs %eo0 : f32
    %eo = spirv.GL.FMin %eo1, %one : f32
    %aw = spirv.CompositeExtract %a[3 : i32] : !v4
    %pl = spirv.FunctionCall @paint_lin(%aw) : (f32) -> f32
    %pl2 = spirv.FMul %pl, %two : f32
    %rule = spirv.FSub %aw, %pl2 : f32
    %r = spirv.GL.FMix %nz : f32, %eo : f32, %rule : f32 -> f32
    spirv.ReturnValue %r : f32
  }

  // A path's a.w is its fill rule (0 non-zero, 1 even-odd) plus 2 when
  // its image paint holds encoded linear premultiplied texels (a texture
  // the GPU drew, render/gpurender.mlir @emit_path): that flag, 1 or 0.
  spirv.func @paint_lin(%aw: f32) -> f32 "None" {
    %zero = spirv.Constant 0.0 : f32
    %one = spirv.Constant 1.0 : f32
    %two = spirv.Constant 2.0 : f32
    %ge = spirv.FOrdGreaterThanEqual %aw, %two : f32
    %l = spirv.Select %ge, %one, %zero : i1, f32
    spirv.ReturnValue %l : f32
  }

  spirv.func @fs_path() "None" {
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %pc = spirv.FunctionCall @path_cov(%p) : (!v2) -> f32
    %k = spirv.FMul %pc, %cl : f32
    %col = spirv.FunctionCall @in1() : () -> !v4
    spirv.FunctionCall @emit(%col, %k) : (!v4, f32) -> ()
    spirv.Return
  }

  // The path's coverage times its image paint (binding 0, sampled at the
  // vertex's texture coordinate as fs_image samples; @paint_lin: texels
  // the GPU drew are decoded as they are, as fs_image's a.x = 1).
  spirv.func @fs_pathimg() "None" {
    %k0 = spirv.Constant 0 : i32
    %eps = spirv.Constant 0.000001 : f32
    %one = spirv.Constant 1.0 : f32
    %ones = spirv.Constant dense<1.0> : !v3
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %pc = spirv.FunctionCall @path_cov(%p) : (!v2) -> f32
    %cov = spirv.FMul %pc, %cl : f32
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %uv = spirv.VectorShuffle [2 : i32, 3 : i32] %i0, %i0 : !v4, !v4 -> !v2
    %t = spirv.FunctionCall @sample(%k0, %uv) : (i32, !v2) -> !v4
    %ta = spirv.CompositeExtract %t[3 : i32] : !v4
    %i2 = spirv.FunctionCall @in2() : () -> !v4
    %aw = spirv.CompositeExtract %i2[3 : i32] : !v4
    %gl = spirv.FunctionCall @paint_lin(%aw) : (f32) -> f32
    %am0 = spirv.GL.FMax %ta, %eps : f32
    %am = spirv.GL.FMix %am0 : f32, %one : f32, %gl : f32 -> f32
    %ia = spirv.FDiv %one, %am : f32
    %rgb = spirv.VectorShuffle [0 : i32, 1 : i32, 2 : i32] %t, %t : !v4, !v4 -> !v3
    %un = spirv.VectorTimesScalar %rgb, %ia : (!v3, f32) -> !v3
    %uc = spirv.GL.FMin %un, %ones : !v3
    %lin = spirv.FunctionCall @srgb_dec(%uc) : (!v3) -> !v3
    %w = spirv.FMul %ta, %cov : f32
    %cw = spirv.GL.FMix %w : f32, %cov : f32, %gl : f32 -> f32
    %lw = spirv.VectorTimesScalar %lin, %cw : (!v3, f32) -> !v3
    %r = spirv.CompositeExtract %lw[0 : i32] : !v3
    %g = spirv.CompositeExtract %lw[1 : i32] : !v3
    %b = spirv.CompositeExtract %lw[2 : i32] : !v3
    %o = spirv.CompositeConstruct %r, %g, %b, %w : (f32, f32, f32, f32) -> !v4
    spirv.FunctionCall @emit(%o, %one) : (!v4, f32) -> ()
    spirv.Return
  }

  // An effect group's layer (binding 0: its sRGB view, so linear
  // premultiplied texels) at the group's opacity (the vertex colour's
  // alpha).
  spirv.func @fs_layer() "None" {
    %k0 = spirv.Constant 0 : i32
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %uv = spirv.VectorShuffle [2 : i32, 3 : i32] %i0, %i0 : !v4, !v4 -> !v2
    %t = spirv.FunctionCall @sample(%k0, %uv) : (i32, !v2) -> !v4
    %col = spirv.FunctionCall @in1() : () -> !v4
    %op = spirv.CompositeExtract %col[3 : i32] : !v4
    %k = spirv.FMul %op, %cl : f32
    spirv.FunctionCall @emit(%t, %k) : (!v4, f32) -> ()
    spirv.Return
  }

  // One 1-D box pass of radius r: the mean of the 2 r + 1 taps of
  // binding 0 at the texture coordinate plus k (dx, dy), k = -r .. r,
  // with a = (dx, dy, r, conv).  conv != 0: the source is a layer's sRGB
  // view (linear premultiplied) and each tap is first converted to the
  // CPU renderer's representation (unpremultiplied, sRGB-encoded (IEC
  // 61966-2-1 5.2), premultiplied in that encoding), so the blur filters
  // what boxblur_argb filters; else the source holds that representation
  // (an earlier pass's UNORM target).  Blending is off.
  spirv.func @fs_blur() "None" {
    %k0 = spirv.Constant 0 : i32
    %zero = spirv.Constant 0.0 : f32
    %one = spirv.Constant 1.0 : f32
    %two = spirv.Constant 2.0 : f32
    %eps = spirv.Constant 0.000001 : f32
    %ones = spirv.Constant dense<1.0> : !v3
    %kg = spirv.Constant dense<0.4166667> : !v3
    %ks = spirv.Constant dense<1.055> : !v3
    %ko = spirv.Constant dense<0.055> : !v3
    %kl = spirv.Constant dense<12.92> : !v3
    %kt = spirv.Constant dense<0.0031308> : !v3
    %zero4 = spirv.Constant dense<0.0> : !v4
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %a = spirv.FunctionCall @in2() : () -> !v4
    %uv = spirv.VectorShuffle [2 : i32, 3 : i32] %i0, %i0 : !v4, !v4 -> !v2
    %dir = spirv.VectorShuffle [0 : i32, 1 : i32] %a, %a : !v4, !v4 -> !v2
    %rad = spirv.CompositeExtract %a[2 : i32] : !v4
    %conv = spirv.CompositeExtract %a[3 : i32] : !v4
    %doconv = spirv.FOrdNotEqual %conv, %zero : f32
    %nrad = spirv.FNegate %rad : f32
    %sum = spirv.Variable init(%zero4) : !spirv.ptr<!v4, Function>
    %tap = spirv.Variable init(%zero4) : !spirv.ptr<!v4, Function>
    %kv = spirv.Variable : !spirv.ptr<f32, Function>
    spirv.Store "Function" %kv, %nrad : f32
    spirv.mlir.loop {
      spirv.Branch ^header
    ^header:
      %k = spirv.Load "Function" %kv : f32
      %more = spirv.FOrdLessThanEqual %k, %rad : f32
      spirv.BranchConditional %more, ^body, ^merge
    ^body:
      %off = spirv.VectorTimesScalar %dir, %k : (!v2, f32) -> !v2
      %tc = spirv.FAdd %off, %uv : !v2
      %t = spirv.FunctionCall @sample(%k0, %tc) : (i32, !v2) -> !v4
      spirv.Store "Function" %tap, %t : !v4
      spirv.mlir.selection {
        spirv.BranchConditional %doconv, ^conv, ^done
      ^conv:
        %ta = spirv.CompositeExtract %t[3 : i32] : !v4
        %am = spirv.GL.FMax %ta, %eps : f32
        %ia = spirv.FDiv %one, %am : f32
        %rgb = spirv.VectorShuffle [0 : i32, 1 : i32, 2 : i32] %t, %t : !v4, !v4 -> !v3
        %un0 = spirv.VectorTimesScalar %rgb, %ia : (!v3, f32) -> !v3
        %un = spirv.GL.FMin %un0, %ones : !v3
        %pw = spirv.GL.Pow %un, %kg : !v3
        %hi0 = spirv.FMul %pw, %ks : !v3
        %hi = spirv.FSub %hi0, %ko : !v3
        %lo = spirv.FMul %un, %kl : !v3
        %sel = spirv.FOrdGreaterThan %un, %kt : !v3
        %enc = spirv.Select %sel, %hi, %lo : vector<3xi1>, !v3
        %pm = spirv.VectorTimesScalar %enc, %ta : (!v3, f32) -> !v3
        %er = spirv.CompositeExtract %pm[0 : i32] : !v3
        %eg = spirv.CompositeExtract %pm[1 : i32] : !v3
        %eb = spirv.CompositeExtract %pm[2 : i32] : !v3
        %ct = spirv.CompositeConstruct %er, %eg, %eb, %ta : (f32, f32, f32, f32) -> !v4
        spirv.Store "Function" %tap, %ct : !v4
        spirv.Branch ^done
      ^done:
        spirv.mlir.merge
      }
      %tv = spirv.Load "Function" %tap : !v4
      %s0 = spirv.Load "Function" %sum : !v4
      %s1 = spirv.FAdd %s0, %tv : !v4
      spirv.Store "Function" %sum, %s1 : !v4
      spirv.Branch ^continue
    ^continue:
      %kn = spirv.FAdd %k, %one : f32
      spirv.Store "Function" %kv, %kn : f32
      spirv.Branch ^header
    ^merge:
      spirv.mlir.merge
    }
    %tot = spirv.Load "Function" %sum : !v4
    %r2 = spirv.FMul %rad, %two : f32
    %n = spirv.FAdd %r2, %one : f32
    %inv = spirv.FDiv %one, %n : f32
    spirv.FunctionCall @emit(%tot, %inv) : (!v4, f32) -> ()
    spirv.Return
  }

  // A drop shadow: the colour at the coverage of a blurred layer's alpha
  // (binding 0).
  spirv.func @fs_alpha() "None" {
    %k0 = spirv.Constant 0 : i32
    %p = spirv.FunctionCall @centre() : () -> !v2
    %cl = spirv.FunctionCall @clip_cov(%p) : (!v2) -> f32
    %i0 = spirv.FunctionCall @in0() : () -> !v4
    %uv = spirv.VectorShuffle [2 : i32, 3 : i32] %i0, %i0 : !v4, !v4 -> !v2
    %t = spirv.FunctionCall @sample(%k0, %uv) : (i32, !v2) -> !v4
    %ta = spirv.CompositeExtract %t[3 : i32] : !v4
    %k = spirv.FMul %ta, %cl : f32
    %col = spirv.FunctionCall @in1() : () -> !v4
    spirv.FunctionCall @emit(%col, %k) : (!v4, f32) -> ()
    spirv.Return
  }

  spirv.EntryPoint "Vertex" @vs, @a0, @a1, @a2, @a3, @pos, @o0, @o1, @o2, @o3
  spirv.EntryPoint "Fragment" @fs_solid, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_sdf, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_tri, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_line, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_image, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_mask, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_lcd, @i0, @i1, @i2, @i3, @col0, @col1
  spirv.EntryPoint "Fragment" @fs_ycbcr, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_path, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_pathimg, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_layer, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_blur, @i0, @i1, @i2, @i3, @col0
  spirv.EntryPoint "Fragment" @fs_alpha, @i0, @i1, @i2, @i3, @col0
  spirv.ExecutionMode @fs_solid "OriginUpperLeft"
  spirv.ExecutionMode @fs_sdf "OriginUpperLeft"
  spirv.ExecutionMode @fs_tri "OriginUpperLeft"
  spirv.ExecutionMode @fs_line "OriginUpperLeft"
  spirv.ExecutionMode @fs_image "OriginUpperLeft"
  spirv.ExecutionMode @fs_mask "OriginUpperLeft"
  spirv.ExecutionMode @fs_lcd "OriginUpperLeft"
  spirv.ExecutionMode @fs_ycbcr "OriginUpperLeft"
  spirv.ExecutionMode @fs_path "OriginUpperLeft"
  spirv.ExecutionMode @fs_pathimg "OriginUpperLeft"
  spirv.ExecutionMode @fs_layer "OriginUpperLeft"
  spirv.ExecutionMode @fs_blur "OriginUpperLeft"
  spirv.ExecutionMode @fs_alpha "OriginUpperLeft"
}
