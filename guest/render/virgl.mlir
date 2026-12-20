// virgl command-stream encoder: the Gallium state tracker's wire format
// that SUBMIT_3D carries to virglrenderer (virgl_protocol.h, release
// 1.3.0; the reference encoder is Mesa's
// src/gallium/drivers/virgl/virgl_encode.c).  Every command is a header
// dword cmd | object type << 8 | payload length (dwords) << 16 followed by
// the payload; floats are IEEE binary32 bit patterns; shaders travel as
// TGSI text (NUL terminated, padded to a dword), which virglrenderer
// parses with tgsi_text_translate and compiles to GLSL, so no binary
// shader format is involved.
//
// The encoder appends to a growable dword buffer (doubling: O(1)
// amortised per dword).  An allocation failure, or a command longer than
// the header's 16-bit length field allows (VIRGL_MAX_PAYLOAD dwords), is
// latched (virgl_error) and later commands are dropped, so a caller
// checks once before submitting.  Object handles are chosen by the caller (non-zero, unique
// per context and object type).
//
//   virgl_new(cap_dwords) -> enc | null      virgl_free(e)
//   virgl_reset(e)                           empty, error cleared
//   virgl_data(e) -> ptr   virgl_bytes(e) -> stream bytes
//   virgl_error(e) -> 0 | -ENOMEM | -E2BIG
//   virgl_room(e, n) -> ptr                  n more dwords reserved (null:
//       error latched); also the buffer of the Venus encoder
//       (render/venus.mlir), whose commands are not Gallium dwords
// Objects (VIRGL_CCMD_CREATE_OBJECT):
//   virgl_blend(e, h, enable, src, dst)       one render target, colour
//       mask RGBA, ADD; src/dst factors for colour and alpha (PIPE_*)
//   virgl_rasterizer(e, h, scissor)           filled, no culling, depth
//       clip, half-pixel centres (GL rules), line width 1
//   virgl_dsa(e, h)                           depth, stencil, alpha off
//   virgl_shader(e, h, type, parts, n, tokens)  TGSI text: the n
//       NUL-terminated pieces at parts (pointers) back to back, the NUL
//       appended once; tokens is the tgsi_token budget virglrenderer
//       allocates for the translation
//   virgl_vertex_elements(e, h, n, elems)     n x {src_offset, format}
//       (i64 pairs), all from vertex buffer 0
//   virgl_sampler_view(e, h, res, format)     level 0 of a 2D texture,
//       identity swizzle
//   virgl_sampler_state(e, h, filter)         clamp to edge, min = mag
//       filter, no mipmapping
//   virgl_surface(e, h, res, format)          level 0 of a render target
//   virgl_bind(e, type, h)   virgl_bind_shader(e, h, type)
//   virgl_link_shader(e, vs, fs)              program of vs and fs built
//       before its first draw (VIRGL_CCMD_LINK_SHADER)
//   virgl_destroy(e, type, h)
// State and drawing:
//   virgl_framebuffer(e, surface)             one colour buffer, no depth
//   virgl_viewport(e, w, h)                   NDC -> window over w x h
//   virgl_vertex_buffer(e, stride, offset, res)
//   virgl_constants(e, shader, words, n)      n float dwords to CONST[0..)
//   virgl_sampler_views(e, shader, views, n)  slots 0 .. n - 1 (i64
//       handles at views)
//   virgl_sampler_states(e, shader, states, n)  slots 0 .. n - 1
//   virgl_scissor(e, x0, y0, x1, y1)
//   virgl_clear(e)                            colour buffer 0 to transparent
//   virgl_draw(e, mode, start, count)
//   virgl_inline_write(e, res, x, y, w, h, stride, data, bytes)  level 0
//       box (x, y, w, h) of res from data (bytes, row pitch stride), in
//       row bands when one command would exceed the 16-bit length
//   virgl_copy_region(e, dst, dx, dy, src, sx, sy, w, h)
//   virgl_pipe_resource_create(e, target, format, bind, w, h, flags,
//       blob_id)   the host object a HOST3D blob (RESOURCE_CREATE_BLOB)
//       wraps; flags VIRGL_RESOURCE_FLAG_MAP_* make it mappable
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64

  func.func @virgl_new(%cap: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @virgl_enc
    %e = llvm.call @alloc_zeroed(%esz) : (i64) -> !llvm.ptr
    %ne = llvm.icmp "eq" %e, %z : !llvm.ptr
    %r = scf.if %ne -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %c = arith.maxui %cap, %c64 : i64
      %bytes = arith.muli %c, %c4 : i64
      %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %nb = llvm.icmp "eq" %b, %z : !llvm.ptr
      %rr = scf.if %nb -> (!llvm.ptr) {
        llvm.call @free(%e) : (!llvm.ptr) -> ()
        scf.yield %z : !llvm.ptr
      } else {
        layout.store %b, %e, @virgl_enc::@buf : !llvm.ptr, !llvm.ptr
        layout.store %c, %e, @virgl_enc::@cap : i64, !llvm.ptr
        scf.yield %e : !llvm.ptr
      }
      scf.yield %rr : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @virgl_free(%e: !llvm.ptr) {
    %b = layout.load %e, @virgl_enc::@buf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    return
  }

  func.func @virgl_reset(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %e, @virgl_enc::@len : i64, !llvm.ptr
    layout.store %c0, %e, @virgl_enc::@err : i64, !llvm.ptr
    return
  }

  func.func @virgl_data(%e: !llvm.ptr) -> !llvm.ptr {
    %b = layout.load %e, @virgl_enc::@buf : !llvm.ptr -> !llvm.ptr
    return %b : !llvm.ptr
  }

  func.func @virgl_bytes(%e: !llvm.ptr) -> i64 {
    %c4 = arith.constant 4 : i64
    %n = layout.load %e, @virgl_enc::@len : !llvm.ptr -> i64
    %b = arith.muli %n, %c4 : i64
    return %b : i64
  }

  func.func @virgl_error(%e: !llvm.ptr) -> i64 {
    %v = layout.load %e, @virgl_enc::@err : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @f32bits(%v: i64) -> i64 {
    %f = arith.sitofp %v : i64 to f32
    %b = arith.bitcast %f : f32 to i32
    %r = arith.extui %b : i32 to i64
    return %r : i64
  }

  // Room for n more dwords: the address of the first, or null (error
  // latched) when the buffer cannot grow.
  func.func @virgl_room(%e: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %err = layout.load %e, @virgl_enc::@err : !llvm.ptr -> i64
    %bad = arith.cmpi ne, %err, %c0 : i64
    cf.cond_br %bad, ^fail, ^check
  ^check:
    %len = layout.load %e, @virgl_enc::@len : !llvm.ptr -> i64
    %cap = layout.load %e, @virgl_enc::@cap : !llvm.ptr -> i64
    %need = arith.addi %len, %n : i64
    %fits = arith.cmpi ule, %need, %cap : i64
    cf.cond_br %fits, ^at, ^grow
  ^grow:
    %dbl = arith.muli %cap, %c2 : i64
    %ncap = arith.maxui %dbl, %need : i64
    %nbytes = arith.muli %ncap, %c4 : i64
    %nb = llvm.call @alloc(%nbytes) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nb, %z : !llvm.ptr
    cf.cond_br %none, ^oom, ^copy
  ^copy:
    %ob = layout.load %e, @virgl_enc::@buf : !llvm.ptr -> !llvm.ptr
    %obytes = arith.muli %len, %c4 : i64
    %d = llvm.call @memcpy(%nb, %ob, %obytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    layout.store %nb, %e, @virgl_enc::@buf : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %e, @virgl_enc::@cap : i64, !llvm.ptr
    cf.br ^at
  ^at:
    %b = layout.load %e, @virgl_enc::@buf : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %b[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    layout.store %need, %e, @virgl_enc::@len : i64, !llvm.ptr
    return %p : !llvm.ptr
  ^oom:
    layout.store %enomem, %e, @virgl_enc::@err : i64, !llvm.ptr
    cf.br ^fail
  ^fail:
    return %z : !llvm.ptr
  }

  // Dword i of a reserved block.
  func.func private @put(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v32 = arith.trunci %v : i64 to i32
    llvm.store %v32, %q : i32, !llvm.ptr
    return
  }

  // A command of n payload dwords: its header written, the block (n + 1
  // dwords) returned, or null.  The header's length field has 16 bits: a
  // longer payload latches -E2BIG (VIRGL_MAX_PAYLOAD; callers split their
  // data below it) instead of wrapping into a corrupt stream.
  func.func private @cmd(%e: !llvm.ptr, %op: i64, %obj: i64, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @VIRGL_MAX_PAYLOAD
    %long = arith.cmpi ugt, %n, %max : i64
    cf.cond_br %long, ^big, ^room
  ^big:
    %e2big = arith.constant -7 : i64
    %err0 = layout.load %e, @virgl_enc::@err : !llvm.ptr -> i64
    %first = arith.cmpi eq, %err0, %c0 : i64
    %err1 = arith.select %first, %e2big, %err0 : i64
    layout.store %err1, %e, @virgl_enc::@err : i64, !llvm.ptr
    return %z : !llvm.ptr
  ^room:
    %t = arith.addi %n, %c1 : i64
    %p = func.call @virgl_room(%e, %t) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %o = arith.shli %obj, %c8 : i64
      %l = arith.shli %n, %c16 : i64
      %h0 = arith.ori %op, %o : i64
      %h = arith.ori %h0, %l : i64
      func.call @put(%p, %c0, %h) : (!llvm.ptr, i64, i64) -> ()
    }
    return %p : !llvm.ptr
  }

  // Up to six payload dwords (the rest of a small command).
  func.func private @cmd_words(%e: !llvm.ptr, %op: i64, %obj: i64, %n: i64, %a: i64, %b: i64, %c: i64, %d: i64, %f: i64, %g: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %p = func.call @cmd(%e, %op, %obj, %n) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %w = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
      llvm.store %a, %w : i64, !llvm.ptr
      %w1 = llvm.getelementptr %w[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %w2 = llvm.getelementptr %w[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %w3 = llvm.getelementptr %w[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %w4 = llvm.getelementptr %w[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %w5 = llvm.getelementptr %w[5] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %b, %w1 : i64, !llvm.ptr
      llvm.store %c, %w2 : i64, !llvm.ptr
      llvm.store %d, %w3 : i64, !llvm.ptr
      llvm.store %f, %w4 : i64, !llvm.ptr
      llvm.store %g, %w5 : i64, !llvm.ptr
      %m = arith.minui %n, %c6 : i64
      %c0 = arith.constant 0 : i64
      scf.for %i = %c0 to %m step %c1 : i64 {
        %wp = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %wp : !llvm.ptr -> i64
        %j = arith.addi %i, %c1 : i64
        func.call @put(%p, %j, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  //===-- objects -------------------------------------------------------===//

  func.func @virgl_blend(%e: !llvm.ptr, %h: i64, %enable: i64, %src: i64, %dst: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c17 = arith.constant 17 : i64
    %c22 = arith.constant 22 : i64
    %mask = arith.constant 2013265920 : i64   // colormask 0xF << 27
    %op = layout.constant @VIRGL_CCMD_CREATE_OBJECT
    %ty = layout.constant @VIRGL_OBJECT_BLEND
    %p = func.call @cmd(%e, %op, %ty, %c11) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      // S2[0]: enable, RGB func ADD (0), RGB src/dst, alpha ADD, alpha
      // src/dst, colour mask.
      %en = arith.andi %enable, %c1 : i64
      %rs = arith.shli %src, %c4 : i64
      %rd = arith.shli %dst, %c9 : i64
      %as = arith.shli %src, %c17 : i64
      %ad = arith.shli %dst, %c22 : i64
      %s0 = arith.ori %en, %rs : i64
      %s1 = arith.ori %s0, %rd : i64
      %s2 = arith.ori %s1, %as : i64
      %s3 = arith.ori %s2, %ad : i64
      %s4 = arith.ori %s3, %mask : i64
      func.call @put(%p, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
      %c2 = arith.constant 2 : i64
      func.call @put(%p, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c3, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c4, %s4) : (!llvm.ptr, i64, i64) -> ()
      %c5 = arith.constant 5 : i64
      %c12 = arith.constant 12 : i64
      scf.for %i = %c5 to %c12 step %c1 : i64 {
        func.call @put(%p, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  func.func @virgl_rasterizer(%e: !llvm.ptr, %h: i64, %scissor: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c14 = arith.constant 14 : i64
    // depth_clip (1), half_pixel_center (29).
    %base = arith.constant 536870914 : i64
    %op = layout.constant @VIRGL_CCMD_CREATE_OBJECT
    %ty = layout.constant @VIRGL_OBJECT_RASTERIZER
    %p = func.call @cmd(%e, %op, %ty, %c9) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %sc = arith.andi %scissor, %c1 : i64
      %scb = arith.shli %sc, %c14 : i64
      %s0 = arith.ori %base, %scb : i64
      %one = func.call @f32bits(%c1) : (i64) -> i64
      func.call @put(%p, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      func.call @put(%p, %c2, %s0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c3, %one) : (!llvm.ptr, i64, i64) -> ()   // point size
      func.call @put(%p, %c4, %c0) : (!llvm.ptr, i64, i64) -> ()    // sprite coord
      func.call @put(%p, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()    // S3
      func.call @put(%p, %c6, %one) : (!llvm.ptr, i64, i64) -> ()   // line width
      func.call @put(%p, %c7, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c8, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c9, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @virgl_dsa(%e: !llvm.ptr, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %op = layout.constant @VIRGL_CCMD_CREATE_OBJECT
    %ty = layout.constant @VIRGL_OBJECT_DSA
    func.call @cmd_words(%e, %op, %ty, %c5, %h, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @virgl_shader(%e: !llvm.ptr, %h: i64, %type: i64, %parts: !llvm.ptr, %np: i64, %tokens: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %len = scf.for %i = %c0 to %np step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %pp = llvm.getelementptr %parts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %s = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      %sn = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
      %a = arith.addi %acc, %sn : i64
      scf.yield %a : i64
    }
    // The text with its NUL, padded to whole dwords.
    %tl = arith.addi %len, %c1 : i64
    %t3 = arith.addi %tl, %c3 : i64
    %nw = arith.divui %t3, %c4 : i64
    %n = arith.addi %nw, %c5 : i64
    %op = layout.constant @VIRGL_CCMD_CREATE_OBJECT
    %ty = layout.constant @VIRGL_OBJECT_SHADER
    %p = func.call @cmd(%e, %op, %ty, %n) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      func.call @put(%p, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %type) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c3, %tl) : (!llvm.ptr, i64, i64) -> ()     // whole length, first chunk
      func.call @put(%p, %c4, %tokens) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()     // no stream output
      %tp = llvm.getelementptr %p[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      scf.for %i = %c0 to %nw step %c1 : i64 {
        func.call @put(%tp, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      %end = scf.for %i = %c0 to %np step %c1 iter_args(%at = %c0) -> (i64) : i64 {
        %pp = llvm.getelementptr %parts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %s = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %sn = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
        %dst = llvm.getelementptr %tp[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.call @memcpy(%dst, %s, %sn) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %a = arith.addi %at, %sn : i64
        scf.yield %a : i64
      }
    }
    return
  }

  func.func @virgl_vertex_elements(%e: !llvm.ptr, %h: i64, %ne: i64, %elems: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %n4 = arith.muli %ne, %c4 : i64
    %n = arith.addi %n4, %c1 : i64
    %op = layout.constant @VIRGL_CCMD_CREATE_OBJECT
    %ty = layout.constant @VIRGL_OBJECT_VERTEX_ELEMENTS
    %p = func.call @cmd(%e, %op, %ty, %n) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      func.call @put(%p, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
      scf.for %i = %c0 to %ne step %c1 : i64 {
        %i2 = arith.muli %i, %c2 : i64
        %op0 = llvm.getelementptr %elems[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %of = llvm.load %op0 : !llvm.ptr -> i64
        %fp = llvm.getelementptr %op0[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %fmt = llvm.load %fp : !llvm.ptr -> i64
        %b = arith.muli %i, %c4 : i64
        %o0 = arith.addi %b, %c2 : i64
        %o1 = arith.addi %b, %c3 : i64
        %o2 = arith.addi %b, %c4 : i64
        %c5 = arith.constant 5 : i64
        %o3 = arith.addi %b, %c5 : i64
        func.call @put(%p, %o0, %of) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%p, %o1, %c0) : (!llvm.ptr, i64, i64) -> ()    // instance divisor
        func.call @put(%p, %o2, %c0) : (!llvm.ptr, i64, i64) -> ()    // vertex buffer 0
        func.call @put(%p, %o3, %fmt) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  func.func @virgl_sampler_view(%e: !llvm.ptr, %h: i64, %res: i64, %fmt: i64) {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    // Identity swizzle: R=0, G=1, B=2, A=3 in 3-bit fields.
    %swz = arith.constant 1672 : i64
    // format | PIPE_TEXTURE_2D << 24 (the view's target).
    %tgt = arith.constant 33554432 : i64
    %f = arith.ori %fmt, %tgt : i64
    %op = layout.constant @VIRGL_CCMD_CREATE_OBJECT
    %ty = layout.constant @VIRGL_OBJECT_SAMPLER_VIEW
    func.call @cmd_words(%e, %op, %ty, %c6, %h, %res, %f, %c0, %c0, %swz) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @virgl_sampler_state(%e: !llvm.ptr, %h: i64, %filter: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %op = layout.constant @VIRGL_CCMD_CREATE_OBJECT
    %ty = layout.constant @VIRGL_OBJECT_SAMPLER_STATE
    %p = func.call @cmd(%e, %op, %ty, %c9) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      // wrap S/T/R clamp-to-edge (2), min/mag filter, mip filter none (2).
      %ws = arith.shli %c2, %c3 : i64
      %wr = arith.shli %c2, %c6 : i64
      %f = arith.andi %filter, %c1 : i64
      %mi = arith.shli %f, %c9 : i64
      %ma = arith.shli %f, %c13 : i64
      %c11 = arith.constant 11 : i64
      %mip = arith.shli %c2, %c11 : i64
      %a = arith.ori %c2, %ws : i64
      %b = arith.ori %a, %wr : i64
      %c = arith.ori %b, %mi : i64
      %d = arith.ori %c, %ma : i64
      %s0 = arith.ori %d, %mip : i64
      func.call @put(%p, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %s0) : (!llvm.ptr, i64, i64) -> ()
      %c10 = arith.constant 10 : i64
      scf.for %i = %c3 to %c10 step %c1 : i64 {
        func.call @put(%p, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  func.func @virgl_surface(%e: !llvm.ptr, %h: i64, %res: i64, %fmt: i64) {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %op = layout.constant @VIRGL_CCMD_CREATE_OBJECT
    %ty = layout.constant @VIRGL_OBJECT_SURFACE
    func.call @cmd_words(%e, %op, %ty, %c5, %h, %res, %fmt, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @virgl_bind(%e: !llvm.ptr, %type: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %op = layout.constant @VIRGL_CCMD_BIND_OBJECT
    func.call @cmd_words(%e, %op, %type, %c1, %h, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @virgl_bind_shader(%e: !llvm.ptr, %h: i64, %type: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %op = layout.constant @VIRGL_CCMD_BIND_SHADER
    func.call @cmd_words(%e, %op, %c0, %c2, %h, %type, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @virgl_destroy(%e: !llvm.ptr, %type: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %op = layout.constant @VIRGL_CCMD_DESTROY_OBJECT
    func.call @cmd_words(%e, %op, %type, %c1, %h, %c0, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  //===-- state and drawing ---------------------------------------------===//

  func.func @virgl_framebuffer(%e: !llvm.ptr, %surf: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %op = layout.constant @VIRGL_CCMD_SET_FRAMEBUFFER_STATE
    func.call @cmd_words(%e, %op, %c0, %c3, %c1, %c0, %surf, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  // Window = NDC * (w/2, h/2, 1/2) + (w/2, h/2, 1/2): NDC (-1, -1) is the
  // framebuffer's first row (virglrenderer renders into textures with GL's
  // row order, which matches the transfers' row order).
  func.func @virgl_viewport(%e: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %op = layout.constant @VIRGL_CCMD_SET_VIEWPORT_STATE
    %p = func.call @cmd(%e, %op, %c0, %c7) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %wf = arith.sitofp %w : i64 to f32
      %hf = arith.sitofp %h : i64 to f32
      %half = arith.constant 0.5 : f32
      %sx = arith.mulf %wf, %half : f32
      %sy = arith.mulf %hf, %half : f32
      %bx = arith.bitcast %sx : f32 to i32
      %by = arith.bitcast %sy : f32 to i32
      %bh = arith.bitcast %half : f32 to i32
      %x = arith.extui %bx : i32 to i64
      %y = arith.extui %by : i32 to i64
      %hb = arith.extui %bh : i32 to i64
      func.call @put(%p, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %x) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c3, %y) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c4, %hb) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c5, %x) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c6, %y) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c7, %hb) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // CLEAR of colour buffer 0 to transparent black (the whole bound
  // surface; PIPE_CLEAR_COLOR0 = 4, colour, depth binary64, stencil).
  func.func @virgl_clear(%e: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %op = layout.constant @VIRGL_CCMD_CLEAR
    %p = func.call @cmd(%e, %op, %c0, %c8) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      func.call @put(%p, %c1, %c4) : (!llvm.ptr, i64, i64) -> ()
      scf.for %i = %c2 to %c9 step %c1 : i64 {
        func.call @put(%p, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  func.func @virgl_vertex_buffer(%e: !llvm.ptr, %stride: i64, %off: i64, %res: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %op = layout.constant @VIRGL_CCMD_SET_VERTEX_BUFFERS
    func.call @cmd_words(%e, %op, %c0, %c3, %stride, %off, %res, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @virgl_constants(%e: !llvm.ptr, %shader: i64, %words: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %op = layout.constant @VIRGL_CCMD_SET_CONSTANT_BUFFER
    %len = arith.addi %n, %c2 : i64
    %p = func.call @cmd(%e, %op, %c0, %len) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      func.call @put(%p, %c1, %shader) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()     // index 0
      scf.for %i = %c0 to %n step %c1 : i64 {
        %wp = llvm.getelementptr %words[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %wp : !llvm.ptr -> i64
        %j = arith.addi %i, %c3 : i64
        func.call @put(%p, %j, %v) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  // A command of shader type, start slot 0 and the n handles at hs.
  func.func private @slots(%e: !llvm.ptr, %op: i64, %shader: i64, %hs: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %len = arith.addi %n, %c2 : i64
    %p = func.call @cmd(%e, %op, %c0, %len) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      func.call @put(%p, %c1, %shader) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()
      scf.for %i = %c0 to %n step %c1 : i64 {
        %hp = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %h = llvm.load %hp : !llvm.ptr -> i64
        %j = arith.addi %i, %c3 : i64
        func.call @put(%p, %j, %h) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return
  }

  func.func @virgl_sampler_views(%e: !llvm.ptr, %shader: i64, %views: !llvm.ptr, %n: i64) {
    %op = layout.constant @VIRGL_CCMD_SET_SAMPLER_VIEWS
    func.call @slots(%e, %op, %shader, %views, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    return
  }

  func.func @virgl_sampler_states(%e: !llvm.ptr, %shader: i64, %states: !llvm.ptr, %n: i64) {
    %op = layout.constant @VIRGL_CCMD_BIND_SAMPLER_STATES
    func.call @slots(%e, %op, %shader, %states, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
    return
  }

  // Scissor box [x0, x1) x [y0, y1): minx | miny << 16, maxx | maxy << 16.
  func.func @virgl_scissor(%e: !llvm.ptr, %x0: i64, %y0: i64, %x1: i64, %y1: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %op = layout.constant @VIRGL_CCMD_SET_SCISSOR_STATE
    %ys = arith.shli %y0, %c16 : i64
    %mn = arith.ori %x0, %ys : i64
    %ye = arith.shli %y1, %c16 : i64
    %mx = arith.ori %x1, %ye : i64
    func.call @cmd_words(%e, %op, %c0, %c3, %c0, %mn, %mx, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }

  func.func @virgl_draw(%e: !llvm.ptr, %mode: i64, %start: i64, %count: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %op = layout.constant @VIRGL_CCMD_DRAW_VBO
    %p = func.call @cmd(%e, %op, %c0, %c12) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %c13 = arith.constant 13 : i64
      scf.for %i = %c1 to %c13 step %c1 : i64 {
        func.call @put(%p, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      %last0 = arith.addi %start, %count : i64
      %last = arith.subi %last0, %c1 : i64
      func.call @put(%p, %c1, %start) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %count) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c3, %mode) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c5, %c1) : (!llvm.ptr, i64, i64) -> ()    // one instance
      %c10 = arith.constant 10 : i64
      func.call @put(%p, %c10, %start) : (!llvm.ptr, i64, i64) -> ()  // min index
      func.call @put(%p, %c11, %last) : (!llvm.ptr, i64, i64) -> ()   // max index
    }
    return
  }

  // One RESOURCE_INLINE_WRITE of the box (x, y, w, h) from data (bytes,
  // row pitch stride).
  func.func private @inline_one(%e: !llvm.ptr, %res: i64, %x: i64, %y: i64, %w: i64, %h: i64, %stride: i64, %data: !llvm.ptr, %bytes: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %b3 = arith.addi %bytes, %c3 : i64
    %nw = arith.divui %b3, %c4 : i64
    %n = arith.addi %nw, %c11 : i64
    %op = layout.constant @VIRGL_CCMD_RESOURCE_INLINE_WRITE
    %p = func.call @cmd(%e, %op, %c0, %n) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %c2 = arith.constant 2 : i64
      %c5 = arith.constant 5 : i64
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %c9 = arith.constant 9 : i64
      %c10 = arith.constant 10 : i64
      func.call @put(%p, %c1, %res) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()     // level
      func.call @put(%p, %c3, %c0) : (!llvm.ptr, i64, i64) -> ()     // usage
      func.call @put(%p, %c4, %stride) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()     // layer stride
      func.call @put(%p, %c6, %x) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c7, %y) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c8, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c9, %w) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c10, %h) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c11, %c1) : (!llvm.ptr, i64, i64) -> ()    // depth
      %dp = llvm.getelementptr %p[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %last = arith.subi %nw, %c1 : i64
      %any = arith.cmpi sgt, %nw, %c0 : i64
      scf.if %any {
        func.call @put(%dp, %last, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      %d = llvm.call @memcpy(%dp, %data, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // The box as RESOURCE_INLINE_WRITEs of whole row bands, each within the
  // header's 16-bit payload length (VIRGL_MAX_PAYLOAD dwords, 11 of them
  // the box): one command unless the data is larger (a glyph mask of more
  // than 256 KiB); band k holds rows [k rows, (k + 1) rows) of the box.
  func.func @virgl_inline_write(%e: !llvm.ptr, %res: i64, %x: i64, %y: i64, %w: i64, %h: i64, %stride: i64, %data: !llvm.ptr, %bytes: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c11 = arith.constant 11 : i64
    %max = layout.constant @VIRGL_MAX_PAYLOAD
    %mw = arith.subi %max, %c11 : i64
    %cap = arith.muli %mw, %c4 : i64
    %small = arith.cmpi ule, %bytes, %cap : i64
    %one = arith.cmpi ule, %h, %c1 : i64
    %whole = arith.ori %small, %one : i1
    %nostride = arith.cmpi eq, %stride, %c0 : i64
    %single = arith.ori %whole, %nostride : i1
    scf.if %single {
      func.call @inline_one(%e, %res, %x, %y, %w, %h, %stride, %data, %bytes) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    } else {
      // Rows per band (at least one: a longer row latches -E2BIG).
      %r0 = arith.divui %cap, %stride : i64
      %rows = arith.maxui %r0, %c1 : i64
      %band = arith.muli %rows, %stride : i64
      scf.for %y0 = %c0 to %h step %rows : i64 {
        %left = arith.subi %h, %y0 : i64
        %bh = arith.minui %rows, %left : i64
        %off = arith.muli %y0, %stride : i64
        %rest = arith.subi %bytes, %off : i64
        %bb = arith.minui %band, %rest : i64
        %src = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %by = arith.addi %y, %y0 : i64
        func.call @inline_one(%e, %res, %x, %by, %w, %bh, %stride, %src, %bb) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func @virgl_copy_region(%e: !llvm.ptr, %dst: i64, %dx: i64, %dy: i64, %src: i64, %sx: i64, %sy: i64, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %op = layout.constant @VIRGL_CCMD_RESOURCE_COPY_REGION
    %p = func.call @cmd(%e, %op, %c0, %c13) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %c9 = arith.constant 9 : i64
      %c10 = arith.constant 10 : i64
      %c11 = arith.constant 11 : i64
      %c12 = arith.constant 12 : i64
      func.call @put(%p, %c1, %dst) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c3, %dx) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c4, %dy) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c6, %src) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c7, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c8, %sx) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c9, %sy) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c10, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c11, %w) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c12, %h) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c13, %c1) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @virgl_pipe_resource_create(%e: !llvm.ptr, %target: i64, %fmt: i64, %bind: i64, %w: i64, %h: i64, %flags: i64, %blob: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c11 = arith.constant 11 : i64
    %op = layout.constant @VIRGL_CCMD_PIPE_RESOURCE_CREATE
    %p = func.call @cmd(%e, %op, %c0, %c11) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %ok {
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %c9 = arith.constant 9 : i64
      %c10 = arith.constant 10 : i64
      func.call @put(%p, %c1, %target) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c2, %fmt) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c3, %bind) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c4, %w) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c5, %h) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c6, %c1) : (!llvm.ptr, i64, i64) -> ()     // depth
      func.call @put(%p, %c7, %c1) : (!llvm.ptr, i64, i64) -> ()     // array size
      func.call @put(%p, %c8, %c0) : (!llvm.ptr, i64, i64) -> ()     // last level
      func.call @put(%p, %c9, %c0) : (!llvm.ptr, i64, i64) -> ()     // samples
      func.call @put(%p, %c10, %flags) : (!llvm.ptr, i64, i64) -> ()
      func.call @put(%p, %c11, %blob) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Links vertex shader vs with fragment shader fs ahead of the first draw
  // that uses them (no geometry, tessellation or compute stage).
  func.func @virgl_link_shader(%e: !llvm.ptr, %vs: i64, %fs: i64) {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %op = layout.constant @VIRGL_CCMD_LINK_SHADER
    func.call @cmd_words(%e, %op, %c0, %c6, %vs, %fs, %c0, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> ()
    return
  }
}
