// virgl command stream (virglrenderer src/virgl_protocol.h and
// src/virgl_hw.h, release 1.3.0) and the Gallium enums it carries
// (Mesa src/gallium/include/pipe/p_defines.h).  The encoder object of
// render/virgl.mlir.
module {
  // enum virgl_context_cmd.
  layout.const @VIRGL_CCMD_CREATE_OBJECT = 1
  layout.const @VIRGL_CCMD_BIND_OBJECT = 2
  layout.const @VIRGL_CCMD_DESTROY_OBJECT = 3
  layout.const @VIRGL_CCMD_SET_VIEWPORT_STATE = 4
  layout.const @VIRGL_CCMD_SET_FRAMEBUFFER_STATE = 5
  layout.const @VIRGL_CCMD_SET_VERTEX_BUFFERS = 6
  layout.const @VIRGL_CCMD_CLEAR = 7
  layout.const @VIRGL_CCMD_DRAW_VBO = 8
  layout.const @VIRGL_CCMD_RESOURCE_INLINE_WRITE = 9
  layout.const @VIRGL_CCMD_SET_SAMPLER_VIEWS = 10
  layout.const @VIRGL_CCMD_SET_CONSTANT_BUFFER = 12
  layout.const @VIRGL_CCMD_SET_SCISSOR_STATE = 15
  layout.const @VIRGL_CCMD_RESOURCE_COPY_REGION = 17
  layout.const @VIRGL_CCMD_BIND_SAMPLER_STATES = 18
  layout.const @VIRGL_CCMD_BIND_SHADER = 31
  layout.const @VIRGL_CCMD_PIPE_RESOURCE_CREATE = 48
  layout.const @VIRGL_CCMD_LINK_SHADER = 52

  // enum virgl_object_type.
  layout.const @VIRGL_OBJECT_BLEND = 1
  layout.const @VIRGL_OBJECT_RASTERIZER = 2
  layout.const @VIRGL_OBJECT_DSA = 3
  layout.const @VIRGL_OBJECT_SHADER = 4
  layout.const @VIRGL_OBJECT_VERTEX_ELEMENTS = 5
  layout.const @VIRGL_OBJECT_SAMPLER_VIEW = 6
  layout.const @VIRGL_OBJECT_SAMPLER_STATE = 7
  layout.const @VIRGL_OBJECT_SURFACE = 8

  // enum virgl_formats.
  layout.const @VIRGL_FORMAT_B8G8R8A8_UNORM = 1
  layout.const @VIRGL_FORMAT_B8G8R8A8_SRGB = 100
  layout.const @VIRGL_FORMAT_B8G8R8X8_SRGB = 101
  layout.const @VIRGL_FORMAT_R32G32B32A32_FLOAT = 31
  layout.const @VIRGL_FORMAT_R8_UNORM = 64

  // VIRGL_BIND_*.
  layout.const @VIRGL_BIND_RENDER_TARGET = 2
  layout.const @VIRGL_BIND_SAMPLER_VIEW = 8
  layout.const @VIRGL_BIND_VERTEX_BUFFER = 16

  // Gallium: pipe_texture_target, pipe_shader_type, pipe_prim_type,
  // PIPE_CLEAR_COLOR0, pipe_blendfactor, pipe_tex_wrap/filter,
  // PIPE_MASK_RGBA.
  layout.const @PIPE_BUFFER = 0
  layout.const @PIPE_TEXTURE_2D = 2
  layout.const @PIPE_SHADER_VERTEX = 0
  layout.const @PIPE_SHADER_FRAGMENT = 1
  layout.const @PIPE_PRIM_TRIANGLES = 4
  layout.const @PIPE_BLENDFACTOR_ONE = 1
  layout.const @PIPE_BLENDFACTOR_INV_SRC_ALPHA = 19
  layout.const @PIPE_BLENDFACTOR_INV_SRC1_COLOR = 25
  layout.const @PIPE_TEX_FILTER_NEAREST = 0
  layout.const @PIPE_TEX_FILTER_LINEAR = 1

  // A command's payload length is the header's bits 16..31.
  layout.const @VIRGL_MAX_PAYLOAD = 65535

  // Command-stream encoder (render/virgl.mlir): dwords [0, len) of buf
  // (cap dwords allocated); err latches the first allocation failure.
  layout.struct @virgl_enc expect_size 32 {
    layout.field @buf : !llvm.ptr
    layout.field @len : i64
    layout.field @cap : i64
    layout.field @err : i64
  }

  // GPU renderer (render/gpurender.mlir).  Vertices: {x, y, u, v} pixel
  // position and texture coordinate, premultiplied colour, two parameter
  // vectors a and b (binary32 each).
  layout.const @GPUR_ATLAS = 1024           // glyph atlas texture side
  layout.const @GPUR_PIPELINES = 13
  // Path segments: a GPUR_SEG_W-texel-wide R32G32B32A32_FLOAT texture,
  // segment k at texel (k mod GPUR_SEG_W, k div GPUR_SEG_W).
  layout.const @GPUR_SEG_W = 4096

  layout.struct @gpur_vertex expect_size 64 {
    layout.field @x : f32
    layout.field @y : f32
    layout.field @u : f32
    layout.field @v : f32
    layout.field @r : f32
    layout.field @g : f32
    layout.field @b : f32
    layout.field @a : f32
    layout.field @p : f32 count 8
  }

  // One draw of a frame: pipeline (fragment shader index), texture
  // sampler view (0: none) and sampler state, vertex range, clip box and
  // shape clip.
  layout.struct @gpur_draw expect_size 88 {
    layout.field @pipe : i64
    layout.field @view : i64
    layout.field @sampler : i64
    layout.field @first : i64
    layout.field @count : i64
    layout.field @cx0 : i64
    layout.field @cy0 : i64
    layout.field @cx1 : i64
    layout.field @cy1 : i64
    layout.field @clip : i64            // shape clip entry (0: none)
    layout.field @op : i64              // render pass (@gpur_op; 0: the target)
  }

  // A job of the frame build's fill pass: the vertices [first, first +
  // count) of one scene command (cmd, its index id; drawn again by the
  // fill with view, the texture its count pass resolved, lin, its
  // linear flag, and a text command's glyph records [g0, g0 + gn)) or of
  // one quad drawn outside a
  // command (cmd null: pipeline, view, sampler, corners q = {x0, y0, x1,
  // y1, u0, v0, u1, v1}, vertex colour col, parameters par), in the state
  // it was counted in: clip box, shape clip entry and render pass.
  layout.struct @gpur_job expect_size 208 {
    layout.field @cmd : !llvm.ptr
    layout.field @id : i64
    layout.field @first : i64
    layout.field @count : i64
    layout.field @cx0 : i64
    layout.field @cy0 : i64
    layout.field @cx1 : i64
    layout.field @cy1 : i64
    layout.field @clip : i64
    layout.field @op : i64
    layout.field @view : i64
    layout.field @lin : i64
    layout.field @pipe : i64
    layout.field @samp : i64
    layout.field @g0 : i64
    layout.field @gn : i64
    layout.field @q : f32 count 8
    layout.field @col : f32 count 4
    layout.field @par : f32 count 8
  }

  // A glyph the count pass met in a text command: its mask's place in
  // the atlas (x | y << 16), the mask's size and its position.
  layout.struct @gpur_glyph expect_size 40 {
    layout.field @place : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @dx : i64
    layout.field @dy : i64
  }

  // A render pass of a frame into a texture: an effect group's layer
  // (cleared, then its content's draws), one blur pass, or a scene
  // surface's buffer (its damage over what it holds): surface, the
  // texture's size, the scene position of its texel (0, 0), whether it
  // starts cleared, and the box (scene coordinates) its draws are
  // scissored to.
  layout.struct @gpur_op expect_size 80 {
    layout.field @surf : i64
    layout.field @tw : i64
    layout.field @th : i64
    layout.field @x0 : i64
    layout.field @y0 : i64
    layout.field @clear : i64
    layout.field @sx0 : i64
    layout.field @sy0 : i64
    layout.field @sx1 : i64
    layout.field @sy1 : i64
  }

  // The textures of one effect group drawn by a frame (its slot): the
  // layer L (rendered and sampled through B8G8R8A8_SRGB views) and the
  // blur pass targets B1, B2 (B8G8R8A8_UNORM surfaces and views), all tw x
  // th texels.
  layout.struct @gpur_layer expect_size 88 {
    layout.field @res : i64 count 3
    layout.field @tw : i64
    layout.field @th : i64
    layout.field @surf : i64 count 3
    layout.field @view : i64 count 3
  }

  // A clip entry: the fragment-shader constants of the open shape clips,
  // GPUR_CLIP_SLOTS slots of GPUR_CLIP_WORDS binary32 words (one i64 per
  // word), slot k at CONST[5k..5k+4]: CONST[5k] = (lo, hi) of a rounded
  // box, CONST[5k+1] = (r + 1/2, box on, triangle on, slot active),
  // CONST[5k+2..5k+4] = the triangle's edges (n.x, n.y, c, 0).  Scene
  // clips nest at most 8 deep (render/scene.mlir), so 8 slots hold every
  // nesting of shape clips.
  layout.const @GPUR_CLIP_WORDS = 20
  layout.const @GPUR_CLIP_SLOTS = 8
  layout.const @GPUR_CLIP_ENTRY = 160

  // A GPU resource the renderer tracks: host resource, its virgl object
  // (surface or sampler view), the last fence that used it, the frame
  // that last used it, and what it caches: a retained image (null for a
  // shadow, whose texture is keyed by its parameters) or a render target.
  // A planar Y'CbCr image is three R8 textures (@planes 3): @res / @handle
  // the luma texture and view, @pres the chroma resources, whose views
  // are @handle + 1 and @handle + 2.  A scene surface's buffer
  // (gpur_render_image) is a render target texture: @rt its attachment
  // (virgl: an sRGB surface object; Venus: the texture's handle), 0 for
  // any other record.
  layout.struct @gpur_res expect_size 128 {
    layout.field @key : i64
    layout.field @res : i64
    layout.field @handle : i64
    layout.field @fence : i64
    layout.field @frame : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @img : !llvm.ptr
    layout.field @backing : !llvm.ptr
    layout.field @params : i64 count 3   // a shadow's geometry, radii, colour
    layout.field @planes : i64
    layout.field @pres : i64 count 2
    layout.field @rt : i64
  }

  // A glyph atlas texture: host resource, glyph key -> packed place map
  // and the shelf packer's state (current shelf's next x, its top y and
  // height).
  layout.struct @gpur_atlas expect_size 40 {
    layout.field @res : i64
    layout.field @map : !llvm.ptr
    layout.field @x : i64
    layout.field @y : i64
    layout.field @row : i64
  }
  // Atlases: GPUR_ATLAS_GRAY (R8 coverage) and GPUR_ATLAS_LCD (per-channel
  // subpixel coverage in B8G8R8A8 texels).
  layout.const @GPUR_ATLAS_GRAY = 0
  layout.const @GPUR_ATLAS_LCD = 1
  layout.struct @gpur expect_size 672 {
    layout.field @vk : !llvm.ptr        // Venus backend (render/vkrender.mlir), null: virgl
    layout.field @ctx : i64
    layout.field @enc : !llvm.ptr
    layout.field @blob : i64            // vertex buffers are mapped host blobs
    layout.field @vb_res : i64 count 2
    layout.field @vb_fence : i64 count 2
    layout.field @vb_map : !llvm.ptr count 2
    layout.field @vb_cap : i64          // bytes per vertex buffer
    layout.field @vb_hoff : i64         // host-visible offset of the vertex blobs
    layout.field @vb_cur : i64
    layout.field @verts : !llvm.ptr     // the frame's vertices (CPU copy)
    layout.field @nverts : i64
    layout.field @verts_cap : i64
    layout.field @draws : !llvm.ptr
    layout.field @ndraws : i64
    layout.field @draws_cap : i64
    layout.field @draws2 : !llvm.ptr    // the sort's other array (@pass_spans)
    layout.field @draws2_cap : i64
    layout.field @spans : !llvm.ptr     // per pass: first draw, draw count
    layout.field @spans_cap : i64       // passes
    layout.field @last_fence : i64      // fence of the last virgl submission
    layout.field @enc2 : !llvm.ptr      // the encoder not in use, its buffer the device's until
    layout.field @enc2_fence : i64      // this fence retires
    layout.field @lcd_buf : !llvm.ptr   // subpixel masks repacked for upload
    layout.field @lcd_cap : i64
    layout.field @atlas : @gpur_atlas count 2
    layout.field @res_map : !llvm.ptr   // key -> @gpur_res
    layout.field @res_list : !llvm.ptr  // @gpur_res pointers
    layout.field @nres : i64
    layout.field @res_cap : i64
    layout.field @next_handle : i64
    layout.field @frame : i64
    layout.field @fail : i64            // first error of the frame
    layout.field @tex_max : i64         // the host's largest 2D texture side
    layout.field @color : i64           // current text colour (glyph callback)
    layout.field @lcd : i64             // the frame's glyph mask format (glyph_subpixel)
    layout.field @cx0 : i64             // current clip (glyph callback)
    layout.field @cy0 : i64
    layout.field @cx1 : i64
    layout.field @cy1 : i64
    layout.field @frames : i64
    layout.field @draw_calls : i64
    // The last frame build's count pass and fill pass (@build), ns.
    layout.field @count_ns : i64
    layout.field @fill_ns : i64
    layout.field @clips : !llvm.ptr     // GPUR_CLIP_ENTRY i64 per entry
    layout.field @nclips : i64
    layout.field @clips_cap : i64
    layout.field @cur_clip : i64        // the current shape clip entry
    layout.field @segs_res : i64        // path segment texture (0: none)
    layout.field @segs_rows : i64       // its rows
    layout.field @segpool : !llvm.ptr   // path binning buffers (@seg_pool)
    layout.field @lays : !llvm.ptr      // @gpur_layer per slot
    layout.field @lay_cap : i64
    layout.field @lay_used : i64        // slots this frame
    layout.field @ops : !llvm.ptr       // @gpur_op; op 0 is the target
    layout.field @nops : i64
    layout.field @ops_cap : i64
    layout.field @order : !llvm.ptr     // ops in execution order
    layout.field @norder : i64
    layout.field @cur_op : i64          // the op new draws go to
    // Frame build (render/gpurender.mlir @build): 1 in a fill range's
    // copy of this record, 0 in the renderer (the count pass); while the
    // count pass is inside a scene command, 1 (its quads are the
    // command's job); the command's texture view and whether its texels
    // are encoded linear premultiplied (render/gpurender.mlir
    // @image_tex); the jobs.
    layout.field @fill : i64
    layout.field @incmd : i64
    layout.field @jview : i64
    layout.field @jlin : i64
    layout.field @jobs : !llvm.ptr     // @gpur_job
    layout.field @njobs : i64
    layout.field @jobs_cap : i64
    // The frame's glyph records (@gpur_glyph); in a fill range's copy the
    // records of the text command being drawn, [jg0, jg0 + jgn).
    layout.field @glyphs : !llvm.ptr
    layout.field @nglyphs : i64
    layout.field @glyphs_cap : i64
    layout.field @jg0 : i64
    layout.field @jgn : i64
  }
}
