// Records of the triangle setup (render/raster.mlir) and of the affine
// texture-coordinate stage (render/shader.mlir).  Field meanings are
// documented in the owning modules' headers.
module {
  // render/raster.mlir: the three edge equations of a triangle as
  // per-coefficient 4-lane vectors (lane i = edge i, lane 3 = padding).
  layout.struct @tri_edges expect_size 128 {
    layout.field @a : i64 count 4
    layout.field @b : i64 count 4
    layout.field @c : i64 count 4
    layout.field @len : i64 count 4
  }

  // render/shader.mlir: u = a x + b y + c, v = d x + e y + f (32.32 fixed
  // point texel coordinates) and the clamp bounds of the 24.8 results.
  layout.struct @sh_affine expect_size 64 {
    layout.field @a : i64
    layout.field @b : i64
    layout.field @c : i64
    layout.field @d : i64
    layout.field @e : i64
    layout.field @f : i64
    layout.field @umax : i64
    layout.field @vmax : i64
  }
}
