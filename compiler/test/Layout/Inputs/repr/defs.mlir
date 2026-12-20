module {
  // natural: a 0, b 8, c 16 -> 24
  layout.struct @nat {
    layout.field @a : i8
    layout.field @b : i64
    layout.field @c : i8
  }
  // reordered: b 0, a 8, c 9 -> 16
  layout.struct @re repr "reordered" {
    layout.field @a : i8
    layout.field @b : i64
    layout.field @c : i8
  }
  // packed: a 0, b 1 (accessed at alignment 1), c 9 -> 10, align 1
  layout.struct @pk repr "packed" {
    layout.field @a : i8
    layout.field @b : i64
    layout.field @c : i8
  }
  // auto with the plan: x and y are hot, the array cold.  Natural order
  // puts y on the third line; hot-first puts x and y on the first.
  layout.struct @au repr "auto" {
    layout.field @x : i64
    layout.field @cold : i64 count 16
    layout.field @y : i64
  }
  // auto, but embedded in a pinned struct: keeps its declared layout.
  layout.struct @emb repr "auto" {
    layout.field @x : i64
    layout.field @cold : i64 count 16
    layout.field @y : i64
  }
  layout.struct @pin expect_size 144 {
    layout.field @e : @emb
  }
}
