module {
  layout.struct @a {
    layout.field @x : @b
  }
  layout.struct @b {
    layout.field @y : @a
  }
}
