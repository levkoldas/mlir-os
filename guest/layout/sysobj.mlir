// Named system objects (guest/net/sysobj.mlir): the store collection that
// maps a name hash to its object, and the object's header.
module {
  // Collection id in shard 0 ("SYSOBJ" in ASCII).
  layout.const @SYSOBJ_COLL = 91699139744330
  layout.const @SYSOBJ_NAME_MAX = 64
  // Object contents: this header, the name, then the data.
  layout.struct @sysobj_hdr expect_size 8 {
    layout.field @name_len : i64
  }
}
