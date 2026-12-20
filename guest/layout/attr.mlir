// Object attributes (guest/store/attr.mlir).
module {
  // Collection on every shard: object id -> its attribute blob object (same
  // shard); on shard 0, key 0 (never an object id) -> the key dictionary
  // object.  "ATTR" in ASCII.
  layout.const @ATTR_COLL = 1096045650
  // Secondary-index ids: base | key id; numbers ("ATN" << 40) and strings
  // ("ATS" << 40).
  layout.const @ATTR_IDX_NUM = 4707473272415977472
  layout.const @ATTR_IDX_STR = 4707478769974116352
  layout.const @ATTR_KEY_MAX = 64
  layout.const @ATTR_STR_MAX = 1024
  layout.const @ATTR_BLOB_MAX = 65536
  layout.const @ATTR_SCALE_MAX = 18
  // Value kinds.
  layout.const @ATTR_STR = 0
  layout.const @ATTR_INT = 1
  layout.const @ATTR_DEC = 2

  // One attribute: key id, kind, and the value: an integer (num), a
  // decimal num / 10^scale (scale 0..18, no trailing zero digit in num
  // unless scale is 0) or a string (ptr, len).
  layout.struct @attr_val expect_size 48 {
    layout.field @key : i64
    layout.field @kind : i64
    layout.field @num : i64
    layout.field @scale : i64
    layout.field @len : i64
    layout.field @ptr : !llvm.ptr
  }

  // Blob reader/writer cursor: bytes [buf, buf + n), position, and the
  // first error (a read past n or a malformed varint: -EBADMSG).
  layout.struct @attr_cur expect_size 32 {
    layout.field @buf : !llvm.ptr
    layout.field @n : i64
    layout.field @pos : i64
    layout.field @err : i64
  }

  // One predicate of attr_select: attribute key (ptr, klen) equal to lo
  // (hi null), in the numeric range [lo, hi], or present (lo null); alt 1
  // starts a new alternative (OR) before this predicate.
  layout.struct @attr_pred expect_size 40 {
    layout.field @key : !llvm.ptr
    layout.field @klen : i64
    layout.field @lo : !llvm.ptr
    layout.field @hi : !llvm.ptr
    layout.field @alt : i64
  }

  // Object ids collected from attr_find: ids[0, n) of room cap, and the
  // first error (-ENOMEM).
  layout.struct @attr_ids expect_size 32 {
    layout.field @ids : !llvm.ptr
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @err : i64
  }

  // Resident key dictionary of a mounted volume (@store::@attr; store/
  // attr.mlir).  Keys by content: an insert-only open-addressing table
  // (@attr_tab); ids to keys: chunk c of the directory holds the entries
  // of ids [16 (2^c - 1), 16 (2^(c+1) - 1)).  @ATTR_STRIPES mutexes
  // serialise the blob updates of the objects that hash to them.
  layout.const @ATTR_CHUNKS = 40
  layout.const @ATTR_STRIPES = 256
  // attr_select: predicates evaluated as parallel tasks from this many
  // (the measured crossover, store/attr.mlir header); a reduction level
  // combines its pairs as parallel tasks from this many.
  layout.const @ATTR_SELECT_PAR = 2
  layout.const @ATTR_PAIR_PAR = 2
  layout.struct @attr_key expect_size 96 {
    layout.field @id : i64
    layout.field @len : i64
    layout.field @hash : i64             // xxh64 of the bytes
    layout.field @pad : i64
    layout.field @bytes : i8 count 64
  }
  // Hash table header; mask + 1 entry slots (null: free) follow.
  layout.struct @attr_tab expect_size 24 {
    layout.field @mask : i64
    layout.field @used : i64
    layout.field @prev : !llvm.ptr       // the table it replaced (freed at unmount)
  }
  layout.struct @attr_dict expect_size 14744 {
    layout.field @append : @mutex        // new keys: id, entry, dictionary object
    layout.field @count : i64            // published keys (ids 0 .. count - 1)
    layout.field @doid : i64             // dictionary object, 0 none yet (append lock)
    layout.field @dsz : i64              // its size (append lock)
    layout.field @tab : !llvm.ptr        // @attr_tab, null while empty
    layout.field @chunks : !llvm.ptr count @ATTR_CHUNKS
    layout.field @stripes : @mutex count @ATTR_STRIPES
  }
}
