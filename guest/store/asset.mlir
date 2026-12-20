// Typed image, audio and video assets (spec §12.3: "image/audio/table asset:
// typed descriptor and shared extents; native decode or direct typed
// access").
//
// An asset is an ordinary object whose head kind word names its asset class
// (@ASSET_IMAGE, @ASSET_AUDIO, @ASSET_VIDEO; store/object.mlir
// obj_create_kind), which also fixes its chunk size: 128 KiB for images,
// 256 KiB for audio and video (decoded or streamed whole, so larger chunks
// halve or quarter the descriptors, tree entries and device requests per
// byte and give the codecs a larger window), 64 KiB for byte objects
// (random access).  Its bytes are the encoded media file, stored in shared,
// immutable extents like every object (clones and range clones of the
// same class share them).
//
// The typed descriptor is what a consumer needs before decoding: the format
// code and the geometry (images and video: width, height; audio: sample
// rate, channels, sample bits) plus one more byte (images: bytes per pixel
// of the decoded form; audio: bits per sample; video: frames per second).
// It lives in the shard's index tree as (@ASSET_IDX, oid, 0) -> packed word
// fmt | a << 8 | b << 32 | c << 56 (fmt, c: 8 bits; a, b: 24 bits), written
// under the shard lock and committed with the shard; obj_delete_locked drops
// it with the object.  Index entries are not versioned: snapshots of the
// object keep its bytes, not its descriptor.
//
// Producers and consumers: `view` (media/view.mlir decoding) records an
// image's descriptor after a successful decode and `play` an audio
// stream's after its header (apps/cmd_media.mlir); `obj asset <id>`
// prints class, chunk size and descriptor (apps/cmd_objm.mlir).
//
// API (st = mounted store; d = @asset_desc {fmt, a, b, c}):
//   obj_asset_set(st, oid, d) -> 0 | -EINVAL (not a media asset object: a
//       byte object or typed column (store/tcol.mlir), or a field out of
//       range) | -ENOENT | err
//   obj_asset_get(st, oid, d) -> 1 (d filled) | 0 none | -EINVAL | err
// Store-internal:
//   st_asset_drop_locked(sh, oid) -> 0 | err   (shard lock held)
// Complexity: O(log n) per call (one index-tree operation plus the head
// lookup, O(1) when the head is resident).
module {
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @st_head_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64

  func.func private @itree(%sh: !llvm.ptr) -> !llvm.ptr {
    %ti = layout.constant @TREE_SIDX
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    return %t : !llvm.ptr
  }
  // The shard of oid or null.
  func.func private @shard_of(%s: !llvm.ptr, %oid: i64) -> !llvm.ptr {
    %c56 = arith.constant 56 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %shard = arith.shrui %oid, %c56 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %shard, %n : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %p = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // 0 when oid is a live media asset object (image, audio or video class),
  // -EINVAL when it is another object (bytes, a typed column) or record,
  // -ENOENT, or a read error (lock held).
  func.func private @is_asset(%sh: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
    %ty = arith.andi %k, %c255 : i64
    %kcs = layout.constant @KIND_CLASS_SHIFT
    %cl0 = arith.shrui %k, %kcs : i64
    %cl = arith.andi %cl0, %c255 : i64
    %obj = arith.cmpi eq, %ty, %c0 : i64
    %media0 = arith.cmpi ne, %cl, %c0 : i64
    %kcol = layout.constant @ASSET_COL_I64
    %media1 = arith.cmpi ult, %cl, %kcol : i64
    %typed = arith.andi %media0, %media1 : i1
    %ok = arith.andi %obj, %typed : i1
    %v = arith.select %ok, %c0, %einval : i64
    %found = arith.cmpi eq, %g, %c1 : i64
    %gbad = arith.cmpi slt, %g, %c0 : i64
    %miss = arith.select %gbad, %g, %enoent : i64
    %r = arith.select %found, %v, %miss : i64
    return %r : i64
  }

  func.func @obj_asset_set(%s: !llvm.ptr, %oid: i64, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c56 = arith.constant 56 : i64
    %c256 = arith.constant 256 : i64
    %c2p24 = arith.constant 16777216 : i64
    %einval = arith.constant -22 : i64
    %fmt = layout.load %d, @asset_desc::@fmt : !llvm.ptr -> i64
    %a = layout.load %d, @asset_desc::@a : !llvm.ptr -> i64
    %b = layout.load %d, @asset_desc::@b : !llvm.ptr -> i64
    %cc = layout.load %d, @asset_desc::@c : !llvm.ptr -> i64
    %o1 = arith.cmpi ult, %fmt, %c256 : i64
    %o2 = arith.cmpi ult, %a, %c2p24 : i64
    %o3 = arith.cmpi ult, %b, %c2p24 : i64
    %o4 = arith.cmpi ult, %cc, %c256 : i64
    %o12 = arith.andi %o1, %o2 : i1
    %o34 = arith.andi %o3, %o4 : i1
    %fits = arith.andi %o12, %o34 : i1
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %hassh = llvm.icmp "ne" %sh, %z : !llvm.ptr
    %go = arith.andi %fits, %hassh : i1
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    %r = scf.if %go -> (i64) {
      %r2 = scf.if %isf -> (i64) {
        scf.yield %failed : i64
      } else {
        %w1 = arith.shli %a, %c8 : i64
        %w2 = arith.shli %b, %c32 : i64
        %w3 = arith.shli %cc, %c56 : i64
        %w12 = arith.ori %w1, %w2 : i64
        %w123 = arith.ori %w12, %w3 : i64
        %word = arith.ori %w123, %fmt : i64
        %vb = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        llvm.store %word, %vb : i64, !llvm.ptr
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %ok = func.call @is_asset(%sh, %oid) : (!llvm.ptr, i64) -> i64
        %isok = arith.cmpi eq, %ok, %c0 : i64
        %x = scf.if %isok -> (i64) {
          %t = func.call @itree(%sh) : (!llvm.ptr) -> !llvm.ptr
          %ix = layout.constant @ASSET_IDX
          %p = llvm.call @bpt_put(%t, %ix, %oid, %c0, %vb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
          %pbad = arith.cmpi slt, %p, %c0 : i64
          %y = arith.select %pbad, %p, %c0 : i64
          scf.yield %y : i64
        } else {
          scf.yield %ok : i64
        }
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @obj_asset_get(%s: !llvm.ptr, %oid: i64, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %m24 = arith.constant 16777215 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %nosh = llvm.icmp "eq" %sh, %z : !llvm.ptr
    %r = scf.if %nosh -> (i64) {
      scf.yield %einval : i64
    } else {
      %vb = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %ok = func.call @is_asset(%sh, %oid) : (!llvm.ptr, i64) -> i64
      %isok = arith.cmpi eq, %ok, %c0 : i64
      %g = scf.if %isok -> (i64) {
        %t = func.call @itree(%sh) : (!llvm.ptr) -> !llvm.ptr
        %ix = layout.constant @ASSET_IDX
        %x = llvm.call @bpt_get(%t, %ix, %oid, %c0, %vb) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %ok : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %found = arith.cmpi eq, %g, %c1 : i64
      scf.if %found {
        %w = llvm.load %vb : !llvm.ptr -> i64
        %fmt = arith.andi %w, %c255 : i64
        %a0 = arith.shrui %w, %c8 : i64
        %a = arith.andi %a0, %m24 : i64
        %b0 = arith.shrui %w, %c32 : i64
        %b = arith.andi %b0, %m24 : i64
        %cc = arith.shrui %w, %c56 : i64
        layout.store %fmt, %d, @asset_desc::@fmt : i64, !llvm.ptr
        layout.store %a, %d, @asset_desc::@a : i64, !llvm.ptr
        layout.store %b, %d, @asset_desc::@b : i64, !llvm.ptr
        layout.store %cc, %d, @asset_desc::@c : i64, !llvm.ptr
      }
      scf.yield %g : i64
    }
    return %r : i64
  }

  func.func @st_asset_drop_locked(%sh: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = func.call @itree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %ix = layout.constant @ASSET_IDX
    %d = llvm.call @bpt_del(%t, %ix, %oid, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %gone = arith.cmpi eq, %d, %c1 : i64
    scf.if %gone {
      layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    }
    %bad = arith.cmpi slt, %d, %c0 : i64
    %r = arith.select %bad, %d, %c0 : i64
    return %r : i64
  }
}
