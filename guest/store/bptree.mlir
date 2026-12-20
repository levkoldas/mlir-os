// Copy-on-write B+tree of the object store (spec 12.2, 13.1): 4 KiB slotted
// node pages holding byte-string keys of 1..@BPT_KEY_MAX (255) bytes in
// unsigned lexicographic order (memcmp order, a key before every longer
// key it is a prefix of) and fixed-size values per tree.  Updates shadow
// the root-to-leaf path (O. Rodeh, "B-trees, Shadowing, and Clones", ACM
// TOS 3(4), 2008): a node that was written is never overwritten; modifying
// it makes its RAM copy dirty and hands the old address to the store
// (release), so small updates copy only the changed metadata path and the
// last committed tree stays intact on disk until the next commit is
// durable.  Deletion is free-at-empty (T. Johnson, D. Shasha, "Utilization
// of B-trees with inserts, deletes and modifies", PODS 1989): nodes are
// never merged or rebalanced; a node is removed only when its last entry
// goes, and an internal root with one child collapses.
//
// Node page (4096 bytes, little-endian), the slotted page of G. Graefe,
// "Modern B-Tree Techniques", Found. Trends Databases 3(4), 2011, §3:
//   +0   magic  u32  0x4E423052
//   +4   level  u16  0 = leaf, children are one level lower
//   +6   count  u16  1..@BPT_FANOUT_MAX entries (written nodes are never
//                    empty)
//   +8   gen    u64  flush generation
//   +16  time   u64  flush time
//   +24  vsize  u16  value size of the tree (multiple of 8, 8..64)
//   +26  tag    u16  tree tag (bpt_init): a node read for another tree fails
//                    verification
//   +28  crc    u32  crc32c(0, image, 4096) with this field zero
//   +32  plen   u16  length P of the node's key prefix (<= 255)
//   +34  lo     u16  offset of the lowest entry byte
//   +36  pad    u32  zero
//   +40  slot array: count u16 entry offsets in ascending key order (dense)
//        free space up to lo, zero
//   [lo, 4096 - P)  entries: suffix length u8, suffix bytes, then the
//        payload, unaligned: the vsize-byte value (leaf) or the child
//        address u64 (internal)
//   [4096 - P, 4096)  the prefix bytes
// Prefix truncation (R. Bayer, K. Unterauer, "Prefix B-trees", ACM TODS
// 2(1), 1977; Graefe §4.2): every key of a leaf, and every key but key 0
// of an internal node, starts with the node's prefix, which is stored once;
// an entry stores only the rest of its key.  Internal key i >= 1 is a
// lower bound of child i's subtree and exceeds every key of child i - 1;
// key 0 is the exact minimum of the node's subtree (lowered on insert,
// refreshed from the new child 0 when the minimum leaves on delete) and is
// stored whole, outside the prefix, so changing it never re-expands the
// other entries.  Object, extent, collection and index keys are word
// tuples whose leading words a leaf's keys share (shard and sequence
// bytes of object ids, collection and index ids), so the prefix removes
// those bytes from every entry and raises the fanout of all four word
// trees; directory names (store/view.mlir) share the directory id and
// often longer name prefixes.
// Capacity is in bytes.  A node's charged size is 40 + P + per entry 3
// (slot, suffix length) + suffix + payload, with an internal key 0 charged
// at 3 + 255 + 8 bytes whatever its length (replacing it always fits);
// every node's charged size is at most 4096.  An entry takes at most
// 3 + 255 + 64 bytes, so a node holds at least 11 of them.  RAM images
// keep every header field but gen, time and crc current at all times;
// flush sets gen, time, the child addresses and the crc.  New and rebuilt
// images zero their free space, so unused bytes never carry unrelated heap
// contents to disk.
//
// Search compares the probe once with the node prefix (a probe that does
// not share it lies before or after every prefixed entry) and binary-
// searches the slots comparing only the probe's bytes after the prefix.
// An insert that shares the stored prefix and fits goes in place (the
// slot array shifts by one slot, the entry is written below lo); a delete
// compacts in place (the entries below the removed one move up by its
// size, no hole stays); anything else rebuilds the node from a copy with
// the longest common prefix of its first and last prefixed keys (the keys
// between share it), O(page).  A node that cannot take an insert splits:
// at the byte midpoint of its entries with the new one when both halves
// fit, each half taking the longest common prefix of its own keys (it can
// only grow); otherwise the new key does not share the node's prefix and
// sits at one end of it, and the split separates it (with key 0 of an
// internal node) from the old entries, which fit as before.  The split
// plan is a function of the entry sequence alone, so the preparation pass
// and the update pass split alike.  An internal right node's key 0 (the
// separator inserted into the parent) becomes the exact minimum of its
// child 0.
//
// Records: layout @bpt_img, @bpt_node, @bpt_tree, @bpt_ops
// (guest/layout/bptree.mlir), @bpt_fge_ctx, @bpt_wscan_ctx, @bpt_item,
// @bpt_bulk (guest/layout/bptree_ext.mlir).
// RAM node handle (@bpt_node): the image (null while the node is not
// resident), the written address (0 = dirty: never written or modified
// since its last write), the child handles of a resident internal node,
// the level its image must have, and LRU links.
// Callback table (@bpt_ops):
//   release(ctx, addr)              a clean node is replaced (shadowed) or
//                                   dropped; the tree forgets addr
//   read(ctx, addr, buf) -> i64     fill 4096 bytes; 0 | -errno; called
//                                   concurrently by the read-ahead of
//                                   bpt_nodes (bpt_prefetch)
//   alloc(ctx) -> i64               new node address > 0 | -errno
//   write(ctx, addr, image) -> i64  0 | -errno; called concurrently for
//                                   different addresses by bpt_flush
//
// Residency.  bpt_load creates only the root handle; a node's image is
// read and verified when a walk first reaches it (bpt_fault: magic, crc,
// vsize, tag, the level its parent implies, count, and that the prefix,
// slots and entries lie inside the page with keys of 1..255 bytes;
// -EBADMSG), and faulting an internal node creates handles (address, no
// image) for its children.  Dirty nodes are always resident.  Clean
// resident nodes sit on an LRU list, most recently used first; every walk
// moves the nodes it passes to the front.  When an operation ends with
// more than `cap` resident images the least recently used clean node is
// unloaded until the count is back under cap or no clean resident node is
// left: its image and every resident image below it are freed (a clean
// node roots a clean subtree), its handle stays with the address.  Full
// walks (scans, bpt_nodes) unload again whatever they faulted in, so a
// scan of a large tree keeps at most one path resident.  Residency and
// evictions are accounted in the store's chunk cache statistics
// (cache_nodes_add, cache_nodes_evicted, store/cache.mlir).
//
// Invariant: a dirty node's parent is dirty, so a clean node roots a clean
// subtree and a dirty parent's child-address fields are refreshed at flush.
// Every modifying operation first locates its path read-only (a delete of
// an absent key changes nothing) and faults in every node it will read,
// then shadows the path top-down: a clean node becomes dirty in place
// (release(old addr), addr = 0; its RAM image is the shadow, the written
// original is untouched), a dirty node is changed in place.  Inserts plan
// bottom-up first: which path nodes split, the separator each split hands
// up and the child whose minimum becomes an internal right node's key 0
// (faulted in); then the nodes for every split (plus a new root when all
// path nodes split) and a scratch page are allocated before anything is
// shadowed, so an error leaves the tree unchanged.
//
// Height: a split needs a node that cannot take one more entry, i.e. at
// least (4096 - 40 - 255) / 266 + 1 = 15 entries with the new one, and a
// new root starts with 2, so each level above the leaves costs at least 13
// splits of the level below.  A midpoint split leaves each half at most
// half the bytes plus one entry, (4096 + 3 * 322) / 2 < 4096 - 40 - 255,
// so it always fits when the new key shares the node's prefix; a prefix
// boundary split can leave the old half as full as before, so a
// pathological key sequence could split one node per insert.  The height
// is therefore capped: a root image of level
// >= @BPT_HEIGHT_MAX (24) fails verification (-EBADMSG) and an insert that
// would add a level above that fails with -ENOSPC (tree unchanged), so the
// 32-entry path arrays never overflow and recursion depth stays <= 24.
//
// API (the caller serialises all calls on one tree; scan and node
// callbacks must not modify it; one tree is used through one key family).
// -errno results from reading a node (I/O, -EBADMSG, -ENOMEM) leave the
// tree unchanged.  Byte keys (key, klen): get, put and del take 1..255
// bytes, scan bounds and first_ge probes 0..255 (-EINVAL otherwise):
//   bpt_init(t, vsize, ops, ctx, tag, cap)    tag: low 16 bits stamped in
//                                             images; cap: resident images
//   bpt_vget(t, key, klen, val_out) -> i64    1 found (vsize bytes copied
//                                             when val_out non-null) | 0 |
//                                             -errno
//   bpt_vput(t, key, klen, val) -> i64        0 inserted | 1 replaced |
//                                             -errno (tree unchanged;
//                                             -ENOSPC: height cap); a
//                                             value equal to the stored
//                                             one shadows nothing
//   bpt_vdel(t, key, klen) -> i64             1 removed | 0 absent | -errno
//   bpt_vscan(t, lo, lolen, hi, hilen, cb, cbctx) -> i64
//       in-order cb(cbctx, keyptr, klen, valptr) -> i64 for lo <= key <= hi
//       (hi null: no upper bound); the key and an 8-byte aligned copy of
//       the value are valid during the call; a nonzero cb result stops the
//       scan and is returned; else 0 | -errno
//   bpt_vfirst_ge(t, key, klen, key_out, klen_out, val_out) -> i64
//       1 with the smallest key >= key (up to 255 bytes), its length (i64)
//       and its value copied to the non-null outputs | 0 | -errno
// Word keys: (k0, k1, k2) is the 24-byte big-endian encoding of the three
// u64 words, whose byte order is the unsigned lexicographic word order:
//   bpt_get(t, k0, k1, k2, val_out), bpt_put(t, k0, k1, k2, val),
//   bpt_del(t, k0, k1, k2)                    as the byte forms
//   bpt_put_batch(t, recs, n) -> i64          n records of a 24-byte key
//       (three native u64 words) + vsize-byte value, keys strictly
//       ascending (-EINVAL, nothing applied, otherwise): number of new keys
//       | -errno (the records before the failing one are applied; a bulk
//       load applies all or nothing).  From @bpt_tree::@bulk_min records,
//       when the keys fall into one gap of the tree (bpt_gap: no key in
//       [first, last], all routed to one leaf position), a bulk load (all
//       records are new); else the sorted batch edit (spec 34.2): one
//       root-to-leaf walk per touched leaf, not per record.  The group's
//       first record goes through a put (it may lower the leaf minimum or
//       split); the records after it that route to the same leaf (below
//       the separator that bounds the leaf, read off the path) are placed
//       into the now dirty leaf directly while it has room, so k records
//       touching L leaves cost O(L log n + k log f) comparisons and copy
//       each changed ancestor once.
//   bpt_bulk_prep(t, recs, n) -> pre | null   the leaves of a bulk load,
//       built before the caller takes the tree's lock: it touches no tree
//       state (only vsize, tag and the cutoffs).  Null below
//       @bpt_tree::@bulk_min records, for keys not strictly ascending, or
//       out of memory.
//   bpt_bulk_put(t, recs, n, pre) -> i64      bpt_put_batch with the leaves
//       pre prepared from exactly these records (null: the batch edit);
//       always consumes pre (freed when the batch is not a gap).
//   bpt_bulk_free(pre)                        frees an unused prepared load
//   Bulk load: bottom-up B-tree construction from sorted input (as
//       PostgreSQL's nbtsort.c and Graefe's bulk loading).  The records
//       are packed into leaves greedily, each run the longest of at most
//       @BPT_BULK_FILL charged bytes (found by binary search; the charged
//       size grows with the run), and the leaves built as parallel loop
//       iterations from @bpt_tree::@par_min leaves.  The link packs the gap
//       leaf's entries before and after the gap into their own leaves and
//       rebuilds the path bottom-up: each level's path node is replaced by
//       nodes packed from its children before the gap child, the new nodes
//       of the level below and its children after it (built in parallel
//       when that many); above the old root, levels of new nodes are added
//       until one remains.  A new internal node starting with an old child
//       takes that child's key 0 as its exact minimum.  O(n) work in
//       parallel plus O(n / f + depth f) for the link; any error (-ENOMEM,
//       a read error, -ENOSPC) leaves the tree unchanged.
//   bpt_scan(t, lo0, lo1, lo2, hi0, hi1, hi2, cb, cbctx) -> i64
//       in-order cb(cbctx, keyptr, valptr) -> i64 for lo <= key <= hi, the
//       key as three native u64 words, value as for bpt_vscan; a nonzero cb
//       result stops the scan and is returned; else 0 | -errno
//   bpt_first_ge(t, k0, k1, k2, key_out, val_out) -> i64
//       1 with the smallest key >= k (three native words) and its value
//       copied to the non-null outputs | 0 | -errno
// Both families:
//   bpt_flush(t, gen, time) -> i64            writes the dirty nodes;
//       root address (0 when empty) | -errno.  Addresses are allocated in
//       post-order, so every child has its address before its parent;
//       then each node (child addresses, gen, time, crc32c, write) is
//       independent of the others and they run as parallel loop iterations
//       (from @bpt_tree::@par_min nodes, @BPT_PAR_GRAIN per unit).  The
//       on-disk format embeds child addresses only, no child checksums, so
//       no level-by-level order is needed.  Install in post-order: a node
//       becomes clean when its write succeeded and its children are clean;
//       on an error (the first in post-order; an alloc error stops the
//       allocation, the rest stays dirty) the tree stays usable and the
//       address of a node left dirty is abandoned.  The caller holds the
//       tree's lock throughout (the store's shard mutex: waiters park): the
//       dirty images are the live RAM nodes, which writers change in place
//       (a shadowed clean node keeps its image), and a node marked clean
//       may be evicted and read back from its segment image by the next
//       lock holder, so neither the images nor the written copies may be
//       observed before the flush ends.
//   bpt_load(t, root_addr) -> i64             t empty (-EINVAL otherwise);
//       installs root_addr as the clean, not yet resident root (0 = empty
//       tree); 0 | -ENOMEM.  Nothing is read until a walk needs it.
//   bpt_clear(t)                              free every RAM node, no
//                                             callbacks; t empty
//   bpt_nodes(t, cb, cbctx) -> i64            cb(cbctx, addr) -> i64 per
//       clean node, reading the whole tree; a nonzero cb result stops the
//       walk and is returned; else 0 | -errno
//   bpt_mods(t) -> i64                        how many modifying calls
//       (put, delete, batch, bulk put, touch, load, clear) t has seen: a
//       caller that read entries, let the tree's lock go and took it back
//       knows nothing it read changed (and no RAM node it held went away:
//       eviction happens only inside modifying calls and reads, and reads
//       do not count, so it must not hold node pointers across the gap)
//       when the count is unchanged
//   bpt_touch(t, addr) -> i64                 for the segment cleaner: when
//       the node written at addr is part of the tree, shadow it and its
//       clean ancestors and return how many nodes were shadowed (= release
//       calls); 0 when addr is no longer in the tree | -errno.  The image
//       at addr names its level and its subtree's exact minimum key 0;
//       routing by that key down to that level reaches the node exactly
//       when it is still referenced.
//
// Complexity: get/put/del O(log n) node visits (fanout f >= 11, one image
// read per node that is not resident) with O(log f) key comparisons of at
// most 255 bytes per node; an in-place change moves O(page) bytes, a
// rebuild or split O(page) plus O(f) entry copies; put_batch and bulk
// loads see above; scan O(log n + k); flush O(dirty nodes) work, O(dirty
// nodes / P) span on P CPUs plus the serial allocation and install; touch
// O(log n) plus one image
// read; load O(1); clear O(RAM nodes); nodes O(nodes) reads.  Eviction is
// O(1) per unloaded image.  RAM: cap images plus the dirty ones, each
// internal one with a @BPT_FANOUT_MAX-entry child handle array (48-byte
// handles).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @mesh_alloc(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @cache_nodes_add(i64)
  llvm.func @cache_nodes_evicted(i64)

  // ---- node pages --------------------------------------------------------

  func.func private @bpt_lvl(%img: !llvm.ptr) -> i64 {
    %v = layout.load %img, @bpt_img::@level : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func private @bpt_cnt(%img: !llvm.ptr) -> i64 {
    %v = layout.load %img, @bpt_img::@count : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func private @bpt_setcnt(%img: !llvm.ptr, %n: i64) {
    %v = arith.trunci %n : i64 to i16
    layout.store %v, %img, @bpt_img::@count : i16, !llvm.ptr
    return
  }

  func.func private @bpt_plen(%img: !llvm.ptr) -> i64 {
    %v = layout.load %img, @bpt_img::@plen : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func private @bpt_lo(%img: !llvm.ptr) -> i64 {
    %v = layout.load %img, @bpt_img::@lo : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func private @bpt_setlo(%img: !llvm.ptr, %lo: i64) {
    %v = arith.trunci %lo : i64 to i16
    layout.store %v, %img, @bpt_img::@lo : i16, !llvm.ptr
    return
  }

  // Payload bytes of an entry at level lvl: the value or a child address.
  func.func private @bpt_psz(%t: !llvm.ptr, %lvl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
    %leaf = arith.cmpi eq, %lvl, %c0 : i64
    %r = arith.select %leaf, %vs, %c8 : i64
    return %r : i64
  }

  func.func private @bpt_slotp(%img: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c40 = arith.constant 40 : i64
    %c2 = arith.constant 2 : i64
    %o = arith.muli %i, %c2 : i64
    %off = arith.addi %o, %c40 : i64
    %p = llvm.getelementptr %img[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @bpt_slot(%img: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @bpt_slotp(%img, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func private @bpt_setslot(%img: !llvm.ptr, %i: i64, %off: i64) {
    %p = func.call @bpt_slotp(%img, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = arith.trunci %off : i64 to i16
    llvm.store %v, %p : i16, !llvm.ptr
    return
  }

  func.func private @bpt_ent(%img: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %off = func.call @bpt_slot(%img, %i) : (!llvm.ptr, i64) -> i64
    %p = llvm.getelementptr %img[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Suffix length of entry i.
  func.func private @bpt_slen(%img: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @bpt_ent(%img, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  // Prefix bytes in front of entry i's suffix: 0 for key 0 of an internal
  // node (stored whole), else the node prefix length.
  func.func private @bpt_epl(%img: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %first = arith.cmpi eq, %i, %c0 : i64
    %whole = arith.andi %inner, %first : i1
    %p = func.call @bpt_plen(%img) : (!llvm.ptr) -> i64
    %r = arith.select %whole, %c0, %p : i64
    return %r : i64
  }

  func.func private @bpt_klen(%img: !llvm.ptr, %i: i64) -> i64 {
    %pl = func.call @bpt_epl(%img, %i) : (!llvm.ptr, i64) -> i64
    %sl = func.call @bpt_slen(%img, %i) : (!llvm.ptr, i64) -> i64
    %r = arith.addi %pl, %sl : i64
    return %r : i64
  }

  // The prefix bytes (the last plen bytes of the page).
  func.func private @bpt_pfx(%img: !llvm.ptr) -> !llvm.ptr {
    %c4096 = arith.constant 4096 : i64
    %pl = func.call @bpt_plen(%img) : (!llvm.ptr) -> i64
    %o = arith.subi %c4096, %pl : i64
    %p = llvm.getelementptr %img[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Payload of entry i (unaligned).
  func.func private @bpt_pay(%img: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %e = func.call @bpt_ent(%img, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %sl = func.call @bpt_slen(%img, %i) : (!llvm.ptr, i64) -> i64
    %o = arith.addi %sl, %c1 : i64
    %p = llvm.getelementptr %e[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Copies the full key of entry i to buf (@BPT_KEY_MAX bytes); returns
  // its length.
  func.func private @bpt_key(%img: !llvm.ptr, %i: i64, %buf: !llvm.ptr) -> i64 {
    %pl = func.call @bpt_epl(%img, %i) : (!llvm.ptr, i64) -> i64
    %pf = func.call @bpt_pfx(%img) : (!llvm.ptr) -> !llvm.ptr
    %m = llvm.call @memcpy(%buf, %pf, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e = func.call @bpt_ent(%img, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %e : !llvm.ptr -> i8
    %sl = arith.extui %v : i8 to i64
    %s = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %d = llvm.getelementptr %buf[%pl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m2 = llvm.call @memcpy(%d, %s, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r = arith.addi %pl, %sl : i64
    return %r : i64
  }

  func.func private @bpt_kid_addr(%img: !llvm.ptr, %i: i64) -> i64 {
    %p = func.call @bpt_pay(%img, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
    return %a : i64
  }

  func.func private @bpt_set_kid_addr(%img: !llvm.ptr, %i: i64, %a: i64) {
    %p = func.call @bpt_pay(%img, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %a, %p {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  // ---- keys --------------------------------------------------------------

  // True for a key length get, put and del accept (1..@BPT_KEY_MAX).
  func.func private @bpt_klen_ok(%kl: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %max = layout.constant @BPT_KEY_MAX
    %lo = arith.cmpi uge, %kl, %c1 : i64
    %hi = arith.cmpi ule, %kl, %max : i64
    %r = arith.andi %lo, %hi : i1
    return %r : i1
  }

  // The word key (k0, k1, k2) as 24 big-endian bytes at dst.
  func.func private @bpt_wenc(%dst: !llvm.ptr, %k0: i64, %k1: i64, %k2: i64) {
    %s0 = llvm.intr.bswap(%k0) : (i64) -> i64
    %s1 = llvm.intr.bswap(%k1) : (i64) -> i64
    %s2 = llvm.intr.bswap(%k2) : (i64) -> i64
    %p1 = llvm.getelementptr %dst[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %dst[16] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %s0, %dst {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %s1, %p1 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %s2, %p2 {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  // Three native words at dst from the 24 big-endian key bytes at src.
  func.func private @bpt_wdec(%src: !llvm.ptr, %dst: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %o = arith.muli %i, %c8 : i64
      %p = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
      %s = llvm.intr.bswap(%v) : (i64) -> i64
      %q = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %s, %q : i64, !llvm.ptr
    }
    return
  }

  // Native words (a0, a1, a2) at p compared with (k0, k1, k2), unsigned
  // lexicographic: -1, 0 or 1 (bpt_put_batch's order check).
  func.func private @bpt_wcmp(%p: !llvm.ptr, %k0: i64, %k1: i64, %k2: i64) -> i64 {
    %m1 = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a0 = llvm.load %p : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %a1 = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %a2 = llvm.load %p2 : !llvm.ptr -> i64
    %lt2 = arith.cmpi ult, %a2, %k2 : i64
    %gt2 = arith.cmpi ugt, %a2, %k2 : i64
    %g2 = arith.select %gt2, %c1, %c0 : i64
    %r2 = arith.select %lt2, %m1, %g2 : i64
    %lt1 = arith.cmpi ult, %a1, %k1 : i64
    %gt1 = arith.cmpi ugt, %a1, %k1 : i64
    %g1 = arith.select %gt1, %c1, %r2 : i64
    %r1 = arith.select %lt1, %m1, %g1 : i64
    %lt0 = arith.cmpi ult, %a0, %k0 : i64
    %gt0 = arith.cmpi ugt, %a0, %k0 : i64
    %g0 = arith.select %gt0, %c1, %r1 : i64
    %r0 = arith.select %lt0, %m1, %g0 : i64
    return %r0 : i64
  }

  // Sign of a memcmp result: -1, 0 or 1.
  func.func private @bpt_sgn(%c: i32) -> i64 {
    %z = arith.constant 0 : i32
    %m1 = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lt = arith.cmpi slt, %c, %z : i32
    %gt = arith.cmpi sgt, %c, %z : i32
    %g = arith.select %gt, %c1, %c0 : i64
    %r = arith.select %lt, %m1, %g : i64
    return %r : i64
  }

  // Byte strings (a, al) and (b, bl) in unsigned lexicographic order:
  // -1, 0 or 1.
  func.func private @bpt_bcmp(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i64 {
    %m1 = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = arith.minui %al, %bl : i64
    %c = llvm.call @memcmp(%a, %b, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %s = func.call @bpt_sgn(%c) : (i32) -> i64
    %lt = arith.cmpi ult, %al, %bl : i64
    %gt = arith.cmpi ugt, %al, %bl : i64
    %g = arith.select %gt, %c1, %c0 : i64
    %l = arith.select %lt, %m1, %g : i64
    %eq = arith.cmpi eq, %s, %c0 : i64
    %r = arith.select %eq, %l, %s : i64
    return %r : i64
  }

  // Length of the common prefix of (a, al) and (b, bl).
  func.func private @bpt_lcp(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %m = arith.minui %al, %bl : i64
    %r = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %m : i64
      %same = scf.if %more -> (i1) {
        %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %va = llvm.load %pa : !llvm.ptr -> i8
        %vb = llvm.load %pb : !llvm.ptr -> i8
        %eq = arith.cmpi eq, %va, %vb : i8
        scf.yield %eq : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%same) %i : i64
    } do {
    ^bb0(%i2: i64):
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3 : i64
    }
    return %r : i64
  }

  // Entry i of img compared with the probe (key, kl): -1, 0 or 1.
  func.func private @bpt_kcmp(%img: !llvm.ptr, %i: i64, %key: !llvm.ptr, %kl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pl = func.call @bpt_epl(%img, %i) : (!llvm.ptr, i64) -> i64
    %m = arith.minui %pl, %kl : i64
    %pf = func.call @bpt_pfx(%img) : (!llvm.ptr) -> !llvm.ptr
    %c = llvm.call @memcmp(%pf, %key, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %s = func.call @bpt_sgn(%c) : (i32) -> i64
    %diff = arith.cmpi ne, %s, %c0 : i64
    %r = scf.if %diff -> (i64) {
      scf.yield %s : i64
    } else {
      // The probe ends inside the prefix: the entry is longer, so larger.
      %short = arith.cmpi ult, %kl, %pl : i64
      %r2 = scf.if %short -> (i64) {
        scf.yield %c1 : i64
      } else {
        %e = func.call @bpt_ent(%img, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %v = llvm.load %e : !llvm.ptr -> i8
        %sl = arith.extui %v : i8 to i64
        %sp = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %kq = llvm.getelementptr %key[%pl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rest = arith.subi %kl, %pl : i64
        %x = func.call @bpt_bcmp(%sp, %sl, %kq, %rest) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // First index i in [from, n) whose entry compares >= thr against the
  // probe (thr 0: first key >= probe; thr 1: first key > probe), n when
  // none.  Entries from .. n - 1 carry the node prefix: the probe is
  // compared with it once, then binary search compares suffixes only.
  func.func private @bpt_bsearch(%img: !llvm.ptr, %from: i64, %n: i64, %key: !llvm.ptr, %kl: i64, %thr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pl = func.call @bpt_plen(%img) : (!llvm.ptr) -> i64
    %m = arith.minui %pl, %kl : i64
    %pf = func.call @bpt_pfx(%img) : (!llvm.ptr) -> !llvm.ptr
    %c = llvm.call @memcmp(%pf, %key, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %s = func.call @bpt_sgn(%c) : (i32) -> i64
    %short = arith.cmpi ult, %kl, %pl : i64
    %same = arith.cmpi eq, %s, %c0 : i64
    %gt = arith.cmpi sgt, %s, %c0 : i64
    %ins = arith.andi %same, %short : i1
    // Every prefixed entry is above the probe, or every one below it.
    %above = arith.ori %gt, %ins : i1
    %below = arith.cmpi slt, %s, %c0 : i64
    %r = scf.if %above -> (i64) {
      scf.yield %from : i64
    } else {
      %r2 = scf.if %below -> (i64) {
        scf.yield %n : i64
      } else {
        %kq = llvm.getelementptr %key[%pl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rest = arith.subi %kl, %pl : i64
        %b:2 = scf.while (%lo = %from, %hi = %n) : (i64, i64) -> (i64, i64) {
          %go = arith.cmpi ult, %lo, %hi : i64
          scf.condition(%go) %lo, %hi : i64, i64
        } do {
        ^bb0(%l: i64, %h: i64):
          %sum = arith.addi %l, %h : i64
          %mid = arith.shrui %sum, %c1 : i64
          %e = func.call @bpt_ent(%img, %mid) : (!llvm.ptr, i64) -> !llvm.ptr
          %v = llvm.load %e : !llvm.ptr -> i8
          %sl = arith.extui %v : i8 to i64
          %sp = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
          %cm = func.call @bpt_bcmp(%sp, %sl, %kq, %rest) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %less = arith.cmpi slt, %cm, %thr : i64
          %m1 = arith.addi %mid, %c1 : i64
          %nl = arith.select %less, %m1, %l : i64
          %nh = arith.select %less, %h, %mid : i64
          scf.yield %nl, %nh : i64, i64
        }
        scf.yield %b#0 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Child index of an internal image whose subtree covers the probe: the
  // last entry with key <= probe, or 0 (key 0 is never compared).
  func.func private @bpt_route(%img: !llvm.ptr, %key: !llvm.ptr, %kl: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
    %ub = func.call @bpt_bsearch(%img, %c1, %n, %key, %kl, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %r = arith.subi %ub, %c1 : i64
    return %r : i64
  }

  // True when leaf position pos < n holds the probe.
  func.func private @bpt_at(%img: !llvm.ptr, %n: i64, %pos: i64, %key: !llvm.ptr, %kl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %inr = arith.cmpi ult, %pos, %n : i64
    %f = scf.if %inr -> (i1) {
      %c = func.call @bpt_kcmp(%img, %pos, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %eq = arith.cmpi eq, %c, %c0 : i64
      scf.yield %eq : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %f : i1
  }

  // 0 when img is a well-formed node of tree t at level want (any level
  // below @BPT_HEIGHT_MAX when want < 0), else -EBADMSG.  Beyond the header
  // fields: the prefix, slot array and entries lie inside the page, the
  // slots below lo, and every key has 1..@BPT_KEY_MAX bytes.
  func.func private @bpt_verify(%t: !llvm.ptr, %img: !llvm.ptr, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c40 = arith.constant 40 : i64
    %c4096 = arith.constant 4096 : i64
    %ebadmsg = arith.constant -74 : i64
    %false = arith.constant false
    %z32 = arith.constant 0 : i32
    %magic = arith.constant 1312960594 : i32
    %hmax = layout.constant @BPT_HEIGHT_MAX
    %fmax = layout.constant @BPT_FANOUT_MAX
    %kmax = layout.constant @BPT_KEY_MAX
    %vsize = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
    %tag = layout.load %t, @bpt_tree::@tag : !llvm.ptr -> i64
    %m = layout.load %img, @bpt_img::@magic : !llvm.ptr -> i32
    %okm = arith.cmpi eq, %m, %magic : i32
    %stored = layout.load %img, @bpt_img::@crc : !llvm.ptr -> i32
    layout.store %z32, %img, @bpt_img::@crc : i32, !llvm.ptr
    %crc = algo.crc crc32c %z32, %img, %c4096
    layout.store %stored, %img, @bpt_img::@crc : i32, !llvm.ptr
    %okc = arith.cmpi eq, %crc, %stored : i32
    %v16 = layout.load %img, @bpt_img::@vsize : !llvm.ptr -> i16
    %v = arith.extui %v16 : i16 to i64
    %okv = arith.cmpi eq, %v, %vsize : i64
    %g16 = layout.load %img, @bpt_img::@tag : !llvm.ptr -> i16
    %want16 = arith.trunci %tag : i64 to i16
    %okg = arith.cmpi eq, %g16, %want16 : i16
    %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
    %any = arith.cmpi slt, %want, %c0 : i64
    %low = arith.cmpi ult, %lvl, %hmax : i64
    %exact = arith.cmpi eq, %lvl, %want : i64
    %okl = arith.select %any, %low, %exact : i1
    %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
    %okn1 = arith.cmpi uge, %n, %c1 : i64
    %okn2 = arith.cmpi ule, %n, %fmax : i64
    %pl = func.call @bpt_plen(%img) : (!llvm.ptr) -> i64
    %lo = func.call @bpt_lo(%img) : (!llvm.ptr) -> i64
    %okp = arith.cmpi ule, %pl, %kmax : i64
    %sb = arith.muli %n, %c2 : i64
    %send = arith.addi %sb, %c40 : i64
    %oks = arith.cmpi ule, %send, %lo : i64
    %end = arith.subi %c4096, %pl : i64
    %oke = arith.cmpi ule, %lo, %end : i64
    %a1 = arith.andi %okm, %okc : i1
    %a2 = arith.andi %a1, %okv : i1
    %a3 = arith.andi %a2, %okg : i1
    %a4 = arith.andi %a3, %okl : i1
    %a5 = arith.andi %a4, %okn1 : i1
    %a6 = arith.andi %a5, %okn2 : i1
    %a7 = arith.andi %a6, %okp : i1
    %a8 = arith.andi %a7, %oks : i1
    %hdr = arith.andi %a8, %oke : i1
    %ok = scf.if %hdr -> (i1) {
      %psz = func.call @bpt_psz(%t, %lvl) : (!llvm.ptr, i64) -> i64
      %all = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %hdr) -> (i1) : i64 {
        %off = func.call @bpt_slot(%img, %i) : (!llvm.ptr, i64) -> i64
        %ge = arith.cmpi uge, %off, %lo : i64
        %lt = arith.cmpi ult, %off, %end : i64
        %inb = arith.andi %ge, %lt : i1
        %go = arith.andi %acc, %inb : i1
        %e = scf.if %go -> (i1) {
          %sl = func.call @bpt_slen(%img, %i) : (!llvm.ptr, i64) -> i64
          %epl = func.call @bpt_epl(%img, %i) : (!llvm.ptr, i64) -> i64
          %kl = arith.addi %epl, %sl : i64
          %k1 = arith.cmpi uge, %kl, %c1 : i64
          %k2 = arith.cmpi ule, %kl, %kmax : i64
          %o1 = arith.addi %off, %c1 : i64
          %o2 = arith.addi %o1, %sl : i64
          %o3 = arith.addi %o2, %psz : i64
          %k3 = arith.cmpi ule, %o3, %end : i64
          %k12 = arith.andi %k1, %k2 : i1
          %k123 = arith.andi %k12, %k3 : i1
          scf.yield %k123 : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %e : i1
      }
      scf.yield %all : i1
    } else {
      scf.yield %false : i1
    }
    %r = arith.select %ok, %c0, %ebadmsg : i64
    return %r : i64
  }

  // ---- modification count ---------------------------------------------------

  // Counts a modifying call (every public operation that may change the
  // tree's entries or its RAM nodes' identity: put, delete, batches, bulk
  // loads, touch, load, clear; not flush, which changes neither).
  func.func private @bpt_bump(%t: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %m = layout.load %t, @bpt_tree::@mods : !llvm.ptr -> i64
    %m1 = arith.addi %m, %c1 : i64
    layout.store %m1, %t, @bpt_tree::@mods : i64, !llvm.ptr
    return
  }
  func.func @bpt_mods(%t: !llvm.ptr) -> i64 {
    %m = layout.load %t, @bpt_tree::@mods : !llvm.ptr -> i64
    return %m : i64
  }

  // ---- callbacks ---------------------------------------------------------

  func.func private @bpt_release(%t: !llvm.ptr, %a: i64) {
    %ops = layout.load %t, @bpt_tree::@ops : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %t, @bpt_tree::@ctx : !llvm.ptr -> !llvm.ptr
    %f = layout.load %ops, @bpt_ops::@release : !llvm.ptr -> !llvm.ptr
    llvm.call %f(%ctx, %a) : !llvm.ptr, (!llvm.ptr, i64) -> ()
    return
  }

  // Reads node a of tree t into buf and verifies it (want as for
  // bpt_verify); a zero address is corrupt.  0 | -errno.
  func.func private @bpt_dread(%t: !llvm.ptr, %a: i64, %buf: !llvm.ptr, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ebadmsg = arith.constant -74 : i64
    %zero = arith.cmpi eq, %a, %c0 : i64
    %r = scf.if %zero -> (i64) {
      scf.yield %ebadmsg : i64
    } else {
      %ops = layout.load %t, @bpt_tree::@ops : !llvm.ptr -> !llvm.ptr
      %ctx = layout.load %t, @bpt_tree::@ctx : !llvm.ptr -> !llvm.ptr
      %f = layout.load %ops, @bpt_ops::@read : !llvm.ptr -> !llvm.ptr
      %rd = llvm.call %f(%ctx, %a, %buf) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr) -> i64
      %bad = arith.cmpi slt, %rd, %c0 : i64
      %v = scf.if %bad -> (i64) {
        scf.yield %rd : i64
      } else {
        %ok = func.call @bpt_verify(%t, %buf, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %ok : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // ---- LRU of clean resident nodes ---------------------------------------

  // A node is on the LRU list exactly while it is resident and clean.
  func.func private @bpt_in_lru(%h: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %a = layout.load %h, @bpt_node::@addr : !llvm.ptr -> i64
    %res = llvm.icmp "ne" %img, %null : !llvm.ptr
    %clean = arith.cmpi ne, %a, %c0 : i64
    %r = arith.andi %res, %clean : i1
    return %r : i1
  }

  func.func private @bpt_lru_unlink(%t: !llvm.ptr, %h: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %p = layout.load %h, @bpt_node::@prev : !llvm.ptr -> !llvm.ptr
    %n = layout.load %h, @bpt_node::@next : !llvm.ptr -> !llvm.ptr
    %hasp = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %hasp {
      layout.store %n, %p, @bpt_node::@next : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %n, %t, @bpt_tree::@lru_head : !llvm.ptr, !llvm.ptr
    }
    %hasn = llvm.icmp "ne" %n, %null : !llvm.ptr
    scf.if %hasn {
      layout.store %p, %n, @bpt_node::@prev : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %p, %t, @bpt_tree::@lru_tail : !llvm.ptr, !llvm.ptr
    }
    layout.store %null, %h, @bpt_node::@prev : !llvm.ptr, !llvm.ptr
    layout.store %null, %h, @bpt_node::@next : !llvm.ptr, !llvm.ptr
    return
  }

  // Links h at the most recently used end.
  func.func private @bpt_lru_push(%t: !llvm.ptr, %h: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %head = layout.load %t, @bpt_tree::@lru_head : !llvm.ptr -> !llvm.ptr
    layout.store %null, %h, @bpt_node::@prev : !llvm.ptr, !llvm.ptr
    layout.store %head, %h, @bpt_node::@next : !llvm.ptr, !llvm.ptr
    %has = llvm.icmp "ne" %head, %null : !llvm.ptr
    scf.if %has {
      layout.store %h, %head, @bpt_node::@prev : !llvm.ptr, !llvm.ptr
    } else {
      layout.store %h, %t, @bpt_tree::@lru_tail : !llvm.ptr, !llvm.ptr
    }
    layout.store %h, %t, @bpt_tree::@lru_head : !llvm.ptr, !llvm.ptr
    return
  }

  // A walk passed h: a clean resident node becomes the most recently used.
  func.func private @bpt_lru_use(%t: !llvm.ptr, %h: !llvm.ptr) {
    %in = func.call @bpt_in_lru(%h) : (!llvm.ptr) -> i1
    scf.if %in {
      func.call @bpt_lru_unlink(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @bpt_lru_push(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // ---- RAM nodes ---------------------------------------------------------

  // Adds d to the resident image count of t and of the cache statistics.
  func.func private @bpt_charge(%t: !llvm.ptr, %d: i64) {
    %r = layout.load %t, @bpt_tree::@resident : !llvm.ptr -> i64
    %r2 = arith.addi %r, %d : i64
    layout.store %r2, %t, @bpt_tree::@resident : i64, !llvm.ptr
    llvm.call @cache_nodes_add(%d) : (i64) -> ()
    return
  }

  func.func private @bpt_count_nodes(%t: !llvm.ptr, %d: i64) {
    %n = layout.load %t, @bpt_tree::@nodes : !llvm.ptr -> i64
    %n2 = arith.addi %n, %d : i64
    layout.store %n2, %t, @bpt_tree::@nodes : i64, !llvm.ptr
    return
  }

  // A handle of the clean node written at a, not resident, whose image
  // must have level want; null when out of memory.
  func.func private @bpt_handle(%t: !llvm.ptr, %a: i64, %want: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @bpt_node
    // Handles are cold and many: the meshing pool (mm/mesh.mlir).
    %h = llvm.call @mesh_alloc(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %h, %null : !llvm.ptr
    scf.if %ok {
      layout.store %null, %h, @bpt_node::@image : !llvm.ptr, !llvm.ptr
      layout.store %a, %h, @bpt_node::@addr : i64, !llvm.ptr
      layout.store %null, %h, @bpt_node::@kids : !llvm.ptr, !llvm.ptr
      layout.store %want, %h, @bpt_node::@level : i64, !llvm.ptr
      layout.store %null, %h, @bpt_node::@prev : !llvm.ptr, !llvm.ptr
      layout.store %null, %h, @bpt_node::@next : !llvm.ptr, !llvm.ptr
      func.call @bpt_count_nodes(%t, %c1) : (!llvm.ptr, i64) -> ()
    }
    return %h : !llvm.ptr
  }

  // A dirty, empty, resident node at level lvl, or null when out of memory.
  func.func private @bpt_node_new(%t: !llvm.ptr, %lvl: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c4096 = arith.constant 4096 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %fmax = layout.constant @BPT_FANOUT_MAX
    %kbytes = arith.muli %fmax, %c8 : i64
    %img = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %kids = scf.if %inner -> (!llvm.ptr) {
      %k = llvm.call @alloc(%kbytes) : (i64) -> !llvm.ptr
      scf.yield %k : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %h = func.call @bpt_handle(%t, %c0, %lvl) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %okh = llvm.icmp "ne" %h, %null : !llvm.ptr
    %oki = llvm.icmp "ne" %img, %null : !llvm.ptr
    %nok = llvm.icmp "eq" %kids, %null : !llvm.ptr
    %badk = arith.andi %inner, %nok : i1
    %okk = arith.xori %badk, %true : i1
    %ok1 = arith.andi %okh, %oki : i1
    %ok = arith.andi %ok1, %okk : i1
    scf.if %ok {
      %magic = arith.constant 1312960594 : i32
      layout.store %magic, %img, @bpt_img::@magic : i32, !llvm.ptr
      %l16 = arith.trunci %lvl : i64 to i16
      layout.store %l16, %img, @bpt_img::@level : i16, !llvm.ptr
      %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
      %v16 = arith.trunci %vs : i64 to i16
      layout.store %v16, %img, @bpt_img::@vsize : i16, !llvm.ptr
      %tag = layout.load %t, @bpt_tree::@tag : !llvm.ptr -> i64
      %g16 = arith.trunci %tag : i64 to i16
      layout.store %g16, %img, @bpt_img::@tag : i16, !llvm.ptr
      func.call @bpt_setlo(%img, %c4096) : (!llvm.ptr, i64) -> ()
      layout.store %img, %h, @bpt_node::@image : !llvm.ptr, !llvm.ptr
      layout.store %kids, %h, @bpt_node::@kids : !llvm.ptr, !llvm.ptr
      func.call @bpt_charge(%t, %c1) : (!llvm.ptr, i64) -> ()
    } else {
      llvm.call @free(%kids) : (!llvm.ptr) -> ()
      llvm.call @free(%img) : (!llvm.ptr) -> ()
      scf.if %okh {
        llvm.call @free(%h) : (!llvm.ptr) -> ()
        %m1 = arith.constant -1 : i64
        func.call @bpt_count_nodes(%t, %m1) : (!llvm.ptr, i64) -> ()
      }
    }
    %r = arith.select %ok, %h, %null : !llvm.ptr
    return %r : !llvm.ptr
  }

  // Frees one handle with its image and child array (not the children).
  func.func private @bpt_node_free(%t: !llvm.ptr, %h: !llvm.ptr) {
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %in = func.call @bpt_in_lru(%h) : (!llvm.ptr) -> i1
    scf.if %in {
      func.call @bpt_lru_unlink(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %res = llvm.icmp "ne" %img, %null : !llvm.ptr
    scf.if %res {
      llvm.call @free(%img) : (!llvm.ptr) -> ()
      func.call @bpt_charge(%t, %m1) : (!llvm.ptr, i64) -> ()
    }
    %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%kids) : (!llvm.ptr) -> ()
    llvm.call @free(%h) : (!llvm.ptr) -> ()
    func.call @bpt_count_nodes(%t, %m1) : (!llvm.ptr, i64) -> ()
    return
  }

  // Frees the RAM subtree of h without callbacks; returns how many images
  // were freed.
  func.func private @bpt_free_rec(%t: !llvm.ptr, %h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %res = llvm.icmp "ne" %img, %null : !llvm.ptr
    %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
    %inner = llvm.icmp "ne" %kids, %null : !llvm.ptr
    %sub = scf.if %inner -> (i64) {
      %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
      %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %slot = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %kid = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %k = func.call @bpt_free_rec(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> i64
        %acc2 = arith.addi %acc, %k : i64
        scf.yield %acc2 : i64
      }
      scf.yield %s : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @bpt_node_free(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    %one = arith.extui %res : i1 to i64
    %r = arith.addi %sub, %one : i64
    return %r : i64
  }

  // Unloads the clean resident node h: frees its image, its child handles
  // and every resident image below (all clean); h stays as a handle.
  // Returns how many images were freed.
  func.func private @bpt_unload(%t: !llvm.ptr, %h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @bpt_lru_unlink(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
    %inner = llvm.icmp "ne" %kids, %null : !llvm.ptr
    %sub = scf.if %inner -> (i64) {
      %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
      %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %slot = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %kid = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %k = func.call @bpt_free_rec(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> i64
        %acc2 = arith.addi %acc, %k : i64
        scf.yield %acc2 : i64
      }
      llvm.call @free(%kids) : (!llvm.ptr) -> ()
      layout.store %null, %h, @bpt_node::@kids : !llvm.ptr, !llvm.ptr
      scf.yield %s : i64
    } else {
      scf.yield %c0 : i64
    }
    llvm.call @free(%img) : (!llvm.ptr) -> ()
    layout.store %null, %h, @bpt_node::@image : !llvm.ptr, !llvm.ptr
    func.call @bpt_charge(%t, %m1) : (!llvm.ptr, i64) -> ()
    %r = arith.addi %sub, %c1 : i64
    return %r : i64
  }

  // Unloads h again when a full walk faulted it in (was = it was not
  // resident before) and it is still clean.
  func.func private @bpt_walk_done(%t: !llvm.ptr, %h: !llvm.ptr, %was: i1) {
    %true = arith.constant true
    %fresh = arith.xori %was, %true : i1
    %in = func.call @bpt_in_lru(%h) : (!llvm.ptr) -> i1
    %go = arith.andi %fresh, %in : i1
    scf.if %go {
      %n = func.call @bpt_unload(%t, %h) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    return
  }

  // Makes h resident: reads and verifies its image and, for an internal
  // node, creates its child handles.  The new image is the most recently
  // used.  0 | -errno (h unchanged).
  func.func private @bpt_fault(%t: !llvm.ptr, %h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %img0 = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %res = llvm.icmp "ne" %img0, %null : !llvm.ptr
    %r = scf.if %res -> (i64) {
      scf.yield %c0 : i64
    } else {
      %a = layout.load %h, @bpt_node::@addr : !llvm.ptr -> i64
      %want = layout.load %h, @bpt_node::@level : !llvm.ptr -> i64
      %img = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %noimg = llvm.icmp "eq" %img, %null : !llvm.ptr
      %r1 = scf.if %noimg -> (i64) {
        scf.yield %enomem : i64
      } else {
        %rd = func.call @bpt_dread(%t, %a, %img, %want) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ri = func.call @bpt_install(%t, %h, %img, %rd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %ri : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Second half of a fault: makes the image read for h (status rd of
  // bpt_dread) resident, creating the child handles of an internal node;
  // frees img on any error.  0 | -errno.
  func.func private @bpt_install(%t: !llvm.ptr, %h: !llvm.ptr, %img: !llvm.ptr, %rd: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
        %rdbad = arith.cmpi ne, %rd, %c0 : i64
        %r2 = scf.if %rdbad -> (i64) {
          scf.yield %rd : i64
        } else {
          %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
          %inner = arith.cmpi ne, %lvl, %c0 : i64
          %r3 = scf.if %inner -> (i64) {
            %fmax = layout.constant @BPT_FANOUT_MAX
            %kbytes = arith.muli %fmax, %c8 : i64
            %kids = llvm.call @alloc(%kbytes) : (i64) -> !llvm.ptr
            %nokids = llvm.icmp "eq" %kids, %null : !llvm.ptr
            %r4 = scf.if %nokids -> (i64) {
              scf.yield %enomem : i64
            } else {
              %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
              %lvl1 = arith.subi %lvl, %c1 : i64
              %made = scf.while (%i = %c0) : (i64) -> i64 {
                %more = arith.cmpi ult, %i, %n : i64
                %ok = scf.if %more -> (i1) {
                  %ca = func.call @bpt_kid_addr(%img, %i) : (!llvm.ptr, i64) -> i64
                  %kh = func.call @bpt_handle(%t, %ca, %lvl1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
                  %slot = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                  llvm.store %kh, %slot : !llvm.ptr, !llvm.ptr
                  %got = llvm.icmp "ne" %kh, %null : !llvm.ptr
                  scf.yield %got : i1
                } else {
                  scf.yield %false : i1
                }
                scf.condition(%ok) %i : i64
              } do {
              ^bb0(%i2: i64):
                %i3 = arith.addi %i2, %c1 : i64
                scf.yield %i3 : i64
              }
              %short = arith.cmpi ult, %made, %n : i64
              %r5 = scf.if %short -> (i64) {
                scf.for %j = %c0 to %made step %c1 : i64 {
                  %slot = llvm.getelementptr %kids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                  %kh = llvm.load %slot : !llvm.ptr -> !llvm.ptr
                  func.call @bpt_node_free(%t, %kh) : (!llvm.ptr, !llvm.ptr) -> ()
                }
                llvm.call @free(%kids) : (!llvm.ptr) -> ()
                scf.yield %enomem : i64
              } else {
                layout.store %kids, %h, @bpt_node::@kids : !llvm.ptr, !llvm.ptr
                scf.yield %c0 : i64
              }
              scf.yield %r5 : i64
            }
            scf.yield %r4 : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %r3 : i64
        }
        %done = arith.cmpi eq, %r2, %c0 : i64
        scf.if %done {
          layout.store %img, %h, @bpt_node::@image : !llvm.ptr, !llvm.ptr
          func.call @bpt_charge(%t, %c1) : (!llvm.ptr, i64) -> ()
          func.call @bpt_lru_push(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
        } else {
          llvm.call @free(%img) : (!llvm.ptr) -> ()
        }
    return %r2 : i64
  }

  // Faults in child i of the resident internal node h.  0 | -errno.
  func.func private @bpt_fault_kid(%t: !llvm.ptr, %h: !llvm.ptr, %i: i64) -> i64 {
    %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
    %slot = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %kid = llvm.load %slot : !llvm.ptr -> !llvm.ptr
    %r = func.call @bpt_fault(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // End of an operation: unloads least recently used clean nodes while
  // more than cap images are resident.
  func.func private @bpt_trim(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %cap = layout.load %t, @bpt_tree::@cap : !llvm.ptr -> i64
    %ev = scf.while (%n = %c0) : (i64) -> i64 {
      %r = layout.load %t, @bpt_tree::@resident : !llvm.ptr -> i64
      %over = arith.cmpi ugt, %r, %cap : i64
      %tail = layout.load %t, @bpt_tree::@lru_tail : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %tail, %null : !llvm.ptr
      %go = arith.andi %over, %some : i1
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n2: i64):
      %tail = layout.load %t, @bpt_tree::@lru_tail : !llvm.ptr -> !llvm.ptr
      %k = func.call @bpt_unload(%t, %tail) : (!llvm.ptr, !llvm.ptr) -> i64
      %n3 = arith.addi %n2, %k : i64
      scf.yield %n3 : i64
    }
    %any = arith.cmpi ne, %ev, %c0 : i64
    scf.if %any {
      llvm.call @cache_nodes_evicted(%ev) : (i64) -> ()
    }
    return
  }

  // Shadows h: a clean node becomes dirty and its address is released.
  func.func private @bpt_cow(%t: !llvm.ptr, %h: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %a = layout.load %h, @bpt_node::@addr : !llvm.ptr -> i64
    %clean = arith.cmpi ne, %a, %c0 : i64
    scf.if %clean {
      func.call @bpt_lru_unlink(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @bpt_release(%t, %a) : (!llvm.ptr, i64) -> ()
      layout.store %c0, %h, @bpt_node::@addr : i64, !llvm.ptr
    }
    return
  }

  // Removes the resident node h from the RAM tree: releases it when clean,
  // frees it.
  func.func private @bpt_drop(%t: !llvm.ptr, %h: !llvm.ptr) {
    func.call @bpt_cow(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @bpt_node_free(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Shadows path[0 .. depth) top-down.
  func.func private @bpt_cow_path(%t: !llvm.ptr, %ph: !llvm.ptr, %depth: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %d = %c0 to %depth step %c1 : i64 {
      %lw6 = llvm.getelementptr %ph[%d] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %lw6 : !llvm.ptr -> !llvm.ptr
      func.call @bpt_cow(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // ---- splicing and splitting --------------------------------------------

  // Source of entry r of the sequence src[lo, xpos) ++ x ++ src[ypos, hi)
  // (x present when hasx): the source index, or -1 for x.
  func.func private @bpt_rsrc(%r: i64, %lo: i64, %xpos: i64, %ypos: i64, %hasx: i1) -> i64 {
    %m1 = arith.constant -1 : i64
    %a = arith.subi %xpos, %lo : i64
    %before = arith.cmpi ult, %r, %a : i64
    %hx = arith.extui %hasx : i1 to i64
    %atx = arith.cmpi eq, %r, %a : i64
    %isx = arith.andi %hasx, %atx : i1
    %ra = arith.subi %r, %a : i64
    %rb = arith.subi %ra, %hx : i64
    %after = arith.addi %ypos, %rb : i64
    %j0 = arith.addi %lo, %r : i64
    %r1 = arith.select %isx, %m1, %after : i64
    %res = arith.select %before, %j0, %r1 : i64
    return %res : i64
  }

  // Key length of source entry j (x when j < 0).
  func.func private @bpt_rklen(%src: !llvm.ptr, %j: i64, %xkl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %isx = arith.cmpi slt, %j, %c0 : i64
    %r = scf.if %isx -> (i64) {
      scf.yield %xkl : i64
    } else {
      %l = func.call @bpt_klen(%src, %j) : (!llvm.ptr, i64) -> i64
      scf.yield %l : i64
    }
    return %r : i64
  }

  // Full key of source entry j (x when j < 0) into buf; its length.
  func.func private @bpt_rkey(%src: !llvm.ptr, %j: i64, %xkey: !llvm.ptr, %xkl: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %isx = arith.cmpi slt, %j, %c0 : i64
    %r = scf.if %isx -> (i64) {
      %m = llvm.call @memcpy(%buf, %xkey, %xkl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %xkl : i64
    } else {
      %l = func.call @bpt_key(%src, %j, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %l : i64
    }
    return %r : i64
  }

  // Charged size and prefix length of the node holding the sequence
  // src[lo, xpos) ++ x ++ src[ypos, hi), x = (xkey, xkl) when xkey is
  // non-null (see the header).  k1 receives the first prefixed key, whose
  // first P bytes are the prefix, k2 the last one.
  func.func private @bpt_measure(%t: !llvm.ptr, %src: !llvm.ptr, %lo: i64, %xpos: i64, %ypos: i64, %hi: i64, %xkey: !llvm.ptr, %xkl: i64, %k1: !llvm.ptr, %k2: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c40 = arith.constant 40 : i64
    %c266 = arith.constant 266 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %hasx = llvm.icmp "ne" %xkey, %null : !llvm.ptr
    %hx = arith.extui %hasx : i1 to i64
    %lvl = func.call @bpt_lvl(%src) : (!llvm.ptr) -> i64
    %psz = func.call @bpt_psz(%t, %lvl) : (!llvm.ptr, i64) -> i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %fa = arith.extui %inner : i1 to i64
    %a = arith.subi %xpos, %lo : i64
    %b = arith.subi %hi, %ypos : i64
    %ax = arith.addi %a, %hx : i64
    %m = arith.addi %ax, %b : i64
    %two = arith.cmpi ugt, %m, %fa : i64
    %p = scf.if %two -> (i64) {
      %j1 = func.call @bpt_rsrc(%fa, %lo, %xpos, %ypos, %hasx) : (i64, i64, i64, i64, i1) -> i64
      %l1 = func.call @bpt_rkey(%src, %j1, %xkey, %xkl, %k1) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %ml = arith.subi %m, %c1 : i64
      %j2 = func.call @bpt_rsrc(%ml, %lo, %xpos, %ypos, %hasx) : (i64, i64, i64, i64, i1) -> i64
      %l2 = func.call @bpt_rkey(%src, %j2, %xkey, %xkl, %k2) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %q = func.call @bpt_lcp(%k1, %l1, %k2, %l2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %q : i64
    } else {
      scf.yield %c0 : i64
    }
    %sum = scf.for %r = %c0 to %m step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %first = arith.cmpi eq, %r, %c0 : i64
      %whole = arith.andi %inner, %first : i1
      %e = scf.if %whole -> (i64) {
        scf.yield %c266 : i64
      } else {
        %j = func.call @bpt_rsrc(%r, %lo, %xpos, %ypos, %hasx) : (i64, i64, i64, i64, i1) -> i64
        %kl = func.call @bpt_rklen(%src, %j, %xkl) : (!llvm.ptr, i64, i64) -> i64
        %s1 = arith.subi %kl, %p : i64
        %s2 = arith.addi %s1, %c3 : i64
        %s3 = arith.addi %s2, %psz : i64
        scf.yield %s3 : i64
      }
      %acc2 = arith.addi %acc, %e : i64
      scf.yield %acc2 : i64
    }
    %hd = arith.addi %c40, %p : i64
    %bytes = arith.addi %hd, %sum : i64
    return %bytes, %p : i64, i64
  }

  // Writes into dst (not src) the node holding the sequence of
  // bpt_measure, x with payload xpay (an internal x gets child address 0:
  // flush sets it): src's header, the sequence's longest common prefix,
  // dense slots, entries packed down from the prefix, free space zeroed.
  func.func private @bpt_compose(%t: !llvm.ptr, %dst: !llvm.ptr, %src: !llvm.ptr, %lo: i64, %xpos: i64, %ypos: i64, %hi: i64, %xkey: !llvm.ptr, %xkl: i64, %xpay: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c40 = arith.constant 40 : i64
    %c256 = arith.constant 256 : i64
    %c4096 = arith.constant 4096 : i64
    %z8 = arith.constant 0 : i8
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %k1 = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %k2 = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %sz:2 = func.call @bpt_measure(%t, %src, %lo, %xpos, %ypos, %hi, %xkey, %xkl, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
    %p = arith.addi %sz#1, %c0 : i64
    %hasx = llvm.icmp "ne" %xkey, %null : !llvm.ptr
    %hx = arith.extui %hasx : i1 to i64
    %lvl = func.call @bpt_lvl(%src) : (!llvm.ptr) -> i64
    %psz = func.call @bpt_psz(%t, %lvl) : (!llvm.ptr, i64) -> i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %a = arith.subi %xpos, %lo : i64
    %b = arith.subi %hi, %ypos : i64
    %ax = arith.addi %a, %hx : i64
    %m = arith.addi %ax, %b : i64
    %h = llvm.call @memcpy(%dst, %src, %c40) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %pe = arith.subi %c4096, %p : i64
    %pd = llvm.getelementptr %dst[%pe] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hp = llvm.call @memcpy(%pd, %k1, %p) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %end = scf.for %r = %c0 to %m step %c1 iter_args(%off = %pe) -> (i64) : i64 {
      %j = func.call @bpt_rsrc(%r, %lo, %xpos, %ypos, %hasx) : (i64, i64, i64, i64, i1) -> i64
      %kl = func.call @bpt_rkey(%src, %j, %xkey, %xkl, %kb) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
      %first = arith.cmpi eq, %r, %c0 : i64
      %whole = arith.andi %inner, %first : i1
      %pl = arith.select %whole, %c0, %p : i64
      %sl = arith.subi %kl, %pl : i64
      %e1 = arith.addi %sl, %c1 : i64
      %esz = arith.addi %e1, %psz : i64
      %o2 = arith.subi %off, %esz : i64
      %ep = llvm.getelementptr %dst[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sl8 = arith.trunci %sl : i64 to i8
      llvm.store %sl8, %ep : i8, !llvm.ptr
      %sd = llvm.getelementptr %ep[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %ss = llvm.getelementptr %kb[%pl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mc = llvm.call @memcpy(%sd, %ss, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %q = llvm.getelementptr %sd[%sl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %isx = arith.cmpi slt, %j, %c0 : i64
      scf.if %isx {
        scf.if %inner {
          llvm.store %c0, %q {alignment = 1 : i64} : i64, !llvm.ptr
        } else {
          %mv = llvm.call @memcpy(%q, %xpay, %psz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
      } else {
        %sp = func.call @bpt_pay(%src, %j) : (!llvm.ptr, i64) -> !llvm.ptr
        %mp = llvm.call @memcpy(%q, %sp, %psz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      func.call @bpt_setslot(%dst, %r, %o2) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %o2 : i64
    }
    func.call @bpt_setcnt(%dst, %m) : (!llvm.ptr, i64) -> ()
    %p16 = arith.trunci %p : i64 to i16
    layout.store %p16, %dst, @bpt_img::@plen : i16, !llvm.ptr
    func.call @bpt_setlo(%dst, %end) : (!llvm.ptr, i64) -> ()
    layout.store %z32, %dst, @bpt_img::@crc : i32, !llvm.ptr
    layout.store %z32, %dst, @bpt_img::@pad : i32, !llvm.ptr
    %gb = arith.muli %m, %c2 : i64
    %gs = arith.addi %gb, %c40 : i64
    %gl = arith.subi %end, %gs : i64
    %gp = llvm.getelementptr %dst[%gs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ms = llvm.call @memset(%gp, %z8, %gl) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }

  // Replaces entries [xpos, ypos) of the dirty node h by x = (xkey, xkl,
  // payload xpay, child handle xkid) when xkey is non-null, x absent
  // otherwise.  In place for one insert that shares the stored prefix and
  // fits, or one delete (neither at key 0 of an internal node), else
  // rebuilt from a copy in scr.  The caller has checked that the result
  // fits (bpt_measure); an insert into an empty leaf always goes in place
  // (scr unused).
  func.func private @bpt_splice(%t: !llvm.ptr, %h: !llvm.ptr, %xpos: i64, %ypos: i64, %xkey: !llvm.ptr, %xkl: i64, %xpay: !llvm.ptr, %xkid: !llvm.ptr, %scr: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c255 = arith.constant 255 : i64
    %c4096 = arith.constant 4096 : i64
    %z8 = arith.constant 0 : i8
    %z16 = arith.constant 0 : i16
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
    %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %psz = func.call @bpt_psz(%t, %lvl) : (!llvm.ptr, i64) -> i64
    %pl = func.call @bpt_plen(%img) : (!llvm.ptr) -> i64
    %lo = func.call @bpt_lo(%img) : (!llvm.ptr) -> i64
    %hasx = llvm.icmp "ne" %xkey, %null : !llvm.ptr
    %hx = arith.extui %hasx : i1 to i64
    %width = arith.subi %ypos, %xpos : i64
    %leaf = arith.xori %inner, %true : i1
    %pos1 = arith.cmpi uge, %xpos, %c1 : i64
    %notk0 = arith.ori %leaf, %pos1 : i1
    %w0 = arith.cmpi eq, %width, %c0 : i64
    %w1 = arith.cmpi eq, %width, %c1 : i64
    %i1 = arith.andi %hasx, %w0 : i1
    %ins1 = arith.andi %i1, %notk0 : i1
    %nhx = arith.xori %hasx, %true : i1
    %d1 = arith.andi %nhx, %w1 : i1
    %del1 = arith.andi %d1, %notk0 : i1
    %fit = scf.if %ins1 -> (i1) {
      %longp = arith.cmpi uge, %xkl, %pl : i64
      %r = scf.if %longp -> (i1) {
        %pf = func.call @bpt_pfx(%img) : (!llvm.ptr) -> !llvm.ptr
        %c = llvm.call @memcmp(%xkey, %pf, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %sh = arith.cmpi eq, %c, %z32 : i32
        %sl = arith.subi %xkl, %pl : i64
        %need0 = arith.addi %sl, %c3 : i64
        %need = arith.addi %need0, %psz : i64
        %sb = arith.muli %n, %c2 : i64
        %send = arith.addi %sb, %c40 : i64
        %free = arith.subi %lo, %send : i64
        %slack = scf.if %inner -> (i64) {
          %k0l = func.call @bpt_klen(%img, %c0) : (!llvm.ptr, i64) -> i64
          %s = arith.subi %c255, %k0l : i64
          scf.yield %s : i64
        } else {
          scf.yield %c0 : i64
        }
        %want = arith.addi %need, %slack : i64
        %room = arith.cmpi uge, %free, %want : i64
        %ok = arith.andi %sh, %room : i1
        scf.yield %ok : i1
      } else {
        scf.yield %false : i1
      }
      scf.yield %r : i1
    } else {
      scf.yield %false : i1
    }
    scf.if %fit {
      %sp = func.call @bpt_slotp(%img, %xpos) : (!llvm.ptr, i64) -> !llvm.ptr
      %sq = llvm.getelementptr %sp[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %tl = arith.subi %n, %xpos : i64
      %tb = arith.muli %tl, %c2 : i64
      %mm = llvm.call @memmove(%sq, %sp, %tb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %sl = arith.subi %xkl, %pl : i64
      %e1 = arith.addi %sl, %c1 : i64
      %esz = arith.addi %e1, %psz : i64
      %off = arith.subi %lo, %esz : i64
      %ep = llvm.getelementptr %img[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sl8 = arith.trunci %sl : i64 to i8
      llvm.store %sl8, %ep : i8, !llvm.ptr
      %sd = llvm.getelementptr %ep[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %ks = llvm.getelementptr %xkey[%pl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mc = llvm.call @memcpy(%sd, %ks, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %q = llvm.getelementptr %sd[%sl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.if %inner {
        llvm.store %c0, %q {alignment = 1 : i64} : i64, !llvm.ptr
      } else {
        %mv = llvm.call @memcpy(%q, %xpay, %psz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      func.call @bpt_setslot(%img, %xpos, %off) : (!llvm.ptr, i64, i64) -> ()
      %n1 = arith.addi %n, %c1 : i64
      func.call @bpt_setcnt(%img, %n1) : (!llvm.ptr, i64) -> ()
      func.call @bpt_setlo(%img, %off) : (!llvm.ptr, i64) -> ()
    } else {
      scf.if %del1 {
        // The entries below the removed one move up by its size.
        %off = func.call @bpt_slot(%img, %xpos) : (!llvm.ptr, i64) -> i64
        %sl = func.call @bpt_slen(%img, %xpos) : (!llvm.ptr, i64) -> i64
        %z1 = arith.addi %sl, %c1 : i64
        %z = arith.addi %z1, %psz : i64
        %lp = llvm.getelementptr %img[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %dp = llvm.getelementptr %lp[%z] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ml = arith.subi %off, %lo : i64
        %mm = llvm.call @memmove(%dp, %lp, %ml) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.for %i = %c0 to %n step %c1 : i64 {
          %o = func.call @bpt_slot(%img, %i) : (!llvm.ptr, i64) -> i64
          %below = arith.cmpi ult, %o, %off : i64
          scf.if %below {
            %o2 = arith.addi %o, %z : i64
            func.call @bpt_setslot(%img, %i, %o2) : (!llvm.ptr, i64, i64) -> ()
          }
        }
        %ms = llvm.call @memset(%lp, %z8, %z) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        %sp = func.call @bpt_slotp(%img, %xpos) : (!llvm.ptr, i64) -> !llvm.ptr
        %xp1 = arith.addi %xpos, %c1 : i64
        %sq = func.call @bpt_slotp(%img, %xp1) : (!llvm.ptr, i64) -> !llvm.ptr
        %rest = arith.subi %n, %xp1 : i64
        %rb = arith.muli %rest, %c2 : i64
        %ms2 = llvm.call @memmove(%sp, %sq, %rb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %n1 = arith.subi %n, %c1 : i64
        %lastp = func.call @bpt_slotp(%img, %n1) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %z16, %lastp : i16, !llvm.ptr
        func.call @bpt_setcnt(%img, %n1) : (!llvm.ptr, i64) -> ()
        %lo2 = arith.addi %lo, %z : i64
        func.call @bpt_setlo(%img, %lo2) : (!llvm.ptr, i64) -> ()
      } else {
        %cp = llvm.call @memcpy(%scr, %img, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        func.call @bpt_compose(%t, %img, %scr, %c0, %xpos, %ypos, %n, %xkey, %xkl, %xpay) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
      }
    }
    scf.if %inner {
      %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
      %ks = llvm.getelementptr %kids[%ypos] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %xh = arith.addi %xpos, %hx : i64
      %kd = llvm.getelementptr %kids[%xh] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %kt = arith.subi %n, %ypos : i64
      %kb = arith.muli %kt, %c8 : i64
      %km = llvm.call @memmove(%kd, %ks, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.if %hasx {
        %kx = llvm.getelementptr %kids[%xpos] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %xkid, %kx : !llvm.ptr, !llvm.ptr
      }
    }
    return
  }

  // Key 0 of the dirty internal node h becomes key (it always fits: key 0
  // is charged at its longest).
  func.func private @bpt_set_key0(%t: !llvm.ptr, %h: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %scr: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
    %k0 = llvm.load %kids : !llvm.ptr -> !llvm.ptr
    func.call @bpt_splice(%t, %h, %c0, %c1, %key, %kl, %null, %k0, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Split plan for the node img that cannot take x = (xkey, xkl) at pos:
  // how many entries of E (img with x inserted, n + 1 entries) the left
  // node keeps.  The byte midpoint of E when both halves fit, else the
  // boundary that separates x (it then does not share the prefix and sits
  // at an end; see the header).  A function of E alone: an internal key 0
  // only counts by its charged size.
  func.func private @bpt_plan(%t: !llvm.ptr, %img: !llvm.ptr, %pos: i64, %xkey: !llvm.ptr, %xkl: i64, %k1: !llvm.ptr, %k2: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c40 = arith.constant 40 : i64
    %c266 = arith.constant 266 : i64
    %c4096 = arith.constant 4096 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
    %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %psz = func.call @bpt_psz(%t, %lvl) : (!llvm.ptr, i64) -> i64
    %sz:2 = func.call @bpt_measure(%t, %img, %c0, %pos, %pos, %n, %xkey, %xkl, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
    %p = arith.addi %sz#1, %c0 : i64
    %tb0 = arith.subi %sz#0, %c40 : i64
    %tb = arith.subi %tb0, %p : i64
    %tb1 = arith.addi %tb, %c1 : i64
    %half = arith.shrui %tb1, %c1 : i64
    %np1 = arith.addi %n, %c1 : i64
    // The smallest s whose first s entries hold at least half the bytes.
    %w:2 = scf.while (%s = %c0, %acc = %c0) : (i64, i64) -> (i64, i64) {
      %lt = arith.cmpi ult, %acc, %half : i64
      %more = arith.cmpi ult, %s, %np1 : i64
      %go = arith.andi %lt, %more : i1
      scf.condition(%go) %s, %acc : i64, i64
    } do {
    ^bb0(%s2: i64, %a2: i64):
      %first = arith.cmpi eq, %s2, %c0 : i64
      %whole = arith.andi %inner, %first : i1
      %e = scf.if %whole -> (i64) {
        scf.yield %c266 : i64
      } else {
        %j = func.call @bpt_rsrc(%s2, %c0, %pos, %pos, %true) : (i64, i64, i64, i64, i1) -> i64
        %kl = func.call @bpt_rklen(%img, %j, %xkl) : (!llvm.ptr, i64, i64) -> i64
        %e1 = arith.subi %kl, %p : i64
        %e2 = arith.addi %e1, %c3 : i64
        %e3 = arith.addi %e2, %psz : i64
        scf.yield %e3 : i64
      }
      %s3 = arith.addi %s2, %c1 : i64
      %a3 = arith.addi %a2, %e : i64
      scf.yield %s3, %a3 : i64, i64
    }
    %s1 = arith.maxui %w#0, %c1 : i64
    %smid = arith.minui %s1, %n : i64
    %goleft = arith.cmpi ult, %pos, %smid : i64
    %sm1 = arith.subi %smid, %c1 : i64
    %fits = scf.if %goleft -> (i1) {
      %l:2 = func.call @bpt_measure(%t, %img, %c0, %pos, %pos, %sm1, %xkey, %xkl, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %r:2 = func.call @bpt_measure(%t, %img, %sm1, %n, %n, %n, %null, %c0, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %lf = arith.cmpi ule, %l#0, %c4096 : i64
      %rf = arith.cmpi ule, %r#0, %c4096 : i64
      %both = arith.andi %lf, %rf : i1
      scf.yield %both : i1
    } else {
      %l:2 = func.call @bpt_measure(%t, %img, %c0, %smid, %smid, %smid, %null, %c0, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %r:2 = func.call @bpt_measure(%t, %img, %smid, %pos, %pos, %n, %xkey, %xkl, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
      %lf = arith.cmpi ule, %l#0, %c4096 : i64
      %rf = arith.cmpi ule, %r#0, %c4096 : i64
      %both = arith.andi %lf, %rf : i1
      scf.yield %both : i1
    }
    %atend = arith.cmpi eq, %pos, %n : i64
    %pos1 = arith.addi %pos, %c1 : i64
    %sb = arith.select %atend, %n, %pos1 : i64
    %res = arith.select %fits, %smid, %sb : i64
    return %res : i64
  }

  // Splits the dirty node h, which cannot take x = (xkey, xkl, payload
  // xpay, child xkid) at pos, into h (the first s entries of E, see
  // bpt_plan) and the new empty node r of the same level (the rest).  An
  // internal r's key 0 becomes the exact minimum of its child 0 (resident).
  func.func private @bpt_split_ins(%t: !llvm.ptr, %h: !llvm.ptr, %r: !llvm.ptr, %pos: i64, %xkey: !llvm.ptr, %xkl: i64, %xpay: !llvm.ptr, %xkid: !llvm.ptr, %s: i64, %scr: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %rimg = layout.load %r, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
    %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %cp = llvm.call @memcpy(%scr, %img, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %goleft = arith.cmpi ult, %pos, %s : i64
    %sm1 = arith.subi %s, %c1 : i64
    scf.if %goleft {
      func.call @bpt_compose(%t, %img, %scr, %c0, %pos, %pos, %sm1, %xkey, %xkl, %xpay) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @bpt_compose(%t, %rimg, %scr, %sm1, %n, %n, %n, %null, %c0, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
    } else {
      func.call @bpt_compose(%t, %img, %scr, %c0, %s, %s, %s, %null, %c0, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @bpt_compose(%t, %rimg, %scr, %s, %pos, %pos, %n, %xkey, %xkl, %xpay) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    scf.if %inner {
      %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
      %rkids = layout.load %r, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
      scf.if %goleft {
        %ks = llvm.getelementptr %kids[%sm1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %cnt = arith.subi %n, %sm1 : i64
        %cb = arith.muli %cnt, %c8 : i64
        %m1 = llvm.call @memcpy(%rkids, %ks, %cb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %ka = llvm.getelementptr %kids[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %kq = llvm.getelementptr %ka[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
        %ln = arith.subi %sm1, %pos : i64
        %lb = arith.muli %ln, %c8 : i64
        %m2 = llvm.call @memmove(%kq, %ka, %lb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        llvm.store %xkid, %ka : !llvm.ptr, !llvm.ptr
      } else {
        %ka = llvm.getelementptr %kids[%s] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %l1 = arith.subi %pos, %s : i64
        %l1b = arith.muli %l1, %c8 : i64
        %m1 = llvm.call @memcpy(%rkids, %ka, %l1b) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %rp = llvm.getelementptr %rkids[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %xkid, %rp : !llvm.ptr, !llvm.ptr
        %rq = llvm.getelementptr %rp[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
        %kp = llvm.getelementptr %kids[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %l2 = arith.subi %n, %pos : i64
        %l2b = arith.muli %l2, %c8 : i64
        %m2 = llvm.call @memcpy(%rq, %kp, %l2b) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %first = llvm.load %rkids : !llvm.ptr -> !llvm.ptr
      %fimg = layout.load %first, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
      %kl = func.call @bpt_key(%fimg, %c0, %kb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      func.call @bpt_set_key0(%t, %r, %kb, %kl, %scr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    }
    return
  }

  // Records the root-to-leaf path of the probe, faulting its nodes in:
  // ph[d] the handle at depth d, pi[d] the child index taken (at the leaf:
  // the lower-bound position of the probe).  The tree is non-empty.
  // Returns the depth (number of levels) | -errno.
  func.func private @bpt_path(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %ph: !llvm.ptr, %pi: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %f0 = func.call @bpt_fault(%t, %root) : (!llvm.ptr, !llvm.ptr) -> i64
    %bad0 = arith.cmpi ne, %f0, %c0 : i64
    %res = scf.if %bad0 -> (i64) {
      scf.yield %f0 : i64
    } else {
      func.call @bpt_lru_use(%t, %root) : (!llvm.ptr, !llvm.ptr) -> ()
      %fin:3 = scf.while (%h = %root, %d = %c0, %e = %c0) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
        %ok = arith.cmpi eq, %e, %c0 : i64
        %go = scf.if %ok -> (i1) {
          %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
          %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
          %inner = arith.cmpi ne, %lvl, %c0 : i64
          scf.yield %inner : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%go) %h, %d, %e : !llvm.ptr, i64, i64
      } do {
      ^bb0(%h2: !llvm.ptr, %d2: i64, %e2: i64):
        %img2 = layout.load %h2, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %i = func.call @bpt_route(%img2, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %hp = llvm.getelementptr %ph[%d2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %h2, %hp : !llvm.ptr, !llvm.ptr
        %ip = llvm.getelementptr %pi[%d2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %i, %ip : i64, !llvm.ptr
        %kids = layout.load %h2, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
        %kp = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %kid = llvm.load %kp : !llvm.ptr -> !llvm.ptr
        %f = func.call @bpt_fault(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> i64
        %fok = arith.cmpi eq, %f, %c0 : i64
        scf.if %fok {
          func.call @bpt_lru_use(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %d3 = arith.addi %d2, %c1 : i64
        scf.yield %kid, %d3, %f : !llvm.ptr, i64, i64
      }
      %failed = arith.cmpi ne, %fin#2, %c0 : i64
      %r = scf.if %failed -> (i64) {
        scf.yield %fin#2 : i64
      } else {
        %lp = llvm.getelementptr %ph[%fin#1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %fin#0, %lp : !llvm.ptr, !llvm.ptr
        %limg = layout.load %fin#0, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %n = func.call @bpt_cnt(%limg) : (!llvm.ptr) -> i64
        %pos = func.call @bpt_bsearch(%limg, %c0, %n, %key, %kl, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
        %lq = llvm.getelementptr %pi[%fin#1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %pos, %lq : i64, !llvm.ptr
        %depth = arith.addi %fin#1, %c1 : i64
        scf.yield %depth : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  // Inserts the absent key (key, kl) with value val along the recorded
  // path.  pool has room for depth + 1 node pointers.  0 | -errno (tree
  // unchanged): the plan pass decides bottom-up which path nodes split
  // and faults in every child whose minimum becomes an internal right
  // node's key 0; the new nodes and the scratch page are allocated before
  // anything is shadowed.
  func.func private @bpt_insert(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %val: !llvm.ptr, %ph: !llvm.ptr, %pi: !llvm.ptr, %depth: i64, %pool: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %xa = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %xb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %k1 = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %k2 = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %dl = arith.subi %depth, %c1 : i64
    // Plan: level j (0 = leaf) splits when its new entry x_j does not fit;
    // x_{j+1} is the key 0 of the right node it would make (x_j itself or
    // an entry's key, for an internal node its child's key 0).
    %plan:4 = scf.while (%j = %c0, %xc = %key, %xl = %kl, %e = %c0) : (i64, !llvm.ptr, i64, i64) -> (i64, !llvm.ptr, i64, i64) {
      %more = arith.cmpi ult, %j, %depth : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go0 = arith.andi %more, %ok : i1
      %go = scf.if %go0 -> (i1) {
        %d = arith.subi %dl, %j : i64
        %hp = llvm.getelementptr %ph[%d] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
        %ip = llvm.getelementptr %pi[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ix = llvm.load %ip : !llvm.ptr -> i64
        %leaf = arith.cmpi eq, %j, %c0 : i64
        %st = arith.select %leaf, %c0, %c1 : i64
        %pos = arith.addi %ix, %st : i64
        %sz:2 = func.call @bpt_measure(%t, %img, %c0, %pos, %pos, %n, %xc, %xl, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %full = arith.cmpi ugt, %sz#0, %c4096 : i64
        scf.yield %full : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%go) %j, %xc, %xl, %e : i64, !llvm.ptr, i64, i64
    } do {
    ^bb0(%j2: i64, %xc2: !llvm.ptr, %xl2: i64, %e2: i64):
      %d = arith.subi %dl, %j2 : i64
      %hp = llvm.getelementptr %ph[%d] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
      %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
      %inner = arith.cmpi ne, %lvl, %c0 : i64
      %ip = llvm.getelementptr %pi[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ix = llvm.load %ip : !llvm.ptr -> i64
      %leaf = arith.cmpi eq, %j2, %c0 : i64
      %st = arith.select %leaf, %c0, %c1 : i64
      %pos = arith.addi %ix, %st : i64
      %s = func.call @bpt_plan(%t, %img, %pos, %xc2, %xl2, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %odd = arith.andi %j2, %c1 : i64
      %even = arith.cmpi eq, %odd, %c0 : i64
      %nx = arith.select %even, %xa, %xb : !llvm.ptr
      %sx = arith.cmpi eq, %s, %pos : i64
      %below = arith.cmpi ult, %s, %pos : i64
      %sm = arith.subi %s, %c1 : i64
      %idx = arith.select %below, %s, %sm : i64
      %res:2 = scf.if %sx -> (i64, i64) {
        %m = llvm.call @memcpy(%nx, %xc2, %xl2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %xl2, %c0 : i64, i64
      } else {
        %r2:2 = scf.if %inner -> (i64, i64) {
          %f = func.call @bpt_fault_kid(%t, %h, %idx) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %fok = arith.cmpi eq, %f, %c0 : i64
          %r3:2 = scf.if %fok -> (i64, i64) {
            %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
            %kp = llvm.getelementptr %kids[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %kid = llvm.load %kp : !llvm.ptr -> !llvm.ptr
            %kimg = layout.load %kid, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
            %l = func.call @bpt_key(%kimg, %c0, %nx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            // The path child holds the new key once the update is done:
            // its key 0 is then the smaller of the two.
            %ps = arith.subi %pos, %c1 : i64
            %onpath = arith.cmpi eq, %idx, %ps : i64
            %l2 = scf.if %onpath -> (i64) {
              %c = func.call @bpt_bcmp(%nx, %l, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
              %gt = arith.cmpi sgt, %c, %c0 : i64
              %l3 = scf.if %gt -> (i64) {
                %m = llvm.call @memcpy(%nx, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                scf.yield %kl : i64
              } else {
                scf.yield %l : i64
              }
              scf.yield %l3 : i64
            } else {
              scf.yield %l : i64
            }
            scf.yield %l2, %c0 : i64, i64
          } else {
            scf.yield %c0, %f : i64, i64
          }
          scf.yield %r3#0, %r3#1 : i64, i64
        } else {
          %l = func.call @bpt_key(%img, %idx, %nx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %l, %c0 : i64, i64
        }
        scf.yield %r2#0, %r2#1 : i64, i64
      }
      %j3 = arith.addi %j2, %c1 : i64
      scf.yield %j3, %nx, %res#0, %res#1 : i64, !llvm.ptr, i64, i64
    }
    %need = arith.addi %plan#0, %c0 : i64
    %err = arith.addi %plan#3, %c0 : i64
    %grow = arith.cmpi eq, %need, %depth : i64
    %hmax = layout.constant @BPT_HEIGHT_MAX
    %high = arith.cmpi uge, %depth, %hmax : i64
    %toohigh = arith.andi %grow, %high : i1
    %bad = arith.cmpi ne, %err, %c0 : i64
    %res = scf.if %bad -> (i64) {
      scf.yield %err : i64
    } else {
      %r0 = scf.if %toohigh -> (i64) {
        scf.yield %enospc : i64
      } else {
        %scr = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
        %noscr = llvm.icmp "eq" %scr, %null : !llvm.ptr
        %r1 = scf.if %noscr -> (i64) {
          scf.yield %enomem : i64
        } else {
          // pool[j] splits the node at level j; pool[depth] is the new root
          // when every node on the path splits.
          %gi = arith.extui %grow : i1 to i64
          %total = arith.addi %need, %gi : i64
          %got = scf.while (%a = %c0) : (i64) -> i64 {
            %more2 = arith.cmpi ult, %a, %total : i64
            %ok = scf.if %more2 -> (i1) {
              %nh = func.call @bpt_node_new(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
              %pp = llvm.getelementptr %pool[%a] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              llvm.store %nh, %pp : !llvm.ptr, !llvm.ptr
              %nn = llvm.icmp "ne" %nh, %null : !llvm.ptr
              scf.yield %nn : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%ok) %a : i64
          } do {
          ^bb0(%a2: i64):
            %a3 = arith.addi %a2, %c1 : i64
            scf.yield %a3 : i64
          }
          %short = arith.cmpi ult, %got, %total : i64
          %r2 = scf.if %short -> (i64) {
            scf.for %b = %c0 to %got step %c1 : i64 {
              %pp = llvm.getelementptr %pool[%b] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %ph2 = llvm.load %pp : !llvm.ptr -> !llvm.ptr
              func.call @bpt_node_free(%t, %ph2) : (!llvm.ptr, !llvm.ptr) -> ()
            }
            scf.yield %enomem : i64
          } else {
            func.call @bpt_cow_path(%t, %ph, %depth) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            // The key becomes key 0 of every internal path node it
            // undercuts (internal key 0 is stored whole).
            scf.for %e = %c0 to %dl step %c1 : i64 {
              %ep = llvm.getelementptr %ph[%e] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %eh = llvm.load %ep : !llvm.ptr -> !llvm.ptr
              %eimg = layout.load %eh, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
              %e0 = func.call @bpt_ent(%eimg, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
              %v = llvm.load %e0 : !llvm.ptr -> i8
              %sl = arith.extui %v : i8 to i64
              %sp = llvm.getelementptr %e0[1] : (!llvm.ptr) -> !llvm.ptr, i8
              %c = func.call @bpt_bcmp(%sp, %sl, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
              %gt = arith.cmpi sgt, %c, %c0 : i64
              scf.if %gt {
                func.call @bpt_set_key0(%t, %eh, %key, %kl, %scr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
              }
            }
            // Bottom-up: level j < need splits and hands its right node
            // (key 0, handle) up to level j + 1; the first level that fits
            // takes its entry and ends the walk (j = depth + 1).
            %up:4 = scf.while (%j4 = %c0, %xc = %key, %xl = %kl, %xk = %null) : (i64, !llvm.ptr, i64, !llvm.ptr) -> (i64, !llvm.ptr, i64, !llvm.ptr) {
              %go = arith.cmpi ult, %j4, %depth : i64
              scf.condition(%go) %j4, %xc, %xl, %xk : i64, !llvm.ptr, i64, !llvm.ptr
            } do {
            ^bb0(%jj: i64, %xc3: !llvm.ptr, %xl3: i64, %xk3: !llvm.ptr):
              %dd = arith.subi %dl, %jj : i64
              %hp = llvm.getelementptr %ph[%dd] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %hh = llvm.load %hp : !llvm.ptr -> !llvm.ptr
              %ip = llvm.getelementptr %pi[%dd] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %pidx = llvm.load %ip : !llvm.ptr -> i64
              %isleaf = arith.cmpi eq, %jj, %c0 : i64
              %step = arith.select %isleaf, %c0, %c1 : i64
              %pos = arith.addi %pidx, %step : i64
              %xpay = arith.select %isleaf, %val, %null : !llvm.ptr
              %split = arith.cmpi ult, %jj, %need : i64
              %nx:4 = scf.if %split -> (i64, !llvm.ptr, i64, !llvm.ptr) {
                %rp = llvm.getelementptr %pool[%jj] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                %rr = llvm.load %rp : !llvm.ptr -> !llvm.ptr
                %himg = layout.load %hh, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
                %s = func.call @bpt_plan(%t, %himg, %pos, %xc3, %xl3, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
                func.call @bpt_split_ins(%t, %hh, %rr, %pos, %xc3, %xl3, %xpay, %xk3, %s, %scr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
                %odd = arith.andi %jj, %c1 : i64
                %even = arith.cmpi eq, %odd, %c0 : i64
                %nb = arith.select %even, %xa, %xb : !llvm.ptr
                %rimg = layout.load %rr, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
                %l = func.call @bpt_key(%rimg, %c0, %nb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
                %jn = arith.addi %jj, %c1 : i64
                scf.yield %jn, %nb, %l, %rr : i64, !llvm.ptr, i64, !llvm.ptr
              } else {
                func.call @bpt_splice(%t, %hh, %pos, %pos, %xc3, %xl3, %xpay, %xk3, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
                %stop = arith.addi %depth, %c1 : i64
                scf.yield %stop, %xc3, %xl3, %xk3 : i64, !llvm.ptr, i64, !llvm.ptr
              }
              scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, !llvm.ptr, i64, !llvm.ptr
            }
            %grew = arith.cmpi eq, %up#0, %depth : i64
            scf.if %grew {
              %np = llvm.getelementptr %pool[%depth] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %nr = llvm.load %np : !llvm.ptr -> !llvm.ptr
              %old = llvm.load %ph : !llvm.ptr -> !llvm.ptr
              %oimg = layout.load %old, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
              %ol = func.call @bpt_key(%oimg, %c0, %k1) : (!llvm.ptr, i64, !llvm.ptr) -> i64
              func.call @bpt_splice(%t, %nr, %c0, %c0, %k1, %ol, %null, %old, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
              func.call @bpt_splice(%t, %nr, %c1, %c1, %up#1, %up#2, %null, %up#3, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
              layout.store %nr, %t, @bpt_tree::@root : !llvm.ptr, !llvm.ptr
            }
            scf.yield %c0 : i64
          }
          llvm.call @free(%scr) : (!llvm.ptr) -> ()
          scf.yield %r2 : i64
        }
        scf.yield %r1 : i64
      }
      scf.yield %r0 : i64
    }
    return %res : i64
  }
  // ---- API: RAM tree -----------------------------------------------------

  func.func @bpt_init(%t: !llvm.ptr, %vsize: i64, %ops: !llvm.ptr, %ctx: !llvm.ptr, %tag: i64, %cap: i64) {
    %mz = arith.constant 0 : i64
    layout.store %mz, %t, @bpt_tree::@mods : i64, !llvm.ptr
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %t, @bpt_tree::@root : !llvm.ptr, !llvm.ptr
    layout.store %vsize, %t, @bpt_tree::@vsize : i64, !llvm.ptr
    layout.store %ops, %t, @bpt_tree::@ops : !llvm.ptr, !llvm.ptr
    layout.store %ctx, %t, @bpt_tree::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %tag, %t, @bpt_tree::@tag : i64, !llvm.ptr
    layout.store %cap, %t, @bpt_tree::@cap : i64, !llvm.ptr
    layout.store %c0, %t, @bpt_tree::@nodes : i64, !llvm.ptr
    layout.store %c0, %t, @bpt_tree::@resident : i64, !llvm.ptr
    layout.store %null, %t, @bpt_tree::@lru_head : !llvm.ptr, !llvm.ptr
    layout.store %null, %t, @bpt_tree::@lru_tail : !llvm.ptr, !llvm.ptr
    %pmin = layout.constant @BPT_PAR_MIN
    %bmin = layout.constant @BPT_BULK_MIN
    layout.store %pmin, %t, @bpt_tree::@par_min : i64, !llvm.ptr
    layout.store %bmin, %t, @bpt_tree::@bulk_min : i64, !llvm.ptr
    return
  }

  // Lookup of a valid key: 1 found (value copied when out is non-null) |
  // 0 | -errno.
  func.func private @bpt_get_one(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ph = llvm.alloca %c32 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pi = llvm.alloca %c32 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %root, %null : !llvm.ptr
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      %depth = func.call @bpt_path(%t, %key, %kl, %ph, %pi) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %bad = arith.cmpi slt, %depth, %c0 : i64
      %r = scf.if %bad -> (i64) {
        scf.yield %depth : i64
      } else {
        %dl = arith.subi %depth, %c1 : i64
        %lp = llvm.getelementptr %ph[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %leaf = llvm.load %lp : !llvm.ptr -> !llvm.ptr
        %limg = layout.load %leaf, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %ip = llvm.getelementptr %pi[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pos = llvm.load %ip : !llvm.ptr -> i64
        %n = func.call @bpt_cnt(%limg) : (!llvm.ptr) -> i64
        %found = func.call @bpt_at(%limg, %n, %pos, %key, %kl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
        %want = llvm.icmp "ne" %out, %null : !llvm.ptr
        %copy = arith.andi %found, %want : i1
        scf.if %copy {
          %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
          %vp = func.call @bpt_pay(%limg, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
          %m = llvm.call @memcpy(%out, %vp, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %f = arith.extui %found : i1 to i64
        scf.yield %f : i64
      }
      func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @bpt_vget(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %out: !llvm.ptr) -> i64 {
    %einval = arith.constant -22 : i64
    %ok = func.call @bpt_klen_ok(%kl) : (i64) -> i1
    %r = scf.if %ok -> (i64) {
      %g = func.call @bpt_get_one(%t, %key, %kl, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @bpt_get(%t: !llvm.ptr, %k0: i64, %k1: i64, %k2: i64, %out: !llvm.ptr) -> i64 {
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %kb = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @bpt_wenc(%kb, %k0, %k1, %k2) : (!llvm.ptr, i64, i64, i64) -> ()
    %r = func.call @bpt_get_one(%t, %kb, %c24, %out) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Put of a valid key: 0 inserted | 1 replaced | -errno.
  func.func private @bpt_put_one(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %val: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c33 = arith.constant 33 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ph = llvm.alloca %c32 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pi = llvm.alloca %c32 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pool = llvm.alloca %c33 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %root, %null : !llvm.ptr
    %res = scf.if %empty -> (i64) {
      %h = func.call @bpt_node_new(%t, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %h, %null : !llvm.ptr
      %r = scf.if %ok -> (i64) {
        func.call @bpt_splice(%t, %h, %c0, %c0, %key, %kl, %val, %null, %null) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        layout.store %h, %t, @bpt_tree::@root : !llvm.ptr, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %r : i64
    } else {
      %depth = func.call @bpt_path(%t, %key, %kl, %ph, %pi) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %bad = arith.cmpi slt, %depth, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        scf.yield %depth : i64
      } else {
        %dl = arith.subi %depth, %c1 : i64
        %lp = llvm.getelementptr %ph[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %leaf = llvm.load %lp : !llvm.ptr -> !llvm.ptr
        %limg = layout.load %leaf, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %ip = llvm.getelementptr %pi[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pos = llvm.load %ip : !llvm.ptr -> i64
        %n = func.call @bpt_cnt(%limg) : (!llvm.ptr) -> i64
        %found = func.call @bpt_at(%limg, %n, %pos, %key, %kl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
        %r3 = scf.if %found -> (i64) {
          // The same value again changes nothing: no path is shadowed.
          %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
          %vp0 = func.call @bpt_pay(%limg, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
          %cv = llvm.call @memcmp(%vp0, %val, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %z32 = arith.constant 0 : i32
          %differs = arith.cmpi ne, %cv, %z32 : i32
          scf.if %differs {
            func.call @bpt_cow_path(%t, %ph, %depth) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            %vp = func.call @bpt_pay(%limg, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
            %m = llvm.call @memcpy(%vp, %val, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          scf.yield %c1 : i64
        } else {
          %r4 = func.call @bpt_insert(%t, %key, %kl, %val, %ph, %pi, %depth, %pool) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %r4 : i64
        }
        scf.yield %r3 : i64
      }
      func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    }
    return %res : i64
  }

  func.func @bpt_vput(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %val: !llvm.ptr) -> i64 {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %einval = arith.constant -22 : i64
    %ok = func.call @bpt_klen_ok(%kl) : (i64) -> i1
    %r = scf.if %ok -> (i64) {
      %p = func.call @bpt_put_one(%t, %key, %kl, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @bpt_put(%t: !llvm.ptr, %k0: i64, %k1: i64, %k2: i64, %val: !llvm.ptr) -> i64 {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %kb = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @bpt_wenc(%kb, %k0, %k1, %k2) : (!llvm.ptr, i64, i64, i64) -> ()
    %r = func.call @bpt_put_one(%t, %kb, %c24, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // ---- sorted batches and bulk loads ---------------------------------------

  // True when the n records of stride bytes at recs have strictly
  // ascending keys (three native words): a parallel reduction over the
  // adjacent pairs.
  func.func private @bpt_sorted(%recs: !llvm.ptr, %n: i64, %stride: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %two = arith.cmpi ugt, %n, %c1 : i64
    %r = scf.if %two -> (i1) {
      %v = work.parallel_reduce andi %c1 to %n {
      ^bb0(%i: i64):
        %k1 = arith.constant 1 : i64
        %k0 = arith.constant 0 : i64
        %im = arith.subi %i, %k1 : i64
        %o0 = arith.muli %im, %stride : i64
        %o1 = arith.muli %i, %stride : i64
        %p0 = llvm.getelementptr %recs[%o0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p1 = llvm.getelementptr %recs[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b0 = llvm.load %p1 : !llvm.ptr -> i64
        %q1 = llvm.getelementptr %p1[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %b1 = llvm.load %q1 : !llvm.ptr -> i64
        %q2 = llvm.getelementptr %p1[2] : (!llvm.ptr) -> !llvm.ptr, i64
        %b2 = llvm.load %q2 : !llvm.ptr -> i64
        %c = func.call @bpt_wcmp(%p0, %b0, %b1, %b2) : (!llvm.ptr, i64, i64, i64) -> i64
        %lt = arith.cmpi slt, %c, %k0 : i64
        %x = arith.extui %lt : i1 to i64
        work.reduce_yield %x
      }
      %ok = arith.cmpi ne, %v, %c0 : i64
      scf.yield %ok : i1
    } else {
      scf.yield %true : i1
    }
    return %r : i1
  }

  // The exclusive upper bound of the leaf at the end of a recorded path
  // (dl = depth - 1): the next separator at the deepest of the levels
  // [0, dl) that has one, copied to bb; its length, or -1 when the leaf is
  // the rightmost.
  func.func private @bpt_bound(%ph: !llvm.ptr, %pi: !llvm.ptr, %dl: i64, %bb: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %bl = scf.for %d = %c0 to %dl step %c1 iter_args(%b = %m1) -> (i64) : i64 {
      %hp = llvm.getelementptr %ph[%d] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
      %ip = llvm.getelementptr %pi[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ix = llvm.load %ip : !llvm.ptr -> i64
      %nx = arith.addi %ix, %c1 : i64
      %cnt = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
      %has = arith.cmpi ult, %nx, %cnt : i64
      %b2 = scf.if %has -> (i64) {
        %l = func.call @bpt_key(%img, %nx, %bb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %l : i64
      } else {
        scf.yield %b : i64
      }
      scf.yield %b2 : i64
    }
    return %bl : i64
  }

  // Item i of an item array (@bpt_item).
  func.func private @bpt_item_at(%items: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @bpt_item
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %items[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @bpt_item_key(%items: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %it = func.call @bpt_item_at(%items, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = layout.load %it, @bpt_item::@key : !llvm.ptr -> !llvm.ptr
    return %k : !llvm.ptr
  }

  // Prefix length of the node holding items [s, e) at level lvl: the
  // longest common prefix of its first and last prefixed keys (an internal
  // key 0 is stored whole, a one-entry internal node has none), as
  // bpt_measure.
  func.func private @bpt_bulk_plen(%items: !llvm.ptr, %s: i64, %e: i64, %lvl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %fa = arith.extui %inner : i1 to i64
    %first = arith.addi %s, %fa : i64
    %some = arith.cmpi ult, %first, %e : i64
    %r = scf.if %some -> (i64) {
      %a = func.call @bpt_item_key(%items, %first) : (!llvm.ptr, i64) -> !llvm.ptr
      %el = arith.subi %e, %c1 : i64
      %b = func.call @bpt_item_key(%items, %el) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = func.call @bpt_lcp(%a, %c24, %b, %c24) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %l : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Charged size of that node (the header's rule with 24-byte keys and
  // psz-byte payloads).
  func.func private @bpt_bulk_size(%items: !llvm.ptr, %s: i64, %e: i64, %lvl: i64, %psz: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c27 = arith.constant 27 : i64
    %c40 = arith.constant 40 : i64
    %c266 = arith.constant 266 : i64
    %p = func.call @bpt_bulk_plen(%items, %s, %e, %lvl) : (!llvm.ptr, i64, i64, i64) -> i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %fa = arith.extui %inner : i1 to i64
    %k0 = arith.select %inner, %c266, %c0 : i64
    %m = arith.subi %e, %s : i64
    %np = arith.subi %m, %fa : i64
    %e1 = arith.subi %c27, %p : i64
    %per = arith.addi %e1, %psz : i64
    %body = arith.muli %np, %per : i64
    %h = arith.addi %c40, %p : i64
    %h2 = arith.addi %h, %k0 : i64
    %r = arith.addi %h2, %body : i64
    return %r : i64
  }

  // Greedy packing of items [0, m) at level lvl into nodes of at most
  // @BPT_BULK_FILL charged bytes and @BPT_FANOUT_MAX entries: from each
  // start the longest run that fits, by binary search (the charged size
  // grows with the run: an entry adds 3 + payload bytes more than the
  // shorter prefix can save).  starts[0..r] receives the run starts and m;
  // returns r.  O(r log f) size evaluations.
  func.func private @bpt_bulk_plan(%t: !llvm.ptr, %items: !llvm.ptr, %m: i64, %lvl: i64, %starts: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %psz = func.call @bpt_psz(%t, %lvl) : (!llvm.ptr, i64) -> i64
    %fill = layout.constant @BPT_BULK_FILL
    %fmax = layout.constant @BPT_FANOUT_MAX
    %fin:2 = scf.while (%s = %c0, %r = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %s, %m : i64
      scf.condition(%more) %s, %r : i64, i64
    } do {
    ^bb0(%s2: i64, %r2: i64):
      %sp = llvm.getelementptr %starts[%r2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %s2, %sp : i64, !llvm.ptr
      %lim0 = arith.addi %s2, %fmax : i64
      %lim = arith.minui %lim0, %m : i64
      %lo0 = arith.addi %s2, %c1 : i64
      %b:2 = scf.while (%lo = %lo0, %hi = %lim) : (i64, i64) -> (i64, i64) {
        %go = arith.cmpi ult, %lo, %hi : i64
        scf.condition(%go) %lo, %hi : i64, i64
      } do {
      ^bb0(%l: i64, %h: i64):
        %sum = arith.addi %l, %h : i64
        %sum1 = arith.addi %sum, %c1 : i64
        %mid = arith.shrui %sum1, %c1 : i64
        %sz = func.call @bpt_bulk_size(%items, %s2, %mid, %lvl, %psz) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %fits = arith.cmpi ule, %sz, %fill : i64
        %mm1 = arith.subi %mid, %c1 : i64
        %nl = arith.select %fits, %mid, %l : i64
        %nh = arith.select %fits, %h, %mm1 : i64
        scf.yield %nl, %nh : i64, i64
      }
      %r3 = arith.addi %r2, %c1 : i64
      scf.yield %b#0, %r3 : i64, i64
    }
    %ep = llvm.getelementptr %starts[%fin#1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %m, %ep : i64, !llvm.ptr
    return %fin#1 : i64
  }

  // A dirty node of level lvl holding items [s, e), not counted in the
  // tree (the link counts it): the image (as bpt_compose writes it: dense
  // slots, entries packed down from the prefix, free space zeroed; an
  // internal entry's child address 0 until flush), the child array of an
  // internal node, the handle.  Writes only memory it allocates, so the
  // nodes of a level are built concurrently.  Null when out of memory.
  func.func private @bpt_bulk_node(%t: !llvm.ptr, %items: !llvm.ptr, %s: i64, %e: i64, %lvl: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c40 = arith.constant 40 : i64
    %c4096 = arith.constant 4096 : i64
    %z8 = arith.constant 0 : i8
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %fmax = layout.constant @BPT_FANOUT_MAX
    %kbytes = arith.muli %fmax, %c8 : i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %img = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %kids = scf.if %inner -> (!llvm.ptr) {
      %k = llvm.call @alloc(%kbytes) : (i64) -> !llvm.ptr
      scf.yield %k : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %hsz = layout.size @bpt_node
    %h = llvm.call @mesh_alloc(%hsz) : (i64) -> !llvm.ptr
    %okh = llvm.icmp "ne" %h, %null : !llvm.ptr
    %oki = llvm.icmp "ne" %img, %null : !llvm.ptr
    %nok = llvm.icmp "eq" %kids, %null : !llvm.ptr
    %badk = arith.andi %inner, %nok : i1
    %okk = arith.xori %badk, %true : i1
    %ok1 = arith.andi %okh, %oki : i1
    %ok = arith.andi %ok1, %okk : i1
    scf.if %ok {
      %m = arith.subi %e, %s : i64
      %psz = func.call @bpt_psz(%t, %lvl) : (!llvm.ptr, i64) -> i64
      %p = func.call @bpt_bulk_plen(%items, %s, %e, %lvl) : (!llvm.ptr, i64, i64, i64) -> i64
      %magic = arith.constant 1312960594 : i32
      layout.store %magic, %img, @bpt_img::@magic : i32, !llvm.ptr
      %l16 = arith.trunci %lvl : i64 to i16
      layout.store %l16, %img, @bpt_img::@level : i16, !llvm.ptr
      func.call @bpt_setcnt(%img, %m) : (!llvm.ptr, i64) -> ()
      layout.store %c0, %img, @bpt_img::@gen : i64, !llvm.ptr
      layout.store %c0, %img, @bpt_img::@time : i64, !llvm.ptr
      %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
      %v16 = arith.trunci %vs : i64 to i16
      layout.store %v16, %img, @bpt_img::@vsize : i16, !llvm.ptr
      %tag = layout.load %t, @bpt_tree::@tag : !llvm.ptr -> i64
      %g16 = arith.trunci %tag : i64 to i16
      layout.store %g16, %img, @bpt_img::@tag : i16, !llvm.ptr
      layout.store %z32, %img, @bpt_img::@crc : i32, !llvm.ptr
      %p16 = arith.trunci %p : i64 to i16
      layout.store %p16, %img, @bpt_img::@plen : i16, !llvm.ptr
      layout.store %z32, %img, @bpt_img::@pad : i32, !llvm.ptr
      %pe = arith.subi %c4096, %p : i64
      %fa = arith.extui %inner : i1 to i64
      %first = arith.addi %s, %fa : i64
      %some = arith.cmpi ult, %first, %e : i64
      scf.if %some {
        %fk = func.call @bpt_item_key(%items, %first) : (!llvm.ptr, i64) -> !llvm.ptr
        %pd = llvm.getelementptr %img[%pe] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %mp = llvm.call @memcpy(%pd, %fk, %p) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %end = scf.for %r = %c0 to %m step %c1 iter_args(%off = %pe) -> (i64) : i64 {
        %ix = arith.addi %s, %r : i64
        %it = func.call @bpt_item_at(%items, %ix) : (!llvm.ptr, i64) -> !llvm.ptr
        %key = layout.load %it, @bpt_item::@key : !llvm.ptr -> !llvm.ptr
        %pay = layout.load %it, @bpt_item::@pay : !llvm.ptr -> !llvm.ptr
        %r0 = arith.cmpi eq, %r, %c0 : i64
        %whole = arith.andi %inner, %r0 : i1
        %pl = arith.select %whole, %c0, %p : i64
        %sl = arith.subi %c24, %pl : i64
        %e1 = arith.addi %sl, %c1 : i64
        %esz = arith.addi %e1, %psz : i64
        %o2 = arith.subi %off, %esz : i64
        %ep = llvm.getelementptr %img[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %sl8 = arith.trunci %sl : i64 to i8
        llvm.store %sl8, %ep : i8, !llvm.ptr
        %sd = llvm.getelementptr %ep[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %ks = llvm.getelementptr %key[%pl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %mc = llvm.call @memcpy(%sd, %ks, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %q = llvm.getelementptr %sd[%sl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.if %inner {
          llvm.store %c0, %q {alignment = 1 : i64} : i64, !llvm.ptr
          %kp = llvm.getelementptr %kids[%r] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %pay, %kp : !llvm.ptr, !llvm.ptr
        } else {
          %mv = llvm.call @memcpy(%q, %pay, %psz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        func.call @bpt_setslot(%img, %r, %o2) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %o2 : i64
      }
      func.call @bpt_setlo(%img, %end) : (!llvm.ptr, i64) -> ()
      %gb = arith.muli %m, %c2 : i64
      %gs = arith.addi %gb, %c40 : i64
      %gl = arith.subi %end, %gs : i64
      %gp = llvm.getelementptr %img[%gs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ms = llvm.call @memset(%gp, %z8, %gl) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      layout.store %img, %h, @bpt_node::@image : !llvm.ptr, !llvm.ptr
      layout.store %c0, %h, @bpt_node::@addr : i64, !llvm.ptr
      layout.store %kids, %h, @bpt_node::@kids : !llvm.ptr, !llvm.ptr
      layout.store %lvl, %h, @bpt_node::@level : i64, !llvm.ptr
      layout.store %null, %h, @bpt_node::@prev : !llvm.ptr, !llvm.ptr
      layout.store %null, %h, @bpt_node::@next : !llvm.ptr, !llvm.ptr
    } else {
      llvm.call @free(%kids) : (!llvm.ptr) -> ()
      llvm.call @free(%img) : (!llvm.ptr) -> ()
      scf.if %okh {
        llvm.call @free(%h) : (!llvm.ptr) -> ()
      }
    }
    %res = arith.select %ok, %h, %null : !llvm.ptr
    return %res : !llvm.ptr
  }

  // Frees the uncounted nodes hs[0..r) of bpt_bulk_node (null entries
  // skipped), not their children, and the array.
  func.func private @bpt_bulk_drop(%hs: !llvm.ptr, %r: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %r step %c1 : i64 {
      %hp = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %h, %null : !llvm.ptr
      scf.if %has {
        %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%img) : (!llvm.ptr) -> ()
        llvm.call @free(%kids) : (!llvm.ptr) -> ()
        llvm.call @free(%h) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%hs) : (!llvm.ptr) -> ()
    return
  }

  // Builds the r planned nodes of items at level lvl, one parallel loop
  // iteration each once r reaches @bpt_tree::@par_min (fewer: in the
  // caller).  The handle array, or null when out of memory (nothing kept).
  func.func private @bpt_bulk_build(%t: !llvm.ptr, %items: !llvm.ptr, %starts: !llvm.ptr, %r: i64, %lvl: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %b = arith.muli %r, %c8 : i64
    %hs = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %hs, %null : !llvm.ptr
    %res = scf.if %got -> (!llvm.ptr) {
      %pmin = layout.load %t, @bpt_tree::@par_min : !llvm.ptr -> i64
      %small = arith.cmpi ult, %r, %pmin : i64
      %pg = layout.constant @BPT_PAR_GRAIN
      %g0 = arith.select %small, %r, %pg : i64
      %grain = arith.maxui %g0, %c1 : i64
      work.parallel_for %c0 to %r grain %grain {
      ^bb0(%i: i64):
        %k1 = arith.constant 1 : i64
        %sp = llvm.getelementptr %starts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s = llvm.load %sp : !llvm.ptr -> i64
        %i1 = arith.addi %i, %k1 : i64
        %ep = llvm.getelementptr %starts[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %e = llvm.load %ep : !llvm.ptr -> i64
        %h = func.call @bpt_bulk_node(%t, %items, %s, %e, %lvl) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> !llvm.ptr
        %hp = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
        work.parallel_yield
      }
      %all = scf.for %i = %c0 to %r step %c1 iter_args(%a = %true) -> (i1) : i64 {
        %hp = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %nn = llvm.icmp "ne" %h, %null : !llvm.ptr
        %a2 = arith.andi %a, %nn : i1
        scf.yield %a2 : i1
      }
      %out = scf.if %all -> (!llvm.ptr) {
        scf.yield %hs : !llvm.ptr
      } else {
        func.call @bpt_bulk_drop(%hs, %r) : (!llvm.ptr, i64) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %out : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  // Bulk load, unlocked phase (see the header): null below
  // @bpt_tree::@bulk_min records, for keys not strictly ascending, or out
  // of memory.  Reads only t's vsize, tag and par_min.
  func.func @bpt_bulk_prep(%t: !llvm.ptr, %recs: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
    %stride = arith.addi %vs, %c24 : i64
    %bmin = layout.load %t, @bpt_tree::@bulk_min : !llvm.ptr -> i64
    %big0 = arith.cmpi uge, %n, %bmin : i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    %big = arith.andi %big0, %some : i1
    %sorted = scf.if %big -> (i1) {
      %s = func.call @bpt_sorted(%recs, %n, %stride) : (!llvm.ptr, i64, i64) -> i1
      scf.yield %s : i1
    } else {
      scf.yield %false : i1
    }
    %res = scf.if %sorted -> (!llvm.ptr) {
      %bsz = layout.size @bpt_bulk
      %pre = llvm.call @alloc(%bsz) : (i64) -> !llvm.ptr
      %kb = arith.muli %n, %c24 : i64
      %keys = llvm.call @alloc(%kb) : (i64) -> !llvm.ptr
      %isz = layout.size @bpt_item
      %ib = arith.muli %n, %isz : i64
      %items = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
      %n8 = arith.shrui %n, %c3 : i64
      %ns = arith.addi %n8, %c2 : i64
      %sb = arith.muli %ns, %c8 : i64
      %starts = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      %o1 = llvm.icmp "ne" %pre, %null : !llvm.ptr
      %o2 = llvm.icmp "ne" %keys, %null : !llvm.ptr
      %o3 = llvm.icmp "ne" %items, %null : !llvm.ptr
      %o4 = llvm.icmp "ne" %starts, %null : !llvm.ptr
      %o12 = arith.andi %o1, %o2 : i1
      %o34 = arith.andi %o3, %o4 : i1
      %ok = arith.andi %o12, %o34 : i1
      %r = scf.if %ok -> (!llvm.ptr) {
        // Encoded keys and the leaf items.
        work.parallel_for %c0 to %n {
        ^bb0(%i: i64):
          %k24 = arith.constant 24 : i64
          %ro = arith.muli %i, %stride : i64
          %rp = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %w0 = llvm.load %rp : !llvm.ptr -> i64
          %q1 = llvm.getelementptr %rp[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %w1 = llvm.load %q1 : !llvm.ptr -> i64
          %q2 = llvm.getelementptr %rp[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %w2 = llvm.load %q2 : !llvm.ptr -> i64
          %ko = arith.muli %i, %k24 : i64
          %kp = llvm.getelementptr %keys[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          func.call @bpt_wenc(%kp, %w0, %w1, %w2) : (!llvm.ptr, i64, i64, i64) -> ()
          %it = func.call @bpt_item_at(%items, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %kp, %it, @bpt_item::@key : !llvm.ptr, !llvm.ptr
          %vp = llvm.getelementptr %rp[24] : (!llvm.ptr) -> !llvm.ptr, i8
          layout.store %vp, %it, @bpt_item::@pay : !llvm.ptr, !llvm.ptr
          work.parallel_yield
        }
        %nr = func.call @bpt_bulk_plan(%t, %items, %n, %c0, %starts) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %hs = func.call @bpt_bulk_build(%t, %items, %starts, %nr, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
        %built = llvm.icmp "ne" %hs, %null : !llvm.ptr
        scf.if %built {
          layout.store %n, %pre, @bpt_bulk::@n : i64, !llvm.ptr
          layout.store %nr, %pre, @bpt_bulk::@nodes : i64, !llvm.ptr
          layout.store %hs, %pre, @bpt_bulk::@hs : !llvm.ptr, !llvm.ptr
          layout.store %keys, %pre, @bpt_bulk::@keys : !llvm.ptr, !llvm.ptr
          layout.store %starts, %pre, @bpt_bulk::@starts : !llvm.ptr, !llvm.ptr
        }
        %v = arith.select %built, %pre, %null : !llvm.ptr
        scf.yield %v : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      llvm.call @free(%items) : (!llvm.ptr) -> ()
      %fail = llvm.icmp "eq" %r, %null : !llvm.ptr
      scf.if %fail {
        llvm.call @free(%keys) : (!llvm.ptr) -> ()
        llvm.call @free(%starts) : (!llvm.ptr) -> ()
        llvm.call @free(%pre) : (!llvm.ptr) -> ()
      }
      scf.yield %r : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %res : !llvm.ptr
  }

  // Frees a prepared bulk load (null: nothing).
  func.func @bpt_bulk_free(%pre: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %pre, %null : !llvm.ptr
    scf.if %has {
      %hs = layout.load %pre, @bpt_bulk::@hs : !llvm.ptr -> !llvm.ptr
      %nr = layout.load %pre, @bpt_bulk::@nodes : !llvm.ptr -> i64
      func.call @bpt_bulk_drop(%hs, %nr) : (!llvm.ptr, i64) -> ()
      %keys = layout.load %pre, @bpt_bulk::@keys : !llvm.ptr -> !llvm.ptr
      %starts = layout.load %pre, @bpt_bulk::@starts : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%keys) : (!llvm.ptr) -> ()
      llvm.call @free(%starts) : (!llvm.ptr) -> ()
      llvm.call @free(%pre) : (!llvm.ptr) -> ()
    }
    return
  }

  // Whether the strictly ascending 24-byte keys first..last fall into one
  // gap of the tree: no key in [first, last], and all of them route to
  // one leaf position (below the leaf's next key and below the separator
  // that bounds the leaf).  Records first's path (bpt_path).  (depth |
  // -errno, gap); depth 0 for the empty tree.
  func.func private @bpt_gap(%t: !llvm.ptr, %first: !llvm.ptr, %last: !llvm.ptr, %ph: !llvm.ptr, %pi: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %c256 = arith.constant 256 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %bb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %root, %null : !llvm.ptr
    %res:2 = scf.if %empty -> (i64, i1) {
      scf.yield %c0, %true : i64, i1
    } else {
      %depth = func.call @bpt_path(%t, %first, %c24, %ph, %pi) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %bad = arith.cmpi slt, %depth, %c0 : i64
      %g:2 = scf.if %bad -> (i64, i1) {
        scf.yield %depth, %false : i64, i1
      } else {
        %dl = arith.subi %depth, %c1 : i64
        %lp = llvm.getelementptr %ph[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %leaf = llvm.load %lp : !llvm.ptr -> !llvm.ptr
        %limg = layout.load %leaf, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %ip = llvm.getelementptr %pi[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pos = llvm.load %ip : !llvm.ptr -> i64
        %cnt = func.call @bpt_cnt(%limg) : (!llvm.ptr) -> i64
        %hit = func.call @bpt_at(%limg, %cnt, %pos, %first, %c24) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
        %inr = arith.cmpi ult, %pos, %cnt : i64
        %below = scf.if %inr -> (i1) {
          %c = func.call @bpt_kcmp(%limg, %pos, %last, %c24) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %gt = arith.cmpi sgt, %c, %c0 : i64
          scf.yield %gt : i1
        } else {
          scf.yield %true : i1
        }
        %bl = func.call @bpt_bound(%ph, %pi, %dl, %bb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %nob = arith.cmpi slt, %bl, %c0 : i64
        %under = scf.if %nob -> (i1) {
          scf.yield %true : i1
        } else {
          %c = func.call @bpt_bcmp(%bb, %bl, %last, %c24) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %gt = arith.cmpi sgt, %c, %c0 : i64
          scf.yield %gt : i1
        }
        %miss = arith.xori %hit, %true : i1
        %g1 = arith.andi %miss, %below : i1
        %gap = arith.andi %g1, %under : i1
        scf.yield %depth, %gap : i64, i1
      }
      scf.yield %g#0, %g#1 : i64, i1
    }
    return %res#0, %res#1 : i64, i1
  }

  // Packs items [0, m) of level lvl into new nodes (bpt_bulk_plan,
  // bpt_bulk_build) for bpt_bulk_link: records the handle array in
  // lvh/lvn[*nlv] (cleanup) and appends each node's minimum key (its first
  // item's) and handle to mk/mh from index at.  An internal node whose
  // first item is an old child other than the path node's key 0, i.e.
  // outside [xlo, xhi) and not item 0, takes that child's key 0 (faulted
  // in) as its exact minimum, in place of the separator, which is only a
  // lower bound; key 0 is charged at its longest and outside the prefix,
  // so the plan holds.  Nodes appended | -errno (nothing recorded).
  func.func private @bpt_bulk_part(%t: !llvm.ptr, %items: !llvm.ptr, %m: i64, %lvl: i64, %xlo: i64, %xhi: i64, %mk: !llvm.ptr, %mh: !llvm.ptr, %at: i64, %lvh: !llvm.ptr, %lvn: !llvm.ptr, %nlv: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %zero = arith.cmpi eq, %m, %c0 : i64
    %res = scf.if %zero -> (i64) {
      scf.yield %c0 : i64
    } else {
      %m1 = arith.addi %m, %c1 : i64
      %sb = arith.muli %m1, %c8 : i64
      %starts = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
      %nost = llvm.icmp "eq" %starts, %null : !llvm.ptr
      %x = scf.if %nost -> (i64) {
        scf.yield %enomem : i64
      } else {
        %r = func.call @bpt_bulk_plan(%t, %items, %m, %lvl, %starts) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %inner = arith.cmpi ne, %lvl, %c0 : i64
        %fx:2 = scf.while (%i = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi ult, %i, %r : i64
          %fine = arith.cmpi eq, %e, %c0 : i64
          %go0 = arith.andi %more, %fine : i1
          %go = arith.andi %go0, %inner : i1
          scf.condition(%go) %i, %e : i64, i64
        } do {
        ^bb0(%i2: i64, %e2: i64):
          %sp = llvm.getelementptr %starts[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %s = llvm.load %sp : !llvm.ptr -> i64
          %pos = arith.cmpi ugt, %s, %c0 : i64
          %lo = arith.cmpi ult, %s, %xlo : i64
          %hi = arith.cmpi uge, %s, %xhi : i64
          %out = arith.ori %lo, %hi : i1
          %old = arith.andi %pos, %out : i1
          %f = scf.if %old -> (i64) {
            %it = func.call @bpt_item_at(%items, %s) : (!llvm.ptr, i64) -> !llvm.ptr
            %kh = layout.load %it, @bpt_item::@pay : !llvm.ptr -> !llvm.ptr
            %fl = func.call @bpt_fault(%t, %kh) : (!llvm.ptr, !llvm.ptr) -> i64
            %fok = arith.cmpi eq, %fl, %c0 : i64
            scf.if %fok {
              %kimg = layout.load %kh, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
              %kk = layout.load %it, @bpt_item::@key : !llvm.ptr -> !llvm.ptr
              %l = func.call @bpt_key(%kimg, %c0, %kk) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            }
            scf.yield %fl : i64
          } else {
            scf.yield %c0 : i64
          }
          %i3 = arith.addi %i2, %c1 : i64
          scf.yield %i3, %f : i64, i64
        }
        %fbad = arith.cmpi ne, %fx#1, %c0 : i64
        %y = scf.if %fbad -> (i64) {
          scf.yield %fx#1 : i64
        } else {
          %hs = func.call @bpt_bulk_build(%t, %items, %starts, %r, %lvl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> !llvm.ptr
          %nohs = llvm.icmp "eq" %hs, %null : !llvm.ptr
          %z = scf.if %nohs -> (i64) {
            scf.yield %enomem : i64
          } else {
            %k = llvm.load %nlv : !llvm.ptr -> i64
            %hp = llvm.getelementptr %lvh[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %hs, %hp : !llvm.ptr, !llvm.ptr
            %np = llvm.getelementptr %lvn[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %r, %np : i64, !llvm.ptr
            %k1 = arith.addi %k, %c1 : i64
            llvm.store %k1, %nlv : i64, !llvm.ptr
            scf.for %i = %c0 to %r step %c1 : i64 {
              %sp = llvm.getelementptr %starts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %s = llvm.load %sp : !llvm.ptr -> i64
              %key = func.call @bpt_item_key(%items, %s) : (!llvm.ptr, i64) -> !llvm.ptr
              %ai = arith.addi %at, %i : i64
              %kp = llvm.getelementptr %mk[%ai] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              llvm.store %key, %kp : !llvm.ptr, !llvm.ptr
              %hq = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %h = llvm.load %hq : !llvm.ptr -> !llvm.ptr
              %hd = llvm.getelementptr %mh[%ai] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              llvm.store %h, %hd : !llvm.ptr, !llvm.ptr
            }
            scf.yield %r : i64
          }
          scf.yield %z : i64
        }
        llvm.call @free(%starts) : (!llvm.ptr) -> ()
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %res : i64
  }

  // Items of the path node h for a level above the gap: its entries
  // [lo, hi) with their full keys copied to the 24-byte slots of arena
  // (indexed by entry) and their child handles, into items from index at.
  func.func private @bpt_bulk_old(%h: !llvm.ptr, %lo: i64, %hi: i64, %arena: !llvm.ptr, %items: !llvm.ptr, %at: i64) {
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
    scf.for %i = %lo to %hi step %c1 : i64 {
      %ko = arith.muli %i, %c24 : i64
      %kp = llvm.getelementptr %arena[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l = func.call @bpt_key(%img, %i, %kp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %d0 = arith.subi %i, %lo : i64
      %d = arith.addi %d0, %at : i64
      %it = func.call @bpt_item_at(%items, %d) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %kp, %it, @bpt_item::@key : !llvm.ptr, !llvm.ptr
      %kq = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %kid = llvm.load %kq : !llvm.ptr -> !llvm.ptr
      layout.store %kid, %it, @bpt_item::@pay : !llvm.ptr, !llvm.ptr
    }
    return
  }

  // Links the prepared leaves of pre into the gap whose path ph/pi
  // (depth levels; 0: empty tree) bpt_gap recorded, rebuilding the path
  // bottom-up.  Level 0: the path leaf's entries before the gap (packed
  // anew), the prepared leaves, its entries after the gap.  Each level
  // above: the path node's children before the gap child, the new nodes
  // of the level below (each with its exact minimum as separator), its
  // children after the gap child, packed into new nodes (bpt_bulk_part);
  // above the old root, levels of new nodes alone until one remains,
  // the new root.  The old path nodes are dropped (released when clean).
  // Consumes pre.  n | -errno with the tree unchanged (-ENOMEM, a node
  // read error, -ENOSPC beyond @BPT_HEIGHT_MAX levels).
  func.func private @bpt_bulk_link(%t: !llvm.ptr, %pre: !llvm.ptr, %ph: !llvm.ptr, %pi: !llvm.ptr, %depth: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %fmax = layout.constant @BPT_FANOUT_MAX
    %hmax = layout.constant @BPT_HEIGHT_MAX
    %isz = layout.size @bpt_item
    %n = layout.load %pre, @bpt_bulk::@n : !llvm.ptr -> i64
    %pn = layout.load %pre, @bpt_bulk::@nodes : !llvm.ptr -> i64
    %phs = layout.load %pre, @bpt_bulk::@hs : !llvm.ptr -> !llvm.ptr
    %pkeys = layout.load %pre, @bpt_bulk::@keys : !llvm.ptr -> !llvm.ptr
    %pst = layout.load %pre, @bpt_bulk::@starts : !llvm.ptr -> !llvm.ptr
    // Built levels (cleanup): handle arrays and their lengths.
    %lvh = llvm.alloca %c32 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lvn = llvm.alloca %c32 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nlv = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.store %c0, %nlv : i64, !llvm.ptr
    // Full keys of the old path entries: per level fmax 24-byte slots.
    %d1 = arith.addi %depth, %c1 : i64
    %ab0 = arith.muli %d1, %fmax : i64
    %ab = arith.muli %ab0, %c24 : i64
    %arena = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    // Level 0.
    %hasleaf = arith.cmpi ugt, %depth, %c0 : i64
    %dl = arith.subi %depth, %c1 : i64
    %lcnt = scf.if %hasleaf -> (i64) {
      %lp = llvm.getelementptr %ph[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %leaf = llvm.load %lp : !llvm.ptr -> !llvm.ptr
      %limg = layout.load %leaf, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
      %cn = func.call @bpt_cnt(%limg) : (!llvm.ptr) -> i64
      scf.yield %cn : i64
    } else {
      scf.yield %c0 : i64
    }
    %cap0a = arith.addi %pn, %lcnt : i64
    %cap0 = arith.addi %cap0a, %c2 : i64
    %cb0 = arith.muli %cap0, %c8 : i64
    %mk0 = llvm.call @alloc(%cb0) : (i64) -> !llvm.ptr
    %mh0 = llvm.call @alloc(%cb0) : (i64) -> !llvm.ptr
    %li0 = arith.muli %lcnt, %isz : i64
    %li = arith.maxui %li0, %isz : i64
    %litems = llvm.call @alloc(%li) : (i64) -> !llvm.ptr
    %a1 = llvm.icmp "ne" %arena, %null : !llvm.ptr
    %a2 = llvm.icmp "ne" %mk0, %null : !llvm.ptr
    %a3 = llvm.icmp "ne" %mh0, %null : !llvm.ptr
    %a4 = llvm.icmp "ne" %litems, %null : !llvm.ptr
    %a12 = arith.andi %a1, %a2 : i1
    %a34 = arith.andi %a3, %a4 : i1
    %aok = arith.andi %a12, %a34 : i1
    // (nodes at level 0 | -errno)
    %l0 = scf.if %aok -> (i64) {
      %lr:2 = scf.if %hasleaf -> (i64, i64) {
        %lp = llvm.getelementptr %ph[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %leaf = llvm.load %lp : !llvm.ptr -> !llvm.ptr
        %limg = layout.load %leaf, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %ip = llvm.getelementptr %pi[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pos = llvm.load %ip : !llvm.ptr -> i64
        scf.for %i = %c0 to %lcnt step %c1 : i64 {
          %ko = arith.muli %i, %c24 : i64
          %kp = llvm.getelementptr %arena[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %l = func.call @bpt_key(%limg, %i, %kp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %it = func.call @bpt_item_at(%litems, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %kp, %it, @bpt_item::@key : !llvm.ptr, !llvm.ptr
          %vp = func.call @bpt_pay(%limg, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %vp, %it, @bpt_item::@pay : !llvm.ptr, !llvm.ptr
        }
        %rn = arith.subi %lcnt, %pos : i64
        scf.yield %pos, %rn : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      %nl = func.call @bpt_bulk_part(%t, %litems, %lr#0, %c0, %c0, %c0, %mk0, %mh0, %c0, %lvh, %lvn, %nlv) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %lbad = arith.cmpi slt, %nl, %c0 : i64
      %z = scf.if %lbad -> (i64) {
        scf.yield %nl : i64
      } else {
        scf.for %i = %c0 to %pn step %c1 : i64 {
          %sp = llvm.getelementptr %pst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %s = llvm.load %sp : !llvm.ptr -> i64
          %ko = arith.muli %s, %c24 : i64
          %kp = llvm.getelementptr %pkeys[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ai = arith.addi %nl, %i : i64
          %kd = llvm.getelementptr %mk0[%ai] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %kp, %kd : !llvm.ptr, !llvm.ptr
          %hq = llvm.getelementptr %phs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %h = llvm.load %hq : !llvm.ptr -> !llvm.ptr
          %hd = llvm.getelementptr %mh0[%ai] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %h, %hd : !llvm.ptr, !llvm.ptr
        }
        %at = arith.addi %nl, %pn : i64
        %ro = arith.muli %lr#0, %isz : i64
        %ritems = llvm.getelementptr %litems[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nr = func.call @bpt_bulk_part(%t, %ritems, %lr#1, %c0, %c0, %c0, %mk0, %mh0, %at, %lvh, %lvn, %nlv) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %rbad = arith.cmpi slt, %nr, %c0 : i64
        %tot = arith.addi %at, %nr : i64
        %v = arith.select %rbad, %nr, %tot : i64
        scf.yield %v : i64
      }
      scf.yield %z : i64
    } else {
      scf.yield %enomem : i64
    }
    llvm.call @free(%litems) : (!llvm.ptr) -> ()
    // Levels above: (level, its new nodes' keys and handles, count, error).
    %up:5 = scf.while (%lv = %c1, %mk = %mk0, %mh = %mh0, %c = %l0, %e = %c0) : (i64, !llvm.ptr, !llvm.ptr, i64, i64) -> (i64, !llvm.ptr, !llvm.ptr, i64, i64) {
      %cbad = arith.cmpi slt, %c, %c0 : i64
      %ebad = arith.cmpi ne, %e, %c0 : i64
      %stop0 = arith.ori %cbad, %ebad : i1
      // Done when the level below is at or above the old root's and holds
      // a single node.
      %lvb = arith.subi %lv, %c1 : i64
      %top = arith.cmpi sge, %lvb, %dl : i64
      %one = arith.cmpi eq, %c, %c1 : i64
      %done = arith.andi %top, %one : i1
      %stop = arith.ori %stop0, %done : i1
      %t1 = arith.constant true
      %go = arith.xori %stop, %t1 : i1
      scf.condition(%go) %lv, %mk, %mh, %c, %e : i64, !llvm.ptr, !llvm.ptr, i64, i64
    } do {
    ^bb0(%lv2: i64, %mk2: !llvm.ptr, %mh2: !llvm.ptr, %c2v: i64, %e2: i64):
      %high = arith.cmpi uge, %lv2, %hmax : i64
      %step:4 = scf.if %high -> (!llvm.ptr, !llvm.ptr, i64, i64) {
        scf.yield %mk2, %mh2, %c2v, %enospc : !llvm.ptr, !llvm.ptr, i64, i64
      } else {
        %hasp = arith.cmpi slt, %lv2, %depth : i64
        %dp0 = arith.subi %dl, %lv2 : i64
        %dp = arith.select %hasp, %dp0, %c0 : i64
        %php = llvm.getelementptr %ph[%dp] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %ph0 = llvm.load %php : !llvm.ptr -> !llvm.ptr
        %pih = llvm.getelementptr %pi[%dp] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %g0 = llvm.load %pih : !llvm.ptr -> i64
        %g = arith.select %hasp, %g0, %c0 : i64
        %pc = scf.if %hasp -> (i64) {
          %pimg = layout.load %ph0, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
          %x = func.call @bpt_cnt(%pimg) : (!llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %g1 = arith.addi %g, %c1 : i64
        %nr0 = arith.subi %pc, %g1 : i64
        %nr = arith.select %hasp, %nr0, %c0 : i64
        %m0 = arith.addi %g, %c2v : i64
        %m = arith.addi %m0, %nr : i64
        %ib = arith.muli %m, %isz : i64
        %items = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
        %mb = arith.muli %m, %c8 : i64
        %nmk = llvm.call @alloc(%mb) : (i64) -> !llvm.ptr
        %nmh = llvm.call @alloc(%mb) : (i64) -> !llvm.ptr
        %b1 = llvm.icmp "ne" %items, %null : !llvm.ptr
        %b2 = llvm.icmp "ne" %nmk, %null : !llvm.ptr
        %b3 = llvm.icmp "ne" %nmh, %null : !llvm.ptr
        %b12 = arith.andi %b1, %b2 : i1
        %bok = arith.andi %b12, %b3 : i1
        %res:4 = scf.if %bok -> (!llvm.ptr, !llvm.ptr, i64, i64) {
          %ao0 = arith.muli %lv2, %fmax : i64
          %ao = arith.muli %ao0, %c24 : i64
          %ar = llvm.getelementptr %arena[%ao] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          scf.if %hasp {
            func.call @bpt_bulk_old(%ph0, %c0, %g, %ar, %items, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
            %rat = arith.addi %g, %c2v : i64
            func.call @bpt_bulk_old(%ph0, %g1, %pc, %ar, %items, %rat) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> ()
          }
          scf.for %i = %c0 to %c2v step %c1 : i64 {
            %kq = llvm.getelementptr %mk2[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %k = llvm.load %kq : !llvm.ptr -> !llvm.ptr
            %hq = llvm.getelementptr %mh2[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %h = llvm.load %hq : !llvm.ptr -> !llvm.ptr
            %d = arith.addi %g, %i : i64
            %it = func.call @bpt_item_at(%items, %d) : (!llvm.ptr, i64) -> !llvm.ptr
            layout.store %k, %it, @bpt_item::@key : !llvm.ptr, !llvm.ptr
            layout.store %h, %it, @bpt_item::@pay : !llvm.ptr, !llvm.ptr
          }
          %xhi = arith.addi %g, %c2v : i64
          %r = func.call @bpt_bulk_part(%t, %items, %m, %lv2, %g, %xhi, %nmk, %nmh, %c0, %lvh, %lvn, %nlv) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          llvm.call @free(%items) : (!llvm.ptr) -> ()
          llvm.call @free(%mk2) : (!llvm.ptr) -> ()
          llvm.call @free(%mh2) : (!llvm.ptr) -> ()
          %rbad = arith.cmpi slt, %r, %c0 : i64
          %re = arith.select %rbad, %r, %c0 : i64
          %rc = arith.select %rbad, %c0, %r : i64
          scf.yield %nmk, %nmh, %rc, %re : !llvm.ptr, !llvm.ptr, i64, i64
        } else {
          llvm.call @free(%items) : (!llvm.ptr) -> ()
          llvm.call @free(%nmk) : (!llvm.ptr) -> ()
          llvm.call @free(%nmh) : (!llvm.ptr) -> ()
          scf.yield %mk2, %mh2, %c2v, %enomem : !llvm.ptr, !llvm.ptr, i64, i64
        }
        scf.yield %res#0, %res#1, %res#2, %res#3 : !llvm.ptr, !llvm.ptr, i64, i64
      }
      %lv3 = arith.addi %lv2, %c1 : i64
      scf.yield %lv3, %step#0, %step#1, %step#2, %step#3 : i64, !llvm.ptr, !llvm.ptr, i64, i64
    }
    %cneg = arith.cmpi slt, %up#3, %c0 : i64
    %err = arith.select %cneg, %up#3, %up#4 : i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %k = llvm.load %nlv : !llvm.ptr -> i64
    scf.if %ok {
      // Commit: count the new nodes, drop the old path, install the root.
      %built = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %pn) -> (i64) : i64 {
        %np = llvm.getelementptr %lvn[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %np : !llvm.ptr -> i64
        %acc2 = arith.addi %acc, %x : i64
        scf.yield %acc2 : i64
      }
      func.call @bpt_count_nodes(%t, %built) : (!llvm.ptr, i64) -> ()
      func.call @bpt_charge(%t, %built) : (!llvm.ptr, i64) -> ()
      scf.for %d = %c0 to %depth step %c1 : i64 {
        %hp = llvm.getelementptr %ph[%d] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        func.call @bpt_drop(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %nroot = llvm.load %up#2 : !llvm.ptr -> !llvm.ptr
      layout.store %nroot, %t, @bpt_tree::@root : !llvm.ptr, !llvm.ptr
      scf.for %i = %c0 to %k step %c1 : i64 {
        %hp = llvm.getelementptr %lvh[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %hs = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%hs) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%phs) : (!llvm.ptr) -> ()
      llvm.call @free(%pkeys) : (!llvm.ptr) -> ()
      llvm.call @free(%pst) : (!llvm.ptr) -> ()
      llvm.call @free(%pre) : (!llvm.ptr) -> ()
    } else {
      scf.for %i = %c0 to %k step %c1 : i64 {
        %hp = llvm.getelementptr %lvh[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %hs = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %np = llvm.getelementptr %lvn[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %x = llvm.load %np : !llvm.ptr -> i64
        func.call @bpt_bulk_drop(%hs, %x) : (!llvm.ptr, i64) -> ()
      }
      func.call @bpt_bulk_free(%pre) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%up#1) : (!llvm.ptr) -> ()
    llvm.call @free(%up#2) : (!llvm.ptr) -> ()
    llvm.call @free(%arena) : (!llvm.ptr) -> ()
    %res = arith.select %ok, %n, %err : i64
    return %res : i64
  }

  // The sorted batch edit (see the header at bpt_put_batch).
  func.func private @bpt_batch_edit(%t: !llvm.ptr, %recs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %c4096 = arith.constant 4096 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %false = arith.constant false
    %true = arith.constant true
    %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
    %stride = arith.addi %vs, %c24 : i64
    %ph = llvm.alloca %c32 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pi = llvm.alloca %c32 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %eb = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %jb = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %bb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %k1 = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %k2 = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %sorted = func.call @bpt_sorted(%recs, %n, %stride) : (!llvm.ptr, i64, i64) -> i1
    %res = scf.if %sorted -> (i64) {
      %scr = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %noscr = llvm.icmp "eq" %scr, %null : !llvm.ptr
      %rs = scf.if %noscr -> (i64) {
        scf.yield %enomem : i64
      } else {
        %out:3 = scf.while (%i = %c0, %ins = %c0, %err = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
          %more = arith.cmpi ult, %i, %n : i64
          %ok = arith.cmpi eq, %err, %c0 : i64
          %go = arith.andi %more, %ok : i1
          scf.condition(%go) %i, %ins, %err : i64, i64, i64
        } do {
        ^bb0(%i2: i64, %ins2: i64, %e2: i64):
          %o = arith.muli %i2, %stride : i64
          %rp = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %k0 = llvm.load %rp : !llvm.ptr -> i64
          %kp1 = llvm.getelementptr %rp[1] : (!llvm.ptr) -> !llvm.ptr, i64
          %kk1 = llvm.load %kp1 : !llvm.ptr -> i64
          %kp2 = llvm.getelementptr %rp[2] : (!llvm.ptr) -> !llvm.ptr, i64
          %kk2 = llvm.load %kp2 : !llvm.ptr -> i64
          %vp = llvm.getelementptr %rp[24] : (!llvm.ptr) -> !llvm.ptr, i8
          func.call @bpt_wenc(%eb, %k0, %kk1, %kk2) : (!llvm.ptr, i64, i64, i64) -> ()
          %r = func.call @bpt_put_one(%t, %eb, %c24, %vp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %rbad = arith.cmpi slt, %r, %c0 : i64
          %step:3 = scf.if %rbad -> (i64, i64, i64) {
            scf.yield %i2, %ins2, %r : i64, i64, i64
          } else {
            %new = arith.cmpi eq, %r, %c0 : i64
            %nw = arith.extui %new : i1 to i64
            %ins3 = arith.addi %ins2, %nw : i64
            %i3 = arith.addi %i2, %c1 : i64
            %depth = func.call @bpt_path(%t, %eb, %c24, %ph, %pi) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
            %dbad = arith.cmpi slt, %depth, %c0 : i64
            %g:3 = scf.if %dbad -> (i64, i64, i64) {
              scf.yield %i3, %ins3, %depth : i64, i64, i64
            } else {
              %dl = arith.subi %depth, %c1 : i64
              %lp = llvm.getelementptr %ph[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %leaf = llvm.load %lp : !llvm.ptr -> !llvm.ptr
              %limg = layout.load %leaf, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
              // The leaf's exclusive upper bound (length -1: none).
              %bl = func.call @bpt_bound(%ph, %pi, %dl, %bb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
              %nob = arith.cmpi slt, %bl, %c0 : i64
              // Fill the dirty leaf with the following records.
              %f:3 = scf.while (%j = %i3, %ic = %ins3, %stop = %false) : (i64, i64, i1) -> (i64, i64, i1) {
                %jin = arith.cmpi ult, %j, %n : i64
                %ns = arith.xori %stop, %true : i1
                %go = arith.andi %jin, %ns : i1
                scf.condition(%go) %j, %ic, %stop : i64, i64, i1
              } do {
              ^bb0(%j2: i64, %ic2: i64, %s2: i1):
                %oj = arith.muli %j2, %stride : i64
                %jp = llvm.getelementptr %recs[%oj] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %j0 = llvm.load %jp : !llvm.ptr -> i64
                %jq1 = llvm.getelementptr %jp[1] : (!llvm.ptr) -> !llvm.ptr, i64
                %jk1 = llvm.load %jq1 : !llvm.ptr -> i64
                %jq2 = llvm.getelementptr %jp[2] : (!llvm.ptr) -> !llvm.ptr, i64
                %jk2 = llvm.load %jq2 : !llvm.ptr -> i64
                %jv = llvm.getelementptr %jp[24] : (!llvm.ptr) -> !llvm.ptr, i8
                func.call @bpt_wenc(%jb, %j0, %jk1, %jk2) : (!llvm.ptr, i64, i64, i64) -> ()
                %inleaf = scf.if %nob -> (i1) {
                  scf.yield %true : i1
                } else {
                  %c = func.call @bpt_bcmp(%bb, %bl, %jb, %c24) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
                  %gt = arith.cmpi sgt, %c, %c0 : i64
                  scf.yield %gt : i1
                }
                %st:3 = scf.if %inleaf -> (i64, i64, i1) {
                  %cnt = func.call @bpt_cnt(%limg) : (!llvm.ptr) -> i64
                  %pos = func.call @bpt_bsearch(%limg, %c0, %cnt, %jb, %c24, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
                  %hit = func.call @bpt_at(%limg, %cnt, %pos, %jb, %c24) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
                  %jn = arith.addi %j2, %c1 : i64
                  %x:3 = scf.if %hit -> (i64, i64, i1) {
                    %ep = func.call @bpt_pay(%limg, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
                    %m = llvm.call @memcpy(%ep, %jv, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                    scf.yield %jn, %ic2, %false : i64, i64, i1
                  } else {
                    %sz:2 = func.call @bpt_measure(%t, %limg, %c0, %pos, %pos, %cnt, %jb, %c24, %k1, %k2) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
                    %room = arith.cmpi ule, %sz#0, %c4096 : i64
                    %y:3 = scf.if %room -> (i64, i64, i1) {
                      func.call @bpt_splice(%t, %leaf, %pos, %pos, %jb, %c24, %jv, %null, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
                      %ic3 = arith.addi %ic2, %c1 : i64
                      scf.yield %jn, %ic3, %false : i64, i64, i1
                    } else {
                      scf.yield %j2, %ic2, %true : i64, i64, i1
                    }
                    scf.yield %y#0, %y#1, %y#2 : i64, i64, i1
                  }
                  scf.yield %x#0, %x#1, %x#2 : i64, i64, i1
                } else {
                  scf.yield %j2, %ic2, %true : i64, i64, i1
                }
                scf.yield %st#0, %st#1, %st#2 : i64, i64, i1
              }
              scf.yield %f#0, %f#1, %c0 : i64, i64, i64
            }
            scf.yield %g#0, %g#1, %g#2 : i64, i64, i64
          }
          scf.yield %step#0, %step#1, %step#2 : i64, i64, i64
        }
        llvm.call @free(%scr) : (!llvm.ptr) -> ()
        func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
        %bad = arith.cmpi slt, %out#2, %c0 : i64
        %rr = arith.select %bad, %out#2, %out#1 : i64
        scf.yield %rr : i64
      }
      scf.yield %rs : i64
    } else {
      scf.yield %einval : i64
    }
    return %res : i64
  }

  // A bulk load of the n sorted records when their keys first..last
  // (24 bytes each) fall into one gap of the tree: pre's leaves, or (pre
  // null) leaves prepared here once the gap is confirmed.  Consumes pre.
  // (result, handled): not handled when the keys do not fall into one gap
  // or no leaves could be prepared (not sorted, out of memory); the caller
  // then runs the batch edit.
  func.func private @bpt_bulk_try(%t: !llvm.ptr, %recs: !llvm.ptr, %n: i64, %pre: !llvm.ptr, %first: !llvm.ptr, %last: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %ph = llvm.alloca %c32 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pi = llvm.alloca %c32 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %gp:2 = func.call @bpt_gap(%t, %first, %last, %ph, %pi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i1)
    %gbad = arith.cmpi slt, %gp#0, %c0 : i64
    %r:2 = scf.if %gp#1 -> (i64, i1) {
      %given = llvm.icmp "ne" %pre, %null : !llvm.ptr
      %p = scf.if %given -> (!llvm.ptr) {
        scf.yield %pre : !llvm.ptr
      } else {
        %q = func.call @bpt_bulk_prep(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %q : !llvm.ptr
      }
      %got = llvm.icmp "ne" %p, %null : !llvm.ptr
      %x:2 = scf.if %got -> (i64, i1) {
        %l = func.call @bpt_bulk_link(%t, %p, %ph, %pi, %gp#0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %l, %true : i64, i1
      } else {
        scf.yield %c0, %false : i64, i1
      }
      scf.yield %x#0, %x#1 : i64, i1
    } else {
      func.call @bpt_bulk_free(%pre) : (!llvm.ptr) -> ()
      scf.yield %gp#0, %gbad : i64, i1
    }
    scf.if %r#1 {
      func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
    }
    return %r#0, %r#1 : i64, i1
  }

  // Sorted batch put (see the header): from @bpt_tree::@bulk_min records
  // a bulk load when the batch falls into one gap, else the batch edit.
  func.func @bpt_put_batch(%t: !llvm.ptr, %recs: !llvm.ptr, %n: i64) -> i64 {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %bmin = layout.load %t, @bpt_tree::@bulk_min : !llvm.ptr -> i64
    %big0 = arith.cmpi uge, %n, %bmin : i64
    %some = arith.cmpi ugt, %n, %c0 : i64
    %big = arith.andi %big0, %some : i1
    %bulk:2 = scf.if %big -> (i64, i1) {
      %fk = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %lk = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
      %stride = arith.addi %vs, %c24 : i64
      %f0 = llvm.load %recs : !llvm.ptr -> i64
      %fp1 = llvm.getelementptr %recs[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %f1 = llvm.load %fp1 : !llvm.ptr -> i64
      %fp2 = llvm.getelementptr %recs[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %f2 = llvm.load %fp2 : !llvm.ptr -> i64
      func.call @bpt_wenc(%fk, %f0, %f1, %f2) : (!llvm.ptr, i64, i64, i64) -> ()
      %nl = arith.subi %n, %c1 : i64
      %lo = arith.muli %nl, %stride : i64
      %lr = llvm.getelementptr %recs[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %l0 = llvm.load %lr : !llvm.ptr -> i64
      %lp1 = llvm.getelementptr %lr[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %l1 = llvm.load %lp1 : !llvm.ptr -> i64
      %lp2 = llvm.getelementptr %lr[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %l2 = llvm.load %lp2 : !llvm.ptr -> i64
      func.call @bpt_wenc(%lk, %l0, %l1, %l2) : (!llvm.ptr, i64, i64, i64) -> ()
      %x:2 = func.call @bpt_bulk_try(%t, %recs, %n, %null, %fk, %lk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i1)
      scf.yield %x#0, %x#1 : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %r = scf.if %bulk#1 -> (i64) {
      scf.yield %bulk#0 : i64
    } else {
      %e = func.call @bpt_batch_edit(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // bpt_put_batch with leaves prepared before the caller took the tree's
  // lock (bpt_bulk_prep; null: none, the batch edit).  Consumes pre.
  func.func @bpt_bulk_put(%t: !llvm.ptr, %recs: !llvm.ptr, %n: i64, %pre: !llvm.ptr) -> i64 {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %pre, %null : !llvm.ptr
    %bulk:2 = scf.if %has -> (i64, i1) {
      %pkeys = layout.load %pre, @bpt_bulk::@keys : !llvm.ptr -> !llvm.ptr
      %pn = layout.load %pre, @bpt_bulk::@n : !llvm.ptr -> i64
      %pl = arith.subi %pn, %c1 : i64
      %lo = arith.muli %pl, %c24 : i64
      %plast = llvm.getelementptr %pkeys[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x:2 = func.call @bpt_bulk_try(%t, %recs, %n, %pre, %pkeys, %plast) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i1)
      scf.yield %x#0, %x#1 : i64, i1
    } else {
      scf.yield %c0, %false : i64, i1
    }
    %r = scf.if %bulk#1 -> (i64) {
      scf.yield %bulk#0 : i64
    } else {
      %e = func.call @bpt_batch_edit(%t, %recs, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // Faults in, for every path parent whose path child is child 0, its
  // child 1: when child 0 empties, child 1's key 0 becomes the parent's.
  // 0 | -errno.
  func.func private @bpt_del_prefault(%t: !llvm.ptr, %ph: !llvm.ptr, %pi: !llvm.ptr, %dl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r = scf.for %d = %c0 to %dl step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %e, %c0 : i64
      %slot = llvm.getelementptr %ph[%d] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %h = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %islot = llvm.getelementptr %pi[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %ci = llvm.load %islot : !llvm.ptr -> i64
      %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
      %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
      %first = arith.cmpi eq, %ci, %c0 : i64
      %two = arith.cmpi uge, %n, %c2 : i64
      %need0 = arith.andi %first, %two : i1
      %need = arith.andi %need0, %ok : i1
      %e2 = scf.if %need -> (i64) {
        %f = func.call @bpt_fault_kid(%t, %h, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e2 : i64
    }
    return %r : i64
  }

  // Delete of a valid key: 1 removed | 0 absent | -errno.
  func.func private @bpt_del_one(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %ph = llvm.alloca %c32 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %pi = llvm.alloca %c32 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %root, %null : !llvm.ptr
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      %depth = func.call @bpt_path(%t, %key, %kl, %ph, %pi) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %pbad = arith.cmpi slt, %depth, %c0 : i64
      %rp = scf.if %pbad -> (i64) {
        scf.yield %depth : i64
      } else {
        %dl = arith.subi %depth, %c1 : i64
        %lp = llvm.getelementptr %ph[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %leaf = llvm.load %lp : !llvm.ptr -> !llvm.ptr
        %limg = layout.load %leaf, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %ip = llvm.getelementptr %pi[%dl] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pos = llvm.load %ip : !llvm.ptr -> i64
        %n = func.call @bpt_cnt(%limg) : (!llvm.ptr) -> i64
        %found0 = func.call @bpt_at(%limg, %n, %pos, %key, %kl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i1
        %pf = scf.if %found0 -> (i64) {
          %x = func.call @bpt_del_prefault(%t, %ph, %pi, %dl) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %pfbad = arith.cmpi ne, %pf, %c0 : i64
        %r = scf.if %pfbad -> (i64) {
          scf.yield %pf : i64
        } else {
          %r0 = scf.if %found0 -> (i64) {
            %scr = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
            %noscr = llvm.icmp "eq" %scr, %null : !llvm.ptr
            %r1 = scf.if %noscr -> (i64) {
              scf.yield %enomem : i64
            } else {
              func.call @bpt_cow_path(%t, %ph, %depth) : (!llvm.ptr, !llvm.ptr, i64) -> ()
              %pos1 = arith.addi %pos, %c1 : i64
              func.call @bpt_splice(%t, %leaf, %pos, %pos1, %null, %c0, %null, %null, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
              // Upward: an emptied node leaves its parent; a changed minimum
              // (entry 0 gone) refreshes the parent's key 0 while the path
              // went through child 0.
              %chg0 = arith.cmpi eq, %pos, %c0 : i64
              %up:2 = scf.while (%d = %dl, %chg = %chg0) : (i64, i1) -> (i64, i1) {
                %above = arith.cmpi ugt, %d, %c0 : i64
                %go = scf.if %above -> (i1) {
                  %hp = llvm.getelementptr %ph[%d] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                  %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
                  %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
                  %cn = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
                  %emp = arith.cmpi eq, %cn, %c0 : i64
                  %g = arith.ori %emp, %chg : i1
                  scf.yield %g : i1
                } else {
                  scf.yield %false : i1
                }
                scf.condition(%go) %d, %chg : i64, i1
              } do {
              ^bb0(%d2: i64, %chg2: i1):
                %hp2 = llvm.getelementptr %ph[%d2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                %h2 = llvm.load %hp2 : !llvm.ptr -> !llvm.ptr
                %img2 = layout.load %h2, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
                %n2 = func.call @bpt_cnt(%img2) : (!llvm.ptr) -> i64
                %dp = arith.subi %d2, %c1 : i64
                %pp = llvm.getelementptr %ph[%dp] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                %par = llvm.load %pp : !llvm.ptr -> !llvm.ptr
                %pimg = layout.load %par, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
                %cp = llvm.getelementptr %pi[%dp] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                %ci = llvm.load %cp : !llvm.ptr -> i64
                %first = arith.cmpi eq, %ci, %c0 : i64
                %emp2 = arith.cmpi eq, %n2, %c0 : i64
                scf.if %emp2 {
                  %pn = func.call @bpt_cnt(%pimg) : (!llvm.ptr) -> i64
                  %two = arith.cmpi uge, %pn, %c2 : i64
                  %repl = arith.andi %first, %two : i1
                  scf.if %repl {
                    // Child 1 becomes child 0: its key 0 the parent's.
                    %pk = layout.load %par, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
                    %nkp = llvm.getelementptr %pk[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
                    %nk = llvm.load %nkp : !llvm.ptr -> !llvm.ptr
                    %nkimg = layout.load %nk, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
                    %l = func.call @bpt_key(%nkimg, %c0, %kb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
                    func.call @bpt_drop(%t, %h2) : (!llvm.ptr, !llvm.ptr) -> ()
                    func.call @bpt_splice(%t, %par, %c0, %c2, %kb, %l, %null, %nk, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
                  } else {
                    func.call @bpt_drop(%t, %h2) : (!llvm.ptr, !llvm.ptr) -> ()
                    %ci1 = arith.addi %ci, %c1 : i64
                    func.call @bpt_splice(%t, %par, %ci, %ci1, %null, %c0, %null, %null, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
                  }
                } else {
                  scf.if %first {
                    %l = func.call @bpt_key(%img2, %c0, %kb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
                    func.call @bpt_set_key0(%t, %par, %kb, %l, %scr) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
                  }
                }
                scf.yield %dp, %first : i64, i1
              }
              %rt = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
              %rimg = layout.load %rt, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
              %rn = func.call @bpt_cnt(%rimg) : (!llvm.ptr) -> i64
              %rempty = arith.cmpi eq, %rn, %c0 : i64
              scf.if %rempty {
                func.call @bpt_drop(%t, %rt) : (!llvm.ptr, !llvm.ptr) -> ()
                layout.store %null, %t, @bpt_tree::@root : !llvm.ptr, !llvm.ptr
              } else {
                // An internal root with one child collapses into it.  The
                // child is faulted in to look at; when that fails the
                // collapse stops there (an internal root with one child is a
                // valid tree and the next walk of it meets the error).
                %top = scf.while (%c = %rt) : (!llvm.ptr) -> !llvm.ptr {
                  %cf = func.call @bpt_fault(%t, %c) : (!llvm.ptr, !llvm.ptr) -> i64
                  %cok = arith.cmpi eq, %cf, %c0 : i64
                  %go2 = scf.if %cok -> (i1) {
                    %cimg = layout.load %c, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
                    %cl = func.call @bpt_lvl(%cimg) : (!llvm.ptr) -> i64
                    %cn2 = func.call @bpt_cnt(%cimg) : (!llvm.ptr) -> i64
                    %cin = arith.cmpi ne, %cl, %c0 : i64
                    %single = arith.cmpi eq, %cn2, %c1 : i64
                    %g2 = arith.andi %cin, %single : i1
                    scf.yield %g2 : i1
                  } else {
                    scf.yield %false : i1
                  }
                  scf.condition(%go2) %c : !llvm.ptr
                } do {
                ^bb0(%c2h: !llvm.ptr):
                  %ck = layout.load %c2h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
                  %only = llvm.load %ck : !llvm.ptr -> !llvm.ptr
                  func.call @bpt_drop(%t, %c2h) : (!llvm.ptr, !llvm.ptr) -> ()
                  layout.store %only, %t, @bpt_tree::@root : !llvm.ptr, !llvm.ptr
                  scf.yield %only : !llvm.ptr
                }
              }
              llvm.call @free(%scr) : (!llvm.ptr) -> ()
              scf.yield %c1 : i64
            }
            scf.yield %r1 : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %r0 : i64
        }
        scf.yield %r : i64
      }
      func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
      scf.yield %rp : i64
    }
    return %res : i64
  }

  func.func @bpt_vdel(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64) -> i64 {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %einval = arith.constant -22 : i64
    %ok = func.call @bpt_klen_ok(%kl) : (i64) -> i1
    %r = scf.if %ok -> (i64) {
      %d = func.call @bpt_del_one(%t, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %d : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @bpt_del(%t: !llvm.ptr, %k0: i64, %k1: i64, %k2: i64) -> i64 {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %kb = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @bpt_wenc(%kb, %k0, %k1, %k2) : (!llvm.ptr, i64, i64, i64) -> ()
    %r = func.call @bpt_del_one(%t, %kb, %c24) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // ---- scans -------------------------------------------------------------

  // True when entry i of img lies above the bound (hi, hil); never for a
  // null bound.
  func.func private @bpt_past(%img: !llvm.ptr, %i: i64, %hi: !llvm.ptr, %hil: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %hi, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %c = func.call @bpt_kcmp(%img, %i, %hi, %hil) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %gt = arith.cmpi sgt, %c, %c0 : i64
      scf.yield %gt : i1
    } else {
      %false = arith.constant false
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Calls cb for the entries of a leaf image with lo <= key <= hi, the key
  // copied to kb and the value to vb; stops at the first nonzero cb result
  // and returns it.
  func.func private @bpt_leaf_scan(%t: !llvm.ptr, %img: !llvm.ptr, %lo: !llvm.ptr, %lol: i64, %hi: !llvm.ptr, %hil: i64, %cb: !llvm.ptr, %cbctx: !llvm.ptr, %kb: !llvm.ptr, %vb: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
    %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
    %start = func.call @bpt_bsearch(%img, %c0, %n, %lo, %lol, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %o:2 = scf.while (%i = %start, %r = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      %zero = arith.cmpi eq, %r, %c0 : i64
      %m = arith.andi %more, %zero : i1
      %go = scf.if %m -> (i1) {
        %past = func.call @bpt_past(%img, %i, %hi, %hil) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
        %in = arith.xori %past, %true : i1
        scf.yield %in : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%go) %i, %r : i64, i64
    } do {
    ^bb0(%i2: i64, %r2: i64):
      %kl = func.call @bpt_key(%img, %i2, %kb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %vp = func.call @bpt_pay(%img, %i2) : (!llvm.ptr, i64) -> !llvm.ptr
      %mv = llvm.call @memcpy(%vb, %vp, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %rr = llvm.call %cb(%cbctx, %kb, %kl, %vb) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3, %rr : i64, i64
    }
    return %o#1 : i64
  }

  // Scans the subtree of the resident node h.  Children faulted in only
  // for this scan are unloaded again after it passes them.
  func.func private @bpt_scan_rec(%t: !llvm.ptr, %h: !llvm.ptr, %lo: !llvm.ptr, %lol: i64, %hi: !llvm.ptr, %hil: i64, %cb: !llvm.ptr, %cbctx: !llvm.ptr, %kb: !llvm.ptr, %vb: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
    %leaf = arith.cmpi eq, %lvl, %c0 : i64
    %res = scf.if %leaf -> (i64) {
      %r = func.call @bpt_leaf_scan(%t, %img, %lo, %lol, %hi, %hil, %cb, %cbctx, %kb, %vb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
      %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
      %start = func.call @bpt_route(%img, %lo, %lol) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %o:2 = scf.while (%i = %start, %e = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %i, %n : i64
        %zero = arith.cmpi eq, %e, %c0 : i64
        %m = arith.andi %more, %zero : i1
        %go = scf.if %m -> (i1) {
          %past = func.call @bpt_past(%img, %i, %hi, %hil) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
          %in = arith.xori %past, %true : i1
          scf.yield %in : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%go) %i, %e : i64, i64
      } do {
      ^bb0(%i2: i64, %e2: i64):
        %kp = llvm.getelementptr %kids[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %kid = llvm.load %kp : !llvm.ptr -> !llvm.ptr
        %kimg = layout.load %kid, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %was = llvm.icmp "ne" %kimg, %null : !llvm.ptr
        %f = func.call @bpt_fault(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> i64
        %fok = arith.cmpi eq, %f, %c0 : i64
        %rr = scf.if %fok -> (i64) {
          scf.if %was {
            func.call @bpt_lru_use(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          %x = func.call @bpt_scan_rec(%t, %kid, %lo, %lol, %hi, %hil, %cb, %cbctx, %kb, %vb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          func.call @bpt_walk_done(%t, %kid, %was) : (!llvm.ptr, !llvm.ptr, i1) -> ()
          scf.yield %x : i64
        } else {
          scf.yield %f : i64
        }
        %i3 = arith.addi %i2, %c1 : i64
        scf.yield %i3, %rr : i64, i64
      }
      scf.yield %o#1 : i64
    }
    return %res : i64
  }

  // In-order scan of lo <= key <= hi (hi null: unbounded) with byte-key
  // callbacks cb(cbctx, keyptr, klen, valptr).
  func.func private @bpt_scan_any(%t: !llvm.ptr, %lo: !llvm.ptr, %lol: i64, %hi: !llvm.ptr, %hil: i64, %cb: !llvm.ptr, %cbctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %vb = llvm.alloca %c8 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %root, %null : !llvm.ptr
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      %rimg = layout.load %root, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
      %was = llvm.icmp "ne" %rimg, %null : !llvm.ptr
      %f = func.call @bpt_fault(%t, %root) : (!llvm.ptr, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r = scf.if %fok -> (i64) {
        scf.if %was {
          func.call @bpt_lru_use(%t, %root) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %x = func.call @bpt_scan_rec(%t, %root, %lo, %lol, %hi, %hil, %cb, %cbctx, %kb, %vb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        func.call @bpt_walk_done(%t, %root, %was) : (!llvm.ptr, !llvm.ptr, i1) -> ()
        scf.yield %x : i64
      } else {
        scf.yield %f : i64
      }
      func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @bpt_vscan(%t: !llvm.ptr, %lo: !llvm.ptr, %lol: i64, %hi: !llvm.ptr, %hil: i64, %cb: !llvm.ptr, %cbctx: !llvm.ptr) -> i64 {
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @BPT_KEY_MAX
    %okl = arith.cmpi ule, %lol, %max : i64
    %nohi = llvm.icmp "eq" %hi, %null : !llvm.ptr
    %okh0 = arith.cmpi ule, %hil, %max : i64
    %okh = arith.ori %nohi, %okh0 : i1
    %ok = arith.andi %okl, %okh : i1
    %r = scf.if %ok -> (i64) {
      %x = func.call @bpt_scan_any(%t, %lo, %lol, %hi, %hil, %cb, %cbctx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Byte-key scan callback of the word API: the key decoded into the
  // context's words, then the caller's cb(cx, words, valptr).
  func.func private @bpt_wscan_cb(%wc: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %vp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %kw = layout.addr %wc, @bpt_wscan_ctx::@k[%c0] : !llvm.ptr
    func.call @bpt_wdec(%kp, %kw) : (!llvm.ptr, !llvm.ptr) -> ()
    %cb = layout.load %wc, @bpt_wscan_ctx::@cb : !llvm.ptr -> !llvm.ptr
    %cx = layout.load %wc, @bpt_wscan_ctx::@cx : !llvm.ptr -> !llvm.ptr
    %r = llvm.call %cb(%cx, %kw, %vp) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  func.func @bpt_scan(%t: !llvm.ptr, %lo0: i64, %lo1: i64, %lo2: i64, %hi0: i64, %hi1: i64, %hi2: i64, %cb: !llvm.ptr, %cbctx: !llvm.ptr) -> i64 {
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %lb = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hb = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %wsz = layout.size @bpt_wscan_ctx
    %wc = llvm.alloca %wsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @bpt_wenc(%lb, %lo0, %lo1, %lo2) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @bpt_wenc(%hb, %hi0, %hi1, %hi2) : (!llvm.ptr, i64, i64, i64) -> ()
    layout.store %cb, %wc, @bpt_wscan_ctx::@cb : !llvm.ptr, !llvm.ptr
    layout.store %cbctx, %wc, @bpt_wscan_ctx::@cx : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @bpt_wscan_cb
    %r = func.call @bpt_scan_any(%t, %lb, %c24, %hb, %c24, %fp, %wc) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // Scan callback of bpt_vfirst_ge (@bpt_fge_ctx): copies the first entry
  // out and stops.
  func.func private @bpt_fge_cb(%ctx: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %vp: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kout = layout.load %ctx, @bpt_fge_ctx::@kout : !llvm.ptr -> !llvm.ptr
    %klout = layout.load %ctx, @bpt_fge_ctx::@klout : !llvm.ptr -> !llvm.ptr
    %vout = layout.load %ctx, @bpt_fge_ctx::@vout : !llvm.ptr -> !llvm.ptr
    %vs = layout.load %ctx, @bpt_fge_ctx::@vsize : !llvm.ptr -> i64
    %hk = llvm.icmp "ne" %kout, %null : !llvm.ptr
    scf.if %hk {
      %m = llvm.call @memcpy(%kout, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %hl = llvm.icmp "ne" %klout, %null : !llvm.ptr
    scf.if %hl {
      llvm.store %kl, %klout : i64, !llvm.ptr
    }
    %hv = llvm.icmp "ne" %vout, %null : !llvm.ptr
    scf.if %hv {
      %m2 = llvm.call @memcpy(%vout, %vp, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %c1 : i64
  }

  func.func @bpt_vfirst_ge(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %kout: !llvm.ptr, %klout: !llvm.ptr, %vout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @BPT_KEY_MAX
    %csz = layout.size @bpt_fge_ctx
    %ctx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ok = arith.cmpi ule, %kl, %max : i64
    %r = scf.if %ok -> (i64) {
      layout.store %kout, %ctx, @bpt_fge_ctx::@kout : !llvm.ptr, !llvm.ptr
      layout.store %klout, %ctx, @bpt_fge_ctx::@klout : !llvm.ptr, !llvm.ptr
      layout.store %vout, %ctx, @bpt_fge_ctx::@vout : !llvm.ptr, !llvm.ptr
      %vs = layout.load %t, @bpt_tree::@vsize : !llvm.ptr -> i64
      layout.store %vs, %ctx, @bpt_fge_ctx::@vsize : i64, !llvm.ptr
      %fp = work.fn_addr @bpt_fge_cb
      %x = func.call @bpt_scan_any(%t, %key, %kl, %null, %c0, %fp, %ctx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @bpt_first_ge(%t: !llvm.ptr, %k0: i64, %k1: i64, %k2: i64, %kout: !llvm.ptr, %vout: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kb = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ob = llvm.alloca %c32 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @bpt_wenc(%kb, %k0, %k1, %k2) : (!llvm.ptr, i64, i64, i64) -> ()
    %r = func.call @bpt_vfirst_ge(%t, %kb, %c24, %ob, %null, %vout) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %found = arith.cmpi eq, %r, %c1 : i64
    %want = llvm.icmp "ne" %kout, %null : !llvm.ptr
    %copy = arith.andi %found, %want : i1
    scf.if %copy {
      func.call @bpt_wdec(%ob, %kout) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return %r : i64
  }

  // ---- flush ---------------------------------------------------------------

  // Dirty nodes in the subtree of h (dirty nodes are resident).
  func.func private @bpt_dirty_count(%h: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %a = layout.load %h, @bpt_node::@addr : !llvm.ptr -> i64
    %clean = arith.cmpi ne, %a, %c0 : i64
    %r = scf.if %clean -> (i64) {
      scf.yield %c0 : i64
    } else {
      %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
      %inner = llvm.icmp "ne" %kids, %null : !llvm.ptr
      %sub = scf.if %inner -> (i64) {
        %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
        %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %kp = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %kid = llvm.load %kp : !llvm.ptr -> !llvm.ptr
          %k = func.call @bpt_dirty_count(%kid) : (!llvm.ptr) -> i64
          %acc2 = arith.addi %acc, %k : i64
          scf.yield %acc2 : i64
        }
        scf.yield %s : i64
      } else {
        scf.yield %c0 : i64
      }
      %r1 = arith.addi %sub, %c1 : i64
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // Stores the dirty nodes of h's subtree into hs from index i in
  // post-order (children first); returns the next index.
  func.func private @bpt_dirty_list(%h: !llvm.ptr, %hs: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %a = layout.load %h, @bpt_node::@addr : !llvm.ptr -> i64
    %clean = arith.cmpi ne, %a, %c0 : i64
    %r = scf.if %clean -> (i64) {
      scf.yield %i : i64
    } else {
      %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
      %inner = llvm.icmp "ne" %kids, %null : !llvm.ptr
      %j = scf.if %inner -> (i64) {
        %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
        %s = scf.for %k = %c0 to %n step %c1 iter_args(%at = %i) -> (i64) : i64 {
          %kp = llvm.getelementptr %kids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %kid = llvm.load %kp : !llvm.ptr -> !llvm.ptr
          %at2 = func.call @bpt_dirty_list(%kid, %hs, %at) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %at2 : i64
        }
        scf.yield %s : i64
      } else {
        scf.yield %i : i64
      }
      %hp = llvm.getelementptr %hs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %h, %hp : !llvm.ptr, !llvm.ptr
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    return %r : i64
  }

  // Finalises the dirty node h at the address bpt_flush assigned it (its
  // @addr during the flush): child addresses (every child's address is
  // assigned already), gen, time and crc32c; then writes it.  Touches only
  // h's image, so the nodes of a flush are finalised concurrently.
  // 0 | -errno.
  func.func private @bpt_flush_node(%t: !llvm.ptr, %h: !llvm.ptr, %gen: i64, %time: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
    %inner = llvm.icmp "ne" %kids, %null : !llvm.ptr
    scf.if %inner {
      %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %kp = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %kid = llvm.load %kp : !llvm.ptr -> !llvm.ptr
        %ka = layout.load %kid, @bpt_node::@addr : !llvm.ptr -> i64
        func.call @bpt_set_kid_addr(%img, %i, %ka) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    layout.store %gen, %img, @bpt_img::@gen : i64, !llvm.ptr
    layout.store %time, %img, @bpt_img::@time : i64, !llvm.ptr
    layout.store %z32, %img, @bpt_img::@crc : i32, !llvm.ptr
    %crc = algo.crc crc32c %z32, %img, %c4096
    layout.store %crc, %img, @bpt_img::@crc : i32, !llvm.ptr
    %ops = layout.load %t, @bpt_tree::@ops : !llvm.ptr -> !llvm.ptr
    %ctx = layout.load %t, @bpt_tree::@ctx : !llvm.ptr -> !llvm.ptr
    %fw = layout.load %ops, @bpt_ops::@write : !llvm.ptr -> !llvm.ptr
    %a = layout.load %h, @bpt_node::@addr : !llvm.ptr -> i64
    %w = llvm.call %fw(%ctx, %a, %img) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %w : i64
  }

  // Flush (see the header): the dirty nodes in post-order, their
  // addresses allocated in that order, finalised and written as parallel
  // loop iterations, installed clean in post-order.
  func.func @bpt_flush(%t: !llvm.ptr, %gen: i64, %time: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %root, %null : !llvm.ptr
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      %n = func.call @bpt_dirty_count(%root) : (!llvm.ptr) -> i64
      %none = arith.cmpi eq, %n, %c0 : i64
      %r = scf.if %none -> (i64) {
        %ra = layout.load %root, @bpt_node::@addr : !llvm.ptr -> i64
        scf.yield %ra : i64
      } else {
        %b = arith.muli %n, %c8 : i64
        %hs = llvm.call @alloc(%b) : (i64) -> !llvm.ptr
        %st = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
        %okh = llvm.icmp "ne" %hs, %null : !llvm.ptr
        %oks = llvm.icmp "ne" %st, %null : !llvm.ptr
        %ok = arith.andi %okh, %oks : i1
        %r2 = scf.if %ok -> (i64) {
          %m = func.call @bpt_dirty_list(%root, %hs, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          %ops = layout.load %t, @bpt_tree::@ops : !llvm.ptr -> !llvm.ptr
          %ctx = layout.load %t, @bpt_tree::@ctx : !llvm.ptr -> !llvm.ptr
          %fa = layout.load %ops, @bpt_ops::@alloc : !llvm.ptr -> !llvm.ptr
          // Addresses in post-order (a node's children before it); an
          // allocation error leaves that node and the rest dirty.
          %al:2 = scf.while (%i = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
            %more = arith.cmpi ult, %i, %n : i64
            %fine = arith.cmpi eq, %e, %c0 : i64
            %go = arith.andi %more, %fine : i1
            scf.condition(%go) %i, %e : i64, i64
          } do {
          ^bb0(%i2: i64, %e2: i64):
            %na = llvm.call %fa(%ctx) : !llvm.ptr, (!llvm.ptr) -> i64
            %bad = arith.cmpi slt, %na, %c0 : i64
            %good = arith.xori %bad, %true : i1
            scf.if %good {
              %hp = llvm.getelementptr %hs[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
              layout.store %na, %h, @bpt_node::@addr : i64, !llvm.ptr
            }
            %i3 = arith.addi %i2, %c1 : i64
            %in = arith.select %bad, %i2, %i3 : i64
            %en = arith.select %bad, %na, %c0 : i64
            scf.yield %in, %en : i64, i64
          }
          %k = arith.addi %al#0, %c0 : i64
          %pmin = layout.load %t, @bpt_tree::@par_min : !llvm.ptr -> i64
          %small = arith.cmpi ult, %k, %pmin : i64
          %pg = layout.constant @BPT_PAR_GRAIN
          %g0 = arith.select %small, %k, %pg : i64
          %grain = arith.maxui %g0, %c1 : i64
          work.parallel_for %c0 to %k grain %grain {
          ^bb0(%i: i64):
            %hp = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
            %w = func.call @bpt_flush_node(%t, %h, %gen, %time) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
            %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %w, %sp : i64, !llvm.ptr
            work.parallel_yield
          }
          // Install in post-order: a node becomes clean when its write
          // succeeded and every child is clean (children come first).
          %first = scf.for %i = %c0 to %k step %c1 iter_args(%err = %c0) -> (i64) : i64 {
            %hp = llvm.getelementptr %hs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %h = llvm.load %hp : !llvm.ptr -> !llvm.ptr
            %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %w = llvm.load %sp : !llvm.ptr -> i64
            %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
            %inner = llvm.icmp "ne" %kids, %null : !llvm.ptr
            %kok = scf.if %inner -> (i1) {
              %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
              %cn = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
              %all = scf.for %j = %c0 to %cn step %c1 iter_args(%a = %true) -> (i1) : i64 {
                %kp = llvm.getelementptr %kids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                %kid = llvm.load %kp : !llvm.ptr -> !llvm.ptr
                %ka = layout.load %kid, @bpt_node::@addr : !llvm.ptr -> i64
                %kc = arith.cmpi ne, %ka, %c0 : i64
                %a2 = arith.andi %a, %kc : i1
                scf.yield %a2 : i1
              }
              scf.yield %all : i1
            } else {
              scf.yield %true : i1
            }
            %wok = arith.cmpi eq, %w, %c0 : i64
            %clean = arith.andi %wok, %kok : i1
            scf.if %clean {
              func.call @bpt_lru_push(%t, %h) : (!llvm.ptr, !llvm.ptr) -> ()
            } else {
              layout.store %c0, %h, @bpt_node::@addr : i64, !llvm.ptr
            }
            %noerr = arith.cmpi eq, %err, %c0 : i64
            %err2 = arith.select %noerr, %w, %err : i64
            scf.yield %err2 : i64
          }
          %wbad = arith.cmpi ne, %first, %c0 : i64
          %e = arith.select %wbad, %first, %al#1 : i64
          %ebad = arith.cmpi ne, %e, %c0 : i64
          %ra = layout.load %root, @bpt_node::@addr : !llvm.ptr -> i64
          %v = arith.select %ebad, %e, %ra : i64
          scf.yield %v : i64
        } else {
          scf.yield %enomem : i64
        }
        llvm.call @free(%hs) : (!llvm.ptr) -> ()
        llvm.call @free(%st) : (!llvm.ptr) -> ()
        scf.yield %r2 : i64
      }
      func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @bpt_load(%t: !llvm.ptr, %ra: i64) -> i64 {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %busy = llvm.icmp "ne" %root, %null : !llvm.ptr
    %res = scf.if %busy -> (i64) {
      scf.yield %einval : i64
    } else {
      %zero = arith.cmpi eq, %ra, %c0 : i64
      %r = scf.if %zero -> (i64) {
        scf.yield %c0 : i64
      } else {
        %h = func.call @bpt_handle(%t, %ra, %m1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %ok = llvm.icmp "ne" %h, %null : !llvm.ptr
        layout.store %h, %t, @bpt_tree::@root : !llvm.ptr, !llvm.ptr
        %v = arith.select %ok, %c0, %enomem : i64
        scf.yield %v : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @bpt_clear(%t: !llvm.ptr) {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %root, %null : !llvm.ptr
    scf.if %has {
      %n = func.call @bpt_free_rec(%t, %root) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    layout.store %null, %t, @bpt_tree::@root : !llvm.ptr, !llvm.ptr
    return
  }

  // Reports h (resident) when clean, then walks its children; children
  // faulted in for the walk are unloaded again behind it.
  func.func private @bpt_nodes_rec(%t: !llvm.ptr, %h: !llvm.ptr, %cb: !llvm.ptr, %cbctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %a = layout.load %h, @bpt_node::@addr : !llvm.ptr -> i64
    %clean = arith.cmpi ne, %a, %c0 : i64
    %r0 = scf.if %clean -> (i64) {
      %x = llvm.call %cb(%cbctx, %a) : !llvm.ptr, (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
    %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
    %inner = arith.cmpi ne, %lvl, %c0 : i64
    %ok0 = arith.cmpi eq, %r0, %c0 : i64
    %walk = arith.andi %inner, %ok0 : i1
    %res = scf.if %walk -> (i64) {
      %n = func.call @bpt_cnt(%img) : (!llvm.ptr) -> i64
      %kids = layout.load %h, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
      %pre = func.call @bpt_prefetch(%t, %kids, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %o:2 = scf.while (%i = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %i, %n : i64
        %zero = arith.cmpi eq, %e, %c0 : i64
        %go = arith.andi %more, %zero : i1
        scf.condition(%go) %i, %e : i64, i64
      } do {
      ^bb0(%i2: i64, %e2: i64):
        %lw62 = llvm.getelementptr %kids[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %kid = llvm.load %lw62 : !llvm.ptr -> !llvm.ptr
        %kimg = layout.load %kid, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
        %was = llvm.icmp "ne" %kimg, %null : !llvm.ptr
        %pimg = func.call @bpt_pre_take(%pre, %i2) : (!llvm.ptr, i64) -> !llvm.ptr
        %haspre = llvm.icmp "ne" %pimg, %null : !llvm.ptr
        %f = scf.if %haspre -> (i64) {
          %z0 = arith.constant 0 : i64
          %fi = func.call @bpt_install(%t, %kid, %pimg, %z0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %fi : i64
        } else {
          %ff = func.call @bpt_fault(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %ff : i64
        }
        %fok = arith.cmpi eq, %f, %c0 : i64
        %rr = scf.if %fok -> (i64) {
          %x = func.call @bpt_nodes_rec(%t, %kid, %cb, %cbctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          func.call @bpt_walk_done(%t, %kid, %was) : (!llvm.ptr, !llvm.ptr, i1) -> ()
          scf.yield %x : i64
        } else {
          scf.yield %f : i64
        }
        %i3 = arith.addi %i2, %c1 : i64
        scf.yield %i3, %rr : i64, i64
      }
      // An error ended the walk early: images read ahead for the children
      // not reached go.
      func.call @bpt_pre_free(%pre, %o#0, %n) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %o#1 : i64
    } else {
      scf.yield %r0 : i64
    }
    return %res : i64
  }

  // Read-ahead of a full walk (bpt_nodes): the children of internal node
  // `kids[0..n)` that are not resident are read and verified at once, one
  // child per parallel loop iteration (the read callback and bpt_dread
  // touch no tree state), into an array of images (null where a child is
  // resident or its read failed: the walk's own fault then reports the
  // error).  The walk installs them in child order (bpt_install) as it
  // descends, so a node's children cost one device round trip of
  // overlapped reads instead of one each.  Null when fewer than
  // @BPT_PREFETCH_MIN children need reading (the walk faults them one by
  // one) or memory is short.  O(n) images of 4 KiB held at once per level.
  func.func private @bpt_prefetch(%t: !llvm.ptr, %kids: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cold = scf.for %i = %c0 to %n step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %kh = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %ki = layout.load %kh, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
      %no = llvm.icmp "eq" %ki, %null : !llvm.ptr
      %one = arith.extui %no : i1 to i64
      %k2 = arith.addi %k, %one : i64
      scf.yield %k2 : i64
    }
    %min = layout.constant @BPT_PREFETCH_MIN
    %worth = arith.cmpi uge, %cold, %min : i64
    %r = scf.if %worth -> (!llvm.ptr) {
      %b = arith.muli %n, %c8 : i64
      %pre = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %pre, %null : !llvm.ptr
      scf.if %ok {
        work.parallel_for %c0 to %n grain %c1 {
        ^bb0(%i: i64):
          %sp = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %kh = llvm.load %sp : !llvm.ptr -> !llvm.ptr
          %ki = layout.load %kh, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
          %z = llvm.mlir.zero : !llvm.ptr
          %no = llvm.icmp "eq" %ki, %z : !llvm.ptr
          scf.if %no {
            %k4096 = arith.constant 4096 : i64
            %img = llvm.call @alloc(%k4096) : (i64) -> !llvm.ptr
            %got = llvm.icmp "ne" %img, %z : !llvm.ptr
            scf.if %got {
              %a = layout.load %kh, @bpt_node::@addr : !llvm.ptr -> i64
              %want = layout.load %kh, @bpt_node::@level : !llvm.ptr -> i64
              %rd = func.call @bpt_dread(%t, %a, %img, %want) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
              %k0 = arith.constant 0 : i64
              %good = arith.cmpi eq, %rd, %k0 : i64
              scf.if %good {
                %pp = llvm.getelementptr %pre[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                llvm.store %img, %pp : !llvm.ptr, !llvm.ptr
              } else {
                llvm.call @free(%img) : (!llvm.ptr) -> ()
              }
            }
          }
          work.parallel_yield
        }
      }
      scf.yield %pre : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Takes the read-ahead image of child i (null: none).
  func.func private @bpt_pre_take(%pre: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %pre, %null : !llvm.ptr
    %r = scf.if %has -> (!llvm.ptr) {
      %pp = llvm.getelementptr %pre[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %v = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      llvm.store %null, %pp : !llvm.ptr, !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Frees the read-ahead images of children from..n-1 and the array.
  func.func private @bpt_pre_free(%pre: !llvm.ptr, %from: i64, %n: i64) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %pre, %null : !llvm.ptr
    scf.if %has {
      scf.for %i = %from to %n step %c1 : i64 {
        %pp = llvm.getelementptr %pre[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %v = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %img = llvm.icmp "ne" %v, %null : !llvm.ptr
        scf.if %img {
          llvm.call @free(%v) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%pre) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @bpt_nodes(%t: !llvm.ptr, %cb: !llvm.ptr, %cbctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %root, %null : !llvm.ptr
    %res = scf.if %has -> (i64) {
      %rimg = layout.load %root, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
      %was = llvm.icmp "ne" %rimg, %null : !llvm.ptr
      %f = func.call @bpt_fault(%t, %root) : (!llvm.ptr, !llvm.ptr) -> i64
      %fok = arith.cmpi eq, %f, %c0 : i64
      %r = scf.if %fok -> (i64) {
        %x = func.call @bpt_nodes_rec(%t, %root, %cb, %cbctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        func.call @bpt_walk_done(%t, %root, %was) : (!llvm.ptr, !llvm.ptr, i1) -> ()
        scf.yield %x : i64
      } else {
        scf.yield %f : i64
      }
      func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    return %res : i64
  }

  func.func @bpt_touch(%t: !llvm.ptr, %addr: i64) -> i64 {
    func.call @bpt_bump(%t) : (!llvm.ptr) -> ()
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c4096 = arith.constant 4096 : i64
    %m1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %c256 = arith.constant 256 : i64
    %ph = llvm.alloca %c32 x !llvm.ptr {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %kb = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %root = layout.load %t, @bpt_tree::@root : !llvm.ptr -> !llvm.ptr
    %empty = llvm.icmp "eq" %root, %null : !llvm.ptr
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %r = scf.if %nobuf -> (i64) {
        scf.yield %enomem : i64
      } else {
        %rd = func.call @bpt_dread(%t, %addr, %buf, %m1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %rdbad = arith.cmpi ne, %rd, %c0 : i64
        %r1 = scf.if %rdbad -> (i64) {
          scf.yield %rd : i64
        } else {
          %want = func.call @bpt_lvl(%buf) : (!llvm.ptr) -> i64
          %kl = func.call @bpt_key(%buf, %c0, %kb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %f0 = func.call @bpt_fault(%t, %root) : (!llvm.ptr, !llvm.ptr) -> i64
          %f0bad = arith.cmpi ne, %f0, %c0 : i64
          %r2 = scf.if %f0bad -> (i64) {
            scf.yield %f0 : i64
          } else {
            func.call @bpt_lru_use(%t, %root) : (!llvm.ptr, !llvm.ptr) -> ()
            // Route by the node's key 0 down to its level.
            %fin:3 = scf.while (%h = %root, %d = %c0, %e = %c0) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
              %ok = arith.cmpi eq, %e, %c0 : i64
              %go = scf.if %ok -> (i1) {
                %img = layout.load %h, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
                %lvl = func.call @bpt_lvl(%img) : (!llvm.ptr) -> i64
                %above = arith.cmpi ugt, %lvl, %want : i64
                scf.yield %above : i1
              } else {
                scf.yield %false : i1
              }
              scf.condition(%go) %h, %d, %e : !llvm.ptr, i64, i64
            } do {
            ^bb0(%h2: !llvm.ptr, %d2: i64, %e2: i64):
              %img2 = layout.load %h2, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
              %i = func.call @bpt_route(%img2, %kb, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              %slot = llvm.getelementptr %ph[%d2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              llvm.store %h2, %slot : !llvm.ptr, !llvm.ptr
              %kids = layout.load %h2, @bpt_node::@kids : !llvm.ptr -> !llvm.ptr
              %ks = llvm.getelementptr %kids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
              %kid = llvm.load %ks : !llvm.ptr -> !llvm.ptr
              %f = func.call @bpt_fault(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> i64
              %fok = arith.cmpi eq, %f, %c0 : i64
              scf.if %fok {
                func.call @bpt_lru_use(%t, %kid) : (!llvm.ptr, !llvm.ptr) -> ()
              }
              %d3 = arith.addi %d2, %c1 : i64
              scf.yield %kid, %d3, %f : !llvm.ptr, i64, i64
            }
            %failed = arith.cmpi ne, %fin#2, %c0 : i64
            %r3 = scf.if %failed -> (i64) {
              scf.yield %fin#2 : i64
            } else {
              %himg = layout.load %fin#0, @bpt_node::@image : !llvm.ptr -> !llvm.ptr
              %hl = func.call @bpt_lvl(%himg) : (!llvm.ptr) -> i64
              %ha = layout.load %fin#0, @bpt_node::@addr : !llvm.ptr -> i64
              %samel = arith.cmpi eq, %hl, %want : i64
              %samea = arith.cmpi eq, %ha, %addr : i64
              %hit = arith.andi %samel, %samea : i1
              %r4 = scf.if %hit -> (i64) {
                %slot = llvm.getelementptr %ph[%fin#1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                llvm.store %fin#0, %slot : !llvm.ptr, !llvm.ptr
                %depth = arith.addi %fin#1, %c1 : i64
                %nclean = scf.for %j = %c0 to %depth step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
                  %js = llvm.getelementptr %ph[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
                  %jh = llvm.load %js : !llvm.ptr -> !llvm.ptr
                  %ja = layout.load %jh, @bpt_node::@addr : !llvm.ptr -> i64
                  %jc = arith.cmpi ne, %ja, %c0 : i64
                  %one = arith.extui %jc : i1 to i64
                  %acc2 = arith.addi %acc, %one : i64
                  scf.yield %acc2 : i64
                }
                func.call @bpt_cow_path(%t, %ph, %depth) : (!llvm.ptr, !llvm.ptr, i64) -> ()
                scf.yield %nclean : i64
              } else {
                scf.yield %c0 : i64
              }
              scf.yield %r4 : i64
            }
            scf.yield %r3 : i64
          }
          scf.yield %r2 : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %r1 : i64
      }
      func.call @bpt_trim(%t) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    }
    return %res : i64
  }
}
