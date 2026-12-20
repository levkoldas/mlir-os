// Adaptive Radix Tree over byte-string keys (V. Leis, A. Kemper, T.
// Neumann, "The Adaptive Radix Tree: ARTful Indexing for Main-Memory
// Databases", ICDE 2013): a radix tree of 8-bit spans whose inner nodes
// adapt their representation to the number of children, the general
// starting layout for hot mutable string indexes with prefix queries
// (spec §12.3).  Keys are 1..255 bytes in unsigned lexicographic (memcmp)
// order, a key before every longer key it is a prefix of; values are u64.
//
// Inner nodes (@art_n4/@art_n16/@art_n48/@art_n256, guest/layout/art.mlir):
//   Node4, Node16   sorted key bytes and child pointers; Node16 is searched
//                   with one SSE2 byte compare of its 16 keys (pcmpeqb +
//                   pmovmskb, as in the paper)
//   Node48          a 256-byte index from key byte to one of 48 slots
//   Node256         256 child pointers
// A node grows to the next kind when full and shrinks with hysteresis
// (Node16 -> Node4 at 3 children, Node48 -> Node16 at 12, Node256 ->
// Node48 at 37), so alternating inserts and deletes at a boundary do not
// convert on every operation; a Node4 left with one child and no terminal
// leaf merges into the child (its prefix, the child byte and the child's
// prefix concatenated), with none it becomes its terminal leaf.
// Path compression (§IV-B, the hybrid scheme): every inner node stores
// the length of its compressed path and its first @ART_PREFIX (8) bytes;
// lookups compare the stored bytes and skip the rest (optimistic), and
// the leaf, which holds the full key, decides.  Updates that need the
// bytes beyond the eighth read them from the node's minimum leaf.
// Leaves are single-value leaves referenced by tagged pointers (bit 0).
// Keys that are prefixes of other keys need no terminator byte: an inner
// node has a terminal-leaf slot (@art_hdr::@term) for the key that ends
// exactly after its prefix, visited before its children (byte order).
//
// API (t from art_new; the caller serialises all calls on one tree):
//   art_new() -> t | null
//   art_free(t)                      frees every node, leaf and t
//   art_put(t, key, klen, val) -> 0 inserted | 1 replaced | -EINVAL (klen
//       outside 1..255) | -ENOMEM (tree unchanged)
//   art_get(t, key, klen, out) -> 1 found (value to *out when out non-null)
//       | 0
//   art_del(t, key, klen) -> 1 removed | 0 absent
//   art_scan(t, lo, lolen, plen, cb, cx) -> keys visited | -ENOMEM: in key
//       order every key >= lo (lolen 0..255) that starts with lo[0, plen)
//       (plen <= lolen; 0 no restriction): cb(cx, key, klen, val) -> 0
//       continue, else stop.  The key is valid during the call; cb must not
//       modify the tree.
// Complexity (k = key length, n keys): put/get/del O(k) node visits, each
// O(1) (Node16: one vector compare; a grow or shrink copies one node of at
// most 2 KiB); scan O(k + m) node visits for m keys visited, with an
// explicit stack of @ART_FRAMES frames (no recursion); free O(n).
// Space: 16 + k bytes per leaf plus 64..2072 bytes per inner node; with
// the adaptive kinds at most 52 bytes per key above the leaves (paper
// §III-D bound for this node set).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32

  // ---- leaves ---------------------------------------------------------------
  func.func private @is_leaf(%p: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    %i = llvm.ptrtoint %p : !llvm.ptr to i64
    %b = arith.andi %i, %c1 : i64
    %r = arith.cmpi eq, %b, %c1 : i64
    return %r : i1
  }
  func.func private @leaf(%p: !llvm.ptr) -> !llvm.ptr {
    %cm2 = arith.constant -2 : i64
    %i = llvm.ptrtoint %p : !llvm.ptr to i64
    %a = arith.andi %i, %cm2 : i64
    %r = llvm.inttoptr %a : i64 to !llvm.ptr
    return %r : !llvm.ptr
  }
  func.func private @lkey(%l: !llvm.ptr) -> !llvm.ptr {
    %r = llvm.getelementptr %l[16] : (!llvm.ptr) -> !llvm.ptr, i8
    return %r : !llvm.ptr
  }
  func.func private @lfree(%p: !llvm.ptr) {
    %l = func.call @leaf(%p) : (!llvm.ptr) -> !llvm.ptr
    llvm.call @free(%l) : (!llvm.ptr) -> ()
    return
  }
  // A new tagged leaf (key, kl) -> val; null when out of memory.
  func.func private @mkleaf(%key: !llvm.ptr, %kl: i64, %val: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = arith.addi %kl, %c16 : i64
    %l = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %l, %z : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      layout.store %val, %l, @art_leaf::@val : i64, !llvm.ptr
      layout.store %kl, %l, @art_leaf::@len : i64, !llvm.ptr
      %k = func.call @lkey(%l) : (!llvm.ptr) -> !llvm.ptr
      %m = llvm.call @memcpy(%k, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %i = llvm.ptrtoint %l : !llvm.ptr to i64
      %t = arith.ori %i, %c1 : i64
      %p = llvm.inttoptr %t : i64 to !llvm.ptr
      scf.yield %p : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // memcmp order of (a, al) and (b, bl): < 0, 0, > 0.
  func.func private @kcmp(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %m = arith.minui %al, %bl : i64
    %c = llvm.call @memcmp(%a, %b, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %c64 = arith.extsi %c : i32 to i64
    %lt = arith.cmpi ult, %al, %bl : i64
    %gt = arith.cmpi ugt, %al, %bl : i64
    %l0 = arith.select %gt, %c1, %c0 : i64
    %l = arith.select %lt, %cm1, %l0 : i64
    %same = arith.cmpi eq, %c64, %c0 : i64
    %r = arith.select %same, %l, %c64 : i64
    return %r : i64
  }
  // The tagged leaf p holds exactly key.
  func.func private @lmatch(%p: !llvm.ptr, %key: !llvm.ptr, %kl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %l = func.call @leaf(%p) : (!llvm.ptr) -> !llvm.ptr
    %n = layout.load %l, @art_leaf::@len : !llvm.ptr -> i64
    %k = func.call @lkey(%l) : (!llvm.ptr) -> !llvm.ptr
    %c = func.call @kcmp(%k, %n, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r = arith.cmpi eq, %c, %c0 : i64
    return %r : i1
  }

  // ---- node fields ----------------------------------------------------------
  func.func private @byte(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %b : i8 to i64
    return %r : i64
  }
  func.func private @setbyte(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }
  // Address of pointer slot i of the array at p.
  func.func private @slot(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %q : !llvm.ptr
  }
  func.func private @kind(%n: !llvm.ptr) -> i64 {
    %k = layout.load %n, @art_hdr::@kind : !llvm.ptr -> i8
    %r = arith.extui %k : i8 to i64
    return %r : i64
  }
  func.func private @count(%n: !llvm.ptr) -> i64 {
    %k = layout.load %n, @art_hdr::@count : !llvm.ptr -> i16
    %r = arith.extui %k : i16 to i64
    return %r : i64
  }
  func.func private @set_count(%n: !llvm.ptr, %v: i64) {
    %k = arith.trunci %v : i64 to i16
    layout.store %k, %n, @art_hdr::@count : i16, !llvm.ptr
    return
  }
  func.func private @plen(%n: !llvm.ptr) -> i64 {
    %k = layout.load %n, @art_hdr::@plen : !llvm.ptr -> i32
    %r = arith.extui %k : i32 to i64
    return %r : i64
  }
  func.func private @set_plen(%n: !llvm.ptr, %v: i64) {
    %k = arith.trunci %v : i64 to i32
    layout.store %k, %n, @art_hdr::@plen : i32, !llvm.ptr
    return
  }
  func.func private @pre(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %p = layout.addr %n, @art_hdr::@prefix[%c0] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @term(%n: !llvm.ptr) -> !llvm.ptr {
    %t = layout.load %n, @art_hdr::@term : !llvm.ptr -> !llvm.ptr
    return %t : !llvm.ptr
  }
  func.func private @set_term(%n: !llvm.ptr, %t: !llvm.ptr) {
    layout.store %t, %n, @art_hdr::@term : !llvm.ptr, !llvm.ptr
    return
  }
  // Key bytes and child slots of a Node4 or Node16.
  func.func private @karr(%n: !llvm.ptr) -> (!llvm.ptr, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %n4 = layout.constant @ART_N4
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %is4 = arith.cmpi eq, %k, %n4 : i64
    %k4 = layout.addr %n, @art_n4::@keys[%c0] : !llvm.ptr
    %ch4 = layout.addr %n, @art_n4::@child[%c0] : !llvm.ptr
    %k16 = layout.addr %n, @art_n16::@keys[%c0] : !llvm.ptr
    %ch16 = layout.addr %n, @art_n16::@child[%c0] : !llvm.ptr
    %kp = arith.select %is4, %k4, %k16 : !llvm.ptr
    %cp = arith.select %is4, %ch4, %ch16 : !llvm.ptr
    return %kp, %cp : !llvm.ptr, !llvm.ptr
  }
  // A zeroed inner node of kind k; null when out of memory.
  func.func private @newnode(%k: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %ki = arith.index_cast %k : i64 to index
    %sz = scf.index_switch %ki -> i64
    case 0 {
      %s = layout.size @art_n4
      scf.yield %s : i64
    }
    case 1 {
      %s = layout.size @art_n16
      scf.yield %s : i64
    }
    case 2 {
      %s = layout.size @art_n48
      scf.yield %s : i64
    }
    default {
      %s = layout.size @art_n256
      scf.yield %s : i64
    }
    %n = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %n, %z : !llvm.ptr
    scf.if %ok {
      %k8 = arith.trunci %k : i64 to i8
      layout.store %k8, %n, @art_hdr::@kind : i8, !llvm.ptr
    }
    return %n : !llvm.ptr
  }
  // Copies src's header (count, path, terminal leaf) to dst, keeping dst's
  // kind.
  func.func private @copyhdr(%dst: !llvm.ptr, %src: !llvm.ptr) {
    %k = layout.load %dst, @art_hdr::@kind : !llvm.ptr -> i8
    %hs = layout.size @art_hdr
    %m = llvm.call @memcpy(%dst, %src, %hs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %k, %dst, @art_hdr::@kind : i8, !llvm.ptr
    return
  }

  // ---- child access ---------------------------------------------------------
  // Address of the child slot of key byte b in inner node n, or null.
  func.func private @find(%n: !llvm.ptr, %b: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> !llvm.ptr
    case 0 {
      %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
      %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
      %s = scf.for %i = %c0 to %cnt step %c1 iter_args(%f = %z) -> (!llvm.ptr) : i64 {
        %kb = func.call @byte(%kp, %i) : (!llvm.ptr, i64) -> i64
        %eq = arith.cmpi eq, %kb, %b : i64
        %sp = func.call @slot(%cp, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %g = arith.select %eq, %sp, %f : !llvm.ptr
        scf.yield %g : !llvm.ptr
      }
      scf.yield %s : !llvm.ptr
    }
    case 1 {
      %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
      %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
      %v = llvm.load %kp {alignment = 1 : i64} : !llvm.ptr -> vector<16xi8>
      %b8 = arith.trunci %b : i64 to i8
      %sv = vector.broadcast %b8 : i8 to vector<16xi8>
      %e = arith.cmpi eq, %v, %sv : vector<16xi8>
      %m16 = llvm.bitcast %e : vector<16xi1> to i16
      %m = arith.extui %m16 : i16 to i64
      %top = arith.shli %c1, %cnt : i64
      %valid = arith.subi %top, %c1 : i64
      %mm = arith.andi %m, %valid : i64
      %hit = arith.cmpi ne, %mm, %c0 : i64
      %j = math.cttz %mm : i64
      %c15 = arith.constant 15 : i64
      %jj = arith.andi %j, %c15 : i64
      %sp = func.call @slot(%cp, %jj) : (!llvm.ptr, i64) -> !llvm.ptr
      %g = arith.select %hit, %sp, %z : !llvm.ptr
      scf.yield %g : !llvm.ptr
    }
    case 2 {
      %ip = layout.addr %n, @art_n48::@index[%c0] : !llvm.ptr
      %ix = func.call @byte(%ip, %b) : (!llvm.ptr, i64) -> i64
      %has = arith.cmpi ne, %ix, %c0 : i64
      %cp = layout.addr %n, @art_n48::@child[%c0] : !llvm.ptr
      %j0 = arith.subi %ix, %c1 : i64
      %j = arith.select %has, %j0, %c0 : i64
      %sp = func.call @slot(%cp, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      %g = arith.select %has, %sp, %z : !llvm.ptr
      scf.yield %g : !llvm.ptr
    }
    default {
      %cp = layout.addr %n, @art_n256::@child[%c0] : !llvm.ptr
      %sp = func.call @slot(%cp, %b) : (!llvm.ptr, i64) -> !llvm.ptr
      %c = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %c, %z : !llvm.ptr
      %g = arith.select %has, %sp, %z : !llvm.ptr
      scf.yield %g : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // The child with the smallest key byte >= pos: (byte, child), (256, null)
  // when none.
  func.func private @next(%n: !llvm.ptr, %pos: i64) -> (i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %n48 = layout.constant @ART_N48
    %small = arith.cmpi ult, %k, %n48 : i64
    %r:2 = scf.if %small -> (i64, !llvm.ptr) {
      %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
      %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
      %s:2 = scf.for %i = %c0 to %cnt step %c1 iter_args(%bb = %c256, %cc = %z) -> (i64, !llvm.ptr) : i64 {
        %kb = func.call @byte(%kp, %i) : (!llvm.ptr, i64) -> i64
        %ge = arith.cmpi uge, %kb, %pos : i64
        %first = arith.cmpi eq, %bb, %c256 : i64
        %take = arith.andi %ge, %first : i1
        %sp = func.call @slot(%cp, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        %nb = arith.select %take, %kb, %bb : i64
        %nc = arith.select %take, %cv, %cc : !llvm.ptr
        scf.yield %nb, %nc : i64, !llvm.ptr
      }
      scf.yield %s#0, %s#1 : i64, !llvm.ptr
    } else {
      %is48 = arith.cmpi eq, %k, %n48 : i64
      %ip = layout.addr %n, @art_n48::@index[%c0] : !llvm.ptr
      %cp48 = layout.addr %n, @art_n48::@child[%c0] : !llvm.ptr
      %cp256 = layout.addr %n, @art_n256::@child[%c0] : !llvm.ptr
      %b = scf.while (%i = %pos) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %c256 : i64
        %empty = scf.if %in -> (i1) {
          %e = scf.if %is48 -> (i1) {
            %x = func.call @byte(%ip, %i) : (!llvm.ptr, i64) -> i64
            %e0 = arith.cmpi eq, %x, %c0 : i64
            scf.yield %e0 : i1
          } else {
            %sp = func.call @slot(%cp256, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
            %e1 = llvm.icmp "eq" %cv, %z : !llvm.ptr
            scf.yield %e1 : i1
          }
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%empty) %i : i64
      } do {
      ^bb0(%j: i64):
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1 : i64
      }
      %found = arith.cmpi ult, %b, %c256 : i64
      %bi = arith.minui %b, %c255 : i64
      %c = scf.if %is48 -> (!llvm.ptr) {
        %x = func.call @byte(%ip, %bi) : (!llvm.ptr, i64) -> i64
        %x0 = arith.cmpi eq, %x, %c0 : i64
        %x1 = arith.subi %x, %c1 : i64
        %xi = arith.select %x0, %c0, %x1 : i64
        %sp = func.call @slot(%cp48, %xi) : (!llvm.ptr, i64) -> !llvm.ptr
        %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        scf.yield %cv : !llvm.ptr
      } else {
        %sp = func.call @slot(%cp256, %bi) : (!llvm.ptr, i64) -> !llvm.ptr
        %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        scf.yield %cv : !llvm.ptr
      }
      %cr = arith.select %found, %c, %z : !llvm.ptr
      scf.yield %b, %cr : i64, !llvm.ptr
    }
    return %r#0, %r#1 : i64, !llvm.ptr
  }
  // The leftmost (smallest-key) leaf below p, tagged.
  func.func private @min_leaf(%p: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %r = scf.while (%q = %p) : (!llvm.ptr) -> !llvm.ptr {
      %lf = func.call @is_leaf(%q) : (!llvm.ptr) -> i1
      %nn = llvm.icmp "ne" %q, %z : !llvm.ptr
      %t = arith.constant true
      %inner = arith.xori %lf, %t : i1
      %go = arith.andi %inner, %nn : i1
      scf.condition(%go) %q : !llvm.ptr
    } do {
    ^bb0(%q1: !llvm.ptr):
      %tm = func.call @term(%q1) : (!llvm.ptr) -> !llvm.ptr
      %hast = llvm.icmp "ne" %tm, %z : !llvm.ptr
      %b, %c = func.call @next(%q1, %c0) : (!llvm.ptr, i64) -> (i64, !llvm.ptr)
      %nx = arith.select %hast, %tm, %c : !llvm.ptr
      scf.yield %nx : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Inserts (b, c) into a Node4 or Node16 with room, keeping keys sorted.
  func.func private @add_sorted(%n: !llvm.ptr, %b: i64, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
    %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
    %pos = scf.for %i = %c0 to %cnt step %c1 iter_args(%p = %c0) -> (i64) : i64 {
      %kb = func.call @byte(%kp, %i) : (!llvm.ptr, i64) -> i64
      %lt = arith.cmpi ult, %kb, %b : i64
      %p1 = arith.addi %p, %c1 : i64
      %q = arith.select %lt, %p1, %p : i64
      scf.yield %q : i64
    }
    %mv = arith.subi %cnt, %pos : i64
    %pos1 = arith.addi %pos, %c1 : i64
    %ks = llvm.getelementptr %kp[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kd = llvm.getelementptr %kp[%pos1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m1 = llvm.call @memmove(%kd, %ks, %mv) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cs = func.call @slot(%cp, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
    %cd = func.call @slot(%cp, %pos1) : (!llvm.ptr, i64) -> !llvm.ptr
    %mvb = arith.muli %mv, %c8 : i64
    %m2 = llvm.call @memmove(%cd, %cs, %mvb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @setbyte(%kp, %pos, %b) : (!llvm.ptr, i64, i64) -> ()
    llvm.store %c, %cs : !llvm.ptr, !llvm.ptr
    %cnt1 = arith.addi %cnt, %c1 : i64
    func.call @set_count(%n, %cnt1) : (!llvm.ptr, i64) -> ()
    return
  }
  // Inserts (b, c) into an inner node with room.
  func.func private @add_room(%n: !llvm.ptr, %b: i64, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
    %cnt1 = arith.addi %cnt, %c1 : i64
    %ki = arith.index_cast %k : i64 to index
    scf.index_switch %ki
    case 2 {
      %ip = layout.addr %n, @art_n48::@index[%c0] : !llvm.ptr
      %cp = layout.addr %n, @art_n48::@child[%c0] : !llvm.ptr
      // The first free slot (one exists: count < 48).
      %j = scf.while (%i = %c0) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %c48 : i64
        %used = scf.if %in -> (i1) {
          %sp = func.call @slot(%cp, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
          %u = llvm.icmp "ne" %cv, %z : !llvm.ptr
          scf.yield %u : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%used) %i : i64
      } do {
      ^bb0(%i1: i64):
        %i2 = arith.addi %i1, %c1 : i64
        scf.yield %i2 : i64
      }
      %sp = func.call @slot(%cp, %j) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %c, %sp : !llvm.ptr, !llvm.ptr
      %j1 = arith.addi %j, %c1 : i64
      func.call @setbyte(%ip, %b, %j1) : (!llvm.ptr, i64, i64) -> ()
      func.call @set_count(%n, %cnt1) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    case 3 {
      %cp = layout.addr %n, @art_n256::@child[%c0] : !llvm.ptr
      %sp = func.call @slot(%cp, %b) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %c, %sp : !llvm.ptr, !llvm.ptr
      func.call @set_count(%n, %cnt1) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    default {
      func.call @add_sorted(%n, %b, %c) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      scf.yield
    }
    return
  }
  // A copy of n as the next larger kind, or null when out of memory.
  func.func private @grow(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %k1 = arith.addi %k, %c1 : i64
    %nn = func.call @newnode(%k1) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %nn, %z : !llvm.ptr
    scf.if %ok {
      func.call @copyhdr(%nn, %n) : (!llvm.ptr, !llvm.ptr) -> ()
      %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
      %ki = arith.index_cast %k : i64 to index
      scf.index_switch %ki
      case 0 {
        %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
        %kq, %cq = func.call @karr(%nn) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
        %m1 = llvm.call @memcpy(%kq, %kp, %cnt) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %bytes = arith.muli %cnt, %c8 : i64
        %m2 = llvm.call @memcpy(%cq, %cp, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield
      }
      case 1 {
        %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
        %ip = layout.addr %nn, @art_n48::@index[%c0] : !llvm.ptr
        %cq = layout.addr %nn, @art_n48::@child[%c0] : !llvm.ptr
        scf.for %i = %c0 to %cnt step %c1 : i64 {
          %kb = func.call @byte(%kp, %i) : (!llvm.ptr, i64) -> i64
          %i1 = arith.addi %i, %c1 : i64
          func.call @setbyte(%ip, %kb, %i1) : (!llvm.ptr, i64, i64) -> ()
          %sp = func.call @slot(%cp, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
          %sq = func.call @slot(%cq, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          llvm.store %cv, %sq : !llvm.ptr, !llvm.ptr
        }
        scf.yield
      }
      default {
        %ip = layout.addr %n, @art_n48::@index[%c0] : !llvm.ptr
        %cp = layout.addr %n, @art_n48::@child[%c0] : !llvm.ptr
        %cq = layout.addr %nn, @art_n256::@child[%c0] : !llvm.ptr
        scf.for %b = %c0 to %c256 step %c1 : i64 {
          %ix = func.call @byte(%ip, %b) : (!llvm.ptr, i64) -> i64
          %has = arith.cmpi ne, %ix, %c0 : i64
          scf.if %has {
            %j = arith.subi %ix, %c1 : i64
            %sp = func.call @slot(%cp, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
            %sq = func.call @slot(%cq, %b) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %cv, %sq : !llvm.ptr, !llvm.ptr
          }
        }
        scf.yield
      }
    }
    return %nn : !llvm.ptr
  }
  // A copy of n (Node16, Node48 or Node256) as the next smaller kind, or
  // null when out of memory.
  func.func private @shrink(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %k1 = arith.subi %k, %c1 : i64
    %nn = func.call @newnode(%k1) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %nn, %z : !llvm.ptr
    scf.if %ok {
      func.call @copyhdr(%nn, %n) : (!llvm.ptr, !llvm.ptr) -> ()
      %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
      %ki = arith.index_cast %k : i64 to index
      scf.index_switch %ki
      case 1 {
        %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
        %kq, %cq = func.call @karr(%nn) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
        %m1 = llvm.call @memcpy(%kq, %kp, %cnt) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %bytes = arith.muli %cnt, %c8 : i64
        %m2 = llvm.call @memcpy(%cq, %cp, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield
      }
      case 2 {
        %ip = layout.addr %n, @art_n48::@index[%c0] : !llvm.ptr
        %cp = layout.addr %n, @art_n48::@child[%c0] : !llvm.ptr
        %kq, %cq = func.call @karr(%nn) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
        %e = scf.for %b = %c0 to %c256 step %c1 iter_args(%j = %c0) -> (i64) : i64 {
          %ix = func.call @byte(%ip, %b) : (!llvm.ptr, i64) -> i64
          %has = arith.cmpi ne, %ix, %c0 : i64
          scf.if %has {
            %s = arith.subi %ix, %c1 : i64
            %sp = func.call @slot(%cp, %s) : (!llvm.ptr, i64) -> !llvm.ptr
            %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
            %sq = func.call @slot(%cq, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %cv, %sq : !llvm.ptr, !llvm.ptr
            func.call @setbyte(%kq, %j, %b) : (!llvm.ptr, i64, i64) -> ()
          }
          %j1 = arith.addi %j, %c1 : i64
          %jn = arith.select %has, %j1, %j : i64
          scf.yield %jn : i64
        }
        scf.yield
      }
      default {
        %cp = layout.addr %n, @art_n256::@child[%c0] : !llvm.ptr
        %iq = layout.addr %nn, @art_n48::@index[%c0] : !llvm.ptr
        %cq = layout.addr %nn, @art_n48::@child[%c0] : !llvm.ptr
        %e = scf.for %b = %c0 to %c256 step %c1 iter_args(%j = %c0) -> (i64) : i64 {
          %sp = func.call @slot(%cp, %b) : (!llvm.ptr, i64) -> !llvm.ptr
          %cv = llvm.load %sp : !llvm.ptr -> !llvm.ptr
          %has = llvm.icmp "ne" %cv, %z : !llvm.ptr
          %j1 = arith.addi %j, %c1 : i64
          scf.if %has {
            %sq = func.call @slot(%cq, %j) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.store %cv, %sq : !llvm.ptr, !llvm.ptr
            func.call @setbyte(%iq, %b, %j1) : (!llvm.ptr, i64, i64) -> ()
          }
          %jn = arith.select %has, %j1, %j : i64
          scf.yield %jn : i64
        }
        scf.yield
      }
    }
    return %nn : !llvm.ptr
  }
  // Adds (b, c) to inner node n at *ref, growing it when full: 0 | -ENOMEM
  // (nothing changed).
  func.func private @add_child(%ref: !llvm.ptr, %n: !llvm.ptr, %b: i64, %c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
    %ki = arith.index_cast %k : i64 to index
    %cap = scf.index_switch %ki -> i64
    case 0 {
      scf.yield %c4 : i64
    }
    case 1 {
      scf.yield %c16 : i64
    }
    case 2 {
      scf.yield %c48 : i64
    }
    default {
      scf.yield %c256 : i64
    }
    %full = arith.cmpi uge, %cnt, %cap : i64
    %tgt = scf.if %full -> (!llvm.ptr) {
      %g = func.call @grow(%n) : (!llvm.ptr) -> !llvm.ptr
      %gok = llvm.icmp "ne" %g, %z : !llvm.ptr
      scf.if %gok {
        llvm.store %g, %ref : !llvm.ptr, !llvm.ptr
        llvm.call @free(%n) : (!llvm.ptr) -> ()
      }
      scf.yield %g : !llvm.ptr
    } else {
      scf.yield %n : !llvm.ptr
    }
    %ok = llvm.icmp "ne" %tgt, %z : !llvm.ptr
    scf.if %ok {
      func.call @add_room(%tgt, %b, %c) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    }
    %r = arith.select %ok, %c0, %enomem : i64
    return %r : i64
  }
  // Merges a Node4 with one child and no terminal leaf (at *ref) into its
  // child.
  func.func private @collapse(%ref: !llvm.ptr, %n: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
    %b = func.call @byte(%kp, %c0) : (!llvm.ptr, i64) -> i64
    %c = llvm.load %cp : !llvm.ptr -> !llvm.ptr
    %lf = func.call @is_leaf(%c) : (!llvm.ptr) -> i1
    scf.if %lf {
    } else {
      %np = func.call @plen(%n) : (!llvm.ptr) -> i64
      %cpl = func.call @plen(%c) : (!llvm.ptr) -> i64
      %buf = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %j0 = arith.minui %np, %c8 : i64
      %pn = func.call @pre(%n) : (!llvm.ptr) -> !llvm.ptr
      %m1 = llvm.call @memcpy(%buf, %pn, %j0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %room = arith.cmpi ult, %j0, %c8 : i64
      scf.if %room {
        func.call @setbyte(%buf, %j0, %b) : (!llvm.ptr, i64, i64) -> ()
      }
      %j1a = arith.addi %j0, %c1 : i64
      %j1 = arith.select %room, %j1a, %j0 : i64
      %rem = arith.subi %c8, %j1 : i64
      %take = arith.minui %rem, %cpl : i64
      %pc = func.call @pre(%c) : (!llvm.ptr) -> !llvm.ptr
      %dst = llvm.getelementptr %buf[%j1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m2 = llvm.call @memcpy(%dst, %pc, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %m3 = llvm.call @memcpy(%pc, %buf, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %s1 = arith.addi %np, %c1 : i64
      %s2 = arith.addi %s1, %cpl : i64
      func.call @set_plen(%c, %s2) : (!llvm.ptr, i64) -> ()
    }
    llvm.store %c, %ref : !llvm.ptr, !llvm.ptr
    llvm.call @free(%n) : (!llvm.ptr) -> ()
    return
  }
  // Removes the child of byte b (slot sp) from inner node n at *ref, then
  // shrinks or merges n as its new size calls for.
  func.func private @remove_child(%ref: !llvm.ptr, %n: !llvm.ptr, %b: i64, %sp: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c37 = arith.constant 37 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
    %n48 = layout.constant @ART_N48
    %small = arith.cmpi ult, %k, %n48 : i64
    scf.if %small {
      %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
      %spi = llvm.ptrtoint %sp : !llvm.ptr to i64
      %cpi = llvm.ptrtoint %cp : !llvm.ptr to i64
      %off = arith.subi %spi, %cpi : i64
      %i = arith.divui %off, %c8 : i64
      %i1 = arith.addi %i, %c1 : i64
      %mv0 = arith.subi %cnt, %i : i64
      %mv = arith.subi %mv0, %c1 : i64
      %kd = llvm.getelementptr %kp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ks = llvm.getelementptr %kp[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m1 = llvm.call @memmove(%kd, %ks, %mv) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %cs = func.call @slot(%cp, %i1) : (!llvm.ptr, i64) -> !llvm.ptr
      %mvb = arith.muli %mv, %c8 : i64
      %m2 = llvm.call @memmove(%sp, %cs, %mvb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %last0 = arith.subi %cnt, %c1 : i64
      %ls = func.call @slot(%cp, %last0) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %z, %ls : !llvm.ptr, !llvm.ptr
    } else {
      %is48 = arith.cmpi eq, %k, %n48 : i64
      scf.if %is48 {
        %ip = layout.addr %n, @art_n48::@index[%c0] : !llvm.ptr
        func.call @setbyte(%ip, %b, %c0) : (!llvm.ptr, i64, i64) -> ()
      }
      llvm.store %z, %sp : !llvm.ptr, !llvm.ptr
    }
    %nc = arith.subi %cnt, %c1 : i64
    func.call @set_count(%n, %nc) : (!llvm.ptr, i64) -> ()
    %ki = arith.index_cast %k : i64 to index
    scf.index_switch %ki
    case 0 {
      %tm = func.call @term(%n) : (!llvm.ptr) -> !llvm.ptr
      %none = arith.cmpi eq, %nc, %c0 : i64
      %one = arith.cmpi eq, %nc, %c1 : i64
      %not = llvm.icmp "eq" %tm, %z : !llvm.ptr
      %merge = arith.andi %one, %not : i1
      scf.if %none {
        llvm.store %tm, %ref : !llvm.ptr, !llvm.ptr
        llvm.call @free(%n) : (!llvm.ptr) -> ()
      }
      scf.if %merge {
        func.call @collapse(%ref, %n) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      scf.yield
    }
    default {
      %lim = scf.index_switch %ki -> i64
      case 1 {
        scf.yield %c3 : i64
      }
      case 2 {
        scf.yield %c12 : i64
      }
      default {
        scf.yield %c37 : i64
      }
      %at = arith.cmpi eq, %nc, %lim : i64
      // A failed allocation keeps the larger node, which stays valid.
      scf.if %at {
        %s = func.call @shrink(%n) : (!llvm.ptr) -> !llvm.ptr
        %sok = llvm.icmp "ne" %s, %z : !llvm.ptr
        scf.if %sok {
          llvm.store %s, %ref : !llvm.ptr, !llvm.ptr
          llvm.call @free(%n) : (!llvm.ptr) -> ()
        }
      }
      scf.yield
    }
    return
  }

  // ---- lookup ---------------------------------------------------------------
  // Whether the stored prefix bytes of n (at depth d) agree with key, and
  // key reaches past the whole prefix.
  func.func private @pre_ok(%n: !llvm.ptr, %d: i64, %key: !llvm.ptr, %kl: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %pl = func.call @plen(%n) : (!llvm.ptr) -> i64
    %end = arith.addi %d, %pl : i64
    %fits = arith.cmpi ule, %end, %kl : i64
    %r = scf.if %fits -> (i1) {
      %lim = arith.minui %pl, %c8 : i64
      %pp = func.call @pre(%n) : (!llvm.ptr) -> !llvm.ptr
      %kd = llvm.getelementptr %key[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = llvm.call @memcmp(%pp, %kd, %lim) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  func.func @art_get(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %root = layout.load %t, @art::@root : !llvm.ptr -> !llvm.ptr
    // (node, depth, status: 2 descend, 1 found, 0 absent)
    %res:3 = scf.while (%n = %root, %d = %c0, %st = %c2) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
      %go = arith.cmpi eq, %st, %c2 : i64
      scf.condition(%go) %n, %d, %st : !llvm.ptr, i64, i64
    } do {
    ^bb0(%n1: !llvm.ptr, %d1: i64, %s1: i64):
      %isnull = llvm.icmp "eq" %n1, %z : !llvm.ptr
      %o:3 = scf.if %isnull -> (!llvm.ptr, i64, i64) {
        scf.yield %n1, %d1, %c0 : !llvm.ptr, i64, i64
      } else {
        %lf = func.call @is_leaf(%n1) : (!llvm.ptr) -> i1
        %o2:3 = scf.if %lf -> (!llvm.ptr, i64, i64) {
          %m = func.call @lmatch(%n1, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          %s = arith.select %m, %c1, %c0 : i64
          scf.yield %n1, %d1, %s : !llvm.ptr, i64, i64
        } else {
          %ok = func.call @pre_ok(%n1, %d1, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
          %o3:3 = scf.if %ok -> (!llvm.ptr, i64, i64) {
            %pl = func.call @plen(%n1) : (!llvm.ptr) -> i64
            %d2 = arith.addi %d1, %pl : i64
            %end = arith.cmpi eq, %d2, %kl : i64
            %o4:3 = scf.if %end -> (!llvm.ptr, i64, i64) {
              %tm = func.call @term(%n1) : (!llvm.ptr) -> !llvm.ptr
              scf.yield %tm, %d2, %c2 : !llvm.ptr, i64, i64
            } else {
              %b = func.call @byte(%key, %d2) : (!llvm.ptr, i64) -> i64
              %sp = func.call @find(%n1, %b) : (!llvm.ptr, i64) -> !llvm.ptr
              %has = llvm.icmp "ne" %sp, %z : !llvm.ptr
              %o5:3 = scf.if %has -> (!llvm.ptr, i64, i64) {
                %ch = llvm.load %sp : !llvm.ptr -> !llvm.ptr
                %d3 = arith.addi %d2, %c1 : i64
                scf.yield %ch, %d3, %c2 : !llvm.ptr, i64, i64
              } else {
                scf.yield %n1, %d2, %c0 : !llvm.ptr, i64, i64
              }
              scf.yield %o5#0, %o5#1, %o5#2 : !llvm.ptr, i64, i64
            }
            scf.yield %o4#0, %o4#1, %o4#2 : !llvm.ptr, i64, i64
          } else {
            scf.yield %n1, %d1, %c0 : !llvm.ptr, i64, i64
          }
          scf.yield %o3#0, %o3#1, %o3#2 : !llvm.ptr, i64, i64
        }
        scf.yield %o2#0, %o2#1, %o2#2 : !llvm.ptr, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : !llvm.ptr, i64, i64
    }
    %found = arith.cmpi eq, %res#2, %c1 : i64
    %wantv = llvm.icmp "ne" %out, %z : !llvm.ptr
    %store = arith.andi %found, %wantv : i1
    scf.if %store {
      %l = func.call @leaf(%res#0) : (!llvm.ptr) -> !llvm.ptr
      %v = layout.load %l, @art_leaf::@val : !llvm.ptr -> i64
      llvm.store %v, %out : i64, !llvm.ptr
    }
    return %res#2 : i64
  }

  // ---- insertion ------------------------------------------------------------
  // First index in [0, plen) where n's full prefix (at depth d) and key
  // differ, or min(plen, kl - d) when they agree that far.
  func.func private @mismatch(%n: !llvm.ptr, %d: i64, %key: !llvm.ptr, %kl: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %pl = func.call @plen(%n) : (!llvm.ptr) -> i64
    %left = arith.subi %kl, %d : i64
    %max = arith.minui %pl, %left : i64
    %lim = arith.minui %max, %c8 : i64
    %pp = func.call @pre(%n) : (!llvm.ptr) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %i = scf.while (%j = %c0) : (i64) -> i64 {
      %in = arith.cmpi ult, %j, %lim : i64
      %same = scf.if %in -> (i1) {
        %a = func.call @byte(%pp, %j) : (!llvm.ptr, i64) -> i64
        %kj = arith.addi %d, %j : i64
        %b = func.call @byte(%key, %kj) : (!llvm.ptr, i64) -> i64
        %e = arith.cmpi eq, %a, %b : i64
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%same) %j : i64
    } do {
    ^bb0(%j1: i64):
      %j2 = arith.addi %j1, %c1 : i64
      scf.yield %j2 : i64
    }
    %long = arith.cmpi ugt, %max, %c8 : i64
    %atlim = arith.cmpi eq, %i, %lim : i64
    %more = arith.andi %long, %atlim : i1
    %r = scf.if %more -> (i64) {
      %ml = func.call @min_leaf(%n) : (!llvm.ptr) -> !llvm.ptr
      %l = func.call @leaf(%ml) : (!llvm.ptr) -> !llvm.ptr
      %lk = func.call @lkey(%l) : (!llvm.ptr) -> !llvm.ptr
      %i2 = scf.while (%j = %c8) : (i64) -> i64 {
        %in = arith.cmpi ult, %j, %max : i64
        %same = scf.if %in -> (i1) {
          %kj = arith.addi %d, %j : i64
          %a = func.call @byte(%lk, %kj) : (!llvm.ptr, i64) -> i64
          %b = func.call @byte(%key, %kj) : (!llvm.ptr, i64) -> i64
          %e = arith.cmpi eq, %a, %b : i64
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%same) %j : i64
      } do {
      ^bb0(%j1: i64):
        %j2 = arith.addi %j1, %c1 : i64
        scf.yield %j2 : i64
      }
      scf.yield %i2 : i64
    } else {
      scf.yield %i : i64
    }
    return %r : i64
  }
  // *ref holds leaf p (at depth d) with another key: a Node4 over the
  // common part holding both leaves.  0 | -ENOMEM.
  func.func private @split_leaf(%ref: !llvm.ptr, %p: !llvm.ptr, %d: i64, %key: !llvm.ptr, %kl: i64, %val: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %l = func.call @leaf(%p) : (!llvm.ptr) -> !llvm.ptr
    %lk = func.call @lkey(%l) : (!llvm.ptr) -> !llvm.ptr
    %ll = layout.load %l, @art_leaf::@len : !llvm.ptr -> i64
    %m = arith.minui %ll, %kl : i64
    %i = scf.while (%j = %d) : (i64) -> i64 {
      %in = arith.cmpi ult, %j, %m : i64
      %same = scf.if %in -> (i1) {
        %a = func.call @byte(%lk, %j) : (!llvm.ptr, i64) -> i64
        %b = func.call @byte(%key, %j) : (!llvm.ptr, i64) -> i64
        %e = arith.cmpi eq, %a, %b : i64
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%same) %j : i64
    } do {
    ^bb0(%j1: i64):
      %j2 = arith.addi %j1, %c1 : i64
      scf.yield %j2 : i64
    }
    %n4 = layout.constant @ART_N4
    %nn = func.call @newnode(%n4) : (i64) -> !llvm.ptr
    %nl = func.call @mkleaf(%key, %kl, %val) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %b1 = llvm.icmp "eq" %nn, %z : !llvm.ptr
    %b2 = llvm.icmp "eq" %nl, %z : !llvm.ptr
    %bad = arith.ori %b1, %b2 : i1
    %r = scf.if %bad -> (i64) {
      scf.if %b1 {
      } else {
        llvm.call @free(%nn) : (!llvm.ptr) -> ()
      }
      scf.if %b2 {
      } else {
        func.call @lfree(%nl) : (!llvm.ptr) -> ()
      }
      scf.yield %enomem : i64
    } else {
      %pl = arith.subi %i, %d : i64
      func.call @set_plen(%nn, %pl) : (!llvm.ptr, i64) -> ()
      %cp = arith.minui %pl, %c8 : i64
      %pp = func.call @pre(%nn) : (!llvm.ptr) -> !llvm.ptr
      %kd = llvm.getelementptr %key[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mc = llvm.call @memcpy(%pp, %kd, %cp) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %newend = arith.cmpi eq, %i, %kl : i64
      scf.if %newend {
        func.call @set_term(%nn, %nl) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %b = func.call @byte(%key, %i) : (!llvm.ptr, i64) -> i64
        func.call @add_sorted(%nn, %b, %nl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      }
      %oldend = arith.cmpi eq, %i, %ll : i64
      scf.if %oldend {
        func.call @set_term(%nn, %p) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %b = func.call @byte(%lk, %i) : (!llvm.ptr, i64) -> i64
        func.call @add_sorted(%nn, %b, %p) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      }
      llvm.store %nn, %ref : !llvm.ptr, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Key and n's prefix (n at *ref, depth d) first differ at index m < plen:
  // a Node4 over the first m bytes holding n (prefix shortened) and the new
  // leaf.  0 | -ENOMEM.
  func.func private @split_prefix(%ref: !llvm.ptr, %n: !llvm.ptr, %d: i64, %m: i64, %key: !llvm.ptr, %kl: i64, %val: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n4 = layout.constant @ART_N4
    %nn = func.call @newnode(%n4) : (i64) -> !llvm.ptr
    %nl = func.call @mkleaf(%key, %kl, %val) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %b1 = llvm.icmp "eq" %nn, %z : !llvm.ptr
    %b2 = llvm.icmp "eq" %nl, %z : !llvm.ptr
    %bad = arith.ori %b1, %b2 : i1
    %r = scf.if %bad -> (i64) {
      scf.if %b1 {
      } else {
        llvm.call @free(%nn) : (!llvm.ptr) -> ()
      }
      scf.if %b2 {
      } else {
        func.call @lfree(%nl) : (!llvm.ptr) -> ()
      }
      scf.yield %enomem : i64
    } else {
      %pl = func.call @plen(%n) : (!llvm.ptr) -> i64
      func.call @set_plen(%nn, %m) : (!llvm.ptr, i64) -> ()
      %cm = arith.minui %m, %c8 : i64
      %pq = func.call @pre(%nn) : (!llvm.ptr) -> !llvm.ptr
      %kd = llvm.getelementptr %key[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %mc = llvm.call @memcpy(%pq, %kd, %cm) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %pp = func.call @pre(%n) : (!llvm.ptr) -> !llvm.ptr
      %m1 = arith.addi %m, %c1 : i64
      %npl = arith.subi %pl, %m1 : i64
      %short = arith.cmpi ule, %pl, %c8 : i64
      %bm = scf.if %short -> (i64) {
        %x = func.call @byte(%pp, %m) : (!llvm.ptr, i64) -> i64
        %src = llvm.getelementptr %pp[%m1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %mm = llvm.call @memmove(%pp, %src, %npl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %x : i64
      } else {
        %ml = func.call @min_leaf(%n) : (!llvm.ptr) -> !llvm.ptr
        %l = func.call @leaf(%ml) : (!llvm.ptr) -> !llvm.ptr
        %lk = func.call @lkey(%l) : (!llvm.ptr) -> !llvm.ptr
        %dm = arith.addi %d, %m : i64
        %x = func.call @byte(%lk, %dm) : (!llvm.ptr, i64) -> i64
        %dm1 = arith.addi %dm, %c1 : i64
        %src = llvm.getelementptr %lk[%dm1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %take = arith.minui %npl, %c8 : i64
        %mm = llvm.call @memcpy(%pp, %src, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %x : i64
      }
      func.call @set_plen(%n, %npl) : (!llvm.ptr, i64) -> ()
      func.call @add_sorted(%nn, %bm, %n) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %dm = arith.addi %d, %m : i64
      %end = arith.cmpi eq, %dm, %kl : i64
      scf.if %end {
        func.call @set_term(%nn, %nl) : (!llvm.ptr, !llvm.ptr) -> ()
      } else {
        %b = func.call @byte(%key, %dm) : (!llvm.ptr, i64) -> i64
        func.call @add_sorted(%nn, %b, %nl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      }
      llvm.store %nn, %ref : !llvm.ptr, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // One insertion step at inner node n (*ref, depth d): (next ref, next
  // depth, 2) to descend, else (ref, d, result).
  func.func private @put_inner(%ref: !llvm.ptr, %n: !llvm.ptr, %d: i64, %key: !llvm.ptr, %kl: i64, %val: i64) -> (!llvm.ptr, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pl = func.call @plen(%n) : (!llvm.ptr) -> i64
    %m = func.call @mismatch(%n, %d, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %diff = arith.cmpi ult, %m, %pl : i64
    %r:3 = scf.if %diff -> (!llvm.ptr, i64, i64) {
      %x = func.call @split_prefix(%ref, %n, %d, %m, %key, %kl, %val) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %ref, %d, %x : !llvm.ptr, i64, i64
    } else {
      %d2 = arith.addi %d, %pl : i64
      %end = arith.cmpi eq, %d2, %kl : i64
      %o:3 = scf.if %end -> (!llvm.ptr, i64, i64) {
        %tm = func.call @term(%n) : (!llvm.ptr) -> !llvm.ptr
        %none = llvm.icmp "eq" %tm, %z : !llvm.ptr
        %x = scf.if %none -> (i64) {
          %nl = func.call @mkleaf(%key, %kl, %val) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %ok = llvm.icmp "ne" %nl, %z : !llvm.ptr
          scf.if %ok {
            func.call @set_term(%n, %nl) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          %y = arith.select %ok, %c0, %enomem : i64
          scf.yield %y : i64
        } else {
          // The path matched every byte: the terminal leaf's key is key.
          %l = func.call @leaf(%tm) : (!llvm.ptr) -> !llvm.ptr
          layout.store %val, %l, @art_leaf::@val : i64, !llvm.ptr
          scf.yield %c1 : i64
        }
        scf.yield %ref, %d, %x : !llvm.ptr, i64, i64
      } else {
        %b = func.call @byte(%key, %d2) : (!llvm.ptr, i64) -> i64
        %sp = func.call @find(%n, %b) : (!llvm.ptr, i64) -> !llvm.ptr
        %has = llvm.icmp "ne" %sp, %z : !llvm.ptr
        %o2:3 = scf.if %has -> (!llvm.ptr, i64, i64) {
          %d3 = arith.addi %d2, %c1 : i64
          scf.yield %sp, %d3, %c2 : !llvm.ptr, i64, i64
        } else {
          %nl = func.call @mkleaf(%key, %kl, %val) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %ok = llvm.icmp "ne" %nl, %z : !llvm.ptr
          %x = scf.if %ok -> (i64) {
            %a = func.call @add_child(%ref, %n, %b, %nl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
            %aok = arith.cmpi eq, %a, %c0 : i64
            scf.if %aok {
            } else {
              func.call @lfree(%nl) : (!llvm.ptr) -> ()
            }
            scf.yield %a : i64
          } else {
            scf.yield %enomem : i64
          }
          scf.yield %ref, %d, %x : !llvm.ptr, i64, i64
        }
        scf.yield %o2#0, %o2#1, %o2#2 : !llvm.ptr, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : !llvm.ptr, i64, i64
    }
    return %r#0, %r#1, %r#2 : !llvm.ptr, i64, i64
  }
  func.func @art_put(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64, %val: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c255 = arith.constant 255 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lo = arith.cmpi uge, %kl, %c1 : i64
    %hi = arith.cmpi ule, %kl, %c255 : i64
    %valid = arith.andi %lo, %hi : i1
    %r = scf.if %valid -> (i64) {
      %root = layout.addr %t, @art::@root : !llvm.ptr
      %res:3 = scf.while (%ref = %root, %d = %c0, %st = %c2) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
        %go = arith.cmpi eq, %st, %c2 : i64
        scf.condition(%go) %ref, %d, %st : !llvm.ptr, i64, i64
      } do {
      ^bb0(%ref1: !llvm.ptr, %d1: i64, %s1: i64):
        %n = llvm.load %ref1 : !llvm.ptr -> !llvm.ptr
        %isnull = llvm.icmp "eq" %n, %z : !llvm.ptr
        %o:3 = scf.if %isnull -> (!llvm.ptr, i64, i64) {
          %nl = func.call @mkleaf(%key, %kl, %val) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %ok = llvm.icmp "ne" %nl, %z : !llvm.ptr
          scf.if %ok {
            llvm.store %nl, %ref1 : !llvm.ptr, !llvm.ptr
          }
          %x = arith.select %ok, %c0, %enomem : i64
          scf.yield %ref1, %d1, %x : !llvm.ptr, i64, i64
        } else {
          %lf = func.call @is_leaf(%n) : (!llvm.ptr) -> i1
          %o2:3 = scf.if %lf -> (!llvm.ptr, i64, i64) {
            %m = func.call @lmatch(%n, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
            %x = scf.if %m -> (i64) {
              %l = func.call @leaf(%n) : (!llvm.ptr) -> !llvm.ptr
              layout.store %val, %l, @art_leaf::@val : i64, !llvm.ptr
              scf.yield %c1 : i64
            } else {
              %y = func.call @split_leaf(%ref1, %n, %d1, %key, %kl, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
              scf.yield %y : i64
            }
            scf.yield %ref1, %d1, %x : !llvm.ptr, i64, i64
          } else {
            %p:3 = func.call @put_inner(%ref1, %n, %d1, %key, %kl, %val) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64)
            scf.yield %p#0, %p#1, %p#2 : !llvm.ptr, i64, i64
          }
          scf.yield %o2#0, %o2#1, %o2#2 : !llvm.ptr, i64, i64
        }
        scf.yield %o#0, %o#1, %o#2 : !llvm.ptr, i64, i64
      }
      %new = arith.cmpi eq, %res#2, %c0 : i64
      scf.if %new {
        %n0 = layout.load %t, @art::@n : !llvm.ptr -> i64
        %n1 = arith.addi %n0, %c1 : i64
        layout.store %n1, %t, @art::@n : i64, !llvm.ptr
      }
      scf.yield %res#2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // ---- deletion -------------------------------------------------------------
  // One deletion step at inner node n (*ref, depth d): (next ref, next
  // depth, 2) to descend, else (ref, d, 1 removed | 0 absent).
  func.func private @del_inner(%ref: !llvm.ptr, %n: !llvm.ptr, %d: i64, %key: !llvm.ptr, %kl: i64) -> (!llvm.ptr, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = func.call @pre_ok(%n, %d, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %r:3 = scf.if %ok -> (!llvm.ptr, i64, i64) {
      %pl = func.call @plen(%n) : (!llvm.ptr) -> i64
      %d2 = arith.addi %d, %pl : i64
      %end = arith.cmpi eq, %d2, %kl : i64
      %o:3 = scf.if %end -> (!llvm.ptr, i64, i64) {
        %tm = func.call @term(%n) : (!llvm.ptr) -> !llvm.ptr
        %has = llvm.icmp "ne" %tm, %z : !llvm.ptr
        %x = scf.if %has -> (i64) {
          %m = func.call @lmatch(%tm, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          scf.if %m {
            func.call @set_term(%n, %z) : (!llvm.ptr, !llvm.ptr) -> ()
            func.call @lfree(%tm) : (!llvm.ptr) -> ()
            %k = func.call @kind(%n) : (!llvm.ptr) -> i64
            %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
            %n4 = layout.constant @ART_N4
            %is4 = arith.cmpi eq, %k, %n4 : i64
            %one = arith.cmpi eq, %cnt, %c1 : i64
            %merge = arith.andi %is4, %one : i1
            scf.if %merge {
              func.call @collapse(%ref, %n) : (!llvm.ptr, !llvm.ptr) -> ()
            }
          }
          %y = arith.select %m, %c1, %c0 : i64
          scf.yield %y : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %ref, %d, %x : !llvm.ptr, i64, i64
      } else {
        %b = func.call @byte(%key, %d2) : (!llvm.ptr, i64) -> i64
        %sp = func.call @find(%n, %b) : (!llvm.ptr, i64) -> !llvm.ptr
        %has = llvm.icmp "ne" %sp, %z : !llvm.ptr
        %o2:3 = scf.if %has -> (!llvm.ptr, i64, i64) {
          %ch = llvm.load %sp : !llvm.ptr -> !llvm.ptr
          %lf = func.call @is_leaf(%ch) : (!llvm.ptr) -> i1
          %o3:3 = scf.if %lf -> (!llvm.ptr, i64, i64) {
            %m = func.call @lmatch(%ch, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
            scf.if %m {
              func.call @remove_child(%ref, %n, %b, %sp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
              func.call @lfree(%ch) : (!llvm.ptr) -> ()
            }
            %y = arith.select %m, %c1, %c0 : i64
            scf.yield %ref, %d, %y : !llvm.ptr, i64, i64
          } else {
            %d3 = arith.addi %d2, %c1 : i64
            scf.yield %sp, %d3, %c2 : !llvm.ptr, i64, i64
          }
          scf.yield %o3#0, %o3#1, %o3#2 : !llvm.ptr, i64, i64
        } else {
          scf.yield %ref, %d, %c0 : !llvm.ptr, i64, i64
        }
        scf.yield %o2#0, %o2#1, %o2#2 : !llvm.ptr, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : !llvm.ptr, i64, i64
    } else {
      scf.yield %ref, %d, %c0 : !llvm.ptr, i64, i64
    }
    return %r#0, %r#1, %r#2 : !llvm.ptr, i64, i64
  }
  func.func @art_del(%t: !llvm.ptr, %key: !llvm.ptr, %kl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %root = layout.addr %t, @art::@root : !llvm.ptr
    %res:3 = scf.while (%ref = %root, %d = %c0, %st = %c2) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
      %go = arith.cmpi eq, %st, %c2 : i64
      scf.condition(%go) %ref, %d, %st : !llvm.ptr, i64, i64
    } do {
    ^bb0(%ref1: !llvm.ptr, %d1: i64, %s1: i64):
      %n = llvm.load %ref1 : !llvm.ptr -> !llvm.ptr
      %isnull = llvm.icmp "eq" %n, %z : !llvm.ptr
      %o:3 = scf.if %isnull -> (!llvm.ptr, i64, i64) {
        scf.yield %ref1, %d1, %c0 : !llvm.ptr, i64, i64
      } else {
        %lf = func.call @is_leaf(%n) : (!llvm.ptr) -> i1
        %o2:3 = scf.if %lf -> (!llvm.ptr, i64, i64) {
          %m = func.call @lmatch(%n, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
          scf.if %m {
            llvm.store %z, %ref1 : !llvm.ptr, !llvm.ptr
            func.call @lfree(%n) : (!llvm.ptr) -> ()
          }
          %x = arith.select %m, %c1, %c0 : i64
          scf.yield %ref1, %d1, %x : !llvm.ptr, i64, i64
        } else {
          %p:3 = func.call @del_inner(%ref1, %n, %d1, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> (!llvm.ptr, i64, i64)
          scf.yield %p#0, %p#1, %p#2 : !llvm.ptr, i64, i64
        }
        scf.yield %o2#0, %o2#1, %o2#2 : !llvm.ptr, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : !llvm.ptr, i64, i64
    }
    %gone = arith.cmpi eq, %res#2, %c1 : i64
    scf.if %gone {
      %n0 = layout.load %t, @art::@n : !llvm.ptr -> i64
      %n1 = arith.subi %n0, %c1 : i64
      layout.store %n1, %t, @art::@n : i64, !llvm.ptr
    }
    return %res#2 : i64
  }

  // ---- iteration ------------------------------------------------------------
  func.func private @frame(%fs: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @art_frame
    %o = arith.muli %i, %sz : i64
    %f = llvm.getelementptr %fs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %f : !llvm.ptr
  }
  // Pushes frame (n, depth, pos, tb, term) at index sp.
  func.func private @push(%fs: !llvm.ptr, %sp: i64, %n: !llvm.ptr, %d: i64, %pos: i64, %tb: i64, %term: i64) {
    %f = func.call @frame(%fs, %sp) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %n, %f, @art_frame::@node : !llvm.ptr, !llvm.ptr
    layout.store %d, %f, @art_frame::@depth : i64, !llvm.ptr
    layout.store %pos, %f, @art_frame::@pos : i64, !llvm.ptr
    layout.store %tb, %f, @art_frame::@tb : i64, !llvm.ptr
    layout.store %term, %f, @art_frame::@term : i64, !llvm.ptr
    return
  }
  // Where inner node n (reached at depth d along the lower bound lo) lies
  // relative to lo: (0, _) every key below is < lo; (1, _) every key below
  // is >= lo; (2, b) keys below agree with lo through the prefix and the
  // children from byte b = lo[d + plen] on may hold keys >= lo.
  func.func private @bound(%n: !llvm.ptr, %d: i64, %lo: !llvm.ptr, %lol: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %pl = func.call @plen(%n) : (!llvm.ptr) -> i64
    %pp = func.call @pre(%n) : (!llvm.ptr) -> !llvm.ptr
    %long = arith.cmpi ugt, %pl, %c8 : i64
    %lk = scf.if %long -> (!llvm.ptr) {
      %ml = func.call @min_leaf(%n) : (!llvm.ptr) -> !llvm.ptr
      %l = func.call @leaf(%ml) : (!llvm.ptr) -> !llvm.ptr
      %k = func.call @lkey(%l) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %k : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    // (index, verdict: 3 undecided)
    %w:2 = scf.while (%i = %c0, %v = %c3) : (i64, i64) -> (i64, i64) {
      %und = arith.cmpi eq, %v, %c3 : i64
      %in = arith.cmpi ult, %i, %pl : i64
      %go = arith.andi %und, %in : i1
      scf.condition(%go) %i, %v : i64, i64
    } do {
    ^bb0(%i1: i64, %v1: i64):
      %pos = arith.addi %d, %i1 : i64
      %past = arith.cmpi uge, %pos, %lol : i64
      %nv = scf.if %past -> (i64) {
        scf.yield %c1 : i64
      } else {
        %stored = arith.cmpi ult, %i1, %c8 : i64
        %pb = scf.if %stored -> (i64) {
          %x = func.call @byte(%pp, %i1) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = func.call @byte(%lk, %pos) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        %lb = func.call @byte(%lo, %pos) : (!llvm.ptr, i64) -> i64
        %lt = arith.cmpi ult, %pb, %lb : i64
        %gt = arith.cmpi ugt, %pb, %lb : i64
        %a = arith.select %gt, %c1, %c3 : i64
        %b = arith.select %lt, %c0, %a : i64
        scf.yield %b : i64
      }
      %i2 = arith.addi %i1, %c1 : i64
      scf.yield %i2, %nv : i64, i64
    }
    %und = arith.cmpi eq, %w#1, %c3 : i64
    %d2 = arith.addi %d, %pl : i64
    %past = arith.cmpi uge, %d2, %lol : i64
    %rest = arith.select %past, %c1, %c2 : i64
    %v = arith.select %und, %rest, %w#1 : i64
    %tight = arith.cmpi eq, %v, %c2 : i64
    %tb = scf.if %tight -> (i64) {
      %x = func.call @byte(%lo, %d2) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %v, %tb : i64, i64
  }
  // Visits tagged leaf p: (status: 0 go on, 1 stop; visited 0 or 1).
  func.func private @visit(%p: !llvm.ptr, %tight: i1, %lo: !llvm.ptr, %lol: i64, %pfx: i64, %cb: !llvm.ptr, %cx: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %l = func.call @leaf(%p) : (!llvm.ptr) -> !llvm.ptr
    %k = func.call @lkey(%l) : (!llvm.ptr) -> !llvm.ptr
    %kl = layout.load %l, @art_leaf::@len : !llvm.ptr -> i64
    %below = scf.if %tight -> (i1) {
      %c = func.call @kcmp(%k, %kl, %lo, %lol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %b = arith.cmpi slt, %c, %c0 : i64
      scf.yield %b : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r:2 = scf.if %below -> (i64, i64) {
      scf.yield %c0, %c0 : i64, i64
    } else {
      // Keys >= lo come in order: the first one without the prefix ends
      // the prefix's range.
      %long = arith.cmpi uge, %kl, %pfx : i64
      %inpfx = scf.if %long -> (i1) {
        %c = llvm.call @memcmp(%k, %lo, %pfx) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %e = arith.cmpi eq, %c, %z32 : i32
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %o:2 = scf.if %inpfx -> (i64, i64) {
        %v = layout.load %l, @art_leaf::@val : !llvm.ptr -> i64
        %x = llvm.call %cb(%cx, %k, %kl, %v) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %stop = arith.cmpi ne, %x, %c0 : i64
        %s = arith.select %stop, %c1, %c0 : i64
        scf.yield %s, %c1 : i64, i64
      } else {
        scf.yield %c1, %c0 : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }
  func.func @art_scan(%t: !llvm.ptr, %lo: !llvm.ptr, %lol: i64, %pfx: i64, %cb: !llvm.ptr, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c256 = arith.constant 256 : i64
    %cm1 = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t1 = arith.constant true
    %nf = layout.constant @ART_FRAMES
    %fsz = layout.size @art_frame
    %bytes = arith.muli %nf, %fsz : i64
    %fs = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %nofs = llvm.icmp "eq" %fs, %z : !llvm.ptr
    %r = scf.if %nofs -> (i64) {
      scf.yield %enomem : i64
    } else {
      %root = layout.load %t, @art::@root : !llvm.ptr -> !llvm.ptr
      // (pending node, its depth, pending reached along lo, frames,
      // visited, stop)
      %w:6 = scf.while (%pn = %root, %pd = %c0, %pt = %t1, %sp = %c0, %cnt = %c0, %stop = %c0) : (!llvm.ptr, i64, i1, i64, i64, i64) -> (!llvm.ptr, i64, i1, i64, i64, i64) {
        %hasp = llvm.icmp "ne" %pn, %z : !llvm.ptr
        %hasf = arith.cmpi ugt, %sp, %c0 : i64
        %work = arith.ori %hasp, %hasf : i1
        %run = arith.cmpi eq, %stop, %c0 : i64
        %go = arith.andi %work, %run : i1
        scf.condition(%go) %pn, %pd, %pt, %sp, %cnt, %stop : !llvm.ptr, i64, i1, i64, i64, i64
      } do {
      ^bb0(%pn1: !llvm.ptr, %pd1: i64, %pt1: i1, %sp1: i64, %cnt1: i64, %st1: i64):
        %hasp = llvm.icmp "ne" %pn1, %z : !llvm.ptr
        %o:6 = scf.if %hasp -> (!llvm.ptr, i64, i1, i64, i64, i64) {
          %lf = func.call @is_leaf(%pn1) : (!llvm.ptr) -> i1
          %o2:3 = scf.if %lf -> (i64, i64, i64) {
            %v:2 = func.call @visit(%pn1, %pt1, %lo, %lol, %pfx, %cb, %cx) : (!llvm.ptr, i1, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
            %cnt2 = arith.addi %cnt1, %v#1 : i64
            scf.yield %sp1, %cnt2, %v#0 : i64, i64, i64
          } else {
            %pl = func.call @plen(%pn1) : (!llvm.ptr) -> i64
            %d2 = arith.addi %pd1, %pl : i64
            %b:2 = scf.if %pt1 -> (i64, i64) {
              %x:2 = func.call @bound(%pn1, %pd1, %lo, %lol) : (!llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64)
              scf.yield %x#0, %x#1 : i64, i64
            } else {
              scf.yield %c1, %c0 : i64, i64
            }
            %skip = arith.cmpi eq, %b#0, %c0 : i64
            %tight = arith.cmpi eq, %b#0, %c2 : i64
            %sp2 = scf.if %skip -> (i64) {
              scf.yield %sp1 : i64
            } else {
              %pos = arith.select %tight, %b#1, %c0 : i64
              %tb = arith.select %tight, %b#1, %cm1 : i64
              %tm = arith.select %tight, %c0, %c1 : i64
              func.call @push(%fs, %sp1, %pn1, %d2, %pos, %tb, %tm) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> ()
              %s = arith.addi %sp1, %c1 : i64
              scf.yield %s : i64
            }
            scf.yield %sp2, %cnt1, %st1 : i64, i64, i64
          }
          scf.yield %z, %c0, %t1, %o2#0, %o2#1, %o2#2 : !llvm.ptr, i64, i1, i64, i64, i64
        } else {
          %top = arith.subi %sp1, %c1 : i64
          %f = func.call @frame(%fs, %top) : (!llvm.ptr, i64) -> !llvm.ptr
          %fn = layout.load %f, @art_frame::@node : !llvm.ptr -> !llvm.ptr
          %fd = layout.load %f, @art_frame::@depth : !llvm.ptr -> i64
          %ft = layout.load %f, @art_frame::@term : !llvm.ptr -> i64
          %dot = arith.cmpi ne, %ft, %c0 : i64
          %o3:6 = scf.if %dot -> (!llvm.ptr, i64, i1, i64, i64, i64) {
            layout.store %c0, %f, @art_frame::@term : i64, !llvm.ptr
            %tm = func.call @term(%fn) : (!llvm.ptr) -> !llvm.ptr
            %fls = arith.constant false
            scf.yield %tm, %fd, %fls, %sp1, %cnt1, %st1 : !llvm.ptr, i64, i1, i64, i64, i64
          } else {
            %fp = layout.load %f, @art_frame::@pos : !llvm.ptr -> i64
            %ftb = layout.load %f, @art_frame::@tb : !llvm.ptr -> i64
            %nb, %nc = func.call @next(%fn, %fp) : (!llvm.ptr, i64) -> (i64, !llvm.ptr)
            %done = arith.cmpi eq, %nb, %c256 : i64
            %o4:6 = scf.if %done -> (!llvm.ptr, i64, i1, i64, i64, i64) {
              %fls = arith.constant false
              scf.yield %z, %c0, %fls, %top, %cnt1, %st1 : !llvm.ptr, i64, i1, i64, i64, i64
            } else {
              %nb1 = arith.addi %nb, %c1 : i64
              layout.store %nb1, %f, @art_frame::@pos : i64, !llvm.ptr
              %cd = arith.addi %fd, %c1 : i64
              %ct = arith.cmpi eq, %nb, %ftb : i64
              scf.yield %nc, %cd, %ct, %sp1, %cnt1, %st1 : !llvm.ptr, i64, i1, i64, i64, i64
            }
            scf.yield %o4#0, %o4#1, %o4#2, %o4#3, %o4#4, %o4#5 : !llvm.ptr, i64, i1, i64, i64, i64
          }
          scf.yield %o3#0, %o3#1, %o3#2, %o3#3, %o3#4, %o3#5 : !llvm.ptr, i64, i1, i64, i64, i64
        }
        scf.yield %o#0, %o#1, %o#2, %o#3, %o#4, %o#5 : !llvm.ptr, i64, i1, i64, i64, i64
      }
      llvm.call @free(%fs) : (!llvm.ptr) -> ()
      scf.yield %w#4 : i64
    }
    return %r : i64
  }

  // ---- lifetime -------------------------------------------------------------
  func.func @art_new() -> !llvm.ptr {
    %sz = layout.size @art
    %t = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    return %t : !llvm.ptr
  }
  // Detaches one child of inner node n (the last of a Node4/Node16, the
  // first of a Node48/Node256); null when none is left.
  func.func private @take(%n: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %k = func.call @kind(%n) : (!llvm.ptr) -> i64
    %n48 = layout.constant @ART_N48
    %small = arith.cmpi ult, %k, %n48 : i64
    %r = scf.if %small -> (!llvm.ptr) {
      %cnt = func.call @count(%n) : (!llvm.ptr) -> i64
      %some = arith.cmpi ugt, %cnt, %c0 : i64
      %x = scf.if %some -> (!llvm.ptr) {
        %kp, %cp = func.call @karr(%n) : (!llvm.ptr) -> (!llvm.ptr, !llvm.ptr)
        %last = arith.subi %cnt, %c1 : i64
        %sp = func.call @slot(%cp, %last) : (!llvm.ptr, i64) -> !llvm.ptr
        %c = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        func.call @set_count(%n, %last) : (!llvm.ptr, i64) -> ()
        scf.yield %c : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      %b, %c = func.call @next(%n, %c0) : (!llvm.ptr, i64) -> (i64, !llvm.ptr)
      %some = arith.cmpi ult, %b, %c256 : i64
      scf.if %some {
        %sp = func.call @find(%n, %b) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %z, %sp : !llvm.ptr, !llvm.ptr
        %is48 = arith.cmpi eq, %k, %n48 : i64
        scf.if %is48 {
          %ip = layout.addr %n, @art_n48::@index[%c0] : !llvm.ptr
          func.call @setbyte(%ip, %b, %c0) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      scf.yield %c : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Frees the tree without allocating: entering an inner node frees its
  // terminal leaf and reuses that slot as the link to the parent; children
  // are detached one at a time; an emptied node is freed and the walk
  // returns to its parent.  O(n) for Node4/Node16, O(256) per child of a
  // Node48/Node256.
  func.func @art_free(%t: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %root = layout.load %t, @art::@root : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %root, %z : !llvm.ptr
    scf.if %has {
      %lf = func.call @is_leaf(%root) : (!llvm.ptr) -> i1
      scf.if %lf {
        func.call @lfree(%root) : (!llvm.ptr) -> ()
      } else {
        func.call @enter(%root, %z) : (!llvm.ptr, !llvm.ptr) -> ()
        %e = scf.while (%n = %root) : (!llvm.ptr) -> !llvm.ptr {
          %go = llvm.icmp "ne" %n, %z : !llvm.ptr
          scf.condition(%go) %n : !llvm.ptr
        } do {
        ^bb0(%n1: !llvm.ptr):
          %c = func.call @take(%n1) : (!llvm.ptr) -> !llvm.ptr
          %none = llvm.icmp "eq" %c, %z : !llvm.ptr
          %nx = scf.if %none -> (!llvm.ptr) {
            %up = func.call @term(%n1) : (!llvm.ptr) -> !llvm.ptr
            llvm.call @free(%n1) : (!llvm.ptr) -> ()
            scf.yield %up : !llvm.ptr
          } else {
            %clf = func.call @is_leaf(%c) : (!llvm.ptr) -> i1
            %x = scf.if %clf -> (!llvm.ptr) {
              func.call @lfree(%c) : (!llvm.ptr) -> ()
              scf.yield %n1 : !llvm.ptr
            } else {
              func.call @enter(%c, %n1) : (!llvm.ptr, !llvm.ptr) -> ()
              scf.yield %c : !llvm.ptr
            }
            scf.yield %x : !llvm.ptr
          }
          scf.yield %nx : !llvm.ptr
        }
      }
    }
    llvm.call @free(%t) : (!llvm.ptr) -> ()
    return
  }
  // art_free: frees n's terminal leaf and links n to its parent instead.
  func.func private @enter(%n: !llvm.ptr, %parent: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %tm = func.call @term(%n) : (!llvm.ptr) -> !llvm.ptr
    %ht = llvm.icmp "ne" %tm, %z : !llvm.ptr
    scf.if %ht {
      func.call @lfree(%tm) : (!llvm.ptr) -> ()
    }
    func.call @set_term(%n, %parent) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }
}
