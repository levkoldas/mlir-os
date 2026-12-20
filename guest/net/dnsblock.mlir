// Resolver blocklist: the policy dns_query (net/dns.mlir) applies before
// its cache and before any packet leaves.  guest/net/dns_blocklist.txt (the
// URLhaus malware-distribution hosts) is compiled at build time, for both
// images, by `r0-gen dnsblock` into build/out/gen/dns_blocklist.mlir: the
// key table @dns_block_key in Eytzinger order (Khuong & Morin, ACM JEA 22,
// 2017; searched by lib/sort/eytzinger.mlir), the names (@dns_block_off,
// @dns_block_names) and an Xor8 filter over the keys (@dns_block_filter, an
// instance of lib/container/xor8filter.mlir; Graf & Lemire, "Xor Filters:
// Faster and Smaller Than Bloom and Cuckoo Filters", ACM JEA 25, 2020).
// A listed name blocks itself and every name below it, like a DNS Response
// Policy Zone holding both "name" and "*.name" QNAME triggers
// (draft-vixie-dnsop-dns-rpz §5.1); names compare ASCII case-insensitively
// (RFC 4343) and one trailing dot is ignored.
//
//   dns_blocked(name, namelen) -> 1 listed (the name or a parent domain is
//       on the blocklist) | 0 (also for an empty or > 253-byte name)
//
// key(s) = fnv1a64 of the lower-cased bytes of s in reverse order, so one
// right-to-left pass over the query name yields the key of every suffix
// that starts at a label: at each '.' the running hash is the key of the
// labels to its right.  Each such suffix costs one filter probe (one mix64
// and three byte loads in a 1.23 N + 32 byte table); only a filter hit
// (every listed suffix, otherwise probability 2^-8) is confirmed exactly by
// an Eytzinger search of the keys and a byte compare of the stored name, so the
// answer has no false positives.  Time: O(namelen + labels) plus, per
// filter hit, O(log N + namelen).  Space: the generated tables (8 (N + 1) bytes
// of keys, 4 (N + 1) of offsets, the names, 1.23 N + 32 of fingerprints);
// no allocation, no state, callable from any context.
module {
  llvm.mlir.global external constant @dns_block_count() : i64
  llvm.mlir.global external constant @dns_block_key() : !llvm.array<0 x i64>
  llvm.mlir.global external constant @dns_block_off() : !llvm.array<0 x i32>
  llvm.mlir.global external constant @dns_block_names() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @dns_block_filter() : !llvm.struct<(i64, i64, ptr)>
  llvm.func @xor8_contains(!llvm.ptr, i64) -> i64
  llvm.func @ez_search(!llvm.ptr, i64, i64) -> i64

  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %w = arith.extui %b : i8 to i64
    return %w : i64
  }

  // ASCII case folding (RFC 4343 §3).
  func.func private @lower(%c: i64) -> i64 {
    %cA = arith.constant 65 : i64
    %cZ = arith.constant 90 : i64
    %c32 = arith.constant 32 : i64
    %ge = arith.cmpi uge, %c, %cA : i64
    %le = arith.cmpi ule, %c, %cZ : i64
    %up = arith.andi %ge, %le : i1
    %l = arith.ori %c, %c32 : i64
    %r = arith.select %up, %l, %c : i64
    return %r : i64
  }

  // 1 when s[0, len) (any case) is the listed name whose key is h.
  func.func private @exact(%h: i64, %s: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @dns_block_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %keys = llvm.mlir.addressof @dns_block_key : !llvm.ptr
    %k = llvm.call @ez_search(%keys, %n, %h) : (!llvm.ptr, i64, i64) -> i64
    %in = arith.cmpi sgt, %k, %c0 : i64
    %r = scf.if %in -> (i64) {
      // Entry k's name is names[off[k - 1], off[k]).
      %offs = llvm.mlir.addressof @dns_block_off : !llvm.ptr
      %km1 = arith.subi %k, %c1 : i64
      %op = llvm.getelementptr %offs[%km1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %o0 = llvm.load %op : !llvm.ptr -> i32
      %op1 = llvm.getelementptr %offs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %o1 = llvm.load %op1 : !llvm.ptr -> i32
      %start = arith.extui %o0 : i32 to i64
      %end = arith.extui %o1 : i32 to i64
      %elen = arith.subi %end, %start : i64
      %samel = arith.cmpi eq, %elen, %len : i64
      %r1 = scf.if %samel -> (i64) {
        %names = llvm.mlir.addressof @dns_block_names : !llvm.ptr
        %e = llvm.getelementptr %names[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %diff = scf.for %j = %c0 to %len step %c1 iter_args(%d = %c0) -> (i64) : i64 {
          %a = func.call @ldb(%s, %j) : (!llvm.ptr, i64) -> i64
          %al = func.call @lower(%a) : (i64) -> i64
          %b = func.call @ldb(%e, %j) : (!llvm.ptr, i64) -> i64
          %x = arith.xori %al, %b : i64
          %d1 = arith.ori %d, %x : i64
          scf.yield %d1 : i64
        }
        %eq = arith.cmpi eq, %diff, %c0 : i64
        %v = arith.extui %eq : i1 to i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Filter probe, then the exact check on a hit.
  func.func private @probe(%h: i64, %s: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %f = llvm.mlir.addressof @dns_block_filter : !llvm.ptr
    %m = llvm.call @xor8_contains(%f, %h) : (!llvm.ptr, i64) -> i64
    %maybe = arith.cmpi ne, %m, %c0 : i64
    %r = scf.if %maybe -> (i64) {
      %x = func.call @exact(%h, %s, %len) : (i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @dns_blocked(%name: !llvm.ptr, %n0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c46 = arith.constant 46 : i64
    %c253 = arith.constant 253 : i64
    %basis = arith.constant -3750763034362895579 : i64
    %prime = arith.constant 1099511628211 : i64
    // One trailing dot (an absolute name) is ignored.
    %some = arith.cmpi sgt, %n0, %c0 : i64
    %n = scf.if %some -> (i64) {
      %li = arith.subi %n0, %c1 : i64
      %ch = func.call @ldb(%name, %li) : (!llvm.ptr, i64) -> i64
      %dot = arith.cmpi eq, %ch, %c46 : i64
      %nn = arith.select %dot, %li, %n0 : i64
      scf.yield %nn : i64
    } else {
      scf.yield %c0 : i64
    }
    %empty = arith.cmpi eq, %n, %c0 : i64
    %long = arith.cmpi sgt, %n, %c253 : i64
    %bad = arith.ori %empty, %long : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %c0 : i64
    } else {
      // Right to left; at each '.', probe the labels to its right.
      %w:3 = scf.while (%i = %n, %h = %basis, %hit = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
        %left = arith.cmpi ugt, %i, %c0 : i64
        %none = arith.cmpi eq, %hit, %c0 : i64
        %go = arith.andi %left, %none : i1
        scf.condition(%go) %i, %h, %hit : i64, i64, i64
      } do {
      ^bb0(%i1: i64, %h1: i64, %hit1: i64):
        %i2 = arith.subi %i1, %c1 : i64
        %ch = func.call @ldb(%name, %i2) : (!llvm.ptr, i64) -> i64
        %c = func.call @lower(%ch) : (i64) -> i64
        %dot = arith.cmpi eq, %c, %c46 : i64
        %hit2 = scf.if %dot -> (i64) {
          %suf = llvm.getelementptr %name[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %slen = arith.subi %n, %i1 : i64
          %p = func.call @probe(%h1, %suf, %slen) : (i64, !llvm.ptr, i64) -> i64
          scf.yield %p : i64
        } else {
          scf.yield %c0 : i64
        }
        %x = arith.xori %h1, %c : i64
        %h2 = arith.muli %x, %prime : i64
        scf.yield %i2, %h2, %hit2 : i64, i64, i64
      }
      // The whole name, unless a parent domain already matched.
      %found = arith.cmpi ne, %w#2, %c0 : i64
      %all = scf.if %found -> (i64) {
        scf.yield %c1 : i64
      } else {
        %p = func.call @probe(%w#1, %name, %n) : (i64, !llvm.ptr, i64) -> i64
        scf.yield %p : i64
      }
      scf.yield %all : i64
    }
    return %r : i64
  }
}
