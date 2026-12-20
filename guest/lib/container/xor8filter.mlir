// Xor8 filter query: approximate membership in an immutable set of
// distinct u64 keys (Graf & Lemire, "Xor Filters: Faster and Smaller Than
// Bloom and Cuckoo Filters", ACM JEA 25, 2020).  No false negatives; false
// positive rate 2^-8; ~9.84 bits per key.  Filters are built on the host
// by `r0-gen dnsblock` (compiler/tools/r0-gen: 3-hypergraph peeling); its
// instance @dns_block_filter is the resolver blocklist prefilter
// (net/dnsblock.mlir).
//
//   xor8_contains(ptr self, i64 key) -> i64   1 maybe present, 0 absent
//
// Instance: @xor8 (guest/layout/bloom.mlir) {seed, block (entries per
// third), fingerprints (3 * block bytes)}.
// h = mix64(key + seed) (guest/lib/hash/mix.mlir); fingerprint = low byte
// of h ^ (h >> 32); the three slots are reduce(h), block + reduce(rotl(h,
// 21)), 2 block + reduce(rotl(h, 42)) with reduce(x, m) = (u32(x) * m) >>
// 32 (Lemire's multiply-shift range reduction).  A key is present when the
// xor of its three fingerprints equals its own.
// Time: O(1) per query (one mix64, three byte loads).
module {
  llvm.func @mix64(i64) -> i64

  func.func private @rotl(%x: i64, %r: i64) -> i64 {
    %c64 = arith.constant 64 : i64
    %a = arith.shli %x, %r : i64
    %s = arith.subi %c64, %r : i64
    %b = arith.shrui %x, %s : i64
    %o = arith.ori %a, %b : i64
    return %o : i64
  }

  // Slot of hash h in third w (0..2), as an absolute index.
  func.func private @slot(%h: i64, %w: i64, %block: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c21 = arith.constant 21 : i64
    %c32 = arith.constant 32 : i64
    %mask = arith.constant 4294967295 : i64
    %r = arith.muli %w, %c21 : i64
    %is0 = arith.cmpi eq, %w, %c0 : i64
    %rot = scf.if %is0 -> (i64) {
      scf.yield %h : i64
    } else {
      %x = func.call @rotl(%h, %r) : (i64, i64) -> i64
      scf.yield %x : i64
    }
    %lo = arith.andi %rot, %mask : i64
    %m = arith.muli %lo, %block : i64
    %red = arith.shrui %m, %c32 : i64
    %base = arith.muli %w, %block : i64
    %i = arith.addi %red, %base : i64
    return %i : i64
  }

  func.func private @fingerprint(%h: i64) -> i8 {
    %c32 = arith.constant 32 : i64
    %s = arith.shrui %h, %c32 : i64
    %x = arith.xori %h, %s : i64
    %f = arith.trunci %x : i64 to i8
    return %f : i8
  }

  func.func @xor8_contains(%self: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %seed = layout.load %self, @xor8::@seed : !llvm.ptr -> i64
    %block = layout.load %self, @xor8::@block : !llvm.ptr -> i64
    %fp = layout.load %self, @xor8::@fp : !llvm.ptr -> !llvm.ptr
    %ks = arith.addi %key, %seed : i64
    %h = llvm.call @mix64(%ks) : (i64) -> i64
    %f = func.call @fingerprint(%h) : (i64) -> i8
    %i0 = func.call @slot(%h, %c0, %block) : (i64, i64, i64) -> i64
    %i1 = func.call @slot(%h, %c1, %block) : (i64, i64, i64) -> i64
    %i2 = func.call @slot(%h, %c2, %block) : (i64, i64, i64) -> i64
    %p0 = llvm.getelementptr %fp[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p1 = llvm.getelementptr %fp[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %fp[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %f0 = llvm.load %p0 : !llvm.ptr -> i8
    %f1 = llvm.load %p1 : !llvm.ptr -> i8
    %f2 = llvm.load %p2 : !llvm.ptr -> i8
    %x01 = arith.xori %f0, %f1 : i8
    %x = arith.xori %x01, %f2 : i8
    %hit = arith.cmpi eq, %x, %f : i8
    %r = arith.extui %hit : i1 to i64
    return %r : i64
  }
}
