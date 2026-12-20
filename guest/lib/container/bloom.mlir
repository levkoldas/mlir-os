// Blocked Bloom filter: approximate membership in a growing set of u64
// keys (Putze, Sanders, Singler, "Cache-, Hash- and Space-Efficient Bloom
// Filters", ACM JEA 14, 2009: blocked Bloom filters; one cache line
// per block as in Lang, Neumann, Boncz, Kemper, "Performance-Optimal
// Filtering: Bloom Overtakes Cuckoo at High Throughput", VLDB 2019).  No
// false negatives; deletions are not supported (a deleted key's bits stay
// set, so it keeps answering "maybe").  The mutable counterpart of the
// immutable xor8 filter (xor8filter.mlir); its user is the object store's
// deduplication fingerprint pre-check (store/store_log.mlir st_fp_find).
//
//   bloom_new(expected, bits_per_key) -> ptr   null: expected >= 2^32,
//                                              bits_per_key not in 1..64,
//                                              or no memory
//   bloom_add(f, key)                          O(k)
//   bloom_maybe(f, key) -> i1                  0: key never added; O(k)
//   bloom_full(f) -> i1                        more adds than expected:
//                                              the caller rebuilds bigger
//   bloom_free(f)                              f may be null
//
// Representation (@bloom, guest/layout/bloom.mlir): nblocks 512-bit
// blocks, nblocks = max(ceil(expected * bits_per_key / 512), 64), so the
// array is at least one page and therefore page- and line-aligned.  A key
// touches one block: h = mix64(key) (splitmix64 finaliser,
// guest/lib/hash/mix.mlir); the block is ((h >> 32) * nblocks) >> 32
// (Lemire's multiply-shift range reduction, no division; nblocks < 2^32);
// its k bit positions inside the block are consecutive 9-bit slices of
// the word stream w_1 = mix64(h), w_{j+1} = mix64(w_j), seven slices per
// word.  Independent slices, not Kirsch-Mitzenmacher double hashing
// g_i = a + i b mod 512 (Kirsch, Mitzenmacher, ESA 2006): inside one
// 512-bit block that leaves only 2^17 (a, b) patterns, and patterns
// sharing b overlap in k - 1 bits; measured on the store benchmark
// (fpbloom_test) at 20 bits per key it gave 839 ppm false positives
// against the model's 440.  A lookup ANDs the k bits without an early
// exit, all inside the one line.
//
// k = clamp(round(0.6 * bits_per_key), 1, 16): the optimum of a blocked
// filter lies below the ln 2 * c of a classic Bloom filter (Putze et
// al.).  False-positive rate at n = expected keys from their model (the
// keys per 512-bit block Poisson distributed with mean 512 / c, each
// block a classic filter), against a classic filter with the same k:
// c = 8, k = 5: 2.31% (2.17%);  c = 10, k = 6: 0.96% (0.84%);  c = 12,
// k = 7: 0.41% (0.33%);  c = 16, k = 10: 0.082% (0.047%).
// Space: c bits per expected key (+ the 64-block floor).  Time: 2 +
// floor(k / 7) mix64 and k accesses to one cache line per add or lookup.
//
// Concurrency: a blocked Bloom filter only ever sets bits, so bloom_add
// sets each bit with an atomic OR (lock or) and counts with an atomic add,
// and bloom_maybe reads each word with a relaxed atomic load: adds and
// lookups from any number of CPUs need no lock (no false negative for a
// key whose bloom_add returned before the lookup started; a lookup
// concurrent with its key's add may see some of its bits).  bloom_new and
// bloom_free are not concurrent with the others.
module {
  llvm.func @mix64(i64) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  func.func @bloom_new(%expected: i64, %bpk: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c64 = arith.constant 64 : i64
    %c511 = arith.constant 511 : i64
    %lim = arith.constant 4294967296 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %okn = arith.cmpi ult, %expected, %lim : i64
    %okb0 = arith.cmpi uge, %bpk, %c1 : i64
    %okb1 = arith.cmpi ule, %bpk, %c64 : i64
    %okb = arith.andi %okb0, %okb1 : i1
    %ok = arith.andi %okn, %okb : i1
    %r = scf.if %ok -> (!llvm.ptr) {
      %cap = arith.maxui %expected, %c1 : i64
      %bits = arith.muli %cap, %bpk : i64
      %bits1 = arith.addi %bits, %c511 : i64
      %nb0 = arith.shrui %bits1, %c9 : i64
      %minb = layout.constant @BLOOM_MIN_BLOCKS
      %nb = arith.maxui %nb0, %minb : i64
      %k3 = arith.muli %bpk, %c3 : i64
      %k3r = arith.addi %k3, %c2 : i64
      %k0 = arith.divui %k3r, %c5 : i64
      %kmax = layout.constant @BLOOM_MAX_K
      %k1 = arith.minui %k0, %kmax : i64
      %k = arith.maxui %k1, %c1 : i64
      %ssz = layout.size @bloom
      %f = llvm.call @alloc_zeroed(%ssz) : (i64) -> !llvm.ptr
      %bytes = arith.shli %nb, %c6 : i64
      %blk = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %nof = llvm.icmp "eq" %f, %null : !llvm.ptr
      %nob = llvm.icmp "eq" %blk, %null : !llvm.ptr
      %bad = arith.ori %nof, %nob : i1
      %x = scf.if %bad -> (!llvm.ptr) {
        llvm.call @free(%f) : (!llvm.ptr) -> ()
        llvm.call @free(%blk) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        layout.store %blk, %f, @bloom::@blocks : !llvm.ptr, !llvm.ptr
        layout.store %nb, %f, @bloom::@nblocks : i64, !llvm.ptr
        layout.store %k, %f, @bloom::@k : i64, !llvm.ptr
        layout.store %cap, %f, @bloom::@cap : i64, !llvm.ptr
        scf.yield %f : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // The block of hash h (multiply-shift range reduction of h[32..63]).
  func.func private @bloom_block(%f: !llvm.ptr, %h: i64) -> !llvm.ptr {
    %c32 = arith.constant 32 : i64
    %c3 = arith.constant 3 : i64
    %nb = layout.load %f, @bloom::@nblocks : !llvm.ptr -> i64
    %blk = layout.load %f, @bloom::@blocks : !llvm.ptr -> !llvm.ptr
    %hi = arith.shrui %h, %c32 : i64
    %m = arith.muli %hi, %nb : i64
    %idx = arith.shrui %m, %c32 : i64
    %w = arith.shli %idx, %c3 : i64
    %p = llvm.getelementptr %blk[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // The k bit positions of key: bit set (add) or test (lookup) of each
  // 9-bit slice of the word stream w_1 = mix64(h), w_{j+1} = mix64(w_j),
  // seven slices per word.  Returns the AND of the probed bits (shifted
  // into bit 0) before an add; an add sets them.
  func.func private @bloom_probe(%f: !llvm.ptr, %key: i64, %set: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c63 = arith.constant 63 : i64
    %c511 = arith.constant 511 : i64
    %all = arith.constant -1 : i64
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %blk = func.call @bloom_block(%f, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %w0 = llvm.call @mix64(%h) : (i64) -> i64
    %k = layout.load %f, @bloom::@k : !llvm.ptr -> i64
    %e:4 = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %all, %src = %w0, %w = %w0, %left = %c7) -> (i64, i64, i64, i64) : i64 {
      %pos = arith.andi %w, %c511 : i64
      %wi = arith.shrui %pos, %c6 : i64
      %bi = arith.andi %pos, %c63 : i64
      %wp = llvm.getelementptr %blk[%wi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %word = scf.if %set -> (i64) {
        %bit = arith.shli %c1, %bi : i64
        %old = llvm.atomicrmw _or %wp, %bit monotonic : !llvm.ptr, i64
        scf.yield %old : i64
      } else {
        %cur = llvm.load %wp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.yield %cur : i64
      }
      %s = arith.shrui %word, %bi : i64
      %acc1 = arith.andi %acc, %s : i64
      %left1 = arith.subi %left, %c1 : i64
      %spent = arith.cmpi eq, %left1, %c0 : i64
      %nx:3 = scf.if %spent -> (i64, i64, i64) {
        %n = llvm.call @mix64(%src) : (i64) -> i64
        scf.yield %n, %n, %c7 : i64, i64, i64
      } else {
        %rest = arith.shrui %w, %c9 : i64
        scf.yield %src, %rest, %left1 : i64, i64, i64
      }
      scf.yield %acc1, %nx#0, %nx#1, %nx#2 : i64, i64, i64, i64
    }
    %b = arith.andi %e#0, %c1 : i64
    %r = arith.cmpi ne, %b, %c0 : i64
    return %r : i1
  }

  func.func @bloom_add(%f: !llvm.ptr, %key: i64) {
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %was = func.call @bloom_probe(%f, %key, %t) : (!llvm.ptr, i64, i1) -> i1
    %np = layout.addr %f, @bloom::@n : !llvm.ptr
    %o = llvm.atomicrmw add %np, %c1 monotonic : !llvm.ptr, i64
    return
  }

  func.func @bloom_maybe(%f: !llvm.ptr, %key: i64) -> i1 {
    %false = arith.constant false
    %r = func.call @bloom_probe(%f, %key, %false) : (!llvm.ptr, i64, i1) -> i1
    return %r : i1
  }

  func.func @bloom_full(%f: !llvm.ptr) -> i1 {
    %np = layout.addr %f, @bloom::@n : !llvm.ptr
    %n = llvm.load %np atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %cap = layout.load %f, @bloom::@cap : !llvm.ptr -> i64
    %r = arith.cmpi ugt, %n, %cap : i64
    return %r : i1
  }

  func.func @bloom_free(%f: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %f, %null : !llvm.ptr
    scf.if %has {
      %blk = layout.load %f, @bloom::@blocks : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%blk) : (!llvm.ptr) -> ()
      llvm.call @free(%f) : (!llvm.ptr) -> ()
    }
    return
  }
}
