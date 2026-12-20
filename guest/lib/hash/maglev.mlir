// Maglev consistent hashing (D. E. Eisenbud et al., "Maglev: A Fast and
// Reliable Software Network Load Balancer", NSDI 2016, §3.4, Pseudocode
// 1): fills a lookup table of m entries with backend indices 0 .. n - 1 so
// that (a) every backend owns floor(m / n) or ceil(m / n) entries (each
// round of the population loop gives every backend exactly one entry), and
// (b) changing the backend set moves few entries (minimal disruption):
// backend i walks its own permutation of the table, offset_i + j * skip_i
// (mod m), and claims the next free entry in it once per round, so an
// entry's owner depends mostly on the backends' own permutations, not on
// how many others there are.
//
// The permutation of backend i comes from two independent mixes of its
// key (mix64 of the key and of the key xor a constant; lib/hash/mix.mlir):
// offset = h1 mod m, and skip must be coprime with m so the walk visits
// every entry: for a prime m (the paper's choice, e.g. 65537) skip = h2
// mod (m - 1) + 1, for a power of two m (virtio-net's RSS indirection
// table, §5.1.6.5.7.1, at most 128 entries) skip = an odd value in
// [1, m - 1].  Other m are refused.  Keys are the backend indices mixed
// with `seed`, so the same (seed, i) is the same backend in every table.
//
// Production callers: the virtio-net RSS indirection table and the
// transmit flow-owner table of multiqueue without RSS (net/netdrv.mlir),
// so a change of the active queue-pair count re-steers few flows.
//
// API:
//   maglev_fill(table: u16[m], m, n, seed) -> 0 | -EINVAL (n < 1, n >
//       65535, m < n, m > 2^24, m not a power of two and not prime) |
//       -ENOMEM
//
// Complexity: O(m log m) expected time for the population loop (the
// paper's bound: the expected number of probes of the last entries
// follows the coupon-collector argument), O(m^2) worst case; O(n) extra
// space (offset, skip and next per backend) besides the table.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @mix64(i64) -> i64

  // True when m >= 2 is prime (trial division, O(sqrt m); m <= 2^24).
  func.func private @prime(%m: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r:2 = scf.while (%d = %c2, %ok = %c1) : (i64, i64) -> (i64, i64) {
      %dd = arith.muli %d, %d : i64
      %in = arith.cmpi ule, %dd, %m : i64
      %good = arith.cmpi ne, %ok, %c0 : i64
      %more = arith.andi %in, %good : i1
      scf.condition(%more) %d, %ok : i64, i64
    } do {
    ^bb0(%d: i64, %ok: i64):
      %rem = arith.remui %m, %d : i64
      %div = arith.cmpi eq, %rem, %c0 : i64
      %o = arith.select %div, %c0, %ok : i64
      %d1 = arith.addi %d, %c1 : i64
      scf.yield %d1, %o : i64, i64
    }
    %big = arith.cmpi uge, %m, %c2 : i64
    %p = arith.cmpi ne, %r#1, %c0 : i64
    %res = arith.andi %big, %p : i1
    return %res : i1
  }

  func.func @maglev_fill(%table: !llvm.ptr, %m: i64, %n: i64, %seed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %maxn = arith.constant 65535 : i64
    %maxm = arith.constant 16777216 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %gold = arith.constant -7046029254386353131 : i64
    %salt = arith.constant 6148914691236517205 : i64
    %free16 = arith.constant -1 : i16
    %null = llvm.mlir.zero : !llvm.ptr
    %m1 = arith.subi %m, %c1 : i64
    %pa = arith.andi %m, %m1 : i64
    %pow2 = arith.cmpi eq, %pa, %c0 : i64
    %isprime = func.call @prime(%m) : (i64) -> i1
    %shape = arith.ori %pow2, %isprime : i1
    %n1 = arith.cmpi uge, %n, %c1 : i64
    %n2 = arith.cmpi ule, %n, %maxn : i64
    %fits = arith.cmpi uge, %m, %n : i64
    %small = arith.cmpi ule, %m, %maxm : i64
    %v0 = arith.andi %n1, %n2 : i1
    %v1 = arith.andi %v0, %fits : i1
    %v2 = arith.andi %v1, %small : i1
    %valid = arith.andi %v2, %shape : i1
    %r = scf.if %valid -> (i64) {
      // offset[i], skip[i], next[i]: three words per backend.
      %words = arith.muli %n, %c3 : i64
      %bytes = arith.muli %words, %c8 : i64
      %st = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %st, %null : !llvm.ptr
      %rr = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %ki = arith.muli %i, %gold : i64
          %key = arith.xori %ki, %seed : i64
          %h1 = func.call @mix64(%key) : (i64) -> i64
          %ks = arith.xori %key, %salt : i64
          %h2 = func.call @mix64(%ks) : (i64) -> i64
          %off = arith.remui %h1, %m : i64
          %skip = scf.if %pow2 -> (i64) {
            // An odd value in [1, m - 1] (m >= 2), or 1 when m = 1.
            %o = arith.ori %h2, %c1 : i64
            %s = arith.andi %o, %m1 : i64
            %z = arith.cmpi eq, %s, %c0 : i64
            %s1 = arith.select %z, %c1, %s : i64
            scf.yield %s1 : i64
          } else {
            %s = arith.remui %h2, %m1 : i64
            %s1 = arith.addi %s, %c1 : i64
            scf.yield %s1 : i64
          }
          %b = arith.muli %i, %c3 : i64
          %po = llvm.getelementptr %st[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %off, %po : i64, !llvm.ptr
          %ps = llvm.getelementptr %po[1] : (!llvm.ptr) -> !llvm.ptr, i64
          llvm.store %skip, %ps : i64, !llvm.ptr
          %pn = llvm.getelementptr %po[2] : (!llvm.ptr) -> !llvm.ptr, i64
          llvm.store %c0, %pn : i64, !llvm.ptr
        }
        scf.for %e = %c0 to %m step %c1 : i64 {
          %p = llvm.getelementptr %table[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          llvm.store %free16, %p : i16, !llvm.ptr
        }
        // Rounds: each backend claims the next free entry of its
        // permutation, until every entry is taken.
        %filled = scf.while (%f = %c0) : (i64) -> i64 {
          %more = arith.cmpi ult, %f, %m : i64
          scf.condition(%more) %f : i64
        } do {
        ^bb0(%f: i64):
          %f2 = scf.for %i = %c0 to %n step %c1 iter_args(%ff = %f) -> (i64) : i64 {
            %left = arith.cmpi ult, %ff, %m : i64
            %fo = scf.if %left -> (i64) {
              %b = arith.muli %i, %c3 : i64
              %po = llvm.getelementptr %st[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %off = llvm.load %po : !llvm.ptr -> i64
              %ps = llvm.getelementptr %po[1] : (!llvm.ptr) -> !llvm.ptr, i64
              %skip = llvm.load %ps : !llvm.ptr -> i64
              %pn = llvm.getelementptr %po[2] : (!llvm.ptr) -> !llvm.ptr, i64
              %j0 = llvm.load %pn : !llvm.ptr -> i64
              // First free entry at permutation position >= j0.
              %pos:2 = scf.while (%j = %j0) : (i64) -> (i64, i64) {
                %js = arith.muli %j, %skip : i64
                %jm = arith.remui %js, %m : i64
                %c = arith.addi %off, %jm : i64
                %cm = arith.remui %c, %m : i64
                %pe = llvm.getelementptr %table[%cm] : (!llvm.ptr, i64) -> !llvm.ptr, i16
                %v = llvm.load %pe : !llvm.ptr -> i16
                %taken = arith.cmpi ne, %v, %free16 : i16
                scf.condition(%taken) %j, %cm : i64, i64
              } do {
              ^bb0(%j: i64, %cm: i64):
                %j1 = arith.addi %j, %c1 : i64
                scf.yield %j1 : i64
              }
              %pe = llvm.getelementptr %table[%pos#1] : (!llvm.ptr, i64) -> !llvm.ptr, i16
              %i16 = arith.trunci %i : i64 to i16
              llvm.store %i16, %pe : i16, !llvm.ptr
              %jn = arith.addi %pos#0, %c1 : i64
              llvm.store %jn, %pn : i64, !llvm.ptr
              %f1 = arith.addi %ff, %c1 : i64
              scf.yield %f1 : i64
            } else {
              scf.yield %ff : i64
            }
            scf.yield %fo : i64
          }
          scf.yield %f2 : i64
        }
        llvm.call @free(%st) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
