// Reference Toeplitz hash (Microsoft RSS specification; virtio 1.3
// §5.1.6.5.7) for checking the hashes a virtio-net device reports and the
// queue pair it steers to: for every set input bit k (MSB first), XOR in
// the 32-bit key window starting at key bit k; O(len * 8) bit steps.
//   t_toeplitz(key, keylen, input, len) -> 32-bit hash
//   t_toeplitz_v4(key, keylen, saddr, daddr, sport, dport, ports) -> hash
//       over the network-order {saddr, daddr[, sport, dport]} (host-order
//       arguments; ports = 0 hashes the addresses only)
module {
  func.func private @key_bit(%key: !llvm.ptr, %keylen: i64, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %byte = arith.shrui %i, %c3 : i64
    %in = arith.cmpi ult, %byte, %keylen : i64
    %r = scf.if %in -> (i64) {
      %p = llvm.getelementptr %key[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %p : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %bi = arith.andi %i, %c7 : i64
      %sh = arith.subi %c7, %bi : i64
      %x = arith.shrui %b, %sh : i64
      %y = arith.andi %x, %c1 : i64
      scf.yield %y : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @t_toeplitz(%key: !llvm.ptr, %keylen: i64, %in: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %v0 = scf.for %i = %c0 to %c32 step %c1 iter_args(%v = %c0) -> (i64) : i64 {
      %b = func.call @key_bit(%key, %keylen, %i) : (!llvm.ptr, i64, i64) -> i64
      %s = arith.shli %v, %c1 : i64
      %n = arith.ori %s, %b : i64
      scf.yield %n : i64
    }
    %res:2 = scf.for %j = %c0 to %len step %c1 iter_args(%h = %c0, %w = %v0) -> (i64, i64) : i64 {
      %p = llvm.getelementptr %in[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %p : !llvm.ptr -> i8
      %byte = arith.extui %b8 : i8 to i64
      %r:2 = scf.for %k = %c0 to %c8 step %c1 iter_args(%h1 = %h, %w1 = %w) -> (i64, i64) : i64 {
        %sh = arith.subi %c7, %k : i64
        %x = arith.shrui %byte, %sh : i64
        %bit = arith.andi %x, %c1 : i64
        %set = arith.cmpi ne, %bit, %c0 : i64
        %hx = arith.xori %h1, %w1 : i64
        %h2 = arith.select %set, %hx, %h1 : i64
        %j8 = arith.muli %j, %c8 : i64
        %pos0 = arith.addi %j8, %k : i64
        %pos = arith.addi %pos0, %c32 : i64
        %kb = func.call @key_bit(%key, %keylen, %pos) : (!llvm.ptr, i64, i64) -> i64
        %ws = arith.shli %w1, %c1 : i64
        %wn = arith.ori %ws, %kb : i64
        %w2 = arith.andi %wn, %m32 : i64
        scf.yield %h2, %w2 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    return %res#0 : i64
  }

  func.func private @st_be(%p: !llvm.ptr, %off: i64, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %rem = arith.subi %n, %i : i64
      %rem1 = arith.subi %rem, %c1 : i64
      %sh = arith.muli %rem1, %c8 : i64
      %x = arith.shrui %v, %sh : i64
      %b = arith.trunci %x : i64 to i8
      %o = arith.addi %off, %i : i64
      %q = llvm.getelementptr %p[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %q : i8, !llvm.ptr
    }
    return
  }

  func.func @t_toeplitz_v4(%key: !llvm.ptr, %keylen: i64, %saddr: i64, %daddr: i64, %sport: i64, %dport: i64, %ports: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %in = llvm.alloca %c12 x i8 : (i64) -> !llvm.ptr
    func.call @st_be(%in, %c0, %saddr, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @st_be(%in, %c4, %daddr, %c4) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @st_be(%in, %c8, %sport, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    func.call @st_be(%in, %c10, %dport, %c2) : (!llvm.ptr, i64, i64, i64) -> ()
    %len = arith.select %ports, %c12, %c8 : i64
    %h = func.call @t_toeplitz(%key, %keylen, %in, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %h : i64
  }
}
