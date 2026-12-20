// Toeplitz hash (Microsoft "Receive-Side Scaling" specification; virtio
// 1.3 §5.1.6.4.3.1): for every set input bit k (most significant bit of
// byte 0 first), XOR in the 32-bit window of the key that starts at key
// bit k.  The hash is linear in the input over GF(2), so it splits per
// input byte: hash(in) = XOR over i of T[i][in[i]], where T[i][v] is the
// XOR of the windows of the bits set in v at byte position i.  Building T
// for `maxin` positions is O(maxin * 256) (each entry is an earlier entry
// XOR one window: T[i][v] = T[i][v without its lowest set bit] ^ window of
// that bit), after which a hash costs one table load per input byte
// instead of eight conditional XORs (the table-driven form used by DPDK's
// rte_thash and by NIC drivers that predict RSS queues in software).
//
// Production caller: net/netdrv.mlir predicts the receive queue pair the
// device steers a flow to (the flow's owner) from the transmit direction's
// reversed tuple, with the key and hash types the device accepted.
//
// API:
//   toeplitz_build(tab: u32[maxin * 256], key, keylen, maxin)
//       key bits beyond keylen count as zero; maxin * 8 + 32 bits of key
//       are needed for exact windows (40-byte keys cover 36 input bytes:
//       the IPv6 4-tuple)
//   toeplitz_hash(tab, in, len) -> 32-bit hash (len <= maxin)
//
// Complexity: build O(maxin * 256) time; hash O(len); space 1 KiB per
// input byte position.
module {
  // Key bits [k, k + 32) as a 32-bit value; bytes beyond keylen are 0.
  func.func private @window(%key: !llvm.ptr, %keylen: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %byte = arith.shrui %k, %c3 : i64
    // Five bytes cover a 32-bit window at any bit offset.
    %w = scf.for %j = %c0 to %c5 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %bi = arith.addi %byte, %j : i64
      %in = arith.cmpi ult, %bi, %keylen : i64
      %b = scf.if %in -> (i64) {
        %p = llvm.getelementptr %key[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v8 = llvm.load %p : !llvm.ptr -> i8
        %v = arith.extui %v8 : i8 to i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %sh = arith.shli %acc, %c8 : i64
      %n = arith.ori %sh, %b : i64
      scf.yield %n : i64
    }
    // w holds 40 bits; the window starts (k & 7) bits below the top.
    %bit = arith.andi %k, %c7 : i64
    %down = arith.subi %c8, %bit : i64
    %r = arith.shrui %w, %down : i64
    %r32 = arith.andi %r, %m32 : i64
    return %r32 : i64
  }

  func.func @toeplitz_build(%tab: !llvm.ptr, %key: !llvm.ptr, %keylen: i64, %maxin: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %z32 = arith.constant 0 : i32
    %wins = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %maxin step %c1 : i64 {
      %base = arith.muli %i, %c256 : i64
      %row = llvm.getelementptr %tab[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      // wins[p]: window of the bit with value 1 << p of byte i (bit 7 is
      // the byte's first, most significant, input bit).
      scf.for %p = %c0 to %c8 step %c1 : i64 {
        %i8 = arith.muli %i, %c8 : i64
        %msb = arith.subi %c7, %p : i64
        %k = arith.addi %i8, %msb : i64
        %w = func.call @window(%key, %keylen, %k) : (!llvm.ptr, i64, i64) -> i64
        %wp = llvm.getelementptr %wins[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %w, %wp : i64, !llvm.ptr
      }
      llvm.store %z32, %row : i32, !llvm.ptr
      scf.for %v = %c1 to %c256 step %c1 : i64 {
        %vm1 = arith.subi %v, %c1 : i64
        %rest = arith.andi %v, %vm1 : i64
        %low = arith.xori %v, %rest : i64
        %p = math.cttz %low : i64
        %pp = llvm.getelementptr %row[%rest] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %prev = llvm.load %pp : !llvm.ptr -> i32
        %wp = llvm.getelementptr %wins[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %w = llvm.load %wp : !llvm.ptr -> i64
        %w32 = arith.trunci %w : i64 to i32
        %x = arith.xori %prev, %w32 : i32
        %d = llvm.getelementptr %row[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %x, %d : i32, !llvm.ptr
      }
    }
    return
  }

  func.func @toeplitz_hash(%tab: !llvm.ptr, %in: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %z32 = arith.constant 0 : i32
    %h = scf.for %i = %c0 to %len step %c1 iter_args(%acc = %z32) -> (i32) : i64 {
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %p : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %base = arith.muli %i, %c256 : i64
      %idx = arith.addi %base, %b : i64
      %tp = llvm.getelementptr %tab[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %t = llvm.load %tp : !llvm.ptr -> i32
      %x = arith.xori %acc, %t : i32
      scf.yield %x : i32
    }
    %r = arith.extui %h : i32 to i64
    return %r : i64
  }
}
