// Base32 encoder/decoder, RFC 4648 sec. 6 (alphabet A-Z 2-7, '=' padding).
//
// API:
//   b32_encode(in, n, out) -> i64
//       encodes n bytes in 5-byte groups to 8 characters each, padding the
//       last group with '='; returns the output length 8 * ceil(n / 5)
//   b32_decode(in, n, out) -> i64
//       decoded byte count, or -1 if n is not a multiple of 8, a character
//       is outside A-Z / 2-7 (lowercase is rejected), anything but '='
//       follows the first '=', the pad count is not one of 0/1/3/4/6, or
//       the unused trailing bits are non-zero
//
// Complexity: O(n) time, O(1) extra space.  out needs 8 * ceil(n / 5)
// bytes for encode and 5 * n / 8 for decode.
module {
  llvm.mlir.global internal constant @b32_alpha("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")

  func.func @b32_encode(%in: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %pad = arith.constant 61 : i8
    %alpha = llvm.mlir.addressof @b32_alpha : !llvm.ptr
    %r:2 = scf.while (%i = %c0, %o = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      scf.condition(%more) %i, %o : i64, i64
    } do {
    ^bb0(%i: i64, %o: i64):
      %left = arith.subi %n, %i : i64
      %full = arith.cmpi uge, %left, %c5 : i64
      %chunk = arith.select %full, %c5, %left : i64
      // Up to 40 bits of the group, first byte most significant.
      %acc = scf.for %k = %c0 to %chunk step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %ik = arith.addi %i, %k : i64
        %bp = llvm.getelementptr %in[%ik] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b8 = llvm.load %bp : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        %sh = arith.shli %a, %c8 : i64
        %na = arith.ori %sh, %b : i64
        scf.yield %na : i64
      }
      %bits = arith.muli %chunk, %c8 : i64
      %bits4 = arith.addi %bits, %c4 : i64
      %nch = arith.divui %bits4, %c5 : i64
      scf.for %k = %c0 to %nch step %c1 : i64 {
        // rem = bits still unconsumed; the last symbol is zero-filled.
        %k5 = arith.muli %k, %c5 : i64
        %rem = arith.subi %bits, %k5 : i64
        %short = arith.cmpi slt, %rem, %c5 : i64
        %rm5 = arith.subi %rem, %c5 : i64
        %rsh = arith.select %short, %c0, %rm5 : i64
        %down = arith.shrui %acc, %rsh : i64
        %fill = arith.subi %c5, %rem : i64
        %lsh = arith.select %short, %fill, %c0 : i64
        %up = arith.shli %down, %lsh : i64
        %idx = arith.andi %up, %c31 : i64
        %cp = llvm.getelementptr %alpha[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch = llvm.load %cp : !llvm.ptr -> i8
        %ok = arith.addi %o, %k : i64
        %dp = llvm.getelementptr %out[%ok] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %ch, %dp : i8, !llvm.ptr
      }
      %pad_from = arith.addi %o, %nch : i64
      %o8 = arith.addi %o, %c8 : i64
      scf.for %j = %pad_from to %o8 step %c1 : i64 {
        %dp = llvm.getelementptr %out[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %pad, %dp : i8, !llvm.ptr
      }
      %ni = arith.addi %i, %chunk : i64
      scf.yield %ni, %o8 : i64, i64
    }
    return %r#1 : i64
  }

  // 1 if byte c is in the alphabet A-Z / 2-7.
  func.func private @b32_valid(%c: i8) -> i1 {
    %cA = arith.constant 65 : i64
    %cZ = arith.constant 90 : i64
    %c2 = arith.constant 50 : i64
    %c7 = arith.constant 55 : i64
    %w = arith.extsi %c : i8 to i64
    %ge_a = arith.cmpi uge, %w, %cA : i64
    %le_z = arith.cmpi ule, %w, %cZ : i64
    %letter = arith.andi %ge_a, %le_z : i1
    %ge_2 = arith.cmpi uge, %w, %c2 : i64
    %le_7 = arith.cmpi ule, %w, %c7 : i64
    %digit = arith.andi %ge_2, %le_7 : i1
    %r = arith.ori %letter, %digit : i1
    return %r : i1
  }

  func.func @b32_decode(%in: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c65 = arith.constant 65 : i64
    %c90 = arith.constant 90 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %pad = arith.constant 61 : i8
    %false = arith.constant false
    %true = arith.constant true
    %nrem = arith.remui %n, %c8 : i64
    %aligned = arith.cmpi eq, %nrem, %c0 : i64
    %res = scf.if %aligned -> (i64) {
      // Data length: index of the first non-alphabet byte (or n).
      %dlen = scf.while (%i = %c0) : (i64) -> i64 {
        %in_range = arith.cmpi ult, %i, %n : i64
        %go = scf.if %in_range -> (i1) {
          %cp = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ch = llvm.load %cp : !llvm.ptr -> i8
          %v = func.call @b32_valid(%ch) : (i8) -> i1
          scf.yield %v : i1
        } else {
          scf.yield %false : i1
        }
        scf.condition(%go) %i : i64
      } do {
      ^bb0(%i: i64):
        %ni = arith.addi %i, %c1 : i64
        scf.yield %ni : i64
      }
      %no_pad = arith.cmpi eq, %dlen, %n : i64
      %ok = scf.if %no_pad -> (i1) {
        scf.yield %true : i1
      } else {
        %sp = llvm.getelementptr %in[%dlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %sc = llvm.load %sp : !llvm.ptr -> i8
        %is_pad = arith.cmpi eq, %sc, %pad : i8
        %pad_ok = scf.if %is_pad -> (i1) {
          // The rest must be all '=', with the count fixed by dlen mod 8.
          %pend = scf.while (%j = %dlen) : (i64) -> i64 {
            %in_range = arith.cmpi ult, %j, %n : i64
            %go = scf.if %in_range -> (i1) {
              %cp = llvm.getelementptr %in[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %ch = llvm.load %cp : !llvm.ptr -> i8
              %eq = arith.cmpi eq, %ch, %pad : i8
              scf.yield %eq : i1
            } else {
              scf.yield %false : i1
            }
            scf.condition(%go) %j : i64
          } do {
          ^bb0(%j: i64):
            %nj = arith.addi %j, %c1 : i64
            scf.yield %nj : i64
          }
          %all_pad = arith.cmpi eq, %pend, %n : i64
          %npad = arith.subi %n, %dlen : i64
          %r = arith.remui %dlen, %c8 : i64
          %r0 = arith.cmpi eq, %r, %c0 : i64
          %r2 = arith.cmpi eq, %r, %c2 : i64
          %r4 = arith.cmpi eq, %r, %c4 : i64
          %r5 = arith.cmpi eq, %r, %c5 : i64
          %r7 = arith.cmpi eq, %r, %c7 : i64
          %e0 = arith.select %r0, %c0, %cm1 : i64
          %e2 = arith.select %r2, %c6, %e0 : i64
          %e4 = arith.select %r4, %c4, %e2 : i64
          %e5 = arith.select %r5, %c3, %e4 : i64
          %want = arith.select %r7, %c1, %e5 : i64
          %o1 = arith.ori %r0, %r2 : i1
          %o2 = arith.ori %o1, %r4 : i1
          %o3 = arith.ori %o2, %r5 : i1
          %r_ok = arith.ori %o3, %r7 : i1
          %count_ok = arith.cmpi eq, %npad, %want : i64
          %a1 = arith.andi %all_pad, %r_ok : i1
          %a2 = arith.andi %a1, %count_ok : i1
          scf.yield %a2 : i1
        } else {
          scf.yield %false : i1
        }
        scf.yield %pad_ok : i1
      }
      %r1 = scf.if %ok -> (i64) {
        %d:3 = scf.for %i = %c0 to %dlen step %c1 iter_args(%acc = %c0, %bits = %c0, %o = %c0) -> (i64, i64, i64) : i64 {
          %cp = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ch = llvm.load %cp : !llvm.ptr -> i8
          %w = arith.extsi %ch : i8 to i64
          %ge_a = arith.cmpi uge, %w, %c65 : i64
          %le_z = arith.cmpi ule, %w, %c90 : i64
          %letter = arith.andi %ge_a, %le_z : i1
          %vl = arith.subi %w, %c65 : i64
          %vd = arith.subi %w, %c24 : i64
          %v = arith.select %letter, %vl, %vd : i64
          %sh = arith.shli %acc, %c5 : i64
          %acc1 = arith.ori %sh, %v : i64
          %bits1 = arith.addi %bits, %c5 : i64
          %e:3 = scf.while (%a = %acc1, %b = %bits1, %oo = %o) : (i64, i64, i64) -> (i64, i64, i64) {
            %byte = arith.cmpi uge, %b, %c8 : i64
            scf.condition(%byte) %a, %b, %oo : i64, i64, i64
          } do {
          ^bb0(%a: i64, %b: i64, %oo: i64):
            %rest = arith.subi %b, %c8 : i64
            %top = arith.shrui %a, %rest : i64
            %byte = arith.andi %top, %c255 : i64
            %byte8 = arith.trunci %byte : i64 to i8
            %dp = llvm.getelementptr %out[%oo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.store %byte8, %dp : i8, !llvm.ptr
            %no = arith.addi %oo, %c1 : i64
            %bit = arith.shli %c1, %rest : i64
            %mask = arith.subi %bit, %c1 : i64
            %na = arith.andi %a, %mask : i64
            scf.yield %na, %rest, %no : i64, i64, i64
          }
          scf.yield %e#0, %e#1, %e#2 : i64, i64, i64
        }
        %d5 = arith.muli %dlen, %c5 : i64
        %want = arith.divui %d5, %c8 : i64
        %len_ok = arith.cmpi eq, %d#2, %want : i64
        %bit = arith.shli %c1, %d#1 : i64
        %mask = arith.subi %bit, %c1 : i64
        %tail = arith.andi %d#0, %mask : i64
        %tail_ok = arith.cmpi eq, %tail, %c0 : i64
        %good = arith.andi %len_ok, %tail_ok : i1
        %rv = arith.select %good, %d#2, %cm1 : i64
        scf.yield %rv : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
