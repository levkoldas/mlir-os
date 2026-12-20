// Commands over stored objects' bytes (objects loaded with sh_obj_load).
//   hash <crc16|crc32c|crc64|fletcher16|murmur3|xxh32> <id>
//       "<alg> <hex digest>", zero-padded to the digest width:
//       crc16       CRC-16/CCITT-FALSE           lib/crc/crc16.mlir
//       crc32c      CRC-32C (Castagnoli)         lib/crc/crc32c.mlir
//       crc64       CRC-64/WE (ECMA-182, ones)   lib/crc/crc64.mlir
//       fletcher16  Fletcher-16                  lib/hash/fletcher16.mlir
//       murmur3     MurmurHash3 x86_32, seed 0   lib/hash/murmur3.mlir
//       xxh32       XXH32, seed 0                lib/hash/xxh32.mlir
//       Each is O(size).  The CRCs and Fletcher-16 are linear or sums
//       with a combine of split inputs and run in parallel chunks above
//       their measured cutoffs (lib/crc/crcmsb, crc32, hash/fletcher16);
//       MurmurHash3 and XXH32 are sequential chains by definition (no
//       combine; their module headers give the argument and the serial
//       throughput), so they run on the calling CPU.
//   diff <id> <id>
//       line diff: the lines only in the first object as "-<line>", the
//       lines only in the second as "+<line>", in order (a changed block
//       prints its old lines first); status 0 when the objects have the same
//       lines, 1 otherwise.  Lines are interned exactly (FNV-1a hash table,
//       open addressing, equal lines compared byte for byte; lines hashed
//       and inserted in parallel chunks into a lock-free table whose slot
//       keeps the smallest index of its class by CAS, then looked up in
//       parallel), then the edit
//       script comes from the LCS dynamic program (lib/text/lcs.mlir):
//       O(bytes + na * nb) time, (na + 1) * (nb + 1) * 4 bytes for the
//       table (at most 2^22 cells: larger inputs fail with E2BIG).
// Exported for the line-diff test (test/apps/diff_test.mlir):
//   diff_split(buf, len, ptrs, lens) -> lines   the lines of buf (a final
//       line without '\n' counts), each line's start and length (without
//       '\n') stored in ptrs / lens when ptrs is non-null; O(len)
//   diff_intern(ptrs, lens, n, ids) -> 0 | -ENOMEM   ids[k] = the smallest
//       index of a line equal to line k, through the parallel table above;
//       O(bytes) expected work, a table of at most 32 bytes per line
module {
  llvm.mlir.global external constant @sh_usage_hash() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_diff() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @a_crc16("crc16\00")
  llvm.mlir.global internal constant @a_crc32c("crc32c\00")
  llvm.mlir.global internal constant @a_crc64("crc64\00")
  llvm.mlir.global internal constant @a_fletcher16("fletcher16\00")
  llvm.mlir.global internal constant @a_murmur3("murmur3\00")
  llvm.mlir.global internal constant @a_xxh32("xxh32\00")
  llvm.mlir.global internal constant @s_diff("diff\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_obj_load(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @crc16_ccitt(!llvm.ptr, i64) -> i64
  llvm.func @crc32c(i32, !llvm.ptr, i64) -> i32
  llvm.func @crc64_ones(!llvm.ptr, i64) -> i64
  llvm.func @fletcher16(!llvm.ptr, i64) -> i16
  llvm.func @murmur3_32(!llvm.ptr, i64, i32) -> i32
  llvm.func @xxh32(!llvm.ptr, i64, i32) -> i32
  llvm.func @lcs_script(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64

  //===-- hash ----------------------------------------------------------------===//

  // v as `digits` lowercase hex digits (zero-padded).
  func.func private @put_hex(%ctx: !llvm.ptr, %v: i64, %digits: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %zero = arith.constant 48 : i8
    %buf = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @fmt_u64(%buf, %c24, %v, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
    %fill = arith.subi %digits, %n : i64
    %pads = arith.maxsi %fill, %c0 : i64
    scf.for %i = %c0 to %pads step %c1 : i64 {
      %x = llvm.call @sh_putc(%ctx, %zero) : (!llvm.ptr, i8) -> i64
    }
    %w = llvm.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  // Algorithm index of word 1 (0..5), or -1.
  func.func private @alg_of(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %i0 = arith.constant 0 : i64
    %i1 = arith.constant 1 : i64
    %i2 = arith.constant 2 : i64
    %i3 = arith.constant 3 : i64
    %i4 = arith.constant 4 : i64
    %i5 = arith.constant 5 : i64
    %n0 = llvm.mlir.addressof @a_crc16 : !llvm.ptr
    %n1 = llvm.mlir.addressof @a_crc32c : !llvm.ptr
    %n2 = llvm.mlir.addressof @a_crc64 : !llvm.ptr
    %n3 = llvm.mlir.addressof @a_fletcher16 : !llvm.ptr
    %n4 = llvm.mlir.addressof @a_murmur3 : !llvm.ptr
    %n5 = llvm.mlir.addressof @a_xxh32 : !llvm.ptr
    %m0 = llvm.call @sh_arg_is(%ctx, %c1, %n0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %m1 = llvm.call @sh_arg_is(%ctx, %c1, %n1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %m2 = llvm.call @sh_arg_is(%ctx, %c1, %n2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %m3 = llvm.call @sh_arg_is(%ctx, %c1, %n3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %m4 = llvm.call @sh_arg_is(%ctx, %c1, %n4) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %m5 = llvm.call @sh_arg_is(%ctx, %c1, %n5) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r5 = arith.select %m5, %i5, %cm1 : i64
    %r4 = arith.select %m4, %i4, %r5 : i64
    %r3 = arith.select %m3, %i3, %r4 : i64
    %r2 = arith.select %m2, %i2, %r3 : i64
    %r1 = arith.select %m1, %i1, %r2 : i64
    %r0 = arith.select %m0, %i0, %r1 : i64
    return %r0 : i64
  }

  func.func @sh_cmd_hash(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %z32 = arith.constant 0 : i32
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %alg = func.call @alg_of(%ctx) : (!llvm.ptr) -> i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %known = arith.cmpi sge, %alg, %c0 : i64
    %good = arith.andi %three, %known : i1
    %r = scf.if %good -> (i64) {
      %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %st = llvm.call @sh_obj_load(%ctx, %c2, %bp, %lp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %loaded = arith.cmpi eq, %st, %c0 : i64
      scf.if %loaded {
        %buf = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %len = llvm.load %lp : !llvm.ptr -> i64
        %is0 = arith.cmpi eq, %alg, %c0 : i64
        %is1 = arith.cmpi eq, %alg, %c1 : i64
        %is2 = arith.cmpi eq, %alg, %c2 : i64
        %is3 = arith.cmpi eq, %alg, %c3 : i64
        %is4 = arith.cmpi eq, %alg, %c4 : i64
        // (digest, hex digits)
        %d:2 = scf.if %is0 -> (i64, i64) {
          %h = llvm.call @crc16_ccitt(%buf, %len) : (!llvm.ptr, i64) -> i64
          scf.yield %h, %c4 : i64, i64
        } else {
          %d1:2 = scf.if %is1 -> (i64, i64) {
            %h = llvm.call @crc32c(%z32, %buf, %len) : (i32, !llvm.ptr, i64) -> i32
            %hw = arith.extui %h : i32 to i64
            scf.yield %hw, %c8 : i64, i64
          } else {
            %d2:2 = scf.if %is2 -> (i64, i64) {
              %h = llvm.call @crc64_ones(%buf, %len) : (!llvm.ptr, i64) -> i64
              scf.yield %h, %c16 : i64, i64
            } else {
              %d3:2 = scf.if %is3 -> (i64, i64) {
                %h = llvm.call @fletcher16(%buf, %len) : (!llvm.ptr, i64) -> i16
                %hw = arith.extui %h : i16 to i64
                scf.yield %hw, %c4 : i64, i64
              } else {
                %d4:2 = scf.if %is4 -> (i64, i64) {
                  %h = llvm.call @murmur3_32(%buf, %len, %z32) : (!llvm.ptr, i64, i32) -> i32
                  %hw = arith.extui %h : i32 to i64
                  scf.yield %hw, %c8 : i64, i64
                } else {
                  %h = llvm.call @xxh32(%buf, %len, %z32) : (!llvm.ptr, i64, i32) -> i32
                  %hw = arith.extui %h : i32 to i64
                  scf.yield %hw, %c8 : i64, i64
                }
                scf.yield %d4#0, %d4#1 : i64, i64
              }
              scf.yield %d3#0, %d3#1 : i64, i64
            }
            scf.yield %d2#0, %d2#1 : i64, i64
          }
          scf.yield %d1#0, %d1#1 : i64, i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %name = func.call @alg_name(%alg) : (i64) -> !llvm.ptr
        %a = llvm.call @sh_puts(%ctx, %name) : (!llvm.ptr, !llvm.ptr) -> i64
        %b = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
        func.call @put_hex(%ctx, %d#0, %d#1) : (!llvm.ptr, i64, i64) -> ()
        %e = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
      }
      scf.yield %st : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_hash : !llvm.ptr
      %s = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  func.func private @alg_name(%alg: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %n0 = llvm.mlir.addressof @a_crc16 : !llvm.ptr
    %n1 = llvm.mlir.addressof @a_crc32c : !llvm.ptr
    %n2 = llvm.mlir.addressof @a_crc64 : !llvm.ptr
    %n3 = llvm.mlir.addressof @a_fletcher16 : !llvm.ptr
    %n4 = llvm.mlir.addressof @a_murmur3 : !llvm.ptr
    %n5 = llvm.mlir.addressof @a_xxh32 : !llvm.ptr
    %is0 = arith.cmpi eq, %alg, %c0 : i64
    %is1 = arith.cmpi eq, %alg, %c1 : i64
    %is2 = arith.cmpi eq, %alg, %c2 : i64
    %is3 = arith.cmpi eq, %alg, %c3 : i64
    %is4 = arith.cmpi eq, %alg, %c4 : i64
    %r4 = arith.select %is4, %n4, %n5 : !llvm.ptr
    %r3 = arith.select %is3, %n3, %r4 : !llvm.ptr
    %r2 = arith.select %is2, %n2, %r3 : !llvm.ptr
    %r1 = arith.select %is1, %n1, %r2 : !llvm.ptr
    %r0 = arith.select %is0, %n0, %r1 : !llvm.ptr
    return %r0 : !llvm.ptr
  }

  //===-- diff ----------------------------------------------------------------===//

  // Lines of buf[0, len): a final line without '\n' counts.  With ptrs
  // non-null, also stores each line's start and length (without '\n').
  func.func @diff_split(%buf: !llvm.ptr, %len: i64, %ptrs: !llvm.ptr, %lens: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nlc = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %store = llvm.icmp "ne" %ptrs, %null : !llvm.ptr
    %r:2 = scf.for %i = %c0 to %len step %c1 iter_args(%n = %c0, %start = %c0) -> (i64, i64) : i64 {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %isnl = arith.cmpi eq, %b, %nlc : i8
      %res:2 = scf.if %isnl -> (i64, i64) {
        scf.if %store {
          %sp = llvm.getelementptr %buf[%start] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pp = llvm.getelementptr %ptrs[%n] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %sp, %pp : !llvm.ptr, !llvm.ptr
          %l = arith.subi %i, %start : i64
          %lp = llvm.getelementptr %lens[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %l, %lp : i64, !llvm.ptr
        }
        %n1 = arith.addi %n, %c1 : i64
        %s1 = arith.addi %i, %c1 : i64
        scf.yield %n1, %s1 : i64, i64
      } else {
        scf.yield %n, %start : i64, i64
      }
      scf.yield %res#0, %res#1 : i64, i64
    }
    %tail = arith.cmpi ult, %r#1, %len : i64
    %total = scf.if %tail -> (i64) {
      scf.if %store {
        %sp = llvm.getelementptr %buf[%r#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pp = llvm.getelementptr %ptrs[%r#0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %sp, %pp : !llvm.ptr, !llvm.ptr
        %l = arith.subi %len, %r#1 : i64
        %lp = llvm.getelementptr %lens[%r#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %l, %lp : i64, !llvm.ptr
      }
      %n1 = arith.addi %r#0, %c1 : i64
      scf.yield %n1 : i64
    } else {
      scf.yield %r#0 : i64
    }
    return %total : i64
  }

  // Line k (pointer, length) and whether lines a and b are equal.
  func.func private @line_eq(%ptrs: !llvm.ptr, %lens: !llvm.ptr, %a: i64, %b: i64) -> i1 {
    %z32 = arith.constant 0 : i32
    %pa = llvm.getelementptr %ptrs[%a] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %la = llvm.getelementptr %lens[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %pb = llvm.getelementptr %ptrs[%b] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %lb = llvm.getelementptr %lens[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p = llvm.load %pa : !llvm.ptr -> !llvm.ptr
    %l = llvm.load %la : !llvm.ptr -> i64
    %q = llvm.load %pb : !llvm.ptr -> !llvm.ptr
    %m = llvm.load %lb : !llvm.ptr -> i64
    %samelen = arith.cmpi eq, %l, %m : i64
    %same = scf.if %samelen -> (i1) {
      %c = llvm.call @memcmp(%p, %q, %l) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %same : i1
  }

  // Line k into the lock-free table from slot h & mask: an empty slot is
  // claimed by CAS; a slot holding an equal line keeps the smaller index
  // (CAS, retried when it changed).  After every line is in, each class of
  // equal lines has one slot holding its smallest index.
  func.func private @intern_one(%ptrs: !llvm.ptr, %lens: !llvm.ptr, %tbl: !llvm.ptr, %mask: i64, %k: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %s0 = arith.andi %h, %mask : i64
    // (slot, done)
    %fin:2 = scf.while (%s = %s0, %done = %c0) : (i64, i64) -> (i64, i64) {
      %go = arith.cmpi eq, %done, %c0 : i64
      scf.condition(%go) %s, %done : i64, i64
    } do {
    ^bb0(%s: i64, %done: i64):
      %ep = llvm.getelementptr %tbl[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e = llvm.load %ep atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %empty = arith.cmpi eq, %e, %cm1 : i64
      %next:2 = scf.if %empty -> (i64, i64) {
        %x = llvm.cmpxchg %ep, %cm1, %k acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        %d = arith.extui %won : i1 to i64
        // Lost: look at the same slot again.
        scf.yield %s, %d : i64, i64
      } else {
        %same = func.call @line_eq(%ptrs, %lens, %e, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
        %r:2 = scf.if %same -> (i64, i64) {
          %smaller = arith.cmpi slt, %k, %e : i64
          %d2 = scf.if %smaller -> (i64) {
            %x = llvm.cmpxchg %ep, %e, %k acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
            %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
            %d = arith.extui %won : i1 to i64
            scf.yield %d : i64
          } else {
            scf.yield %c1 : i64
          }
          scf.yield %s, %d2 : i64, i64
        } else {
          %s1 = arith.addi %s, %c1 : i64
          %s2 = arith.andi %s1, %mask : i64
          scf.yield %s2, %c0 : i64, i64
        }
        scf.yield %r#0, %r#1 : i64, i64
      }
      scf.yield %next#0, %next#1 : i64, i64
    }
    return
  }

  // The smallest index of a line equal to line k: its class's slot.
  func.func private @intern_find(%ptrs: !llvm.ptr, %lens: !llvm.ptr, %tbl: !llvm.ptr, %mask: i64, %k: i64, %h: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %s0 = arith.andi %h, %mask : i64
    %fin:2 = scf.while (%s = %s0, %id = %cm1) : (i64, i64) -> (i64, i64) {
      %probing = arith.cmpi eq, %id, %cm1 : i64
      scf.condition(%probing) %s, %id : i64, i64
    } do {
    ^bb0(%s: i64, %id: i64):
      %ep = llvm.getelementptr %tbl[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e = llvm.load %ep : !llvm.ptr -> i64
      %same = func.call @line_eq(%ptrs, %lens, %e, %k) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
      %v = arith.select %same, %e, %cm1 : i64
      %s1 = arith.addi %s, %c1 : i64
      %s2 = arith.andi %s1, %mask : i64
      scf.yield %s2, %v : i64, i64
    }
    return %fin#1 : i64
  }

  // ids[k] = smallest index of a line equal to line k (n lines).  The
  // table has the power of two >= 2n slots (load factor <= 1/2), all -1 at
  // first.  Lines are hashed and inserted in parallel chunks of 256 lines
  // (ids[k] holds line k's hash in between), then every line finds its
  // class's slot in parallel.  0, or -ENOMEM without memory for the table.
  func.func @diff_intern(%ptrs: !llvm.ptr, %lens: !llvm.ptr, %n: i64, %ids: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %chunk = arith.constant 256 : i64
    %chunk1 = arith.constant 255 : i64
    %n1 = arith.maxui %n, %c1 : i64
    %twice = arith.muli %n1, %c2 : i64
    %tsize = scf.while (%t = %c2) : (i64) -> i64 {
      %small = arith.cmpi ult, %t, %twice : i64
      scf.condition(%small) %t : i64
    } do {
    ^bb0(%t: i64):
      %t2 = arith.muli %t, %c2 : i64
      scf.yield %t2 : i64
    }
    %tbytes = arith.muli %tsize, %c8 : i64
    %tbl = llvm.call @alloc(%tbytes) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %oom = llvm.icmp "eq" %tbl, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^go
  ^go:
    %ff = arith.constant -1 : i8
    "llvm.intr.memset"(%tbl, %ff, %tbytes) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %mask = arith.subi %tsize, %c1 : i64
    %nl = arith.addi %n, %chunk1 : i64
    %nch = arith.divui %nl, %chunk : i64
    work.parallel_for %c0 to %nch {
    ^bb0(%j: i64):
      %lo = arith.muli %j, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      scf.for %k = %lo to %hi step %c1 : i64 {
        %pp = llvm.getelementptr %ptrs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %l = llvm.load %lp : !llvm.ptr -> i64
        %h = llvm.call @fnv1a64(%p, %l) : (!llvm.ptr, i64) -> i64
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %h, %ip : i64, !llvm.ptr
        func.call @intern_one(%ptrs, %lens, %tbl, %mask, %k, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      }
      work.parallel_yield
    }
    work.parallel_for %c0 to %nch {
    ^bb0(%j: i64):
      %lo = arith.muli %j, %chunk : i64
      %hi0 = arith.addi %lo, %chunk : i64
      %hi = arith.minui %hi0, %n : i64
      scf.for %k = %lo to %hi step %c1 : i64 {
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %h = llvm.load %ip : !llvm.ptr -> i64
        %id = func.call @intern_find(%ptrs, %lens, %tbl, %mask, %k, %h) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
        llvm.store %id, %ip : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    llvm.call @free(%tbl) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func private @put_line(%ctx: !llvm.ptr, %mark: i8, %ptrs: !llvm.ptr, %lens: !llvm.ptr, %k: i64) {
    %nl = arith.constant 10 : i8
    %pp = llvm.getelementptr %ptrs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %l = llvm.load %lp : !llvm.ptr -> i64
    %a = llvm.call @sh_putc(%ctx, %mark) : (!llvm.ptr, i8) -> i64
    %b = llvm.call @sh_write(%ctx, %p, %l) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %c = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    return
  }

  // Diff of loaded buffers a and b; status 0 equal, 1 different, or the
  // reported failure's status.
  func.func private @diff_bufs(%ctx: !llvm.ptr, %a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %na = func.call @diff_split(%a, %al, %null, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %nb = func.call @diff_split(%b, %bl, %null, %null) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %n = arith.addi %na, %nb : i64
    %n1 = arith.maxui %n, %c1 : i64
    %wbytes = arith.muli %n1, %c8 : i64
    %ptrs = llvm.call @alloc(%wbytes) : (i64) -> !llvm.ptr
    %lens = llvm.call @alloc(%wbytes) : (i64) -> !llvm.ptr
    %ids = llvm.call @alloc(%wbytes) : (i64) -> !llvm.ptr
    %ops = llvm.call @alloc(%n1) : (i64) -> !llvm.ptr
    %f0 = llvm.icmp "eq" %ptrs, %null : !llvm.ptr
    %f1 = llvm.icmp "eq" %lens, %null : !llvm.ptr
    %f2 = llvm.icmp "eq" %ids, %null : !llvm.ptr
    %f4 = llvm.icmp "eq" %ops, %null : !llvm.ptr
    %g0 = arith.ori %f0, %f1 : i1
    %g1 = arith.ori %g0, %f2 : i1
    %oom = arith.ori %g1, %f4 : i1
    %name = llvm.mlir.addressof @s_diff : !llvm.ptr
    %r = scf.if %oom -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %name, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %x = func.call @diff_split(%a, %al, %ptrs, %lens) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %pb = llvm.getelementptr %ptrs[%na] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %lb = llvm.getelementptr %lens[%na] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %y = func.call @diff_split(%b, %bl, %pb, %lb) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %ni = func.call @diff_intern(%ptrs, %lens, %n, %ids) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %interned = arith.cmpi eq, %ni, %c0 : i64
      %nops = scf.if %interned -> (i64) {
        %idb = llvm.getelementptr %ids[%na] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s = llvm.call @lcs_script(%ids, %na, %idb, %nb, %ops) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %s : i64
      } else {
        scf.yield %ni : i64
      }
      %failed = arith.cmpi slt, %nops, %c0 : i64
      %r2 = scf.if %failed -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %name, %nops) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %minus = arith.constant 45 : i8
        %plus = arith.constant 43 : i8
        %keep = arith.constant 0 : i8
        %del = arith.constant 1 : i8
        %end:3 = scf.for %k = %c0 to %nops step %c1 iter_args(%i = %c0, %j = %c0, %changed = %c0) -> (i64, i64, i64) : i64 {
          %opp = llvm.getelementptr %ops[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %op = llvm.load %opp : !llvm.ptr -> i8
          %iskeep = arith.cmpi eq, %op, %keep : i8
          %isdel = arith.cmpi eq, %op, %del : i8
          %st:3 = scf.if %iskeep -> (i64, i64, i64) {
            %i1 = arith.addi %i, %c1 : i64
            %j1 = arith.addi %j, %c1 : i64
            scf.yield %i1, %j1, %changed : i64, i64, i64
          } else {
            %st2:3 = scf.if %isdel -> (i64, i64, i64) {
              func.call @put_line(%ctx, %minus, %ptrs, %lens, %i) : (!llvm.ptr, i8, !llvm.ptr, !llvm.ptr, i64) -> ()
              %i1 = arith.addi %i, %c1 : i64
              scf.yield %i1, %j, %c1 : i64, i64, i64
            } else {
              %bj = arith.addi %na, %j : i64
              func.call @put_line(%ctx, %plus, %ptrs, %lens, %bj) : (!llvm.ptr, i8, !llvm.ptr, !llvm.ptr, i64) -> ()
              %j1 = arith.addi %j, %c1 : i64
              scf.yield %i, %j1, %c1 : i64, i64, i64
            }
            scf.yield %st2#0, %st2#1, %st2#2 : i64, i64, i64
          }
          scf.yield %st#0, %st#1, %st#2 : i64, i64, i64
        }
        scf.yield %end#2 : i64
      }
      scf.yield %r2 : i64
    }
    llvm.call @free(%ptrs) : (!llvm.ptr) -> ()
    llvm.call @free(%lens) : (!llvm.ptr) -> ()
    llvm.call @free(%ids) : (!llvm.ptr) -> ()
    llvm.call @free(%ops) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @sh_cmd_diff(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %r = scf.if %three -> (i64) {
      %ap = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %alp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %blp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %sa = llvm.call @sh_obj_load(%ctx, %c1, %ap, %alp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %oka = arith.cmpi eq, %sa, %c0 : i64
      %r2 = scf.if %oka -> (i64) {
        %a = llvm.load %ap : !llvm.ptr -> !llvm.ptr
        %al = llvm.load %alp : !llvm.ptr -> i64
        %sb = llvm.call @sh_obj_load(%ctx, %c2, %bp, %blp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        %okb = arith.cmpi eq, %sb, %c0 : i64
        %r3 = scf.if %okb -> (i64) {
          %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
          %bl = llvm.load %blp : !llvm.ptr -> i64
          %d = func.call @diff_bufs(%ctx, %a, %al, %b, %bl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
          llvm.call @free(%b) : (!llvm.ptr) -> ()
          scf.yield %d : i64
        } else {
          scf.yield %sb : i64
        }
        llvm.call @free(%a) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      } else {
        scf.yield %sa : i64
      }
      scf.yield %r2 : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_diff : !llvm.ptr
      %s = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }
}
