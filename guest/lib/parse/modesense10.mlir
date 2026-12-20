// Build a SCSI MODE SENSE(10) command descriptor block (opcode 0x5A;
// T10 SPC-4 sec. 6.14).
//
// CDB (10 bytes):
//   [0] 0x5A   [1] LLBAA << 4 | DBD << 3   [2] PC << 6 | page code
//   [3] subpage code   [4..6] 0 (reserved)
//   [7..8] allocation length, big-endian   [9] CONTROL
//
// API:
//   mode_sense10_cdb(cdb, pc, page, subpage, alloc_len, dbd, control) -> i64
//       fills cdb[0..9] (LLBAA is always 0); 0, or -1 (cdb untouched) if
//       pc > 3, page > 63, subpage > 255, alloc_len > 65535, dbd > 1 or
//       control > 255
// Complexity: O(1).
module {
  func.func private @stb(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %q : i8, !llvm.ptr
    return
  }

  func.func @mode_sense10_cdb(%cdb: !llvm.ptr, %pc: i64, %page: i64, %subpage: i64, %alloc_len: i64, %dbd: i64, %control: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c63 = arith.constant 63 : i64
    %c90 = arith.constant 90 : i64
    %c255 = arith.constant 255 : i64
    %c65535 = arith.constant 65535 : i64
    %cm1 = arith.constant -1 : i64
    %ok_pc = arith.cmpi ule, %pc, %c3 : i64
    %ok_page = arith.cmpi ule, %page, %c63 : i64
    %ok_sub = arith.cmpi ule, %subpage, %c255 : i64
    %ok_len = arith.cmpi ule, %alloc_len, %c65535 : i64
    %ok_dbd = arith.cmpi ule, %dbd, %c1 : i64
    %ok_ctl = arith.cmpi ule, %control, %c255 : i64
    %a1 = arith.andi %ok_pc, %ok_page : i1
    %a2 = arith.andi %a1, %ok_sub : i1
    %a3 = arith.andi %a2, %ok_len : i1
    %a4 = arith.andi %a3, %ok_dbd : i1
    %ok = arith.andi %a4, %ok_ctl : i1
    %r = scf.if %ok -> (i64) {
      func.call @stb(%cdb, %c0, %c90) : (!llvm.ptr, i64, i64) -> ()
      %b1 = arith.shli %dbd, %c3 : i64
      func.call @stb(%cdb, %c1, %b1) : (!llvm.ptr, i64, i64) -> ()
      %pcs = arith.shli %pc, %c6 : i64
      %b2 = arith.ori %pcs, %page : i64
      func.call @stb(%cdb, %c2, %b2) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%cdb, %c3, %subpage) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%cdb, %c4, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%cdb, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%cdb, %c6, %c0) : (!llvm.ptr, i64, i64) -> ()
      %hi = arith.shrui %alloc_len, %c8 : i64
      func.call @stb(%cdb, %c7, %hi) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%cdb, %c8, %alloc_len) : (!llvm.ptr, i64, i64) -> ()
      func.call @stb(%cdb, %c9, %control) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
