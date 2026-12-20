// mode_sense10_cdb tests: exact CDB bytes (SPC-4 sec. 6.14: DBD is byte 1
// bit 3, LLBAA bit 4, which this builder never sets) and argument
// rejection leaving the CDB untouched.
module {
  llvm.func @mode_sense10_cdb(!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64

  // Compares cdb[0..9] with the 10 bytes packed little-endian in lo (bytes
  // 0..7) and hi (bytes 8..9).  Returns 0 if equal, else 1 + first index.
  func.func private @cmp10(%cdb: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %i = %c0 to %c10 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %cdb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %p : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %inlo = arith.cmpi ult, %i, %c8 : i64
      %src = arith.select %inlo, %lo, %hi : i64
      %j = arith.subi %i, %c8 : i64
      %k = arith.select %inlo, %i, %j : i64
      %sh = arith.muli %k, %c8 : i64
      %w = arith.shrui %src, %sh : i64
      %e = arith.andi %w, %c255 : i64
      %ne = arith.cmpi ne, %b, %e : i64
      %none = arith.cmpi eq, %acc, %c0 : i64
      %first = arith.andi %ne, %none : i1
      %i1 = arith.addi %i, %c1 : i64
      %acc1 = arith.select %first, %i1, %acc : i64
      scf.yield %acc1 : i64
    }
    return %r : i64
  }

  // pc 2, page 0x3F, subpage 0, alloc 68, dbd 1, control 0:
  // 5A 08 BF 00 00 00 00 00 44 00.
  func.func @test_modesense10_dbd() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c63 = arith.constant 63 : i64
    %c68 = arith.constant 68 : i64
    %one = arith.constant 1 : i32
    %cdb = llvm.alloca %one x !llvm.array<10 x i8> : (i32) -> !llvm.ptr
    %r = llvm.call @mode_sense10_cdb(%cdb, %c2, %c63, %c0, %c68, %c1, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %lo = arith.constant 0xBF085A : i64
    %hi = arith.constant 0x44 : i64
    %d = func.call @cmp10(%cdb, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
    %e1 = arith.constant 1 : i64
    %e2 = arith.constant 2 : i64
    %bad_r = arith.cmpi ne, %r, %c0 : i64
    %bad_d = arith.cmpi ne, %d, %c0 : i64
    %v1 = arith.select %bad_d, %e2, %c0 : i64
    %v0 = arith.select %bad_r, %e1, %v1 : i64
    return %v0 : i64
  }

  // pc 1, page 0x1C, subpage 0xFF, alloc 0x1234, dbd 0, control 0x80:
  // 5A 00 5C FF 00 00 00 12 34 80.
  func.func @test_modesense10_nodbd() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c28 = arith.constant 28 : i64
    %c255 = arith.constant 255 : i64
    %len = arith.constant 0x1234 : i64
    %ctl = arith.constant 0x80 : i64
    %one = arith.constant 1 : i32
    %cdb = llvm.alloca %one x !llvm.array<10 x i8> : (i32) -> !llvm.ptr
    %r = llvm.call @mode_sense10_cdb(%cdb, %c1, %c28, %c255, %len, %c0, %ctl) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %lo = arith.constant 0x12000000FF5C005A : i64
    %hi = arith.constant 0x8034 : i64
    %d = func.call @cmp10(%cdb, %lo, %hi) : (!llvm.ptr, i64, i64) -> i64
    %e1 = arith.constant 1 : i64
    %e2 = arith.constant 2 : i64
    %bad_r = arith.cmpi ne, %r, %c0 : i64
    %bad_d = arith.cmpi ne, %d, %c0 : i64
    %v1 = arith.select %bad_d, %e2, %c0 : i64
    %v0 = arith.select %bad_r, %e1, %v1 : i64
    return %v0 : i64
  }

  // Each out-of-range argument returns -1 and leaves the CDB (filled with
  // 0xEE) untouched.  Error code 10 + case.
  func.func @test_modesense10_reject() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c63 = arith.constant 63 : i64
    %cm1 = arith.constant -1 : i64
    %ee = arith.constant 0xEEEE : i64
    %eeee = arith.constant 0xEEEEEEEEEEEEEEEE : i64
    %one = arith.constant 1 : i32
    %cdb = llvm.alloca %one x !llvm.array<10 x i8> : (i32) -> !llvm.ptr
    %r = scf.for %k = %c0 to %c6 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b8 = arith.constant -18 : i8
      scf.for %i = %c0 to %c10 step %c1 : i64 {
        %p = llvm.getelementptr %cdb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b8, %p : i8, !llvm.ptr
      }
      %k0 = arith.cmpi eq, %k, %c0 : i64
      %k1 = arith.cmpi eq, %k, %c1 : i64
      %k2 = arith.cmpi eq, %k, %c2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %k3 = arith.cmpi eq, %k, %c3 : i64
      %k4 = arith.cmpi eq, %k, %c4 : i64
      %k5 = arith.cmpi eq, %k, %c5 : i64
      %c64 = arith.constant 64 : i64
      %c256 = arith.constant 256 : i64
      %c65536 = arith.constant 65536 : i64
      %pc = arith.select %k0, %c4, %c2 : i64
      %page = arith.select %k1, %c64, %c63 : i64
      %sub = arith.select %k2, %c256, %c0 : i64
      %len = arith.select %k3, %c65536, %c10 : i64
      %dbd = arith.select %k4, %c2, %c1 : i64
      %ctl = arith.select %k5, %c256, %c0 : i64
      %rc = llvm.call @mode_sense10_cdb(%cdb, %pc, %page, %sub, %len, %dbd, %ctl) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
      %d = func.call @cmp10(%cdb, %eeee, %ee) : (!llvm.ptr, i64, i64) -> i64
      %bad_r = arith.cmpi ne, %rc, %cm1 : i64
      %bad_d = arith.cmpi ne, %d, %c0 : i64
      %bad = arith.ori %bad_r, %bad_d : i1
      %none = arith.cmpi eq, %acc, %c0 : i64
      %first = arith.andi %bad, %none : i1
      %code = arith.addi %k, %c10 : i64
      %acc1 = arith.select %first, %code, %acc : i64
      scf.yield %acc1 : i64
    }
    return %r : i64
  }
}
