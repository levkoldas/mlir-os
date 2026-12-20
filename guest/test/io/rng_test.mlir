// virtio-rng driver test: with the device attached (verify.sh base case),
// two 64-byte reads complete with 1..64 bytes of distinct, non-zero data;
// an 8 KiB request is served from one 512-byte slot of the driver's
// premapped buffer (1..512 bytes); a zero-length request is refused with -EINVAL.  Without
// a device every read fails with -ENODEV and the test skips.
module {
  llvm.mlir.global external @rng_vq() : !llvm.ptr
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @skip_none("rng: no device\00") {addr_space = 0 : i32}
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  func.func @test_rng_dev_read() -> i64 {
    %one = arith.constant 1 : i32
    %a = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %b = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %z = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %c512 = arith.constant 512 : i64
    %c8192 = arith.constant 8192 : i64
    %z8 = arith.constant 0 : i8
    %z32 = arith.constant 0 : i32
    "llvm.intr.memset"(%a, %z8, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%b, %z8, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    "llvm.intr.memset"(%z, %z8, %c64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %gq = llvm.mlir.addressof @rng_vq : !llvm.ptr
    %q = llvm.load %gq : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %ra = llvm.call @rng_dev_read(%a, %c64) : (!llvm.ptr, i64) -> i64
    %rb = llvm.call @rng_dev_read(%b, %c64) : (!llvm.ptr, i64) -> i64
    %r0 = llvm.call @rng_dev_read(%a, %c0) : (!llvm.ptr, i64) -> i64
    %big = llvm.call @alloc(%c8192) : (i64) -> !llvm.ptr
    %rh = llvm.call @rng_dev_read(%big, %c8192) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%big) : (!llvm.ptr) -> ()
    %refused = arith.cmpi eq, %r0, %einval : i64
    %r = scf.if %present -> (i64) {
      %ga = arith.cmpi sgt, %ra, %c0 : i64
      %gb = arith.cmpi sgt, %rb, %c0 : i64
      %la = arith.cmpi ule, %ra, %c64 : i64
      %lb = arith.cmpi ule, %rb, %c64 : i64
      %s1 = arith.andi %ga, %gb : i1
      %s2 = arith.andi %la, %lb : i1
      %gh = arith.cmpi sgt, %rh, %c0 : i64
      %lh = arith.cmpi ule, %rh, %c512 : i64
      %s3 = arith.andi %gh, %lh : i1
      %s12 = arith.andi %s1, %s2 : i1
      %sizes = arith.andi %s12, %s3 : i1
      %dab = llvm.call @memcmp(%a, %b, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %daz = llvm.call @memcmp(%a, %z, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %ne1 = arith.cmpi ne, %dab, %z32 : i32
      %ne2 = arith.cmpi ne, %daz, %z32 : i32
      %data = arith.andi %ne1, %ne2 : i1
      %x3 = arith.select %refused, %c0, %c3 : i64
      %x2 = arith.select %data, %x3, %c2 : i64
      %x1 = arith.select %sizes, %x2, %c1 : i64
      scf.yield %x1 : i64
    } else {
      %na = arith.cmpi eq, %ra, %enodev : i64
      %nb = arith.cmpi eq, %r0, %enodev : i64
      %all = arith.andi %na, %nb : i1
      %x = scf.if %all -> (i64) {
        %why = llvm.mlir.addressof @skip_none : !llvm.ptr
        %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
        scf.yield %s : i64
      } else {
        scf.yield %c4 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
}
