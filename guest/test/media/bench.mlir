// Benchmark report line shared by the media and app encoder tests
// (pngenc, jpegenc, gifenc, flacenc, wav/adpcm/g711/aiff, cmd_* tests):
//
//   t_bench3(name, d0, d1, d2)  prints "bench: <name> <median> us"
//     d0..d2: three run times in nanoseconds; the line carries their
//     median in microseconds.  tools/verify.sh runs with CPUS=1 and the
//     default CPU count give the T1/T4 figures recorded in the module
//     headers.
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_bench("bench: \00")
  llvm.mlir.global internal constant @m_us(" us\0A\00")
  llvm.mlir.global internal constant @m_sp(" \00")

  func.func @t_bench3(%name: !llvm.ptr, %d0: i64, %d1: i64, %d2: i64) {
    %c1000 = arith.constant 1000 : i64
    %lo = arith.minui %d0, %d1 : i64
    %hi = arith.maxui %d0, %d1 : i64
    %m0 = arith.minui %hi, %d2 : i64
    %med = arith.maxui %lo, %m0 : i64
    %us = arith.divui %med, %c1000 : i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
    llvm.call @puts(%sp) : (!llvm.ptr) -> ()
    llvm.call @putu64(%us) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    return
  }
}
