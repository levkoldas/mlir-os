// Autotuning workload for gemm.mlir (compiler/tools/autotune.py): a
// 256 x 256 x 256 f32 matrix product (256 KiB per operand, beyond L1 and
// spread over L2, the regime the cache blocking targets).  The operands are
// dynamically shaped, as in the guest, so the schedule's remainder peeling
// applies (with static shapes the tiles divide there is no remainder and the
// transform interpreter rejects the peel).  The workspace holds
// gemm_workspace(256, 256, 256) elements (defined by the schedule's
// packing).  The schedule turns row bands into work.parallel_for tasks;
// work_parallel_for is the host stand-in of the guest runtime
// (sched/pfor.mlir) in compiler/tools/autotune_pfor.c, which runs the
// tasks on `autotune.py search --threads` pinned CPUs.
module {
  func.func private @rtclock() -> f64
  func.func private @printF64(f64)
  func.func private @printNewline()
  func.func private @gemm_workspace(i64, i64, i64) -> i64

  func.func private @work_parallel_for(!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64)

  func.func @mm(%a: memref<?x?xf32>, %b: memref<?x?xf32>, %c: memref<?x?xf32>, %ws: memref<?xf32>) {
    linalg.matmul ins(%a, %b : memref<?x?xf32>, memref<?x?xf32>) outs(%c : memref<?x?xf32>)
    return
  }

  func.func @bench_main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %reps = arith.constant 40 : index
    %warm = arith.constant 4 : index
    %n = arith.constant 256 : i64
    %a = memref.alloc() : memref<256x256xf32>
    %b = memref.alloc() : memref<256x256xf32>
    %c = memref.alloc() : memref<256x256xf32>
    %wn = func.call @gemm_workspace(%n, %n, %n) : (i64, i64, i64) -> i64
    %wi = arith.index_cast %wn : i64 to index
    %ws = memref.alloc(%wi) : memref<?xf32>
    %f1 = arith.constant 0.5 : f32
    %f0 = arith.constant 0.0 : f32
    linalg.fill ins(%f1 : f32) outs(%a : memref<256x256xf32>)
    linalg.fill ins(%f1 : f32) outs(%b : memref<256x256xf32>)
    %da = memref.cast %a : memref<256x256xf32> to memref<?x?xf32>
    %db = memref.cast %b : memref<256x256xf32> to memref<?x?xf32>
    %dc = memref.cast %c : memref<256x256xf32> to memref<?x?xf32>
    linalg.fill ins(%f0 : f32) outs(%c : memref<256x256xf32>)
    scf.for %i = %c0 to %warm step %c1 {
      func.call @mm(%da, %db, %dc, %ws) : (memref<?x?xf32>, memref<?x?xf32>, memref<?x?xf32>, memref<?xf32>) -> ()
    }
    %times = memref.alloc(%reps) : memref<?xf64>
    scf.for %i = %c0 to %reps step %c1 {
      linalg.fill ins(%f0 : f32) outs(%c : memref<256x256xf32>)
      %t0 = func.call @rtclock() : () -> f64
      func.call @mm(%da, %db, %dc, %ws) : (memref<?x?xf32>, memref<?x?xf32>, memref<?x?xf32>, memref<?xf32>) -> ()
      %t1 = func.call @rtclock() : () -> f64
      %d = arith.subf %t1, %t0 : f64
      memref.store %d, %times[%i] : memref<?xf64>
    }
    %expected = arith.constant 64.0 : f32
    %dim = arith.constant 256 : index
    scf.for %i = %c0 to %dim step %c1 {
      scf.for %j = %c0 to %dim step %c1 {
        %out = memref.load %c[%i, %j] : memref<256x256xf32>
        %ok = arith.cmpf oeq, %out, %expected : f32
        cf.assert %ok, "incorrect matrix product"
      }
    }
    %ns = arith.constant 1.0e9 : f64
    scf.for %i = %c0 to %reps step %c1 {
      %elapsed = memref.load %times[%i] : memref<?xf64>
      %r = arith.mulf %elapsed, %ns : f64
      func.call @printF64(%r) : (f64) -> ()
      func.call @printNewline() : () -> ()
    }
    memref.dealloc %times : memref<?xf64>
    memref.dealloc %a : memref<256x256xf32>
    memref.dealloc %b : memref<256x256xf32>
    memref.dealloc %c : memref<256x256xf32>
    memref.dealloc %ws : memref<?xf32>
    return
  }
}
