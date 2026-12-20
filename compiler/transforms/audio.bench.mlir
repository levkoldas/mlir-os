// Autotuning workload for audio.mlir (compiler/tools/autotune.py): the FIR
// body of guest/media/audio.mlir (a linalg.contract over a strided
// history view) for a 32-tap filter over a 960-sample block (10 ms of 48 kHz
// stereo).
module {
  func.func private @rtclock() -> f64
  func.func private @printF64(f64)
  func.func private @printNewline()

  func.func @fir_body(%taps: memref<?xf32>, %a: memref<?x?xf32, strided<[?, 1]>>, %y: memref<?xf32>) {
    linalg.contract
      indexing_maps = [affine_map<(s, k) -> (k)>, affine_map<(s, k) -> (k, s)>,
                       affine_map<(s, k) -> (s)>]
      ins(%taps, %a : memref<?xf32>, memref<?x?xf32, strided<[?, 1]>>) outs(%y : memref<?xf32>)
    return
  }

  func.func @bench_main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %k = arith.constant 32 : index
    %s = arith.constant 960 : index
    %reps = arith.constant 200 : index
    %warm = arith.constant 100 : index
    %taps = memref.alloc(%k) : memref<?xf32>
    %buf = memref.alloc(%k, %s) : memref<?x?xf32>
    %y = memref.alloc(%s) : memref<?xf32>
    %f1 = arith.constant 0.25 : f32
    %f0 = arith.constant 0.0 : f32
    linalg.fill ins(%f1 : f32) outs(%taps : memref<?xf32>)
    linalg.fill ins(%f1 : f32) outs(%buf : memref<?x?xf32>)
    %a = memref.cast %buf : memref<?x?xf32> to memref<?x?xf32, strided<[?, 1]>>
    linalg.fill ins(%f0 : f32) outs(%y : memref<?xf32>)
    scf.for %i = %c0 to %warm step %c1 {
      func.call @fir_body(%taps, %a, %y) : (memref<?xf32>, memref<?x?xf32, strided<[?, 1]>>, memref<?xf32>) -> ()
    }
    %times = memref.alloc(%reps) : memref<?xf64>
    // Each sample times a batch of calls: rtclock has microsecond
    // resolution, one call takes a few microseconds.
    %batch = arith.constant 64 : index
    scf.for %i = %c0 to %reps step %c1 {
      linalg.fill ins(%f0 : f32) outs(%y : memref<?xf32>)
      %t0 = func.call @rtclock() : () -> f64
      scf.for %j = %c0 to %batch step %c1 {
        func.call @fir_body(%taps, %a, %y) : (memref<?xf32>, memref<?x?xf32, strided<[?, 1]>>, memref<?xf32>) -> ()
      }
      %t1 = func.call @rtclock() : () -> f64
      %d = arith.subf %t1, %t0 : f64
      memref.store %d, %times[%i] : memref<?xf64>
    }
    %expected = arith.constant 128.0 : f32
    scf.for %i = %c0 to %s step %c1 {
      %out = memref.load %y[%i] : memref<?xf32>
      %ok = arith.cmpf oeq, %out, %expected : f32
      cf.assert %ok, "incorrect FIR output"
    }
    %ns = arith.constant 15625000.0 : f64
    scf.for %i = %c0 to %reps step %c1 {
      %elapsed = memref.load %times[%i] : memref<?xf64>
      %r = arith.mulf %elapsed, %ns : f64
      func.call @printF64(%r) : (f64) -> ()
      func.call @printNewline() : () -> ()
    }
    memref.dealloc %times : memref<?xf64>
    memref.dealloc %taps : memref<?xf32>
    memref.dealloc %buf : memref<?x?xf32>
    memref.dealloc %y : memref<?xf32>
    return
  }
}
