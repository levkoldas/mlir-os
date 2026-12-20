// Sparse FIR filtering: au_fir's form for filters whose taps are mostly
// zero (echoes, multi-tap delays, comb and early-reflection patterns: a
// few taps spread over up to a second), compiled from a sparse tensor
// kernel by the sparsifier (compiler/lib/Conversion/Sparsify.cpp,
// ring0-sparsify: Bik et al., "Compiler Support for Sparse Tensor
// Computations in MLIR", ACM TACO 2022; Kjolstad et al., "The Tensor
// Algebra Compiler", OOPSLA 2017).
//
// Over the flat interleaved samples y[s] = sum_k h[k] x[s - k ch].  With
// span = (ntaps - 1) ch and the window w = (span history samples ++ the
// input), m = span - k ch turns it into the correlation
//     y[s] = sum_m g[m] w[s + m],   g[span - k ch] = h[k] (h[k] != 0),
// a linalg.generic whose g operand is a compressed sparse vector
// (#sparse_tensor.encoding, one `compressed` level, i32 positions and
// coordinates) of static size 2^20, assembled in place from the stored
// arrays (sparse_tensor.assemble; the guest has no sparse runtime and no
// malloc, so the kernel allocates nothing and writes y in place).  The
// sparsifier emits, per output s, a loop over the nnz stored entries with a
// register accumulator (w gathered at s + crd[e]): O(nnz) per sample
// against the dense forms' O(ntaps) (direct) or O(B + ntaps / B)
// (partitioned FFT, media/convolve.mlir).
//
// The window is a linear buffer of span + chunk samples, chunk = max(span,
// 4096): the history occupies [at, at + span), input is appended after it
// and the kernel runs over [at, at + span + k); when the next k samples
// would pass the end, the history moves to the front (memmove of span
// samples, at most once per chunk >= span samples).  Per sample: nnz
// multiply-adds, one copy into the window and at most one shift copy.
//
//   au_sfir_count(taps, ntaps) -> taps that are not +-0
//   au_sfir_bytes(nz, ntaps, ch) -> bytes of the state
//   au_sfir_init(mem, taps, ntaps, ch)   mem: au_sfir_bytes zeroed bytes
//       (16-byte aligned); requires (ntaps - 1) ch < 2^20
//   au_sfir_run(s, in, out, n)           out = the filtered in, n
//       interleaved f32 samples (whole frames; out must not alias in);
//       history carries across calls
// State: @au_sfir (guest/layout/dsp.mlir), then pos, crd, val, window.
#SparseVec = #sparse_tensor.encoding<{ map = (m) -> (m : compressed), posWidth = 32, crdWidth = 32 }>
#corr = {
  indexing_maps = [
    affine_map<(s, m) -> (m)>,
    affine_map<(s, m) -> (s + m)>,
    affine_map<(s, m) -> (s)>
  ],
  iterator_types = ["parallel", "reduction"]
}
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func private @fa(%b: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    return %p : !llvm.ptr
  }
  func.func private @at(%s: !llvm.ptr, %off: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %s[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @vec_i32(%b: !llvm.ptr, %n: i64) -> memref<?xi32> {
    %c1 = arith.constant 1 : i64
    %v = layout.view %b sizes(%n) strides(%c1) : memref<?xi32>
    return %v : memref<?xi32>
  }
  func.func private @vec_f32(%b: !llvm.ptr, %n: i64) -> memref<?xf32> {
    %c1 = arith.constant 1 : i64
    %v = layout.view %b sizes(%n) strides(%c1) : memref<?xf32>
    return %v : memref<?xf32>
  }

  // y[s] = sum_m g[m] w[s + m] for s < dim(y); g from (pos, crd, val).
  func.func private @kernel(%pos: memref<?xi32>, %crd: memref<?xi32>, %val: memref<?xf32>, %w: memref<?xf32>, %y: memref<?xf32>) {
    %zero = arith.constant 0.0 : f32
    %p = bufferization.to_tensor %pos restrict : memref<?xi32> to tensor<?xi32>
    %c = bufferization.to_tensor %crd restrict : memref<?xi32> to tensor<?xi32>
    %v = bufferization.to_tensor %val restrict : memref<?xf32> to tensor<?xf32>
    %g = sparse_tensor.assemble (%p, %c), %v : (tensor<?xi32>, tensor<?xi32>), tensor<?xf32> to tensor<1048576xf32, #SparseVec>
    %wt = bufferization.to_tensor %w restrict : memref<?xf32> to tensor<?xf32>
    %yt = bufferization.to_tensor %y restrict writable : memref<?xf32> to tensor<?xf32>
    %y0 = linalg.fill ins(%zero : f32) outs(%yt : tensor<?xf32>) -> tensor<?xf32>
    %r = linalg.generic #corr ins(%g, %wt : tensor<1048576xf32, #SparseVec>, tensor<?xf32>) outs(%y0 : tensor<?xf32>) {
    ^bb0(%gv: f32, %wv: f32, %acc: f32):
      %t = arith.mulf %gv, %wv : f32
      %a = arith.addf %acc, %t : f32
      linalg.yield %a : f32
    } -> tensor<?xf32>
    bufferization.materialize_in_destination %r in restrict writable %y : (tensor<?xf32>, memref<?xf32>) -> ()
    return
  }

  func.func @au_sfir_count(%taps: !llvm.ptr, %ntaps: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f32
    %nz = scf.for %k = %c0 to %ntaps step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %p = func.call @fa(%taps, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = llvm.load %p : !llvm.ptr -> f32
      %on = arith.cmpf une, %t, %zero : f32
      %one = arith.extui %on : i1 to i64
      %n1 = arith.addi %n, %one : i64
      scf.yield %n1 : i64
    }
    return %nz : i64
  }

  // Byte offsets of pos, crd, val and the window, and the total size.
  func.func private @offsets(%nz: i64, %span: i64, %chunk: i64) -> (i64, i64, i64, i64, i64) {
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c31 = arith.constant 31 : i64
    %m32 = arith.constant -32 : i64
    %pos = layout.size @au_sfir
    %crd = arith.addi %pos, %c8 : i64
    %nb = arith.muli %nz, %c4 : i64
    %val = arith.addi %crd, %nb : i64
    %w0 = arith.addi %val, %nb : i64
    %w1 = arith.addi %w0, %c31 : i64
    %win = arith.andi %w1, %m32 : i64
    %ws = arith.addi %span, %chunk : i64
    %wb = arith.muli %ws, %c4 : i64
    %end = arith.addi %win, %wb : i64
    return %pos, %crd, %val, %win, %end : i64, i64, i64, i64, i64
  }

  func.func private @chunk(%span: i64) -> i64 {
    %min = arith.constant 4096 : i64
    %c = arith.maxsi %span, %min : i64
    return %c : i64
  }

  func.func @au_sfir_bytes(%nz: i64, %ntaps: i64, %ch: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %h = arith.subi %ntaps, %c1 : i64
    %span = arith.muli %h, %ch : i64
    %chunk = func.call @chunk(%span) : (i64) -> i64
    %o:5 = func.call @offsets(%nz, %span, %chunk) : (i64, i64, i64) -> (i64, i64, i64, i64, i64)
    return %o#4 : i64
  }

  func.func @au_sfir_init(%s: !llvm.ptr, %taps: !llvm.ptr, %ntaps: i64, %ch: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f32
    %nz = func.call @au_sfir_count(%taps, %ntaps) : (!llvm.ptr, i64) -> i64
    %h = arith.subi %ntaps, %c1 : i64
    %span = arith.muli %h, %ch : i64
    %chunk = func.call @chunk(%span) : (i64) -> i64
    %o:5 = func.call @offsets(%nz, %span, %chunk) : (i64, i64, i64) -> (i64, i64, i64, i64, i64)
    layout.store %nz, %s, @au_sfir::@nz : i64, !llvm.ptr
    layout.store %span, %s, @au_sfir::@span : i64, !llvm.ptr
    layout.store %chunk, %s, @au_sfir::@chunk : i64, !llvm.ptr
    layout.store %o#0, %s, @au_sfir::@pos : i64, !llvm.ptr
    layout.store %o#1, %s, @au_sfir::@crd : i64, !llvm.ptr
    layout.store %o#2, %s, @au_sfir::@val : i64, !llvm.ptr
    layout.store %o#3, %s, @au_sfir::@win : i64, !llvm.ptr
    %pos = func.call @at(%s, %o#0) : (!llvm.ptr, i64) -> !llvm.ptr
    %pos1 = llvm.getelementptr %pos[1] : (!llvm.ptr) -> !llvm.ptr, i32
    %nz32 = arith.trunci %nz : i64 to i32
    llvm.store %nz32, %pos1 : i32, !llvm.ptr
    // Entries in ascending m = (ntaps - 1 - k) ch: taps from the last.
    %crd = func.call @at(%s, %o#1) : (!llvm.ptr, i64) -> !llvm.ptr
    %val = func.call @at(%s, %o#2) : (!llvm.ptr, i64) -> !llvm.ptr
    %e = scf.for %j = %c0 to %ntaps step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %k = arith.subi %h, %j : i64
      %tp = func.call @fa(%taps, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> f32
      %on = arith.cmpf une, %t, %zero : f32
      %e1 = scf.if %on -> (i64) {
        %m = arith.muli %j, %ch : i64
        %m32 = arith.trunci %m : i64 to i32
        %cp = llvm.getelementptr %crd[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %m32, %cp : i32, !llvm.ptr
        %vp = func.call @fa(%val, %e) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %t, %vp : f32, !llvm.ptr
        %n = arith.addi %e, %c1 : i64
        scf.yield %n : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e1 : i64
    }
    return
  }

  func.func @au_sfir_run(%s: !llvm.ptr, %in: !llvm.ptr, %out: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %nz = layout.load %s, @au_sfir::@nz : !llvm.ptr -> i64
    %span = layout.load %s, @au_sfir::@span : !llvm.ptr -> i64
    %chunk = layout.load %s, @au_sfir::@chunk : !llvm.ptr -> i64
    %at0 = layout.load %s, @au_sfir::@at : !llvm.ptr -> i64
    %po = layout.load %s, @au_sfir::@pos : !llvm.ptr -> i64
    %co = layout.load %s, @au_sfir::@crd : !llvm.ptr -> i64
    %vo = layout.load %s, @au_sfir::@val : !llvm.ptr -> i64
    %wo = layout.load %s, @au_sfir::@win : !llvm.ptr -> i64
    %pp = func.call @at(%s, %po) : (!llvm.ptr, i64) -> !llvm.ptr
    %cp = func.call @at(%s, %co) : (!llvm.ptr, i64) -> !llvm.ptr
    %vp = func.call @at(%s, %vo) : (!llvm.ptr, i64) -> !llvm.ptr
    %win = func.call @at(%s, %wo) : (!llvm.ptr, i64) -> !llvm.ptr
    %pos = func.call @vec_i32(%pp, %c2) : (!llvm.ptr, i64) -> memref<?xi32>
    %crd = func.call @vec_i32(%cp, %nz) : (!llvm.ptr, i64) -> memref<?xi32>
    %val = func.call @vec_f32(%vp, %nz) : (!llvm.ptr, i64) -> memref<?xf32>
    %spanb = arith.muli %span, %c4 : i64
    %at = scf.for %d = %c0 to %n step %chunk iter_args(%a = %at0) -> (i64) : i64 {
      %left = arith.subi %n, %d : i64
      %k = arith.minsi %chunk, %left : i64
      %end = arith.addi %a, %k : i64
      %full = arith.cmpi sgt, %end, %chunk : i64
      %a1 = scf.if %full -> (i64) {
        %hist = func.call @fa(%win, %a) : (!llvm.ptr, i64) -> !llvm.ptr
        %mv = llvm.call @memmove(%win, %hist, %spanb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %a : i64
      }
      %wa = func.call @fa(%win, %a1) : (!llvm.ptr, i64) -> !llvm.ptr
      %dst = func.call @fa(%wa, %span) : (!llvm.ptr, i64) -> !llvm.ptr
      %src = func.call @fa(%in, %d) : (!llvm.ptr, i64) -> !llvm.ptr
      %kb = arith.muli %k, %c4 : i64
      %cpy = llvm.call @memcpy(%dst, %src, %kb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %wn = arith.addi %span, %k : i64
      %wv = func.call @vec_f32(%wa, %wn) : (!llvm.ptr, i64) -> memref<?xf32>
      %yp = func.call @fa(%out, %d) : (!llvm.ptr, i64) -> !llvm.ptr
      %yv = func.call @vec_f32(%yp, %k) : (!llvm.ptr, i64) -> memref<?xf32>
      func.call @kernel(%pos, %crd, %val, %wv, %yv) : (memref<?xi32>, memref<?xi32>, memref<?xf32>, memref<?xf32>, memref<?xf32>) -> ()
      %a2 = arith.addi %a1, %k : i64
      scf.yield %a2 : i64
    }
    layout.store %at, %s, @au_sfir::@at : i64, !llvm.ptr
    return
  }
}
