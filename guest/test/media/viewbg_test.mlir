// Background views with partial results, cancellation and the decoded image
// cache (media/view.mlir, media/codec/jpeg.mlir jpeg_decode_hook,
// media/imgcache.mlir); verify case `splash` (a display), after
// test_view_fixture's held frame.
//
// The image: a 2048x1536 pattern encoded as a 4:2:0 JPEG with a restart
// interval of 16 MCUs (so its bands decode in parallel).
//
// test_view_progress: jpeg_decode_hook to 640x480 in up to 16 bands reports
// at least 2 bands, rows that add up to at most 480, and the pixels of
// jpeg_decode_scaled; a hook that asks to stop at its first call makes the
// decode return -ECANCELED after at most one call per band (bands already
// past their cancellation check still report; on as many CPUs as bands
// every band may); image_view with a
// sleep that reports cancellation at once returns -ECANCELED with fewer
// rows final than the fitted height, and image_view without one shows the
// whole image (every fitted row final).
// test_view_recall: with the cache on, the first image_view decodes and the
// second is a cache hit (info[3] = 1) that adds a hit to imgc_stat.
module {
  llvm.mlir.global internal @calls(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @rows(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @image(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @image_len(0 : i64) {alignment = 8 : i64} : i64
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @jpeg_encode(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @jpeg_decode_hook(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @jpeg_decode_scaled(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @image_view(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @imgc_stat(i64) -> i64

  // The encoded test image, made once: (buf, len).
  func.func private @make_image() -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %w = arith.constant 2048 : i64
    %h = arith.constant 1536 : i64
    %q = arith.constant 85 : i64
    %ig = llvm.mlir.addressof @image : !llvm.ptr
    %lg = llvm.mlir.addressof @image_len : !llvm.ptr
    %have = llvm.load %ig : !llvm.ptr -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %made = llvm.icmp "ne" %have, %z : !llvm.ptr
    %r:2 = scf.if %made -> (!llvm.ptr, i64) {
      %l = llvm.load %lg : !llvm.ptr -> i64
      scf.yield %have, %l : !llvm.ptr, i64
    } else {
      %n = arith.muli %w, %h : i64
      %bytes = arith.muli %n, %c4 : i64
      %px = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %opaque = arith.constant 4278190080 : i64
      %c3 = arith.constant 3 : i64
      %c5 = arith.constant 5 : i64
      %c8 = arith.constant 8 : i64
      %c255 = arith.constant 255 : i64
      scf.for %y = %c0 to %h step %c1 : i64 {
        scf.for %x = %c0 to %w step %c1 : i64 {
          %r0 = arith.muli %x, %c3 : i64
          %g0 = arith.muli %y, %c5 : i64
          %b0 = arith.xori %x, %y : i64
          %rr = arith.andi %r0, %c255 : i64
          %gg = arith.andi %g0, %c255 : i64
          %bb = arith.andi %b0, %c255 : i64
          %rs = arith.shli %rr, %c16 : i64
          %gs = arith.shli %gg, %c8 : i64
          %v0 = arith.ori %rs, %gs : i64
          %v1 = arith.ori %v0, %bb : i64
          %v = arith.ori %v1, %opaque : i64
          %v32 = arith.trunci %v : i64 to i32
          %yw = arith.muli %y, %w : i64
          %i = arith.addi %yw, %x : i64
          %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %v32, %p : i32, !llvm.ptr
        }
      }
      %cap = arith.constant 8388608 : i64
      %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %len = llvm.call @jpeg_encode(%px, %w, %h, %q, %c1, %c16, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%px) : (!llvm.ptr) -> ()
      llvm.store %out, %ig : !llvm.ptr, !llvm.ptr
      llvm.store %len, %lg : i64, !llvm.ptr
      scf.yield %out, %len : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  func.func private @count_rows(%ctx: !llvm.ptr, %y0: i64, %y1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @calls : !llvm.ptr
    %rg = llvm.mlir.addressof @rows : !llvm.ptr
    %n = arith.subi %y1, %y0 : i64
    %o = llvm.atomicrmw add %cg, %c1 seq_cst : !llvm.ptr, i64
    %o2 = llvm.atomicrmw add %rg, %n seq_cst : !llvm.ptr, i64
    return %c0 : i64
  }

  func.func private @stop_rows(%ctx: !llvm.ptr, %y0: i64, %y1: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @calls : !llvm.ptr
    %o = llvm.atomicrmw add %cg, %c1 seq_cst : !llvm.ptr, i64
    return %c1 : i64
  }

  func.func private @sleep_cancel(%ctx: !llvm.ptr, %ns: i64) -> i64 {
    %ecanceled = arith.constant -125 : i64
    return %ecanceled : i64
  }

  func.func @test_view_progress() -> i64 attributes {test.cases = "splash"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %dw = arith.constant 640 : i64
    %dh = arith.constant 480 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %img:2 = func.call @make_image() : () -> (!llvm.ptr, i64)
    %n = arith.muli %dw, %dh : i64
    %bytes = arith.muli %n, %c4 : i64
    %a = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %cg = llvm.mlir.addressof @calls : !llvm.ptr
    %rg = llvm.mlir.addressof @rows : !llvm.ptr
    llvm.store %c0, %cg : i64, !llvm.ptr
    llvm.store %c0, %rg : i64, !llvm.ptr
    %hook = work.fn_addr @count_rows
    %r1 = llvm.call @jpeg_decode_hook(%img#0, %img#1, %a, %dw, %dh, %c16, %hook, %z) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %r2 = llvm.call @jpeg_decode_scaled(%img#0, %img#1, %b, %dw, %dh) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %calls = llvm.load %cg : !llvm.ptr -> i64
    %rows = llvm.load %rg : !llvm.ptr -> i64
    %k0 = arith.cmpi eq, %r1, %n : i64
    %k1 = arith.cmpi eq, %r2, %n : i64
    %k2 = arith.cmpi uge, %calls, %c2 : i64
    %k3 = arith.cmpi ule, %rows, %dh : i64
    %cmp = llvm.call @memcmp(%a, %b, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z32 = arith.constant 0 : i32
    %k4 = arith.cmpi eq, %cmp, %z32 : i32
    %u0 = arith.andi %k0, %k1 : i1
    %u1 = arith.andi %k2, %k3 : i1
    %u2 = arith.andi %u0, %u1 : i1
    %ok0 = arith.andi %u2, %k4 : i1
    %a0 = func.call @t_expect(%c0, %ok0, %c1) : (i64, i1, i64) -> i64
    // A hook that stops at once.
    llvm.store %c0, %cg : i64, !llvm.ptr
    %stop = work.fn_addr @stop_rows
    %r3 = llvm.call @jpeg_decode_hook(%img#0, %img#1, %a, %dw, %dh, %c16, %stop, %z) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %stopped = llvm.load %cg : !llvm.ptr -> i64
    %ecanceled = arith.constant -125 : i64
    %k5 = arith.cmpi eq, %r3, %ecanceled : i64
    // Bands already past their cancellation check when the hook asked to
    // stop still write and report their rows (with as many CPUs as bands,
    // every band may), so the calls are between 1 and the band count.
    %k6a = arith.cmpi ule, %stopped, %calls : i64
    %k6b = arith.cmpi uge, %stopped, %c1 : i64
    %k6 = arith.andi %k6a, %k6b : i1
    %ok1 = arith.andi %k5, %k6 : i1
    %a1 = func.call @t_expect(%a0, %ok1, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    // A view cancelled at its first frame, then a whole one.
    %info = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %fi5 = llvm.getelementptr %info[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %sc = work.fn_addr @sleep_cancel
    %v1 = llvm.call @image_view(%img#0, %img#1, %c0, %info, %sc, %z) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %cutrows = llvm.load %fi5 : !llvm.ptr -> i64
    %v2 = llvm.call @image_view(%img#0, %img#1, %c0, %info, %z, %z) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %allrows = llvm.load %fi5 : !llvm.ptr -> i64
    %k7 = arith.cmpi eq, %v1, %ecanceled : i64
    %k8 = arith.cmpi ult, %cutrows, %allrows : i64
    %k9 = arith.cmpi eq, %v2, %c0 : i64
    %u3 = arith.andi %k7, %k8 : i1
    %ok2 = arith.andi %u3, %k9 : i1
    %a2 = func.call @t_expect(%a1, %ok2, %c3) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  func.func @test_view_recall() -> i64 attributes {test.cases = "splash"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %img:2 = func.call @make_image() : () -> (!llvm.ptr, i64)
    %info = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %fi3 = llvm.getelementptr %info[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %h0 = llvm.call @imgc_stat(%c2) : (i64) -> i64
    %v1 = llvm.call @image_view(%img#0, %img#1, %c1, %info, %z, %z) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %first = llvm.load %fi3 : !llvm.ptr -> i64
    %v2 = llvm.call @image_view(%img#0, %img#1, %c1, %info, %z, %z) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %second = llvm.load %fi3 : !llvm.ptr -> i64
    %h1 = llvm.call @imgc_stat(%c2) : (i64) -> i64
    %k0 = arith.cmpi eq, %v1, %c0 : i64
    %k1 = arith.cmpi eq, %v2, %c0 : i64
    %k2 = arith.cmpi eq, %first, %c0 : i64
    %k3 = arith.cmpi eq, %second, %c1 : i64
    %k4 = arith.cmpi ugt, %h1, %h0 : i64
    %u0 = arith.andi %k0, %k1 : i1
    %u1 = arith.andi %k2, %k3 : i1
    %u2 = arith.andi %u0, %u1 : i1
    %ok = arith.andi %u2, %k4 : i1
    %a0 = func.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    return %a0 : i64
  }
}
