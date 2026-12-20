// Display scale tests (guest/render/displayscale.mlir), pure.
//
// test_display_scale builds EDID base blocks (header, image size in cm,
// first detailed timing descriptor with active pixels and mm) and checks
// display_scale against mutter's choice worked by hand:
//   QEMU's 1280 x 800 at 100 dpi (325 x 203 mm)            1
//   a 15.6-inch 3840 x 2160 laptop panel (344 x 194 mm)      2
//   a 27-inch 3840 x 2160 monitor (597 x 336 mm)             1
//   a 13.3-inch 2560 x 1600 panel (286 x 179 mm)             2
//   a 10-inch 3840 x 2160 panel (221 x 125 mm)               3
//   a 5-inch 1280 x 720 panel (110 x 62 mm): 2 would leave a
//     640 x 360 logical display, under 600 x 600             1
//   an aspect ratio for a size (160 x 90 mm)                 1
//   no timing descriptor: 34 x 19 cm at 3840 x 2160          2
//   a broken header, or fewer than 128 bytes                 1
// and display_scale_arg: "2" 2, "4" 4, "0", "5", "22", "x" 0.
// Failure codes name the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @display_scale(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @display_scale_arg(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @a2("2")
  llvm.mlir.global internal constant @a4("4")
  llvm.mlir.global internal constant @a0("0")
  llvm.mlir.global internal constant @a5("5")
  llvm.mlir.global internal constant @a22("22")
  llvm.mlir.global internal constant @ax("x")

  func.func private @put(%e: !llvm.ptr, %i: i64, %v: i64) {
    %b = arith.trunci %v : i64 to i8
    %p = llvm.getelementptr %e[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %b, %p : i8, !llvm.ptr
    return
  }

  // An EDID base block into e: header, image size wcm x hcm, and (when
  // clock != 0) a timing descriptor of wpx x hpx pixels on wmm x hmm mm.
  func.func private @edid(%e: !llvm.ptr, %wcm: i64, %hcm: i64, %clock: i64, %wpx: i64, %hpx: i64, %wmm: i64, %hmm: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %c240 = arith.constant 240 : i64
    %c15 = arith.constant 15 : i64
    %n = arith.constant 128 : i64
    %z8 = arith.constant 0 : i8
    %m = llvm.call @memset(%e, %z8, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    scf.for %i = %c1 to %c7 step %c1 : i64 {
      func.call @put(%e, %i, %c255) : (!llvm.ptr, i64, i64) -> ()
    }
    %c21 = arith.constant 21 : i64
    %c22 = arith.constant 22 : i64
    func.call @put(%e, %c21, %wcm) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %c22, %hcm) : (!llvm.ptr, i64, i64) -> ()
    %c54 = arith.constant 54 : i64
    func.call @put(%e, %c54, %clock) : (!llvm.ptr, i64, i64) -> ()
    %c56 = arith.constant 56 : i64
    %c58 = arith.constant 58 : i64
    %c59 = arith.constant 59 : i64
    %c61 = arith.constant 61 : i64
    %c66 = arith.constant 66 : i64
    %c67 = arith.constant 67 : i64
    %c68 = arith.constant 68 : i64
    func.call @put(%e, %c56, %wpx) : (!llvm.ptr, i64, i64) -> ()
    %wh = arith.shrui %wpx, %c8 : i64
    %whs = arith.shli %wh, %c4 : i64
    func.call @put(%e, %c58, %whs) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %c59, %hpx) : (!llvm.ptr, i64, i64) -> ()
    %hh = arith.shrui %hpx, %c8 : i64
    %hhs = arith.shli %hh, %c4 : i64
    func.call @put(%e, %c61, %hhs) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %c66, %wmm) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%e, %c67, %hmm) : (!llvm.ptr, i64, i64) -> ()
    %wmh = arith.shrui %wmm, %c8 : i64
    %wmhs = arith.shli %wmh, %c4 : i64
    %hmh = arith.shrui %hmm, %c8 : i64
    %b68 = arith.ori %wmhs, %hmh : i64
    func.call @put(%e, %c68, %b68) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Whether the EDID of the arguments gives scale want on a dw x dh
  // display.
  func.func private @check(%e: !llvm.ptr, %wcm: i64, %hcm: i64, %clock: i64, %wpx: i64, %hpx: i64, %wmm: i64, %hmm: i64, %dw: i64, %dh: i64, %want: i64) -> i1 {
    %n = arith.constant 128 : i64
    func.call @edid(%e, %wcm, %hcm, %clock, %wpx, %hpx, %wmm, %hmm) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %s = llvm.call @display_scale(%e, %n, %dw, %dh) : (!llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %s, %want : i64
    return %ok : i1
  }

  func.func @test_display_scale() -> i64 attributes {test.pure} {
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
    %c10 = arith.constant 10 : i64
    %clk = arith.constant 1 : i64
    %e = llvm.alloca %c1 x !llvm.array<128 x i8> : (i64) -> !llvm.ptr
    %w1280 = arith.constant 1280 : i64
    %h800 = arith.constant 800 : i64
    %w3840 = arith.constant 3840 : i64
    %h2160 = arith.constant 2160 : i64
    %w2560 = arith.constant 2560 : i64
    %h1600 = arith.constant 1600 : i64
    %h720 = arith.constant 720 : i64
    %m325 = arith.constant 325 : i64
    %m203 = arith.constant 203 : i64
    %m344 = arith.constant 344 : i64
    %m194 = arith.constant 194 : i64
    %m597 = arith.constant 597 : i64
    %m336 = arith.constant 336 : i64
    %m286 = arith.constant 286 : i64
    %m179 = arith.constant 179 : i64
    %m221 = arith.constant 221 : i64
    %m125 = arith.constant 125 : i64
    %m110 = arith.constant 110 : i64
    %m62 = arith.constant 62 : i64
    %m160 = arith.constant 160 : i64
    %m90 = arith.constant 90 : i64
    %cm34 = arith.constant 34 : i64
    %cm19 = arith.constant 19 : i64
    %q1 = func.call @check(%e, %c0, %c0, %clk, %w1280, %h800, %m325, %m203, %w1280, %h800, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %e1 = func.call @t_expect(%c0, %q1, %c1) : (i64, i1, i64) -> i64
    %q2 = func.call @check(%e, %c0, %c0, %clk, %w3840, %h2160, %m344, %m194, %w3840, %h2160, %c2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %e2 = func.call @t_expect(%e1, %q2, %c2) : (i64, i1, i64) -> i64
    %q3 = func.call @check(%e, %c0, %c0, %clk, %w3840, %h2160, %m597, %m336, %w3840, %h2160, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %q3, %c3) : (i64, i1, i64) -> i64
    %q4 = func.call @check(%e, %c0, %c0, %clk, %w2560, %h1600, %m286, %m179, %w2560, %h1600, %c2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %e4 = func.call @t_expect(%e3, %q4, %c4) : (i64, i1, i64) -> i64
    %q5 = func.call @check(%e, %c0, %c0, %clk, %w3840, %h2160, %m221, %m125, %w3840, %h2160, %c3) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %e5 = func.call @t_expect(%e4, %q5, %c5) : (i64, i1, i64) -> i64
    %q6 = func.call @check(%e, %c0, %c0, %clk, %w1280, %h720, %m110, %m62, %w1280, %h720, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %e6 = func.call @t_expect(%e5, %q6, %c6) : (i64, i1, i64) -> i64
    %q7 = func.call @check(%e, %c0, %c0, %clk, %w3840, %h2160, %m160, %m90, %w3840, %h2160, %c1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %e7 = func.call @t_expect(%e6, %q7, %c7) : (i64, i1, i64) -> i64
    %q8 = func.call @check(%e, %cm34, %cm19, %c0, %c0, %c0, %c0, %c0, %w3840, %h2160, %c2) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i1
    %e8 = func.call @t_expect(%e7, %q8, %c8) : (i64, i1, i64) -> i64
    // A broken header; a short block.
    func.call @edid(%e, %c0, %c0, %clk, %w3840, %h2160, %m344, %m194) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %n = arith.constant 128 : i64
    %short = arith.constant 127 : i64
    %ss = llvm.call @display_scale(%e, %short, %w3840, %h2160) : (!llvm.ptr, i64, i64, i64) -> i64
    func.call @put(%e, %c0, %c1) : (!llvm.ptr, i64, i64) -> ()
    %sb = llvm.call @display_scale(%e, %n, %w3840, %h2160) : (!llvm.ptr, i64, i64, i64) -> i64
    %q9a = arith.cmpi eq, %ss, %c1 : i64
    %q9b = arith.cmpi eq, %sb, %c1 : i64
    %q9 = arith.andi %q9a, %q9b : i1
    %e9 = func.call @t_expect(%e8, %q9, %c9) : (i64, i1, i64) -> i64
    // Boot argument values.
    %p2 = llvm.mlir.addressof @a2 : !llvm.ptr
    %p4 = llvm.mlir.addressof @a4 : !llvm.ptr
    %p0 = llvm.mlir.addressof @a0 : !llvm.ptr
    %p5 = llvm.mlir.addressof @a5 : !llvm.ptr
    %p22 = llvm.mlir.addressof @a22 : !llvm.ptr
    %px = llvm.mlir.addressof @ax : !llvm.ptr
    %v2 = llvm.call @display_scale_arg(%p2, %c1) : (!llvm.ptr, i64) -> i64
    %v4 = llvm.call @display_scale_arg(%p4, %c1) : (!llvm.ptr, i64) -> i64
    %v0 = llvm.call @display_scale_arg(%p0, %c1) : (!llvm.ptr, i64) -> i64
    %v5 = llvm.call @display_scale_arg(%p5, %c1) : (!llvm.ptr, i64) -> i64
    %v22 = llvm.call @display_scale_arg(%p22, %c2) : (!llvm.ptr, i64) -> i64
    %vx = llvm.call @display_scale_arg(%px, %c1) : (!llvm.ptr, i64) -> i64
    %a = arith.cmpi eq, %v2, %c2 : i64
    %b = arith.cmpi eq, %v4, %c4 : i64
    %zs0 = arith.ori %v0, %v5 : i64
    %zs1 = arith.ori %v22, %vx : i64
    %zs = arith.ori %zs0, %zs1 : i64
    %cz = arith.cmpi eq, %zs, %c0 : i64
    %ab = arith.andi %a, %b : i1
    %q10 = arith.andi %ab, %cz : i1
    %e10 = func.call @t_expect(%e9, %q10, %c10) : (i64, i1, i64) -> i64
    return %e10 : i64
  }
}
