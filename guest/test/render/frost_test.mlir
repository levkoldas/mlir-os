// Wallpaper and frost image tests (guest/render/frost.mlir).
//
// test_frost_uniform: the frost of a uniform opaque 200 x 120 wallpaper
// is exactly the tint composited over the wallpaper's colour in every
// pixel (the clamp-to-edge blur of a constant is the constant), so the
// frost does not darken at the display's edges; without a wallpaper it
// is exactly the tint over the ground.
// frost_wall returns an opaque wallpaper of the display's size as it is
// (the same image, retained), and scales a 320 x 200 one to cover a 200 x
// 200 display: opaque, centred (its middle pixel the source's middle
// pixel's colour within 2 per channel).
// test_frost_bench makes the frost of a 1920 x 1080 gradient wallpaper
// three times and the cover copy of a 1280 x 800 one to 1920 x 1080, and
// prints the fastest of each:
//   frost: 1920x1080 make <us> us, cover <us> us
// Failure codes name the step.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @theme_color(i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @scene_image_blank(i64, i64, i64) -> !llvm.ptr
  llvm.func @scene_image_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @canvas_init(!llvm.ptr, !llvm.ptr, i64, i64, i64)
  llvm.func @canvas_fill_rect(!llvm.ptr, i64, i64, i64, i64, i64)
  llvm.func @frost_wall(!llvm.ptr, i64, i64, i64) -> !llvm.ptr
  llvm.func @frost_make(!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
  llvm.mlir.global internal constant @m_head("frost: 1920x1080 make \00")
  llvm.mlir.global internal constant @m_cover(" us, cover \00")
  llvm.mlir.global internal constant @m_us(" us\0A\00")

  // An opaque w x h image of colour c (null when out of memory).
  func.func private @uniform(%w: i64, %h: i64, %c: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %img = llvm.call @scene_image_blank(%w, %h, %c1) : (i64, i64, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %img, %z : !llvm.ptr
    scf.if %has {
      %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
      %csz = layout.size @canvas
      %cv = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %stride = arith.muli %w, %c4 : i64
      llvm.call @canvas_init(%cv, %px, %w, %h, %stride) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
      llvm.call @canvas_fill_rect(%cv, %c0, %c0, %w, %h, %c) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    }
    return %img : !llvm.ptr
  }

  // The colour tint over opaque colour c (canvas_fill_rect on one pixel).
  func.func private @over(%c: i64, %tint: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %px = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
    %csz = layout.size @canvas
    %cv = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @canvas_init(%cv, %px, %c1, %c1, %c4) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @canvas_fill_rect(%cv, %c0, %c0, %c1, %c1, %c) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    llvm.call @canvas_fill_rect(%cv, %c0, %c0, %c1, %c1, %tint) : (!llvm.ptr, i64, i64, i64, i64, i64) -> ()
    %v = llvm.load %px : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  // Whether every channel of a and b differs by at most d.
  func.func private @near(%a: i64, %b: i64, %d: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c255 = arith.constant 255 : i64
    %true = arith.constant true
    %r = scf.for %k = %c0 to %c32 step %c8 iter_args(%ok = %true) -> (i1) : i64 {
      %x0 = arith.shrui %a, %k : i64
      %y0 = arith.shrui %b, %k : i64
      %x = arith.andi %x0, %c255 : i64
      %y = arith.andi %y0, %c255 : i64
      %d0 = arith.subi %x, %y : i64
      %d1 = arith.subi %y, %x : i64
      %dd = arith.maxsi %d0, %d1 : i64
      %in = arith.cmpi sle, %dd, %d : i64
      %ok1 = arith.andi %ok, %in : i1
      scf.yield %ok1 : i1
    }
    return %r : i1
  }

  // Whether every pixel of the w x h image is within d of colour c.
  func.func private @all_near(%img: !llvm.ptr, %w: i64, %h: i64, %c: i64, %d: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
    %n = arith.muli %w, %h : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%ok = %true) -> (i1) : i64 {
      %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v32 = llvm.load %p : !llvm.ptr -> i32
      %v = arith.extui %v32 : i32 to i64
      %in = func.call @near(%v, %c, %d) : (i64, i64, i64) -> i1
      %ok1 = arith.andi %ok, %in : i1
      scf.yield %ok1 : i1
    }
    return %r : i1
  }

  func.func @test_frost_uniform() -> i64 attributes {test.cases = "base,stack"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c100 = arith.constant 100 : i64
    %c120 = arith.constant 120 : i64
    %c200 = arith.constant 200 : i64
    %c320 = arith.constant 320 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %groundr = layout.constant @TH_GROUND
    %tintr = layout.constant @TH_VIBRANCY
    %ground = func.call @theme_color(%groundr) : (i64) -> i64
    %tint = func.call @theme_color(%tintr) : (i64) -> i64
    %col = arith.constant 0xFF336699 : i64
    %wall = func.call @uniform(%c200, %c120, %col) : (i64, i64, i64) -> !llvm.ptr
    %fr = llvm.call @frost_make(%wall, %c200, %c120, %ground, %tint) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
    %nofr = llvm.icmp "eq" %fr, %z : !llvm.ptr
    cf.cond_br %nofr, ^out(%c1 : i64), ^check
  ^check:
    %want = func.call @over(%col, %tint) : (i64, i64) -> i64
    %ok2 = func.call @all_near(%fr, %c200, %c120, %want, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %e2 = func.call @t_expect(%c0, %ok2, %c2) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%fr) : (!llvm.ptr) -> ()
    // Without a wallpaper: the tint over the ground, exactly.
    %fs = llvm.call @frost_make(%z, %c200, %c120, %ground, %tint) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
    %wsolid = func.call @over(%ground, %tint) : (i64, i64) -> i64
    %ok3 = func.call @all_near(%fs, %c200, %c120, %wsolid, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%fs) : (!llvm.ptr) -> ()
    // frost_wall: as it is at the display's size; covering otherwise.
    %same = llvm.call @frost_wall(%wall, %c200, %c120, %ground) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %ok4 = llvm.icmp "eq" %same, %wall : !llvm.ptr
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%same) : (!llvm.ptr) -> ()
    %col2 = arith.constant 0xFF884422 : i64
    %src = func.call @uniform(%c320, %c200, %col2) : (i64, i64, i64) -> !llvm.ptr
    %cov = llvm.call @frost_wall(%src, %c200, %c200, %ground) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
    %nocov = llvm.icmp "eq" %cov, %z : !llvm.ptr
    %ok5 = scf.if %nocov -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %w = layout.load %cov, @scene_image::@width : !llvm.ptr -> i64
      %h = layout.load %cov, @scene_image::@height : !llvm.ptr -> i64
      %op = layout.load %cov, @scene_image::@opaque : !llvm.ptr -> i64
      %a0 = arith.cmpi eq, %w, %c200 : i64
      %a1 = arith.cmpi eq, %h, %c200 : i64
      %a2 = arith.cmpi eq, %op, %c1 : i64
      %all = func.call @all_near(%cov, %c200, %c200, %col2, %c2) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      %a01 = arith.andi %a0, %a1 : i1
      %a2a = arith.andi %a2, %all : i1
      %r = arith.andi %a01, %a2a : i1
      llvm.call @scene_image_release(%cov) : (!llvm.ptr) -> ()
      scf.yield %r : i1
    }
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    llvm.call @scene_image_release(%src) : (!llvm.ptr) -> ()
    cf.br ^out(%e5 : i64)
  ^out(%e: i64):
    llvm.call @scene_image_release(%wall) : (!llvm.ptr) -> ()
    return %e : i64
  }

  // A w x h opaque gradient (R across, G down).
  func.func private @gradient(%w: i64, %h: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %opq = arith.constant 0xFF000060 : i64
    %img = llvm.call @scene_image_blank(%w, %h, %c1) : (i64, i64, i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %img, %z : !llvm.ptr
    scf.if %has {
      %px = llvm.call @scene_image_pixels(%img) : (!llvm.ptr) -> !llvm.ptr
      scf.for %y = %c0 to %h step %c1 : i64 {
        scf.for %x = %c0 to %w step %c1 : i64 {
          %r0 = arith.muli %x, %c255 : i64
          %r = arith.divui %r0, %w : i64
          %g0 = arith.muli %y, %c255 : i64
          %g = arith.divui %g0, %h : i64
          %rs = arith.shli %r, %c16 : i64
          %gs = arith.shli %g, %c8 : i64
          %v0 = arith.ori %opq, %rs : i64
          %v1 = arith.ori %v0, %gs : i64
          %v = arith.trunci %v1 : i64 to i32
          %row = arith.muli %y, %w : i64
          %i = arith.addi %row, %x : i64
          %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %v, %p : i32, !llvm.ptr
        }
      }
    }
    return %img : !llvm.ptr
  }

  func.func @test_frost_bench() -> i64 attributes {test.cases = "base,stack"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c1000 = arith.constant 1000 : i64
    %w = arith.constant 1920 : i64
    %h = arith.constant 1080 : i64
    %sw = arith.constant 1280 : i64
    %sh = arith.constant 800 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %big = arith.constant 9223372036854775807 : i64
    %groundr = layout.constant @TH_GROUND
    %tintr = layout.constant @TH_VIBRANCY
    %ground = func.call @theme_color(%groundr) : (i64) -> i64
    %tint = func.call @theme_color(%tintr) : (i64) -> i64
    %wall = func.call @gradient(%w, %h) : (i64, i64) -> !llvm.ptr
    %src = func.call @gradient(%sw, %sh) : (i64, i64) -> !llvm.ptr
    %nw = llvm.icmp "eq" %wall, %z : !llvm.ptr
    %ns = llvm.icmp "eq" %src, %z : !llvm.ptr
    %bad = arith.ori %nw, %ns : i1
    cf.cond_br %bad, ^out(%c1 : i64), ^bench
  ^bench:
    %r:3 = scf.for %i = %c0 to %c3 step %c1 iter_args(%bm = %big, %bc = %big, %e = %c0) -> (i64, i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %fr = llvm.call @frost_make(%wall, %w, %h, %ground, %tint) : (!llvm.ptr, i64, i64, i64, i64) -> !llvm.ptr
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %cv = llvm.call @frost_wall(%src, %w, %h, %ground) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
      %t2 = llvm.call @monotonic_ns() : () -> i64
      %f0 = llvm.icmp "eq" %fr, %z : !llvm.ptr
      %f1 = llvm.icmp "eq" %cv, %z : !llvm.ptr
      %f = arith.ori %f0, %f1 : i1
      llvm.call @scene_image_release(%fr) : (!llvm.ptr) -> ()
      llvm.call @scene_image_release(%cv) : (!llvm.ptr) -> ()
      %dm = arith.subi %t1, %t0 : i64
      %dc = arith.subi %t2, %t1 : i64
      %bm1 = arith.minsi %bm, %dm : i64
      %bc1 = arith.minsi %bc, %dc : i64
      %e1 = arith.select %f, %c2, %e : i64
      scf.yield %bm1, %bc1, %e1 : i64, i64, i64
    }
    %m = llvm.mlir.addressof @m_head : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %mu = arith.divui %r#0, %c1000 : i64
    llvm.call @putu64(%mu) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cover : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    %cu = arith.divui %r#1, %c1000 : i64
    llvm.call @putu64(%cu) : (i64) -> ()
    %mus = llvm.mlir.addressof @m_us : !llvm.ptr
    llvm.call @puts(%mus) : (!llvm.ptr) -> ()
    cf.br ^out(%r#2 : i64)
  ^out(%e: i64):
    llvm.call @scene_image_release(%wall) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%src) : (!llvm.ptr) -> ()
    return %e : i64
  }
}
