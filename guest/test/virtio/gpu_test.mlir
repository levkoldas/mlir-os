// virtio-gpu driver tests (guest/virtio/gpu.mlir).  The device tests run
// against the GPU QEMU attaches (verify cases `gpu` and `devices`) and skip
// without one.  test_gpu_scanout puts a 640x480 test pattern on
// scanout 0, prints "GPU PATTERN 640x480" and keeps it there for 3 s so
// tools/screendump_check.py can compare QEMU's screendump against the
// pattern: pixel (x, y) = R x mod 256, G y mod 256, B 255 when bit 5 of x
// and y differ, else 0.  Failure codes name the failing step.
// test_gpu_scanout and test_gpu_surface skip on a device whose 2D
// commands reach no display (gpu_2d_display false: virtio-gpu-rutabaga
// with only the cross-domain context, verify case gpu-wayland); there a
// RESOURCE_FLUSH of a resource never set as a scanout also crashes QEMU
// 11.1.3 (rutabaga_cmd_resource_flush matches scanout_bitmask 0 against
// scanout 0 and reads the resource's null pixman image).
module {
  llvm.mlir.global internal constant @msg_pattern("GPU PATTERN 640x480\0A\00")
  llvm.mlir.global internal constant @msg_nodev("gpu: no device\0A\00")
  llvm.mlir.global internal constant @msg_no2d("gpu: 2D commands reach no display on this device (cross-domain only)\0A\00")
  llvm.func @gpu_2d_display() -> i1
  llvm.func @gpu_available() -> i1
  llvm.func @gpu_status(i64, i64) -> i64
  llvm.func @gpu_resource_id() -> i64
  llvm.func @gpu_fence_next() -> i64
  llvm.func @gpu_get_display_info() -> i64
  llvm.func @gpu_display(i64, !llvm.ptr) -> i64
  llvm.func @gpu_features() -> i64
  llvm.func @gpu_edid() -> !llvm.ptr
  llvm.func @gpu_edid_size() -> i64
  llvm.func @gpu_get_edid(i64, !llvm.ptr) -> i64
  llvm.func @gpu_resource_create_2d(i64, i64, i64, i64) -> i64
  llvm.func @gpu_resource_unref(i64) -> i64
  llvm.func @gpu_resource_attach_backing(i64, !llvm.ptr, i64) -> i64
  llvm.func @gpu_resource_detach_backing(i64) -> i64
  llvm.func @gpu_set_scanout(i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_transfer_to_host_2d(i64, i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_resource_flush(i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_surface_create(i64, i64, !llvm.ptr) -> i64
  llvm.func @gpu_surface_pixels(!llvm.ptr) -> !llvm.ptr
  llvm.func @gpu_surface_stride(!llvm.ptr) -> i64
  llvm.func @gpu_surface_id(!llvm.ptr) -> i64
  llvm.func @gpu_surface_destroy(!llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1

  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @gpu_cursor_image(!llvm.ptr) -> i64
  llvm.func @gpu_cursor_update(i64, i64, i64, i64, i64, i64) -> i64
  llvm.func @gpu_cursor_move(i64, i64, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)

  func.func @test_gpu_status() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,devices,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,viommu"} {
    %ok = arith.constant 4352 : i64
    %info = arith.constant 4353 : i64
    %oom = arith.constant 4609 : i64
    %scan = arith.constant 4610 : i64
    %param = arith.constant 4613 : i64
    %unspec = arith.constant 4608 : i64
    %tmo = arith.constant -110 : i64
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %eio = arith.constant -5 : i64
    %r0 = llvm.call @gpu_status(%ok, %ok) : (i64, i64) -> i64
    %r1 = llvm.call @gpu_status(%info, %ok) : (i64, i64) -> i64
    %r2 = llvm.call @gpu_status(%oom, %ok) : (i64, i64) -> i64
    %r3 = llvm.call @gpu_status(%scan, %ok) : (i64, i64) -> i64
    %r4 = llvm.call @gpu_status(%param, %ok) : (i64, i64) -> i64
    %r5 = llvm.call @gpu_status(%unspec, %ok) : (i64, i64) -> i64
    %r6 = llvm.call @gpu_status(%tmo, %ok) : (i64, i64) -> i64
    %r7 = llvm.call @gpu_status(%info, %info) : (i64, i64) -> i64
    %a0 = arith.cmpi eq, %r0, %c0 : i64
    %a1 = arith.cmpi eq, %r1, %eio : i64
    %a2 = arith.cmpi eq, %r2, %enomem : i64
    %a3 = arith.cmpi eq, %r3, %einval : i64
    %a4 = arith.cmpi eq, %r4, %einval : i64
    %a5 = arith.cmpi eq, %r5, %eio : i64
    %a6 = arith.cmpi eq, %r6, %tmo : i64
    %a7 = arith.cmpi eq, %r7, %c0 : i64
    %b0 = arith.andi %a0, %a1 : i1
    %b1 = arith.andi %a2, %a3 : i1
    %b2 = arith.andi %a4, %a5 : i1
    %b3 = arith.andi %a6, %a7 : i1
    %d0 = arith.andi %b0, %b1 : i1
    %d1 = arith.andi %b2, %b3 : i1
    %all = arith.andi %d0, %d1 : i1
    %c1 = arith.constant 1 : i64
    %r = arith.select %all, %c0, %c1 : i64
    return %r : i64
  }

  // Test pattern into a w x h buffer of 32-bit B8G8R8X8 pixels.
  func.func private @draw_pattern(%px: !llvm.ptr, %w: i64, %h: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    scf.for %y = %c0 to %h step %c1 : i64 {
      scf.for %x = %c0 to %w step %c1 : i64 {
        %r = arith.andi %x, %c255 : i64
        %g = arith.andi %y, %c255 : i64
        %xb = arith.shrui %x, %c5 : i64
        %yb = arith.shrui %y, %c5 : i64
        %xx = arith.xori %xb, %yb : i64
        %bit = arith.andi %xx, %c1 : i64
        %b = arith.muli %bit, %c255 : i64
        %rs = arith.shli %r, %c16 : i64
        %gs = arith.shli %g, %c8 : i64
        %rg = arith.ori %rs, %gs : i64
        %v = arith.ori %rg, %b : i64
        %v32 = arith.trunci %v : i64 to i32
        %row = arith.muli %y, %w : i64
        %i = arith.addi %row, %x : i64
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v32, %p : i32, !llvm.ptr
      }
    }
    return
  }

  // Every 2D command of §5.7.6.8 answered with its success type, the
  // device's error types for bad requests, and the pattern on scanout 0.
  func.func @test_gpu_scanout() -> i64 attributes {test.cases = "desktop,devices,gpu,gpu-gl,gpu-hostmem,gpu-resize,gpu-venus,iommu,iommu-fs,splash,stack,text,video,vinput,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %w = arith.constant 640 : i64
    %h = arith.constant 480 : i64
    %ok_nodata = arith.constant 4352 : i64
    %ok_info = arith.constant 4353 : i64
    %err_scan = arith.constant 4610 : i64
    %err_res = arith.constant 4611 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^kind, ^none
  ^none:
    %why = llvm.mlir.addressof @msg_nodev : !llvm.ptr
    %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %skipped : i64
  ^kind:
    %d2 = llvm.call @gpu_2d_display() : () -> i1
    cf.cond_br %d2, ^info, ^no2d
  ^no2d:
    %why2 = llvm.mlir.addressof @msg_no2d : !llvm.ptr
    %skipped2 = llvm.call @t_skip(%why2) : (!llvm.ptr) -> i64
    return %skipped2 : i64
  ^info:
    %t1 = llvm.call @gpu_get_display_info() : () -> i64
    %e1 = func.call @t_expect_eq(%c0, %t1, %ok_info, %c1) : (i64, i64, i64, i64) -> i64
    %rect = llvm.alloca %c1 x !llvm.array<4 x i32> {alignment = 4 : i64} : (i64) -> !llvm.ptr
    %en = llvm.call @gpu_display(%c0, %rect) : (i64, !llvm.ptr) -> i64
    %dw32 = layout.load %rect, @gpu_rect::@width : !llvm.ptr -> i32
    %dh32 = layout.load %rect, @gpu_rect::@height : !llvm.ptr -> i32
    %dw = arith.extui %dw32 : i32 to i64
    %dh = arith.extui %dh32 : i32 to i64
    %enabled = arith.cmpi eq, %en, %c1 : i64
    %dwok = arith.cmpi ne, %dw, %c0 : i64
    %dhok = arith.cmpi ne, %dh, %c0 : i64
    %d0 = arith.andi %enabled, %dwok : i1
    %disp = arith.andi %d0, %dhok : i1
    %s2 = arith.constant 2 : i64
    %clean1 = arith.cmpi eq, %e1, %c0 : i64
    %e2a = arith.select %disp, %c0, %s2 : i64
    %e2 = arith.select %clean1, %e2a, %e1 : i64
    // Errors the device must report: resource id 0, an unknown scanout,
    // an unknown resource.
    %s3 = arith.constant 3 : i64
    %t3 = llvm.call @gpu_resource_create_2d(%c0, %c2, %w, %h) : (i64, i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %t3, %err_res, %s3) : (i64, i64, i64, i64) -> i64
    %s4 = arith.constant 4 : i64
    %bogus_scan = arith.constant 99 : i64
    %id = llvm.call @gpu_resource_id() : () -> i64
    %t4 = llvm.call @gpu_set_scanout(%bogus_scan, %id, %c0, %c0, %w, %h) : (i64, i64, i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %t4, %err_scan, %s4) : (i64, i64, i64, i64) -> i64
    %s5 = arith.constant 5 : i64
    %t5 = llvm.call @gpu_set_scanout(%c0, %id, %c0, %c0, %w, %h) : (i64, i64, i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %t5, %err_res, %s5) : (i64, i64, i64, i64) -> i64
    // The pattern resource; its backing is two scatter entries.
    %s6 = arith.constant 6 : i64
    %t6 = llvm.call @gpu_resource_create_2d(%id, %c2, %w, %h) : (i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %t6, %ok_nodata, %s6) : (i64, i64, i64, i64) -> i64
    %ok6 = arith.cmpi eq, %e6, %c0 : i64
    cf.cond_br %ok6, ^backing, ^out(%e6 : i64)
  ^backing:
    %size = arith.constant 1228800 : i64
    %half = arith.constant 614400 : i64
    %px = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    func.call @draw_pattern(%px, %w, %h) : (!llvm.ptr, i64, i64) -> ()
    %esz = layout.size @sg
    %entsb = arith.muli %c2, %esz : i64
    %ents = llvm.alloca %entsb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %px2 = llvm.getelementptr %px[%half] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @sg_set(%ents, %c0, %px, %half) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @sg_set(%ents, %c1, %px2, %half) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %s7 = arith.constant 7 : i64
    %t7 = llvm.call @gpu_resource_attach_backing(%id, %ents, %c2) : (i64, !llvm.ptr, i64) -> i64
    %e7 = func.call @t_expect_eq(%c0, %t7, %ok_nodata, %s7) : (i64, i64, i64, i64) -> i64
    %s8 = arith.constant 8 : i64
    %t8 = llvm.call @gpu_set_scanout(%c0, %id, %c0, %c0, %w, %h) : (i64, i64, i64, i64, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %t8, %ok_nodata, %s8) : (i64, i64, i64, i64) -> i64
    %s9 = arith.constant 9 : i64
    %f1 = llvm.call @gpu_fence_next() : () -> i64
    %t9 = llvm.call @gpu_transfer_to_host_2d(%id, %c0, %c0, %w, %h, %c0, %f1) : (i64, i64, i64, i64, i64, i64, i64) -> i64
    %e9 = func.call @t_expect_eq(%e8, %t9, %ok_nodata, %s9) : (i64, i64, i64, i64) -> i64
    %s10 = arith.constant 10 : i64
    %f2 = llvm.call @gpu_fence_next() : () -> i64
    %t10 = llvm.call @gpu_resource_flush(%id, %c0, %c0, %w, %h, %f2) : (i64, i64, i64, i64, i64, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %t10, %ok_nodata, %s10) : (i64, i64, i64, i64) -> i64
    %shown = arith.cmpi eq, %e10, %c0 : i64
    scf.if %shown {
      %mp = llvm.mlir.addressof @msg_pattern : !llvm.ptr
      llvm.call @puts(%mp) : (!llvm.ptr) -> ()
      %hold = arith.constant 3000000000 : i64
      %slept = llvm.call @sleep_ns(%hold) : (i64) -> i1
    }
    // Scanout 0 off, then the resource goes.  Tests run in name order, so
    // the compositor (started by the test_render_* tests) does not run
    // yet.
    %s11 = arith.constant 11 : i64
    %t11 = llvm.call @gpu_set_scanout(%c0, %c0, %c0, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64) -> i64
    %r11 = llvm.call @gpu_status(%t11, %ok_nodata) : (i64, i64) -> i64
    %ok11 = arith.cmpi eq, %r11, %c0 : i64
    %clean10 = arith.cmpi eq, %e10, %c0 : i64
    %e11a = arith.select %ok11, %c0, %s11 : i64
    %e11 = arith.select %clean10, %e11a, %e10 : i64
    %s12 = arith.constant 12 : i64
    %t12 = llvm.call @gpu_resource_detach_backing(%id) : (i64) -> i64
    %e12 = func.call @t_expect_eq(%e11, %t12, %ok_nodata, %s12) : (i64, i64, i64, i64) -> i64
    %s13 = arith.constant 13 : i64
    %t13 = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
    %e13 = func.call @t_expect_eq(%e12, %t13, %ok_nodata, %s13) : (i64, i64, i64, i64) -> i64
    %ok12 = arith.cmpi eq, %t12, %ok_nodata : i64
    scf.if %ok12 {
      llvm.call @free(%px) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%e13 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // VIRTIO_GPU_F_EDID: the probe's copy and a fresh GET_EDID both carry a
  // base EDID block (header 00 FF FF FF FF FF FF 00).
  func.func @test_gpu_edid() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %c1056 = arith.constant 1056 : i64
    %ok_edid = arith.constant 4356 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    %f = llvm.call @gpu_features() : () -> i64
    %eb = arith.andi %f, %c2 : i64
    %has = arith.cmpi ne, %eb, %c0 : i64
    %run = arith.andi %avail, %has : i1
    cf.cond_br %run, ^go, ^none
  ^none:
    return %c0 : i64
  ^go:
    %n = llvm.call @gpu_edid_size() : () -> i64
    %big = arith.cmpi uge, %n, %c128 : i64
    cf.cond_br %big, ^hdr, ^out(%c1 : i64)
  ^hdr:
    %ed = llvm.call @gpu_edid() : () -> !llvm.ptr
    %h0 = llvm.load %ed {alignment = 1 : i64} : !llvm.ptr -> i64
    %magic = arith.constant 72057594037927680 : i64
    %hok = arith.cmpi eq, %h0, %magic : i64
    cf.cond_br %hok, ^fresh, ^out(%c2 : i64)
  ^fresh:
    %resp = llvm.call @alloc_zeroed(%c1056) : (i64) -> !llvm.ptr
    %t = llvm.call @gpu_get_edid(%c0, %resp) : (i64, !llvm.ptr) -> i64
    %e = func.call @t_expect_eq(%c0, %t, %ok_edid, %c3) : (i64, i64, i64, i64) -> i64
    %fp = llvm.getelementptr %resp[%c32] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %f0 = llvm.load %fp {alignment = 1 : i64} : !llvm.ptr -> i64
    %fok = arith.cmpi eq, %f0, %magic : i64
    %clean = arith.cmpi eq, %e, %c0 : i64
    %e2a = arith.select %fok, %c0, %c4 : i64
    %e2 = arith.select %clean, %e2a, %e : i64
    llvm.call @free(%resp) : (!llvm.ptr) -> ()
    cf.br ^out(%e2 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  // Renderer API: create (a zero width is refused), the pattern drawn and
  // transferred whole and as a damage rectangle, a fenced flush, destroy.
  func.func @test_gpu_surface() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c50 = arith.constant 50 : i64
    %w = arith.constant 320 : i64
    %h = arith.constant 200 : i64
    %einval = arith.constant -22 : i64
    %ok_nodata = arith.constant 4352 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^kind, ^none
  ^none:
    return %c0 : i64
  ^kind:
    %d2 = llvm.call @gpu_2d_display() : () -> i1
    cf.cond_br %d2, ^go, ^no2d
  ^no2d:
    %why2 = llvm.mlir.addressof @msg_no2d : !llvm.ptr
    %skipped2 = llvm.call @t_skip(%why2) : (!llvm.ptr) -> i64
    return %skipped2 : i64
  ^go:
    %bad = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rz = llvm.call @gpu_surface_create(%c0, %h, %bad) : (i64, i64, !llvm.ptr) -> i64
    %zok = arith.cmpi eq, %rz, %einval : i64
    cf.cond_br %zok, ^create, ^out(%c1 : i64)
  ^create:
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = llvm.call @gpu_surface_create(%w, %h, %out) : (i64, i64, !llvm.ptr) -> i64
    %cok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %cok, ^draw, ^out(%c2 : i64)
  ^draw:
    %s = llvm.load %out : !llvm.ptr -> !llvm.ptr
    %px = llvm.call @gpu_surface_pixels(%s) : (!llvm.ptr) -> !llvm.ptr
    %stride = llvm.call @gpu_surface_stride(%s) : (!llvm.ptr) -> i64
    %id = llvm.call @gpu_surface_id(%s) : (!llvm.ptr) -> i64
    %c1280 = arith.constant 1280 : i64
    %sok = arith.cmpi eq, %stride, %c1280 : i64
    %e3 = arith.select %sok, %c0, %c3 : i64
    func.call @draw_pattern(%px, %w, %h) : (!llvm.ptr, i64, i64) -> ()
    %t1 = llvm.call @gpu_transfer_to_host_2d(%id, %c0, %c0, %w, %h, %c0, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %t1, %ok_nodata, %c4) : (i64, i64, i64, i64) -> i64
    // Rectangle (10, 50) 50x10 starts at byte 50 * stride + 10 * 4.
    %ro = arith.muli %c50, %stride : i64
    %c40 = arith.constant 40 : i64
    %off = arith.addi %ro, %c40 : i64
    %t2 = llvm.call @gpu_transfer_to_host_2d(%id, %c10, %c50, %c50, %c10, %off, %c0) : (i64, i64, i64, i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %t2, %ok_nodata, %c5) : (i64, i64, i64, i64) -> i64
    %fence = llvm.call @gpu_fence_next() : () -> i64
    %t3 = llvm.call @gpu_resource_flush(%id, %c10, %c50, %c50, %c10, %fence) : (i64, i64, i64, i64, i64, i64) -> i64
    %e6 = func.call @t_expect_eq(%e5, %t3, %ok_nodata, %c6) : (i64, i64, i64, i64) -> i64
    %d = llvm.call @gpu_surface_destroy(%s) : (!llvm.ptr) -> i64
    %e7 = func.call @t_expect_eq(%e6, %d, %c0, %c7) : (i64, i64, i64, i64) -> i64
    cf.br ^out(%e7 : i64)
  ^out(%e: i64):
    return %e : i64
  }

  // The cursor queue: a 64 x 64 cursor image, shown (UPDATE_CURSOR) with
  // its hot spot at (100, 50), moved (MOVE_CURSOR), hidden again
  // (resource 0), its resource released.  The device answers each with
  // the used buffer.
  func.func @test_gpu_cursor() -> i64 attributes {test.cases = "desktop,devices,gpu,gpu-gl,gpu-hostmem,gpu-resize,gpu-venus,gpu-wayland,iommu,iommu-fs,splash,stack,text,video,vinput,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c50 = arith.constant 50 : i64
    %c80 = arith.constant 80 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %bytes = arith.constant 16384 : i64
    %ok_nodata = arith.constant 4352 : i64
    %avail = llvm.call @gpu_available() : () -> i1
    cf.cond_br %avail, ^go, ^none
  ^none:
    %why = llvm.mlir.addressof @msg_nodev : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    return %sk : i64
  ^go:
    %px = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %opaque = arith.constant -1 : i32
    llvm.store %opaque, %px : i32, !llvm.ptr
    %id = llvm.call @gpu_cursor_image(%px) : (!llvm.ptr) -> i64
    %made = arith.cmpi sgt, %id, %c0 : i64
    %e1 = arith.select %made, %c0, %c1 : i64
    cf.cond_br %made, ^show, ^out(%e1 : i64)
  ^show:
    %u = llvm.call @gpu_cursor_update(%c0, %id, %c100, %c50, %c2, %c3) : (i64, i64, i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%c0, %u, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %m = llvm.call @gpu_cursor_move(%c0, %c200, %c80) : (i64, i64, i64) -> i64
    %e3 = func.call @t_expect_eq(%e2, %m, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %h = llvm.call @gpu_cursor_update(%c0, %c0, %c0, %c0, %c0, %c0) : (i64, i64, i64, i64, i64, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %h, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %t = llvm.call @gpu_resource_unref(%id) : (i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %t, %ok_nodata, %c5) : (i64, i64, i64, i64) -> i64
    %unrefd = arith.cmpi eq, %t, %ok_nodata : i64
    scf.if %unrefd {
      llvm.call @free(%px) : (!llvm.ptr) -> ()
    }
    cf.br ^out(%e5 : i64)
  ^out(%e: i64):
    return %e : i64
  }
}
