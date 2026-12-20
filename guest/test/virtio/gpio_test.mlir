// virtio-gpio: request/response encoding, debouncing, argument checks, and
// with a controller (verify case gpio: QEMU vhost-user-gpio-pci served by
// tools/vhost/gpio_backend.py, outputs 0-7 wired to inputs 8-15, line 16
// driven by the host) real requests: line names, directions and values
// through the loopback wiring, edge (rising, falling, both; latched while
// masked) and level (high, low) interrupts, IRQ_TYPE NONE returning the
// posted buffer INVALID, device errors, and the host's pulse train on line
// 16 counted exactly.
module {
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @gpio_req(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @gpio_resp(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @gpio_lines() -> i64
  llvm.func @gpio_get(i64) -> i64
  llvm.func @gpio_get_direction(i64) -> i64
  llvm.func @gpio_set(i64, i64) -> i64
  llvm.func @gpio_set_direction(i64, i64) -> i64
  llvm.func @gpio_get_names(!llvm.ptr, i64) -> i64
  llvm.func @gpio_irq_type(i64, i64) -> i64
  llvm.func @gpio_irq_arm(i64) -> i64
  llvm.func @gpio_debounce(!llvm.ptr, i64, i64) -> i64
  llvm.func @gpio_irq_count(i64) -> i64
  llvm.func @gpio_irq_armed(i64) -> i64
  llvm.func @gpio_irq_wait(i64, i64, i64) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.mlir.global internal constant @m_none("gpio: none\0A\00")
  llvm.mlir.global internal constant @m_ok("gpio: loopback irqs and host pulses ok\0A\00")
  llvm.mlir.global internal constant @name0("LOOP-OUT0\00")
  llvm.mlir.global internal constant @name16("HOST-PULSE\00")

  // SET_VALUE line 7 to 1; responses OK with value, ERR, short.
  func.func @test_gpio_req_resp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %eio = arith.constant -5 : i64
    %qsz = layout.size @gpio_request
    %rsz = layout.size @gpio_response
    %req = llvm.alloca %qsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %resp = llvm.alloca %rsz x i8 : (i64) -> !llvm.ptr
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @gpio_req(%req, %c5, %c7, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %n, %qsz, %c1) : (i64, i64, i64, i64) -> i64
    %w = llvm.load %req : !llvm.ptr -> i64
    // 05 00 07 00 01 00 00 00
    %want = arith.constant 4295426053 : i64
    %a1 = func.call @t_expect_eq(%a0, %w, %want, %c2) : (i64, i64, i64, i64) -> i64
    %ok = arith.constant 256 : i16
    llvm.store %ok, %resp {alignment = 1 : i64} : i16, !llvm.ptr
    %r0 = llvm.call @gpio_resp(%resp, %c2, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r0, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %v = llvm.load %out : !llvm.ptr -> i64
    %a3 = func.call @t_expect_eq(%a2, %v, %c1, %c4) : (i64, i64, i64, i64) -> i64
    %err = arith.constant 1 : i16
    llvm.store %err, %resp {alignment = 1 : i64} : i16, !llvm.ptr
    %r1 = llvm.call @gpio_resp(%resp, %c2, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r1, %eio, %c5) : (i64, i64, i64, i64) -> i64
    llvm.store %ok, %resp {alignment = 1 : i64} : i16, !llvm.ptr
    %r2 = llvm.call @gpio_resp(%resp, %c1, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect_eq(%a4, %r2, %eio, %c6) : (i64, i64, i64, i64) -> i64
    return %a5 : i64
  }

  // Output follows after three equal samples.
  func.func @test_gpio_debounce() -> i64 attributes {test.pure} {
    %a0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = layout.size @gpio_debounce_state
    %st = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%st, %z, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %s1 = arith.constant 1 : i64
    %d1 = llvm.call @gpio_debounce(%st, %s1, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w1 = arith.constant 0 : i64
    %k1 = arith.constant 1 : i64
    %a1 = func.call @t_expect_eq(%a0, %d1, %w1, %k1) : (i64, i64, i64, i64) -> i64
    %s2 = arith.constant 1 : i64
    %d2 = llvm.call @gpio_debounce(%st, %s2, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w2 = arith.constant 0 : i64
    %k2 = arith.constant 2 : i64
    %a2 = func.call @t_expect_eq(%a1, %d2, %w2, %k2) : (i64, i64, i64, i64) -> i64
    %s3 = arith.constant 0 : i64
    %d3 = llvm.call @gpio_debounce(%st, %s3, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w3 = arith.constant 0 : i64
    %k3 = arith.constant 3 : i64
    %a3 = func.call @t_expect_eq(%a2, %d3, %w3, %k3) : (i64, i64, i64, i64) -> i64
    %s4 = arith.constant 1 : i64
    %d4 = llvm.call @gpio_debounce(%st, %s4, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w4 = arith.constant 0 : i64
    %k4 = arith.constant 4 : i64
    %a4 = func.call @t_expect_eq(%a3, %d4, %w4, %k4) : (i64, i64, i64, i64) -> i64
    %s5 = arith.constant 1 : i64
    %d5 = llvm.call @gpio_debounce(%st, %s5, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w5 = arith.constant 0 : i64
    %k5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %d5, %w5, %k5) : (i64, i64, i64, i64) -> i64
    %s6 = arith.constant 1 : i64
    %d6 = llvm.call @gpio_debounce(%st, %s6, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w6 = arith.constant 1 : i64
    %k6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %d6, %w6, %k6) : (i64, i64, i64, i64) -> i64
    %s7 = arith.constant 1 : i64
    %d7 = llvm.call @gpio_debounce(%st, %s7, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w7 = arith.constant 0 : i64
    %k7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %d7, %w7, %k7) : (i64, i64, i64, i64) -> i64
    %s8 = arith.constant 0 : i64
    %d8 = llvm.call @gpio_debounce(%st, %s8, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w8 = arith.constant 0 : i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %d8, %w8, %k8) : (i64, i64, i64, i64) -> i64
    %s9 = arith.constant 0 : i64
    %d9 = llvm.call @gpio_debounce(%st, %s9, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w9 = arith.constant 0 : i64
    %k9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %d9, %w9, %k9) : (i64, i64, i64, i64) -> i64
    %s10 = arith.constant 0 : i64
    %d10 = llvm.call @gpio_debounce(%st, %s10, %c3) : (!llvm.ptr, i64, i64) -> i64
    %w10 = arith.constant 1 : i64
    %k10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %d10, %w10, %k10) : (i64, i64, i64, i64) -> i64
    return %a10 : i64
  }

  // Without a controller every request fails with -ENODEV (or
  // -EOPNOTSUPP for interrupts); malformed arguments with -EINVAL first.
  func.func @test_gpio_args() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %eopnotsupp = arith.constant -95 : i64
    %buf = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %r0 = llvm.call @gpio_set_direction(%c0, %c3) : (i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %r1 = llvm.call @gpio_set(%c0, %c2) : (i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %r2 = llvm.call @gpio_irq_type(%c0, %c5) : (i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %n = llvm.call @gpio_lines() : () -> i64
    %none = arith.cmpi eq, %n, %c0 : i64
    %a3 = scf.if %none -> (i64) {
      %g = llvm.call @gpio_get(%c0) : (i64) -> i64
      %x0 = func.call @t_expect_eq(%a2, %g, %enodev, %c4) : (i64, i64, i64, i64) -> i64
      %d = llvm.call @gpio_get_direction(%c0) : (i64) -> i64
      %x1 = func.call @t_expect_eq(%x0, %d, %enodev, %c5) : (i64, i64, i64, i64) -> i64
      %s = llvm.call @gpio_set(%c0, %c1) : (i64, i64) -> i64
      %x2 = func.call @t_expect_eq(%x1, %s, %enodev, %c6) : (i64, i64, i64, i64) -> i64
      %nm = llvm.call @gpio_get_names(%buf, %c8) : (!llvm.ptr, i64) -> i64
      %x3 = func.call @t_expect_eq(%x2, %nm, %enodev, %c7) : (i64, i64, i64, i64) -> i64
      %it = llvm.call @gpio_irq_type(%c0, %c1) : (i64, i64) -> i64
      %x4 = func.call @t_expect_eq(%x3, %it, %eopnotsupp, %c8) : (i64, i64, i64, i64) -> i64
      %ia = llvm.call @gpio_irq_arm(%c0) : (i64) -> i64
      %c9 = arith.constant 9 : i64
      %x5 = func.call @t_expect_eq(%x4, %ia, %eopnotsupp, %c9) : (i64, i64, i64, i64) -> i64
      scf.yield %x5 : i64
    } else {
      // Past the last line.
      %g = llvm.call @gpio_get(%n) : (i64) -> i64
      %c10 = arith.constant 10 : i64
      %x = func.call @t_expect_eq(%a2, %g, %einval, %c10) : (i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %a3 : i64
  }

  //===-- with a controller ---------------------------------------------===//

  // 32 lines; names: LOOP-OUT0..7, LOOP-IN0..7, HOST-PULSE, 15 unnamed
  // (178 bytes, one NUL per line).
  func.func private @gpio_dev_names(%acc0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %c152 = arith.constant 152 : i64
    %c178 = arith.constant 178 : i64
    %c256 = arith.constant 256 : i64
    %buf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @gpio_lines() : () -> i64
    %k1 = arith.constant 301 : i64
    %a1 = func.call @t_expect_eq(%acc0, %n, %c32, %k1) : (i64, i64, i64, i64) -> i64
    %sz = llvm.call @gpio_get_names(%buf, %c256) : (!llvm.ptr, i64) -> i64
    %k2 = arith.constant 302 : i64
    %a2 = func.call @t_expect_eq(%a1, %sz, %c178, %k2) : (i64, i64, i64, i64) -> i64
    %w0 = llvm.mlir.addressof @name0 : !llvm.ptr
    %d0 = llvm.call @memcmp(%buf, %w0, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d0x = arith.extsi %d0 : i32 to i64
    %k3 = arith.constant 303 : i64
    %a3 = func.call @t_expect_eq(%a2, %d0x, %c0, %k3) : (i64, i64, i64, i64) -> i64
    %p16 = llvm.getelementptr %buf[152] : (!llvm.ptr) -> !llvm.ptr, i8
    %w16 = llvm.mlir.addressof @name16 : !llvm.ptr
    %d16 = llvm.call @memcmp(%p16, %w16, %c11) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %d16x = arith.extsi %d16 : i32 to i64
    %k4 = arith.constant 304 : i64
    %a4 = func.call @t_expect_eq(%a3, %d16x, %c0, %k4) : (i64, i64, i64, i64) -> i64
    %nuls = scf.for %i = %c0 to %c178 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %z = arith.constant 0 : i8
      %isnul = arith.cmpi eq, %b, %z : i8
      %one = arith.extui %isnul : i1 to i64
      %k2b = arith.addi %k, %one : i64
      scf.yield %k2b : i64
    }
    %k5 = arith.constant 305 : i64
    %a5 = func.call @t_expect_eq(%a4, %nuls, %c32, %k5) : (i64, i64, i64, i64) -> i64
    // A capacity below gpio_names_size is refused.
    %small = llvm.call @gpio_get_names(%buf, %c152) : (!llvm.ptr, i64) -> i64
    %enospc = arith.constant -28 : i64
    %k6 = arith.constant 306 : i64
    %a6 = func.call @t_expect_eq(%a5, %small, %enospc, %k6) : (i64, i64, i64, i64) -> i64
    return %a6 : i64
  }

  // Steps 310..: one call each, checked against the device model.
  func.func private @gpio_dev_lines(%acc0: i64) -> i64 {
    %k0 = arith.constant 0 : i64
    %k1 = arith.constant 310 : i64
    %k2 = arith.constant 1 : i64
    %k3 = arith.constant 311 : i64
    %k4 = arith.constant 312 : i64
    %k5 = arith.constant 313 : i64
    %k6 = arith.constant 8 : i64
    %k7 = arith.constant 2 : i64
    %k8 = arith.constant 314 : i64
    %k9 = arith.constant 315 : i64
    %k10 = arith.constant 316 : i64
    %k11 = arith.constant 317 : i64
    %k12 = arith.constant 318 : i64
    %k13 = arith.constant 319 : i64
    %k14 = arith.constant 320 : i64
    %k15 = arith.constant -16 : i64
    %k16 = arith.constant 321 : i64
    %k17 = arith.constant 1000000000 : i64
    %k18 = arith.constant 322 : i64
    %k19 = arith.constant 323 : i64
    %k20 = arith.constant 324 : i64
    %k21 = arith.constant 325 : i64
    %k22 = arith.constant 326 : i64
    %k23 = arith.constant 3 : i64
    %k24 = arith.constant 20000000 : i64
    %k25 = arith.constant 327 : i64
    %k26 = arith.constant -110 : i64
    %k27 = arith.constant 328 : i64
    %k28 = arith.constant 329 : i64
    %k29 = arith.constant 9 : i64
    %k30 = arith.constant 330 : i64
    %k31 = arith.constant 331 : i64
    %k32 = arith.constant 332 : i64
    %k33 = arith.constant 333 : i64
    %k34 = arith.constant 334 : i64
    %k35 = arith.constant 335 : i64
    %k36 = arith.constant 336 : i64
    %k37 = arith.constant 337 : i64
    %k38 = arith.constant 11 : i64
    %k39 = arith.constant 338 : i64
    %k40 = arith.constant 339 : i64
    %k41 = arith.constant 340 : i64
    %k42 = arith.constant 341 : i64
    %k43 = arith.constant 342 : i64
    %k44 = arith.constant 4 : i64
    %k45 = arith.constant 343 : i64
    %k46 = arith.constant 12 : i64
    %k47 = arith.constant 344 : i64
    %k48 = arith.constant 345 : i64
    %k49 = arith.constant 346 : i64
    %k50 = arith.constant 347 : i64
    %k51 = arith.constant 348 : i64
    %k52 = arith.constant 349 : i64
    %k53 = arith.constant 350 : i64
    %k54 = arith.constant 5 : i64
    %k55 = arith.constant 351 : i64
    %k56 = arith.constant 352 : i64
    %k57 = arith.constant 13 : i64
    %k58 = arith.constant 353 : i64
    %k59 = arith.constant 354 : i64
    %k60 = arith.constant 355 : i64
    %k61 = arith.constant 356 : i64
    %k62 = arith.constant 357 : i64
    %k63 = arith.constant 358 : i64
    %k64 = arith.constant 359 : i64
    %k65 = arith.constant 360 : i64
    %k66 = arith.constant 361 : i64
    %k67 = arith.constant 362 : i64
    %k68 = arith.constant 6 : i64
    %k69 = arith.constant 363 : i64
    %k70 = arith.constant 14 : i64
    %k71 = arith.constant 364 : i64
    %k72 = arith.constant 365 : i64
    %k73 = arith.constant 366 : i64
    %k74 = arith.constant 367 : i64
    %k75 = arith.constant 10 : i64
    %k76 = arith.constant 368 : i64
    %k77 = arith.constant 369 : i64
    %k78 = arith.constant 370 : i64
    %k79 = arith.constant 371 : i64
    %k80 = arith.constant 372 : i64
    %k81 = arith.constant 373 : i64
    %k82 = arith.constant 374 : i64
    %k83 = arith.constant 375 : i64
    %k84 = arith.constant -5 : i64
    %k85 = arith.constant 16 : i64
    %k86 = arith.constant 376 : i64
    %k87 = arith.constant 377 : i64
    %k88 = arith.constant 378 : i64
    %k89 = arith.constant 379 : i64
    %k90 = arith.constant 380 : i64
    %k91 = arith.constant 2000000000 : i64
    %k92 = arith.constant 381 : i64
    %k93 = arith.constant 100000000 : i64
    %k94 = arith.constant 382 : i64
    %k95 = arith.constant 383 : i64
    %k96 = arith.constant 384 : i64
    %k97 = arith.constant 385 : i64
    %k98 = arith.constant 386 : i64
    %k99 = arith.constant 387 : i64
    %k100 = arith.constant 388 : i64
    %k101 = arith.constant 389 : i64
    %k102 = arith.constant 390 : i64
    %k103 = arith.constant 391 : i64
    %k104 = arith.constant 392 : i64
    %k105 = arith.constant 393 : i64
    %k106 = arith.constant 394 : i64
    %k107 = arith.constant 395 : i64
    %k108 = arith.constant 396 : i64
    %k109 = arith.constant 397 : i64
    %k110 = arith.constant 398 : i64
    %k111 = arith.constant 399 : i64
    %k112 = arith.constant 400 : i64
    %k113 = arith.constant 401 : i64
    %k114 = arith.constant 402 : i64
    %k115 = arith.constant 403 : i64
    %k116 = arith.constant 15 : i64
    %k117 = arith.constant 404 : i64
    %k118 = arith.constant 405 : i64
    // Output 0 drives input 8; SET_VALUE before SET_DIRECTION OUT.
    %r1 = llvm.call @gpio_get_direction(%k0) : (i64) -> i64
    %a1 = func.call @t_expect_eq(%acc0, %r1, %k0, %k1) : (i64, i64, i64, i64) -> i64
    %r2 = llvm.call @gpio_set(%k0, %k2) : (i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %k0, %k3) : (i64, i64, i64, i64) -> i64
    %r3 = llvm.call @gpio_set_direction(%k0, %k2) : (i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %k0, %k4) : (i64, i64, i64, i64) -> i64
    %r4 = llvm.call @gpio_get_direction(%k0) : (i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %k2, %k5) : (i64, i64, i64, i64) -> i64
    %r5 = llvm.call @gpio_set_direction(%k6, %k7) : (i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %r5, %k0, %k8) : (i64, i64, i64, i64) -> i64
    %r6 = llvm.call @gpio_get(%k6) : (i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %r6, %k2, %k9) : (i64, i64, i64, i64) -> i64
    %r7 = llvm.call @gpio_set(%k0, %k0) : (i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %r7, %k0, %k10) : (i64, i64, i64, i64) -> i64
    %r8 = llvm.call @gpio_get(%k6) : (i64) -> i64
    %a8 = func.call @t_expect_eq(%a7, %r8, %k0, %k11) : (i64, i64, i64, i64) -> i64
    // EDGE_RISING on 8: one buffer per line; falling edges do not fire.
    %r10 = llvm.call @gpio_irq_type(%k6, %k2) : (i64, i64) -> i64
    %a10 = func.call @t_expect_eq(%a8, %r10, %k0, %k12) : (i64, i64, i64, i64) -> i64
    %r11 = llvm.call @gpio_irq_arm(%k6) : (i64) -> i64
    %a11 = func.call @t_expect_eq(%a10, %r11, %k0, %k13) : (i64, i64, i64, i64) -> i64
    %r12 = llvm.call @gpio_irq_arm(%k6) : (i64) -> i64
    %a12 = func.call @t_expect_eq(%a11, %r12, %k15, %k14) : (i64, i64, i64, i64) -> i64
    %r13 = llvm.call @gpio_set(%k0, %k2) : (i64, i64) -> i64
    %a13 = func.call @t_expect_eq(%a12, %r13, %k0, %k16) : (i64, i64, i64, i64) -> i64
    %r14 = llvm.call @gpio_irq_wait(%k6, %k2, %k17) : (i64, i64, i64) -> i64
    %a14 = func.call @t_expect_eq(%a13, %r14, %k2, %k18) : (i64, i64, i64, i64) -> i64
    %r15 = llvm.call @gpio_set(%k0, %k0) : (i64, i64) -> i64
    %a15 = func.call @t_expect_eq(%a14, %r15, %k0, %k19) : (i64, i64, i64, i64) -> i64
    %r16 = llvm.call @gpio_set(%k0, %k2) : (i64, i64) -> i64
    %a16 = func.call @t_expect_eq(%a15, %r16, %k0, %k20) : (i64, i64, i64, i64) -> i64
    %r17 = llvm.call @gpio_irq_wait(%k6, %k7, %k17) : (i64, i64, i64) -> i64
    %a17 = func.call @t_expect_eq(%a16, %r17, %k7, %k21) : (i64, i64, i64, i64) -> i64
    %r18 = llvm.call @gpio_set(%k0, %k0) : (i64, i64) -> i64
    %a18 = func.call @t_expect_eq(%a17, %r18, %k0, %k22) : (i64, i64, i64, i64) -> i64
    %r19 = llvm.call @gpio_irq_wait(%k6, %k23, %k24) : (i64, i64, i64) -> i64
    %a19 = func.call @t_expect_eq(%a18, %r19, %k26, %k25) : (i64, i64, i64, i64) -> i64
    %r20 = llvm.call @gpio_irq_count(%k6) : (i64) -> i64
    %a20 = func.call @t_expect_eq(%a19, %r20, %k7, %k27) : (i64, i64, i64, i64) -> i64
    // EDGE_BOTH on 9 (output 1): the second edge is latched while masked.
    %r22 = llvm.call @gpio_set_direction(%k2, %k2) : (i64, i64) -> i64
    %a22 = func.call @t_expect_eq(%a20, %r22, %k0, %k28) : (i64, i64, i64, i64) -> i64
    %r23 = llvm.call @gpio_set_direction(%k29, %k7) : (i64, i64) -> i64
    %a23 = func.call @t_expect_eq(%a22, %r23, %k0, %k30) : (i64, i64, i64, i64) -> i64
    %r24 = llvm.call @gpio_irq_type(%k29, %k23) : (i64, i64) -> i64
    %a24 = func.call @t_expect_eq(%a23, %r24, %k0, %k31) : (i64, i64, i64, i64) -> i64
    %r25 = llvm.call @gpio_irq_arm(%k29) : (i64) -> i64
    %a25 = func.call @t_expect_eq(%a24, %r25, %k0, %k32) : (i64, i64, i64, i64) -> i64
    %r26 = llvm.call @gpio_set(%k2, %k2) : (i64, i64) -> i64
    %a26 = func.call @t_expect_eq(%a25, %r26, %k0, %k33) : (i64, i64, i64, i64) -> i64
    %r27 = llvm.call @gpio_set(%k2, %k0) : (i64, i64) -> i64
    %a27 = func.call @t_expect_eq(%a26, %r27, %k0, %k34) : (i64, i64, i64, i64) -> i64
    %r28 = llvm.call @gpio_irq_wait(%k29, %k7, %k17) : (i64, i64, i64) -> i64
    %a28 = func.call @t_expect_eq(%a27, %r28, %k7, %k35) : (i64, i64, i64, i64) -> i64
    // EDGE_FALLING on 11 (output 3).
    %r30 = llvm.call @gpio_set(%k23, %k2) : (i64, i64) -> i64
    %a30 = func.call @t_expect_eq(%a28, %r30, %k0, %k36) : (i64, i64, i64, i64) -> i64
    %r31 = llvm.call @gpio_set_direction(%k23, %k2) : (i64, i64) -> i64
    %a31 = func.call @t_expect_eq(%a30, %r31, %k0, %k37) : (i64, i64, i64, i64) -> i64
    %r32 = llvm.call @gpio_set_direction(%k38, %k7) : (i64, i64) -> i64
    %a32 = func.call @t_expect_eq(%a31, %r32, %k0, %k39) : (i64, i64, i64, i64) -> i64
    %r33 = llvm.call @gpio_irq_type(%k38, %k7) : (i64, i64) -> i64
    %a33 = func.call @t_expect_eq(%a32, %r33, %k0, %k40) : (i64, i64, i64, i64) -> i64
    %r34 = llvm.call @gpio_irq_arm(%k38) : (i64) -> i64
    %a34 = func.call @t_expect_eq(%a33, %r34, %k0, %k41) : (i64, i64, i64, i64) -> i64
    %r35 = llvm.call @gpio_set(%k23, %k0) : (i64, i64) -> i64
    %a35 = func.call @t_expect_eq(%a34, %r35, %k0, %k42) : (i64, i64, i64, i64) -> i64
    %r36 = llvm.call @gpio_irq_wait(%k38, %k2, %k17) : (i64, i64, i64) -> i64
    %a36 = func.call @t_expect_eq(%a35, %r36, %k2, %k43) : (i64, i64, i64, i64) -> i64
    // An edge on enabled but masked 12 (output 4) is reported on unmask.
    %r38 = llvm.call @gpio_set_direction(%k44, %k2) : (i64, i64) -> i64
    %a38 = func.call @t_expect_eq(%a36, %r38, %k0, %k45) : (i64, i64, i64, i64) -> i64
    %r39 = llvm.call @gpio_set_direction(%k46, %k7) : (i64, i64) -> i64
    %a39 = func.call @t_expect_eq(%a38, %r39, %k0, %k47) : (i64, i64, i64, i64) -> i64
    %r40 = llvm.call @gpio_irq_type(%k46, %k2) : (i64, i64) -> i64
    %a40 = func.call @t_expect_eq(%a39, %r40, %k0, %k48) : (i64, i64, i64, i64) -> i64
    %r41 = llvm.call @gpio_set(%k44, %k2) : (i64, i64) -> i64
    %a41 = func.call @t_expect_eq(%a40, %r41, %k0, %k49) : (i64, i64, i64, i64) -> i64
    %r42 = llvm.call @gpio_set(%k44, %k0) : (i64, i64) -> i64
    %a42 = func.call @t_expect_eq(%a41, %r42, %k0, %k50) : (i64, i64, i64, i64) -> i64
    %r43 = llvm.call @gpio_irq_count(%k46) : (i64) -> i64
    %a43 = func.call @t_expect_eq(%a42, %r43, %k0, %k51) : (i64, i64, i64, i64) -> i64
    %r44 = llvm.call @gpio_irq_arm(%k46) : (i64) -> i64
    %a44 = func.call @t_expect_eq(%a43, %r44, %k0, %k52) : (i64, i64, i64, i64) -> i64
    %r45 = llvm.call @gpio_irq_wait(%k46, %k2, %k17) : (i64, i64, i64) -> i64
    %a45 = func.call @t_expect_eq(%a44, %r45, %k2, %k53) : (i64, i64, i64, i64) -> i64
    // LEVEL_HIGH on 13 (output 5): masked after firing, fires on unmask
    // only while the level is active.
    %r48 = llvm.call @gpio_set_direction(%k54, %k2) : (i64, i64) -> i64
    %a48 = func.call @t_expect_eq(%a45, %r48, %k0, %k55) : (i64, i64, i64, i64) -> i64
    %r49 = llvm.call @gpio_set(%k54, %k2) : (i64, i64) -> i64
    %a49 = func.call @t_expect_eq(%a48, %r49, %k0, %k56) : (i64, i64, i64, i64) -> i64
    %r50 = llvm.call @gpio_set_direction(%k57, %k7) : (i64, i64) -> i64
    %a50 = func.call @t_expect_eq(%a49, %r50, %k0, %k58) : (i64, i64, i64, i64) -> i64
    %r51 = llvm.call @gpio_irq_type(%k57, %k44) : (i64, i64) -> i64
    %a51 = func.call @t_expect_eq(%a50, %r51, %k0, %k59) : (i64, i64, i64, i64) -> i64
    %r52 = llvm.call @gpio_irq_arm(%k57) : (i64) -> i64
    %a52 = func.call @t_expect_eq(%a51, %r52, %k0, %k60) : (i64, i64, i64, i64) -> i64
    %r53 = llvm.call @gpio_irq_wait(%k57, %k2, %k17) : (i64, i64, i64) -> i64
    %a53 = func.call @t_expect_eq(%a52, %r53, %k2, %k61) : (i64, i64, i64, i64) -> i64
    %r54 = llvm.call @gpio_irq_armed(%k57) : (i64) -> i64
    %a54 = func.call @t_expect_eq(%a53, %r54, %k0, %k62) : (i64, i64, i64, i64) -> i64
    %r55 = llvm.call @gpio_set(%k54, %k0) : (i64, i64) -> i64
    %a55 = func.call @t_expect_eq(%a54, %r55, %k0, %k63) : (i64, i64, i64, i64) -> i64
    %r56 = llvm.call @gpio_irq_arm(%k57) : (i64) -> i64
    %a56 = func.call @t_expect_eq(%a55, %r56, %k0, %k64) : (i64, i64, i64, i64) -> i64
    %r57 = llvm.call @gpio_irq_wait(%k57, %k7, %k24) : (i64, i64, i64) -> i64
    %a57 = func.call @t_expect_eq(%a56, %r57, %k26, %k65) : (i64, i64, i64, i64) -> i64
    %r58 = llvm.call @gpio_set(%k54, %k2) : (i64, i64) -> i64
    %a58 = func.call @t_expect_eq(%a57, %r58, %k0, %k66) : (i64, i64, i64, i64) -> i64
    %r59 = llvm.call @gpio_irq_wait(%k57, %k7, %k17) : (i64, i64, i64) -> i64
    %a59 = func.call @t_expect_eq(%a58, %r59, %k7, %k67) : (i64, i64, i64, i64) -> i64
    // LEVEL_LOW on 14 (output 6 driving 0).
    %r61 = llvm.call @gpio_set_direction(%k68, %k2) : (i64, i64) -> i64
    %a61 = func.call @t_expect_eq(%a59, %r61, %k0, %k69) : (i64, i64, i64, i64) -> i64
    %r62 = llvm.call @gpio_set_direction(%k70, %k7) : (i64, i64) -> i64
    %a62 = func.call @t_expect_eq(%a61, %r62, %k0, %k71) : (i64, i64, i64, i64) -> i64
    %r63 = llvm.call @gpio_irq_type(%k70, %k6) : (i64, i64) -> i64
    %a63 = func.call @t_expect_eq(%a62, %r63, %k0, %k72) : (i64, i64, i64, i64) -> i64
    %r64 = llvm.call @gpio_irq_arm(%k70) : (i64) -> i64
    %a64 = func.call @t_expect_eq(%a63, %r64, %k0, %k73) : (i64, i64, i64, i64) -> i64
    %r65 = llvm.call @gpio_irq_wait(%k70, %k2, %k17) : (i64, i64, i64) -> i64
    %a65 = func.call @t_expect_eq(%a64, %r65, %k2, %k74) : (i64, i64, i64, i64) -> i64
    // IRQ_TYPE NONE: the device returns 10's posted buffer INVALID.
    %r67 = llvm.call @gpio_set_direction(%k75, %k7) : (i64, i64) -> i64
    %a67 = func.call @t_expect_eq(%a65, %r67, %k0, %k76) : (i64, i64, i64, i64) -> i64
    %r68 = llvm.call @gpio_irq_type(%k75, %k2) : (i64, i64) -> i64
    %a68 = func.call @t_expect_eq(%a67, %r68, %k0, %k77) : (i64, i64, i64, i64) -> i64
    %r69 = llvm.call @gpio_irq_arm(%k75) : (i64) -> i64
    %a69 = func.call @t_expect_eq(%a68, %r69, %k0, %k78) : (i64, i64, i64, i64) -> i64
    %r70 = llvm.call @gpio_irq_armed(%k75) : (i64) -> i64
    %a70 = func.call @t_expect_eq(%a69, %r70, %k2, %k79) : (i64, i64, i64, i64) -> i64
    %r71 = llvm.call @gpio_irq_type(%k75, %k0) : (i64, i64) -> i64
    %a71 = func.call @t_expect_eq(%a70, %r71, %k0, %k80) : (i64, i64, i64, i64) -> i64
    %r72 = llvm.call @gpio_irq_armed(%k75) : (i64) -> i64
    %a72 = func.call @t_expect_eq(%a71, %r72, %k0, %k81) : (i64, i64, i64, i64) -> i64
    %r73 = llvm.call @gpio_irq_count(%k75) : (i64) -> i64
    %a73 = func.call @t_expect_eq(%a72, %r73, %k0, %k82) : (i64, i64, i64, i64) -> i64
    // Device errors: interrupt on an output, OUT on the input-only line
    // 16, a trigger change without disabling first.
    %r76 = llvm.call @gpio_irq_type(%k0, %k2) : (i64, i64) -> i64
    %a76 = func.call @t_expect_eq(%a73, %r76, %k84, %k83) : (i64, i64, i64, i64) -> i64
    %r77 = llvm.call @gpio_set_direction(%k85, %k2) : (i64, i64) -> i64
    %a77 = func.call @t_expect_eq(%a76, %r77, %k84, %k86) : (i64, i64, i64, i64) -> i64
    %r78 = llvm.call @gpio_irq_type(%k6, %k7) : (i64, i64) -> i64
    %a78 = func.call @t_expect_eq(%a77, %r78, %k84, %k87) : (i64, i64, i64, i64) -> i64
    // Line 16: the host's 8 pulses, counted exactly.
    %r80 = llvm.call @gpio_set_direction(%k85, %k7) : (i64, i64) -> i64
    %a80 = func.call @t_expect_eq(%a78, %r80, %k0, %k88) : (i64, i64, i64, i64) -> i64
    %r81 = llvm.call @gpio_irq_type(%k85, %k2) : (i64, i64) -> i64
    %a81 = func.call @t_expect_eq(%a80, %r81, %k0, %k89) : (i64, i64, i64, i64) -> i64
    %r82 = llvm.call @gpio_irq_arm(%k85) : (i64) -> i64
    %a82 = func.call @t_expect_eq(%a81, %r82, %k0, %k90) : (i64, i64, i64, i64) -> i64
    %r83 = llvm.call @gpio_irq_wait(%k85, %k6, %k91) : (i64, i64, i64) -> i64
    %a83 = func.call @t_expect_eq(%a82, %r83, %k6, %k92) : (i64, i64, i64, i64) -> i64
    %z84 = llvm.call @sleep_ns(%k93) : (i64) -> i1
    %r85 = llvm.call @gpio_irq_count(%k85) : (i64) -> i64
    %a85 = func.call @t_expect_eq(%a83, %r85, %k6, %k94) : (i64, i64, i64, i64) -> i64
    // Interrupts off, lines released.
    %r87 = llvm.call @gpio_irq_type(%k6, %k0) : (i64, i64) -> i64
    %a87 = func.call @t_expect_eq(%a85, %r87, %k0, %k95) : (i64, i64, i64, i64) -> i64
    %r88 = llvm.call @gpio_irq_type(%k29, %k0) : (i64, i64) -> i64
    %a88 = func.call @t_expect_eq(%a87, %r88, %k0, %k96) : (i64, i64, i64, i64) -> i64
    %r89 = llvm.call @gpio_irq_type(%k38, %k0) : (i64, i64) -> i64
    %a89 = func.call @t_expect_eq(%a88, %r89, %k0, %k97) : (i64, i64, i64, i64) -> i64
    %r90 = llvm.call @gpio_irq_type(%k46, %k0) : (i64, i64) -> i64
    %a90 = func.call @t_expect_eq(%a89, %r90, %k0, %k98) : (i64, i64, i64, i64) -> i64
    %r91 = llvm.call @gpio_irq_type(%k57, %k0) : (i64, i64) -> i64
    %a91 = func.call @t_expect_eq(%a90, %r91, %k0, %k99) : (i64, i64, i64, i64) -> i64
    %r92 = llvm.call @gpio_irq_type(%k70, %k0) : (i64, i64) -> i64
    %a92 = func.call @t_expect_eq(%a91, %r92, %k0, %k100) : (i64, i64, i64, i64) -> i64
    %r93 = llvm.call @gpio_irq_type(%k85, %k0) : (i64, i64) -> i64
    %a93 = func.call @t_expect_eq(%a92, %r93, %k0, %k101) : (i64, i64, i64, i64) -> i64
    %r94 = llvm.call @gpio_set_direction(%k0, %k0) : (i64, i64) -> i64
    %a94 = func.call @t_expect_eq(%a93, %r94, %k0, %k102) : (i64, i64, i64, i64) -> i64
    %r95 = llvm.call @gpio_set_direction(%k2, %k0) : (i64, i64) -> i64
    %a95 = func.call @t_expect_eq(%a94, %r95, %k0, %k103) : (i64, i64, i64, i64) -> i64
    %r96 = llvm.call @gpio_set_direction(%k7, %k0) : (i64, i64) -> i64
    %a96 = func.call @t_expect_eq(%a95, %r96, %k0, %k104) : (i64, i64, i64, i64) -> i64
    %r97 = llvm.call @gpio_set_direction(%k23, %k0) : (i64, i64) -> i64
    %a97 = func.call @t_expect_eq(%a96, %r97, %k0, %k105) : (i64, i64, i64, i64) -> i64
    %r98 = llvm.call @gpio_set_direction(%k44, %k0) : (i64, i64) -> i64
    %a98 = func.call @t_expect_eq(%a97, %r98, %k0, %k106) : (i64, i64, i64, i64) -> i64
    %r99 = llvm.call @gpio_set_direction(%k54, %k0) : (i64, i64) -> i64
    %a99 = func.call @t_expect_eq(%a98, %r99, %k0, %k107) : (i64, i64, i64, i64) -> i64
    %r100 = llvm.call @gpio_set_direction(%k68, %k0) : (i64, i64) -> i64
    %a100 = func.call @t_expect_eq(%a99, %r100, %k0, %k108) : (i64, i64, i64, i64) -> i64
    %r101 = llvm.call @gpio_set_direction(%k6, %k0) : (i64, i64) -> i64
    %a101 = func.call @t_expect_eq(%a100, %r101, %k0, %k109) : (i64, i64, i64, i64) -> i64
    %r102 = llvm.call @gpio_set_direction(%k29, %k0) : (i64, i64) -> i64
    %a102 = func.call @t_expect_eq(%a101, %r102, %k0, %k110) : (i64, i64, i64, i64) -> i64
    %r103 = llvm.call @gpio_set_direction(%k75, %k0) : (i64, i64) -> i64
    %a103 = func.call @t_expect_eq(%a102, %r103, %k0, %k111) : (i64, i64, i64, i64) -> i64
    %r104 = llvm.call @gpio_set_direction(%k38, %k0) : (i64, i64) -> i64
    %a104 = func.call @t_expect_eq(%a103, %r104, %k0, %k112) : (i64, i64, i64, i64) -> i64
    %r105 = llvm.call @gpio_set_direction(%k46, %k0) : (i64, i64) -> i64
    %a105 = func.call @t_expect_eq(%a104, %r105, %k0, %k113) : (i64, i64, i64, i64) -> i64
    %r106 = llvm.call @gpio_set_direction(%k57, %k0) : (i64, i64) -> i64
    %a106 = func.call @t_expect_eq(%a105, %r106, %k0, %k114) : (i64, i64, i64, i64) -> i64
    %r107 = llvm.call @gpio_set_direction(%k70, %k0) : (i64, i64) -> i64
    %a107 = func.call @t_expect_eq(%a106, %r107, %k0, %k115) : (i64, i64, i64, i64) -> i64
    %r108 = llvm.call @gpio_set_direction(%k116, %k0) : (i64, i64) -> i64
    %a108 = func.call @t_expect_eq(%a107, %r108, %k0, %k117) : (i64, i64, i64, i64) -> i64
    %r109 = llvm.call @gpio_set_direction(%k85, %k0) : (i64, i64) -> i64
    %a109 = func.call @t_expect_eq(%a108, %r109, %k0, %k118) : (i64, i64, i64, i64) -> i64
    return %a109 : i64
  }

  // With a controller: the requests above; otherwise "gpio: none".
  func.func @test_gpio_device() -> i64 attributes {test.cases = "gpio"} {
    %c0 = arith.constant 0 : i64
    %n = llvm.call @gpio_lines() : () -> i64
    %has = arith.cmpi ne, %n, %c0 : i64
    %r = scf.if %has -> (i64) {
      %x = func.call @gpio_dev_names(%c0) : (i64) -> i64
      %y = func.call @gpio_dev_lines(%x) : (i64) -> i64
      %ok = arith.cmpi eq, %y, %c0 : i64
      scf.if %ok {
        %m = llvm.mlir.addressof @m_ok : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %y : i64
    } else {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
