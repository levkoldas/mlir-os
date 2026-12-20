// Device shell commands (guest/apps/cmd_hw.mlir) run through a shell
// session with the output captured in a pipe (t_sh_capture), each in the
// verify case that has its device (test.cases); test_cmd_hw_nodev runs
// them without devices.
//
//   test_cmd_hw_nodev     every device command: "<cmd>: ENODEV" (status
//                         1); bad arguments: the usage line (status 2)
//   test_cmd_mem_balloon  balloon lines (case balloon)
//   test_cmd_mem_vmem     virtio-mem state, plug, unplug, resize,
//                         unplug-all (case memio)
//   test_cmd_rtc          clocks, an alarm 1 s ahead, disable (case rtc)
//   test_cmd_snd          streams and events; rec without a store (case snd)
//   test_cmd_input        devices, LED on/off, watch (case vinput)
//   test_cmd_gpu          features, display 0, EDID (case gpu)
//   test_cmd_vcrypto      services, bench round trips (cases vcrypto,
//                         vcrypto-aead)
//   test_cmd_vcrypto_digest  sha256 / hmac / ecdsa against software (case
//                         vcrypto-aead)
//   test_cmd_vcrypto_refused  sha256 on QEMU's builtin back-end, which
//                         offers no SHA-256 (case vcrypto)
//   test_cmd_scsi         capacity, write/read back, sync, task management
//                         functions and AN query (case scsi)
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @putu64(i64)
  llvm.func @serial_out(!llvm.ptr, i64)
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_sh_expect_usage(!llvm.ptr, !llvm.ptr) -> i1
  llvm.func @input_devices() -> i64
  llvm.func @input_dev_kind(i64) -> i64
  llvm.mlir.global internal constant @m_fail("hw command test: \00")
  llvm.mlir.global internal constant @nodev_mem("mem: ENODEV\0A\00")
  llvm.mlir.global internal constant @nodev_rtc("rtc: ENODEV\0A\00")
  llvm.mlir.global internal constant @nodev_snd("snd: ENODEV\0A\00")
  llvm.mlir.global internal constant @nodev_input("input: ENODEV\0A\00")
  llvm.mlir.global internal constant @nodev_gpu("gpu: ENODEV\0A\00")
  llvm.mlir.global internal constant @nodev_vcrypto("vcrypto: ENODEV\0A\00")
  llvm.mlir.global internal constant @nodev_scsi("scsi: ENODEV\0A\00")
  llvm.mlir.global external constant @sh_usage_gpu() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_mem() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @m_status(" exited \00")
  llvm.mlir.global internal constant @m_output(", printed:\0A\00")
  llvm.mlir.global internal constant @t0("mem\00")
  llvm.mlir.global internal constant @t1("usage: scsi [<target>:<lun>] [read <lba> [blocks] | write <lba> <text> | sync | tmf <abort|abort-set|clear-aca|clear-set|nexus|reset|query|query-set|an-query|an-subscribe|eh> [arg]]\0A\00")
  llvm.mlir.global internal constant @t65_err("usage: scsi [<target>:<lun>] [read <lba> [blocks] | write <lba> <text> | sync | tmf <abort|abort-set|clear-aca|clear-set|nexus|reset|query|query-set|an-query|an-subscribe|eh> [arg]]\0A\00")
  llvm.mlir.global internal constant @t64_err("scsi read: EINVAL\0A\00")
  llvm.mlir.global internal constant @tv7_err("usage: vcrypto [bench [KiB] | sha256 <text> | hmac <key> <text> | ecdsa <text>]\0A\00")
  llvm.mlir.global internal constant @tv1_err("vcrypto sha256: EOPNOTSUPP\0A\00")
  llvm.mlir.global internal constant @t52_err("usage: vcrypto [bench [KiB] | sha256 <text> | hmac <key> <text> | ecdsa <text>]\0A\00")
  llvm.mlir.global internal constant @t70_err("input led: EINVAL\0A\00")
  llvm.mlir.global internal constant @t42_err("usage: snd [rec <seconds> | ctl [<id> <value>... | <id> tlv]]\0A\00")
  llvm.mlir.global internal constant @t41_err("snd rec: ENODEV\0A\00")
  llvm.mlir.global internal constant @t36_err("usage: rtc [alarm <seconds> | alarm off]\0A\00")
  llvm.mlir.global internal constant @t27_err("usage: mem [plug|unplug|state <addr> <blocks> | unplug-all | resize | pools | check]\0A\00")
  llvm.mlir.global internal constant @t26_err("mem plug: EINVAL\0A\00")
  llvm.mlir.global internal constant @t2("rtc\00")
  llvm.mlir.global internal constant @t3("snd\00")
  llvm.mlir.global internal constant @t4("input\00")
  llvm.mlir.global internal constant @t5("gpu\00")
  llvm.mlir.global internal constant @t6("vcrypto\00")
  llvm.mlir.global internal constant @t7("scsi\00")
  llvm.mlir.global internal constant @t8("gpu extra\00")
  llvm.mlir.global internal constant @t9("mem resize now\00")
  llvm.mlir.global internal constant @t10("balloon: target \00")
  llvm.mlir.global internal constant @t11(", features 0x\00")
  llvm.mlir.global internal constant @t12("\0Aballoon: stats requests \00")
  llvm.mlir.global internal constant @t13("vmem: region 0x100000000, usable 256 MiB, block 2048 KiB, node 0\0Avmem: plugged 0 MiB, requested 8 MiB\0A\00")
  llvm.mlir.global internal constant @t14("mem state 0x100000000 4\00")
  llvm.mlir.global internal constant @t15("unplugged\0A\00")
  llvm.mlir.global internal constant @t16("mem plug 0x100000000 1\00")
  llvm.mlir.global internal constant @t17("plugged 1 blocks at 0x100000000\0A\00")
  llvm.mlir.global internal constant @t18("mixed\0A\00")
  llvm.mlir.global internal constant @t19("mem unplug 0x100000000 1\00")
  llvm.mlir.global internal constant @t20("unplugged 1 blocks at 0x100000000\0A\00")
  llvm.mlir.global internal constant @t21("mem resize\00")
  llvm.mlir.global internal constant @t22("vmem: plugged 8 MiB, requested 8 MiB\0A\00")
  llvm.mlir.global internal constant @t23("plugged\0A\00")
  llvm.mlir.global internal constant @t24("mem unplug-all\00")
  llvm.mlir.global internal constant @t25("unplugged every block\0A\00")
  llvm.mlir.global internal constant @t26("mem plug 0x100001000 1\00")
  llvm.mlir.global internal constant @t27("mem plug 0x100000000\00")
  llvm.mlir.global internal constant @t28("clock 0: utc 2\00")
  llvm.mlir.global internal constant @t29(" (wall clock)\0Aalarm: \00")
  llvm.mlir.global internal constant @t30("rtc alarm 1\00")
  llvm.mlir.global internal constant @t31("alarm fired \00")
  llvm.mlir.global internal constant @t32(" us after its time\0A\00")
  llvm.mlir.global internal constant @t33("rtc alarm off\00")
  llvm.mlir.global internal constant @t34("alarm disabled\0A\00")
  llvm.mlir.global internal constant @t35("\0Aalarm: disabled\0A\00")
  llvm.mlir.global internal constant @t36("rtc alarm soon\00")
  llvm.mlir.global internal constant @t37("snd: streams 2, jacks 0, chmaps 0\0A\00")
  llvm.mlir.global internal constant @t38("\0Astream 0: output, channels \00")
  llvm.mlir.global internal constant @t39("\0Aevents: jack connected 0, disconnected 0, \00")
  llvm.mlir.global internal constant @t40("\0Astream 1: input, channels \00")
  llvm.mlir.global internal constant @t41("snd rec 1\00")
  llvm.mlir.global internal constant @t42("snd rec 11\00")
  llvm.mlir.global internal constant @t43("gpu: features 0x\00")
  llvm.mlir.global internal constant @t44("\0Adisplay 0: \00")
  llvm.mlir.global internal constant @t45("\0Aedid: RHT product 0x\00")
  llvm.mlir.global internal constant @t46("vcrypto: services 0x\00")
  llvm.mlir.global internal constant @t47(" (cipher\00")
  llvm.mlir.global internal constant @t48("), cipher algos 0x\00")
  llvm.mlir.global internal constant @t49("vcrypto bench 16\00")
  llvm.mlir.global internal constant @t50("aes-128-cbc: 16 KiB in \00")
  llvm.mlir.global internal constant @t51(" MiB/s, round trip ok\0Aaes-128-gcm: \00")
  llvm.mlir.global internal constant @t52("vcrypto bench 6\00")
  llvm.mlir.global internal constant @t53("scsi 0:0: 2048 blocks of 512 bytes, ready\0A\00")
  llvm.mlir.global internal constant @t54("scsi: events \00")
  llvm.mlir.global internal constant @t55("scsi 0:0 write 2000 hello world\00")
  llvm.mlir.global internal constant @t56("wrote 512 bytes to lba 2000\0A\00")
  llvm.mlir.global internal constant @t57("scsi read 2000\00")
  llvm.mlir.global internal constant @t58("00000000  68 65 6c 6c 6f 20 77 6f 72 6c 64 00 00 00 00 00  hello world.....\0A\00")
  llvm.mlir.global internal constant @t59("\0A000001f0  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00  ................\0A\00")
  llvm.mlir.global internal constant @t60("scsi sync\00")
  llvm.mlir.global internal constant @t61("synchronized\0A\00")
  llvm.mlir.global internal constant @t62("scsi 0:0 tmf reset\00")
  llvm.mlir.global internal constant @t63("tmf reset: function complete\0A\00")
  llvm.mlir.global internal constant @tv1("vcrypto sha256 abc\00")
  llvm.mlir.global internal constant @tv2("sha-256: ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad, matches software\0A\00")
  llvm.mlir.global internal constant @tv3("vcrypto hmac key The quick brown fox jumps over the lazy dog\00")
  llvm.mlir.global internal constant @tv4("hmac-sha-256: f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8, matches software\0A\00")
  llvm.mlir.global internal constant @tv5("vcrypto ecdsa hello world\00")
  llvm.mlir.global internal constant @tv6("ecdsa p-256: device signature verified by software, software signature verified by device, altered digest rejected\0A\00")
  llvm.mlir.global internal constant @tv7("vcrypto sha256\00")
  llvm.mlir.global internal constant @ts1("scsi tmf clear-aca\00")
  llvm.mlir.global internal constant @ts2("tmf clear-aca: function rejected\0A\00")
  llvm.mlir.global internal constant @ts3("scsi tmf bogus\00")
  llvm.mlir.global internal constant @ts4("scsi 0:0 tmf an-query\00")
  llvm.mlir.global internal constant @ts5("tmf an-query: function complete, events 0x\00")
  llvm.mlir.global internal constant @ts6(", timeouts \00")
  llvm.mlir.global internal constant @t64("scsi read 2048\00")
  llvm.mlir.global internal constant @t65("scsi 0:x read 1\00")
  llvm.mlir.global internal constant @t66(", serial RING0VINPUT, keyboard leds, ids \00")
  llvm.mlir.global internal constant @t67(", serial RING0TABLET, pointer x 0..32767 y 0..32767, ids \00")
  llvm.mlir.global internal constant @t68("input watch 0\00")
  llvm.mlir.global internal constant @t69("events: 0\0A\00")
  llvm.mlir.global internal constant @t70("input led 9 1 on\00")
  llvm.mlir.global internal constant @t71("input led 0 1 on\00")
  llvm.mlir.global internal constant @t72("input 0: led 1 on\0A\00")
  llvm.mlir.global internal constant @t73("input led 0 1 off\00")
  llvm.mlir.global internal constant @t74("input 0: led 1 off\0A\00")

  func.func private @copy_line(%dst: !llvm.ptr, %src: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %n = llvm.call @strlen(%src) : (!llvm.ptr) -> i64
    %n1 = arith.addi %n, %c1 : i64
    %x = llvm.call @memcpy(%dst, %src, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // The NUL-terminated needle occurs in buf[0, len) (a null needle does).
  func.func private @contains(%buf: !llvm.ptr, %len: i64, %needle: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %needle, %null : !llvm.ptr
    %r = scf.if %none -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %m = llvm.call @strlen(%needle) : (!llvm.ptr) -> i64
      %fits = arith.cmpi ule, %m, %len : i64
      %last0 = arith.subi %len, %m : i64
      %last = arith.select %fits, %last0, %c0 : i64
      %end = arith.addi %last, %c1 : i64
      %stop = arith.select %fits, %end, %c0 : i64
      %f = arith.constant false
      %hit = scf.for %i = %c0 to %stop step %c1 iter_args(%h = %f) -> (i1) : i64 {
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c = llvm.call @memcmp(%p, %needle, %m) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %c, %z32 : i32
        %h2 = arith.ori %h, %eq : i1
        scf.yield %h2 : i1
      }
      scf.yield %hit : i1
    }
    return %r : i1
  }

  // "hw command test: <line> exited <status>, printed:" and the output,
  // on the console.
  func.func private @report(%line: !llvm.ptr, %st: i64, %buf: !llvm.ptr, %n: i64) {
    %m = llvm.mlir.addressof @m_fail : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @puts(%line) : (!llvm.ptr) -> ()
    %ms = llvm.mlir.addressof @m_status : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @putu64(%st) : (i64) -> ()
    %o = llvm.mlir.addressof @m_output : !llvm.ptr
    llvm.call @puts(%o) : (!llvm.ptr) -> ()
    llvm.call @serial_out(%buf, %n) : (!llvm.ptr, i64) -> ()
    return
  }

  // `line` exits with `status` and its output holds every non-null needle.
  func.func private @run_has(%line: !llvm.ptr, %status: i64, %n0: !llvm.ptr, %n1: !llvm.ptr, %n2: !llvm.ptr) -> i1 {
    %cap = arith.constant 16384 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %h0 = func.call @contains(%buf, %r#1, %n0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %h1 = func.call @contains(%buf, %r#1, %n1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %h2 = func.call @contains(%buf, %r#1, %n2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %same = arith.cmpi eq, %r#0, %status : i64
    %a0 = arith.andi %h0, %h1 : i1
    %a1 = arith.andi %a0, %h2 : i1
    %ok = arith.andi %a1, %same : i1
    scf.if %ok {
    } else {
      func.call @report(%line, %r#0, %buf, %r#1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %ok : i1
  }

  // `line` exits with `status` and prints exactly `expect`.
  func.func private @run_exact(%line: !llvm.ptr, %status: i64, %expect: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %cap = arith.constant 16384 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %el = llvm.call @strlen(%expect) : (!llvm.ptr) -> i64
    %samelen = arith.cmpi eq, %r#1, %el : i64
    %samest = arith.cmpi eq, %r#0, %status : i64
    %same = scf.if %samelen -> (i1) {
      %c = llvm.call @memcmp(%buf, %expect, %el) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %ok = arith.andi %same, %samest : i1
    scf.if %ok {
    } else {
      func.call @report(%line, %r#0, %buf, %r#1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %ok : i1
  }

  // Without their devices the device commands fail with ENODEV (status 1)
  // and say so in the session's text; bad arguments print the usage.
  func.func @test_cmd_hw_nodev() -> i64 attributes {test.cases = "base"} {
    %acc0 = arith.constant 0 : i64
    %k1_l = llvm.mlir.addressof @t0 : !llvm.ptr
    %k1_s = arith.constant 1 : i64
    %k1_o = llvm.mlir.addressof @nodev_mem : !llvm.ptr
    %k1 = func.call @run_exact(%k1_l, %k1_s, %k1_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    %k2_l = llvm.mlir.addressof @t2 : !llvm.ptr
    %k2_s = arith.constant 1 : i64
    %k2_o = llvm.mlir.addressof @nodev_rtc : !llvm.ptr
    %k2 = func.call @run_exact(%k2_l, %k2_s, %k2_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code2 = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %k2, %code2) : (i64, i1, i64) -> i64
    %k3_l = llvm.mlir.addressof @t3 : !llvm.ptr
    %k3_s = arith.constant 1 : i64
    %k3_o = llvm.mlir.addressof @nodev_snd : !llvm.ptr
    %k3 = func.call @run_exact(%k3_l, %k3_s, %k3_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %k3, %code3) : (i64, i1, i64) -> i64
    %k4_l = llvm.mlir.addressof @t4 : !llvm.ptr
    %k4_s = arith.constant 1 : i64
    %k4_o = llvm.mlir.addressof @nodev_input : !llvm.ptr
    %k4 = func.call @run_exact(%k4_l, %k4_s, %k4_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code4 = arith.constant 4 : i64
    %acc4 = func.call @t_expect(%acc3, %k4, %code4) : (i64, i1, i64) -> i64
    %k5_l = llvm.mlir.addressof @t5 : !llvm.ptr
    %k5_s = arith.constant 1 : i64
    %k5_o = llvm.mlir.addressof @nodev_gpu : !llvm.ptr
    %k5 = func.call @run_exact(%k5_l, %k5_s, %k5_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code5 = arith.constant 5 : i64
    %acc5 = func.call @t_expect(%acc4, %k5, %code5) : (i64, i1, i64) -> i64
    %k6_l = llvm.mlir.addressof @t6 : !llvm.ptr
    %k6_s = arith.constant 1 : i64
    %k6_o = llvm.mlir.addressof @nodev_vcrypto : !llvm.ptr
    %k6 = func.call @run_exact(%k6_l, %k6_s, %k6_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code6 = arith.constant 6 : i64
    %acc6 = func.call @t_expect(%acc5, %k6, %code6) : (i64, i1, i64) -> i64
    %k7_l = llvm.mlir.addressof @t7 : !llvm.ptr
    %k7_s = arith.constant 1 : i64
    %k7_o = llvm.mlir.addressof @nodev_scsi : !llvm.ptr
    %k7 = func.call @run_exact(%k7_l, %k7_s, %k7_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code7 = arith.constant 7 : i64
    %acc7 = func.call @t_expect(%acc6, %k7, %code7) : (i64, i1, i64) -> i64
    %k8_l = llvm.mlir.addressof @t8 : !llvm.ptr
    %k8_u = llvm.mlir.addressof @sh_usage_gpu : !llvm.ptr
    %k8 = func.call @t_sh_expect_usage(%k8_l, %k8_u) : (!llvm.ptr, !llvm.ptr) -> i1
    %code8 = arith.constant 8 : i64
    %acc8 = func.call @t_expect(%acc7, %k8, %code8) : (i64, i1, i64) -> i64
    %k9_l = llvm.mlir.addressof @t9 : !llvm.ptr
    %k9_u = llvm.mlir.addressof @sh_usage_mem : !llvm.ptr
    %k9 = func.call @t_sh_expect_usage(%k9_l, %k9_u) : (!llvm.ptr, !llvm.ptr) -> i1
    %code9 = arith.constant 9 : i64
    %acc9 = func.call @t_expect(%acc8, %k9, %code9) : (i64, i1, i64) -> i64
    return %acc9 : i64
  }

  // `mem` with the balloon of the balloon case (no virtio-mem): both balloon lines.
  func.func @test_cmd_mem_balloon() -> i64 attributes {test.cases = "balloon"} {
    %acc0 = arith.constant 0 : i64
    %k1_l = llvm.mlir.addressof @t0 : !llvm.ptr
    %k1_s = arith.constant 0 : i64
    %k1_n0 = llvm.mlir.addressof @t10 : !llvm.ptr
    %k1_n1 = llvm.mlir.addressof @t11 : !llvm.ptr
    %k1_n2 = llvm.mlir.addressof @t12 : !llvm.ptr
    %k1 = func.call @run_has(%k1_l, %k1_s, %k1_n0, %k1_n1, %k1_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    return %acc1 : i64
  }

  // `mem` against the memio case's virtio-mem (256 MiB at 4 GiB, 2 MiB blocks,
  // 8 MiB requested): state, plug, unplug, resize, unplug-all, bad input.
  func.func @test_cmd_mem_vmem() -> i64 attributes {test.cases = "memio"} {
    %acc0 = arith.constant 0 : i64
    %k1_l = llvm.mlir.addressof @t0 : !llvm.ptr
    %k1_s = arith.constant 0 : i64
    %k1_o = llvm.mlir.addressof @t13 : !llvm.ptr
    %k1 = func.call @run_exact(%k1_l, %k1_s, %k1_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    %k2_l = llvm.mlir.addressof @t14 : !llvm.ptr
    %k2_s = arith.constant 0 : i64
    %k2_o = llvm.mlir.addressof @t15 : !llvm.ptr
    %k2 = func.call @run_exact(%k2_l, %k2_s, %k2_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code2 = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %k2, %code2) : (i64, i1, i64) -> i64
    %k3_l = llvm.mlir.addressof @t16 : !llvm.ptr
    %k3_s = arith.constant 0 : i64
    %k3_o = llvm.mlir.addressof @t17 : !llvm.ptr
    %k3 = func.call @run_exact(%k3_l, %k3_s, %k3_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %k3, %code3) : (i64, i1, i64) -> i64
    %k4_l = llvm.mlir.addressof @t14 : !llvm.ptr
    %k4_s = arith.constant 0 : i64
    %k4_o = llvm.mlir.addressof @t18 : !llvm.ptr
    %k4 = func.call @run_exact(%k4_l, %k4_s, %k4_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code4 = arith.constant 4 : i64
    %acc4 = func.call @t_expect(%acc3, %k4, %code4) : (i64, i1, i64) -> i64
    %k5_l = llvm.mlir.addressof @t19 : !llvm.ptr
    %k5_s = arith.constant 0 : i64
    %k5_o = llvm.mlir.addressof @t20 : !llvm.ptr
    %k5 = func.call @run_exact(%k5_l, %k5_s, %k5_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code5 = arith.constant 5 : i64
    %acc5 = func.call @t_expect(%acc4, %k5, %code5) : (i64, i1, i64) -> i64
    %k6_l = llvm.mlir.addressof @t21 : !llvm.ptr
    %k6_s = arith.constant 0 : i64
    %k6_o = llvm.mlir.addressof @t22 : !llvm.ptr
    %k6 = func.call @run_exact(%k6_l, %k6_s, %k6_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code6 = arith.constant 6 : i64
    %acc6 = func.call @t_expect(%acc5, %k6, %code6) : (i64, i1, i64) -> i64
    %k7_l = llvm.mlir.addressof @t14 : !llvm.ptr
    %k7_s = arith.constant 0 : i64
    %k7_o = llvm.mlir.addressof @t23 : !llvm.ptr
    %k7 = func.call @run_exact(%k7_l, %k7_s, %k7_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code7 = arith.constant 7 : i64
    %acc7 = func.call @t_expect(%acc6, %k7, %code7) : (i64, i1, i64) -> i64
    %k8_l = llvm.mlir.addressof @t24 : !llvm.ptr
    %k8_s = arith.constant 0 : i64
    %k8_o = llvm.mlir.addressof @t25 : !llvm.ptr
    %k8 = func.call @run_exact(%k8_l, %k8_s, %k8_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code8 = arith.constant 8 : i64
    %acc8 = func.call @t_expect(%acc7, %k8, %code8) : (i64, i1, i64) -> i64
    %k9_l = llvm.mlir.addressof @t26 : !llvm.ptr
    %k9_s = arith.constant 1 : i64
    %k9_o = llvm.mlir.addressof @t26_err : !llvm.ptr
    %k9 = func.call @run_exact(%k9_l, %k9_s, %k9_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code9 = arith.constant 9 : i64
    %acc9 = func.call @t_expect(%acc8, %k9, %code9) : (i64, i1, i64) -> i64
    %k10_l = llvm.mlir.addressof @t27 : !llvm.ptr
    %k10_s = arith.constant 2 : i64
    %k10_o = llvm.mlir.addressof @t27_err : !llvm.ptr
    %k10 = func.call @run_exact(%k10_l, %k10_s, %k10_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code10 = arith.constant 10 : i64
    %acc10 = func.call @t_expect(%acc9, %k10, %code10) : (i64, i1, i64) -> i64
    return %acc10 : i64
  }

  // `rtc` against the rtc case's back-end (one UTC clock with ALARM_CAP): the
  // clock list, an alarm one second ahead, the disable.
  func.func @test_cmd_rtc() -> i64 attributes {test.cases = "rtc"} {
    %acc0 = arith.constant 0 : i64
    %k1_l = llvm.mlir.addressof @t2 : !llvm.ptr
    %k1_s = arith.constant 0 : i64
    %k1_n0 = llvm.mlir.addressof @t28 : !llvm.ptr
    %k1_n1 = llvm.mlir.addressof @t29 : !llvm.ptr
    %k1_n2 = llvm.mlir.zero : !llvm.ptr
    %k1 = func.call @run_has(%k1_l, %k1_s, %k1_n0, %k1_n1, %k1_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    %k2_l = llvm.mlir.addressof @t30 : !llvm.ptr
    %k2_s = arith.constant 0 : i64
    %k2_n0 = llvm.mlir.addressof @t31 : !llvm.ptr
    %k2_n1 = llvm.mlir.addressof @t32 : !llvm.ptr
    %k2_n2 = llvm.mlir.zero : !llvm.ptr
    %k2 = func.call @run_has(%k2_l, %k2_s, %k2_n0, %k2_n1, %k2_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code2 = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %k2, %code2) : (i64, i1, i64) -> i64
    %k3_l = llvm.mlir.addressof @t33 : !llvm.ptr
    %k3_s = arith.constant 0 : i64
    %k3_o = llvm.mlir.addressof @t34 : !llvm.ptr
    %k3 = func.call @run_exact(%k3_l, %k3_s, %k3_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %k3, %code3) : (i64, i1, i64) -> i64
    %k4_l = llvm.mlir.addressof @t2 : !llvm.ptr
    %k4_s = arith.constant 0 : i64
    %k4_n0 = llvm.mlir.addressof @t35 : !llvm.ptr
    %k4_n1 = llvm.mlir.zero : !llvm.ptr
    %k4_n2 = llvm.mlir.zero : !llvm.ptr
    %k4 = func.call @run_has(%k4_l, %k4_s, %k4_n0, %k4_n1, %k4_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code4 = arith.constant 4 : i64
    %acc4 = func.call @t_expect(%acc3, %k4, %code4) : (i64, i1, i64) -> i64
    %k5_l = llvm.mlir.addressof @t36 : !llvm.ptr
    %k5_s = arith.constant 2 : i64
    %k5_o = llvm.mlir.addressof @t36_err : !llvm.ptr
    %k5 = func.call @run_exact(%k5_l, %k5_s, %k5_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code5 = arith.constant 5 : i64
    %acc5 = func.call @t_expect(%acc4, %k5, %code5) : (i64, i1, i64) -> i64
    return %acc5 : i64
  }

  // `snd` against QEMU's virtio-sound (two streams, no jacks or channel maps);
  // the snd case has no object store, so `snd rec` fails.
  func.func @test_cmd_snd() -> i64 attributes {test.cases = "snd"} {
    %acc0 = arith.constant 0 : i64
    %k1_l = llvm.mlir.addressof @t3 : !llvm.ptr
    %k1_s = arith.constant 0 : i64
    %k1_n0 = llvm.mlir.addressof @t37 : !llvm.ptr
    %k1_n1 = llvm.mlir.addressof @t38 : !llvm.ptr
    %k1_n2 = llvm.mlir.addressof @t39 : !llvm.ptr
    %k1 = func.call @run_has(%k1_l, %k1_s, %k1_n0, %k1_n1, %k1_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    %k2_l = llvm.mlir.addressof @t3 : !llvm.ptr
    %k2_s = arith.constant 0 : i64
    %k2_n0 = llvm.mlir.addressof @t40 : !llvm.ptr
    %k2_n1 = llvm.mlir.zero : !llvm.ptr
    %k2_n2 = llvm.mlir.zero : !llvm.ptr
    %k2 = func.call @run_has(%k2_l, %k2_s, %k2_n0, %k2_n1, %k2_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code2 = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %k2, %code2) : (i64, i1, i64) -> i64
    %k3_l = llvm.mlir.addressof @t41 : !llvm.ptr
    %k3_s = arith.constant 1 : i64
    %k3_o = llvm.mlir.addressof @t41_err : !llvm.ptr
    %k3 = func.call @run_exact(%k3_l, %k3_s, %k3_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %k3, %code3) : (i64, i1, i64) -> i64
    %k4_l = llvm.mlir.addressof @t42 : !llvm.ptr
    %k4_s = arith.constant 2 : i64
    %k4_o = llvm.mlir.addressof @t42_err : !llvm.ptr
    %k4 = func.call @run_exact(%k4_l, %k4_s, %k4_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code4 = arith.constant 4 : i64
    %acc4 = func.call @t_expect(%acc3, %k4, %code4) : (i64, i1, i64) -> i64
    return %acc4 : i64
  }

  // `input` against the vinput case's tagged keyboard and tablet: the
  // device list, the keyboard's caps lock LED on and off, an empty watch,
  // and a device that does not exist.
  func.func @test_cmd_input() -> i64 attributes {test.cases = "vinput"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %zero = arith.constant 48 : i64
    %k1_l = llvm.mlir.addressof @t4 : !llvm.ptr
    %k1_s = arith.constant 0 : i64
    %k1_n0 = llvm.mlir.addressof @t66 : !llvm.ptr
    %k1_n1 = llvm.mlir.addressof @t67 : !llvm.ptr
    %k1_n2 = llvm.mlir.zero : !llvm.ptr
    %k1 = func.call @run_has(%k1_l, %k1_s, %k1_n0, %k1_n1, %k1_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %acc1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    // The first device with LEDs (kind bit 2).
    %n = llvm.call @input_devices() : () -> i64
    %kbd = scf.for %i = %c0 to %n step %c1 iter_args(%f = %n) -> (i64) : i64 {
      %kind = llvm.call @input_dev_kind(%i) : (i64) -> i64
      %lb = arith.andi %kind, %c4 : i64
      %led = arith.cmpi ne, %lb, %c0 : i64
      %first = arith.cmpi eq, %f, %n : i64
      %take = arith.andi %led, %first : i1
      %f2 = arith.select %take, %i, %f : i64
      scf.yield %f2 : i64
    }
    %found = arith.cmpi ult, %kbd, %n : i64
    %code2 = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %found, %code2) : (i64, i1, i64) -> i64
    %digit64 = arith.addi %kbd, %zero : i64
    %digit = arith.trunci %digit64 : i64 to i8
    %line = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %want = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %l_on = llvm.mlir.addressof @t71 : !llvm.ptr
    %o_on = llvm.mlir.addressof @t72 : !llvm.ptr
    func.call @copy_line(%line, %l_on) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @copy_line(%want, %o_on) : (!llvm.ptr, !llvm.ptr) -> ()
    %ld = llvm.getelementptr %line[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %wd = llvm.getelementptr %want[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %digit, %ld : i8, !llvm.ptr
    llvm.store %digit, %wd : i8, !llvm.ptr
    %s0 = arith.constant 0 : i64
    %k3 = func.call @run_exact(%line, %s0, %want) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %k3, %code3) : (i64, i1, i64) -> i64
    %l_off = llvm.mlir.addressof @t73 : !llvm.ptr
    %o_off = llvm.mlir.addressof @t74 : !llvm.ptr
    func.call @copy_line(%line, %l_off) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @copy_line(%want, %o_off) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.store %digit, %ld : i8, !llvm.ptr
    llvm.store %digit, %wd : i8, !llvm.ptr
    %k4 = func.call @run_exact(%line, %s0, %want) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code4 = arith.constant 4 : i64
    %acc4 = func.call @t_expect(%acc3, %k4, %code4) : (i64, i1, i64) -> i64
    %k5_l = llvm.mlir.addressof @t68 : !llvm.ptr
    %k5_s = arith.constant 0 : i64
    %k5_o = llvm.mlir.addressof @t69 : !llvm.ptr
    %k5 = func.call @run_exact(%k5_l, %k5_s, %k5_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code5 = arith.constant 5 : i64
    %acc5 = func.call @t_expect(%acc4, %k5, %code5) : (i64, i1, i64) -> i64
    %k6_l = llvm.mlir.addressof @t70 : !llvm.ptr
    %k6_s = arith.constant 1 : i64
    %k6_o = llvm.mlir.addressof @t70_err : !llvm.ptr
    %k6 = func.call @run_exact(%k6_l, %k6_s, %k6_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code6 = arith.constant 6 : i64
    %acc6 = func.call @t_expect(%acc5, %k6, %code6) : (i64, i1, i64) -> i64
    return %acc6 : i64
  }

  // `gpu` against QEMU's virtio-gpu: features, scanout 0 and QEMU's EDID
  // (vendor RHT).
  func.func @test_cmd_gpu() -> i64 attributes {test.cases = "gpu"} {
    %acc0 = arith.constant 0 : i64
    %k1_l = llvm.mlir.addressof @t5 : !llvm.ptr
    %k1_s = arith.constant 0 : i64
    %k1_n0 = llvm.mlir.addressof @t43 : !llvm.ptr
    %k1_n1 = llvm.mlir.addressof @t44 : !llvm.ptr
    %k1_n2 = llvm.mlir.addressof @t45 : !llvm.ptr
    %k1 = func.call @run_has(%k1_l, %k1_s, %k1_n0, %k1_n1, %k1_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    return %acc1 : i64
  }

  // `vcrypto` and a 16 KiB `vcrypto bench`: AES-128-CBC round trip in both
  // cases, AES-128-GCM where the device offers it (vcrypto-aead).
  func.func @test_cmd_vcrypto() -> i64 attributes {test.cases = "vcrypto,vcrypto-aead"} {
    %acc0 = arith.constant 0 : i64
    %k1_l = llvm.mlir.addressof @t6 : !llvm.ptr
    %k1_s = arith.constant 0 : i64
    %k1_n0 = llvm.mlir.addressof @t46 : !llvm.ptr
    %k1_n1 = llvm.mlir.addressof @t47 : !llvm.ptr
    %k1_n2 = llvm.mlir.addressof @t48 : !llvm.ptr
    %k1 = func.call @run_has(%k1_l, %k1_s, %k1_n0, %k1_n1, %k1_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    %k2_l = llvm.mlir.addressof @t49 : !llvm.ptr
    %k2_s = arith.constant 0 : i64
    %k2_n0 = llvm.mlir.addressof @t50 : !llvm.ptr
    %k2_n1 = llvm.mlir.addressof @t51 : !llvm.ptr
    %k2_n2 = llvm.mlir.zero : !llvm.ptr
    %k2 = func.call @run_has(%k2_l, %k2_s, %k2_n0, %k2_n1, %k2_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code2 = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %k2, %code2) : (i64, i1, i64) -> i64
    %k3_l = llvm.mlir.addressof @t52 : !llvm.ptr
    %k3_s = arith.constant 2 : i64
    %k3_o = llvm.mlir.addressof @t52_err : !llvm.ptr
    %k3 = func.call @run_exact(%k3_l, %k3_s, %k3_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %k3, %code3) : (i64, i1, i64) -> i64
    return %acc3 : i64
  }

  // `vcrypto sha256` (FIPS 180-4 "abc"), `vcrypto hmac` (the HMAC-SHA-256
  // of RFC 2104's usual "key" / quick brown fox example) and `vcrypto ecdsa`
  // on crypto_backend.py, each matching the guest's software; `vcrypto
  // sha256` without text is a usage error.
  func.func @test_cmd_vcrypto_digest() -> i64 attributes {test.cases = "vcrypto-aead"} {
    %acc0 = arith.constant 0 : i64
    %s0 = arith.constant 0 : i64
    %s2 = arith.constant 2 : i64
    %l1 = llvm.mlir.addressof @tv1 : !llvm.ptr
    %o1 = llvm.mlir.addressof @tv2 : !llvm.ptr
    %k1 = func.call @run_exact(%l1, %s0, %o1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    %l2 = llvm.mlir.addressof @tv3 : !llvm.ptr
    %o2 = llvm.mlir.addressof @tv4 : !llvm.ptr
    %k2 = func.call @run_exact(%l2, %s0, %o2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code2 = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %k2, %code2) : (i64, i1, i64) -> i64
    %l3 = llvm.mlir.addressof @tv5 : !llvm.ptr
    %o3 = llvm.mlir.addressof @tv6 : !llvm.ptr
    %k3 = func.call @run_exact(%l3, %s0, %o3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %k3, %code3) : (i64, i1, i64) -> i64
    %l4 = llvm.mlir.addressof @tv7 : !llvm.ptr
    %o4 = llvm.mlir.addressof @tv7_err : !llvm.ptr
    %k4 = func.call @run_exact(%l4, %s2, %o4) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code4 = arith.constant 4 : i64
    %acc4 = func.call @t_expect(%acc3, %k4, %code4) : (i64, i1, i64) -> i64
    return %acc4 : i64
  }

  // QEMU's builtin back-end advertises HASH with SHA-1 only: `vcrypto
  // sha256` fails with EOPNOTSUPP (status 1).
  func.func @test_cmd_vcrypto_refused() -> i64 attributes {test.cases = "vcrypto"} {
    %acc0 = arith.constant 0 : i64
    %s1 = arith.constant 1 : i64
    %l1 = llvm.mlir.addressof @tv1 : !llvm.ptr
    %o1 = llvm.mlir.addressof @tv1_err : !llvm.ptr
    %k1 = func.call @run_exact(%l1, %s1, %o1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    return %acc1 : i64
  }

  // `scsi` against the scsi case's 1 MiB disk at 0:0: capacity and readiness,
  // a block written and read back, SYNCHRONIZE CACHE, LOGICAL UNIT RESET,
  // CLEAR ACA (QEMU rejects it), an AN query, an unknown function, reads
  // past the end and malformed addresses refused.
  func.func @test_cmd_scsi() -> i64 attributes {test.cases = "scsi"} {
    %acc0 = arith.constant 0 : i64
    %k1_l = llvm.mlir.addressof @t7 : !llvm.ptr
    %k1_s = arith.constant 0 : i64
    %k1_n0 = llvm.mlir.addressof @t53 : !llvm.ptr
    %k1_n1 = llvm.mlir.addressof @t54 : !llvm.ptr
    %k1_n2 = llvm.mlir.addressof @ts6 : !llvm.ptr
    %k1 = func.call @run_has(%k1_l, %k1_s, %k1_n0, %k1_n1, %k1_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code1 = arith.constant 1 : i64
    %acc1 = func.call @t_expect(%acc0, %k1, %code1) : (i64, i1, i64) -> i64
    %k2_l = llvm.mlir.addressof @t55 : !llvm.ptr
    %k2_s = arith.constant 0 : i64
    %k2_o = llvm.mlir.addressof @t56 : !llvm.ptr
    %k2 = func.call @run_exact(%k2_l, %k2_s, %k2_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code2 = arith.constant 2 : i64
    %acc2 = func.call @t_expect(%acc1, %k2, %code2) : (i64, i1, i64) -> i64
    %k3_l = llvm.mlir.addressof @t57 : !llvm.ptr
    %k3_s = arith.constant 0 : i64
    %k3_n0 = llvm.mlir.addressof @t58 : !llvm.ptr
    %k3_n1 = llvm.mlir.addressof @t59 : !llvm.ptr
    %k3_n2 = llvm.mlir.zero : !llvm.ptr
    %k3 = func.call @run_has(%k3_l, %k3_s, %k3_n0, %k3_n1, %k3_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code3 = arith.constant 3 : i64
    %acc3 = func.call @t_expect(%acc2, %k3, %code3) : (i64, i1, i64) -> i64
    %k4_l = llvm.mlir.addressof @t60 : !llvm.ptr
    %k4_s = arith.constant 0 : i64
    %k4_o = llvm.mlir.addressof @t61 : !llvm.ptr
    %k4 = func.call @run_exact(%k4_l, %k4_s, %k4_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code4 = arith.constant 4 : i64
    %acc4 = func.call @t_expect(%acc3, %k4, %code4) : (i64, i1, i64) -> i64
    %k5_l = llvm.mlir.addressof @t62 : !llvm.ptr
    %k5_s = arith.constant 0 : i64
    %k5_o = llvm.mlir.addressof @t63 : !llvm.ptr
    %k5 = func.call @run_exact(%k5_l, %k5_s, %k5_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code5 = arith.constant 5 : i64
    %acc5 = func.call @t_expect(%acc4, %k5, %code5) : (i64, i1, i64) -> i64
    %k6_l = llvm.mlir.addressof @t64 : !llvm.ptr
    %k6_s = arith.constant 1 : i64
    %k6_o = llvm.mlir.addressof @t64_err : !llvm.ptr
    %k6 = func.call @run_exact(%k6_l, %k6_s, %k6_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code6 = arith.constant 6 : i64
    %acc6 = func.call @t_expect(%acc5, %k6, %code6) : (i64, i1, i64) -> i64
    %k7_l = llvm.mlir.addressof @t65 : !llvm.ptr
    %k7_s = arith.constant 2 : i64
    %k7_o = llvm.mlir.addressof @t65_err : !llvm.ptr
    %k7 = func.call @run_exact(%k7_l, %k7_s, %k7_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code7 = arith.constant 7 : i64
    %acc7 = func.call @t_expect(%acc6, %k7, %code7) : (i64, i1, i64) -> i64
    %k8_l = llvm.mlir.addressof @ts1 : !llvm.ptr
    %k8_s = arith.constant 0 : i64
    %k8_o = llvm.mlir.addressof @ts2 : !llvm.ptr
    %k8 = func.call @run_exact(%k8_l, %k8_s, %k8_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code8 = arith.constant 8 : i64
    %acc8 = func.call @t_expect(%acc7, %k8, %code8) : (i64, i1, i64) -> i64
    %k9_l = llvm.mlir.addressof @ts3 : !llvm.ptr
    %k9_s = arith.constant 2 : i64
    %k9_o = llvm.mlir.addressof @t1 : !llvm.ptr
    %k9 = func.call @run_exact(%k9_l, %k9_s, %k9_o) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %code9 = arith.constant 9 : i64
    %acc9 = func.call @t_expect(%acc8, %k9, %code9) : (i64, i1, i64) -> i64
    %k10_l = llvm.mlir.addressof @ts4 : !llvm.ptr
    %k10_s = arith.constant 0 : i64
    %k10_n0 = llvm.mlir.addressof @ts5 : !llvm.ptr
    %k10_n1 = llvm.mlir.zero : !llvm.ptr
    %k10_n2 = llvm.mlir.zero : !llvm.ptr
    %k10 = func.call @run_has(%k10_l, %k10_s, %k10_n0, %k10_n1, %k10_n2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    %code10 = arith.constant 10 : i64
    %acc10 = func.call @t_expect(%acc9, %k10, %code10) : (i64, i1, i64) -> i64
    return %acc10 : i64
  }
}
