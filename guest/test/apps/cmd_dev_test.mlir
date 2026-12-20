// Device shell commands (apps/cmd_dev.mlir) run in shell sessions with
// their output captured (test/lib/shell.mlir), each in the verify case
// that has its device; test_cmd_dev_absent runs them without devices.
// A step that fails prints its line and output; the test returns the
// first failing step's number.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @fs_present() -> i1
  llvm.func @p9_present() -> i1
  llvm.func @gpio_lines() -> i64
  llvm.func @gpio_set(i64, i64) -> i64
  llvm.func @i2c_present() -> i1
  llvm.func @spi_config() -> !llvm.ptr
  llvm.func @scmi_present() -> i1
  llvm.mlir.global external @vnsm_q() : !llvm.ptr
  func.func private @t_sh_expect_usage(!llvm.ptr, !llvm.ptr) -> i1
  llvm.mlir.global external constant @sh_usage_fs() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_gpio() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_i2c() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_spi() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_scmi() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_usage_nsm() : !llvm.array<0 x i8>

  // Runs one step: acc, else 0 when `line` exits with `status` and prints
  // exactly `expect`, else `code`.
  func.func private @step(%acc: i64, %line: !llvm.ptr, %status: i64, %expect: !llvm.ptr, %code: i64) -> i64 {
    %ok = func.call @t_sh_expect(%line, %status, %expect) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // A step that exits with status 2 printing exactly the usage line
  // `usage` (r0-gen mph @sh_usage_<name>) and its newline.
  func.func private @step_usage(%acc: i64, %line: !llvm.ptr, %usage: !llvm.ptr, %code: i64) -> i64 {
    %ok = func.call @t_sh_expect_usage(%line, %usage) : (!llvm.ptr, !llvm.ptr) -> i1
    %r = func.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  // Sets output 0 high 200 ms after it starts (the edge test_gpio_shell
  // waits for on input 8).
  func.func private @gpio_rise(%unused: !llvm.ptr) -> i64 {
    %ms200 = arith.constant 200000000 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = llvm.call @sleep_ns(%ms200) : (i64) -> i1
    %r = llvm.call @gpio_set(%c0, %c1) : (i64, i64) -> i64
    return %r : i64
  }

  llvm.mlir.global internal constant @cmd_dev_absent_l0("fs info\00")
  llvm.mlir.global internal constant @cmd_dev_absent_o0("fs: ENODEV\0A\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l1("p9 info\00")
  llvm.mlir.global internal constant @cmd_dev_absent_o1("p9: ENODEV\0A\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l2("gpio ls\00")
  llvm.mlir.global internal constant @cmd_dev_absent_o2("gpio: ENODEV\0A\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l3("i2c scan\00")
  llvm.mlir.global internal constant @cmd_dev_absent_o3("i2c: ENODEV\0A\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l4("spi info\00")
  llvm.mlir.global internal constant @cmd_dev_absent_o4("spi: ENODEV\0A\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l5("scmi info\00")
  llvm.mlir.global internal constant @cmd_dev_absent_o5("scmi: ENODEV\0A\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l6("nsm describe\00")
  llvm.mlir.global internal constant @cmd_dev_absent_o6("nsm: ENODEV\0A\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l7("nsm random 4\00")
  llvm.mlir.global internal constant @cmd_dev_absent_o7("nsm: ENODEV\0A\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l8("fs\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l9("fs stat\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l10("gpio dir 1\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l11("i2c read 0x80 1\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l12("spi xfer 0\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l13("scmi trip 0\00")
  llvm.mlir.global internal constant @cmd_dev_absent_l14("nsm pcr x\00")
  // Without the devices every command fails with ENODEV (status 1, the
  // error in the session's text); malformed arguments print the usage
  // first (status 2).
  func.func @test_cmd_dev_absent() -> i64 attributes {test.cases = "base,pgo"} {
    %c0 = arith.constant 0 : i64
    %l0 = llvm.mlir.addressof @cmd_dev_absent_l0 : !llvm.ptr
    %o0 = llvm.mlir.addressof @cmd_dev_absent_o0 : !llvm.ptr
    %s0 = arith.constant 1 : i64
    %k0 = arith.constant 1 : i64
    %a0 = func.call @step(%c0, %l0, %s0, %o0, %k0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l1 = llvm.mlir.addressof @cmd_dev_absent_l1 : !llvm.ptr
    %o1 = llvm.mlir.addressof @cmd_dev_absent_o1 : !llvm.ptr
    %s1 = arith.constant 1 : i64
    %k1 = arith.constant 2 : i64
    %a1 = func.call @step(%a0, %l1, %s1, %o1, %k1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l2 = llvm.mlir.addressof @cmd_dev_absent_l2 : !llvm.ptr
    %o2 = llvm.mlir.addressof @cmd_dev_absent_o2 : !llvm.ptr
    %s2 = arith.constant 1 : i64
    %k2 = arith.constant 3 : i64
    %a2 = func.call @step(%a1, %l2, %s2, %o2, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l3 = llvm.mlir.addressof @cmd_dev_absent_l3 : !llvm.ptr
    %o3 = llvm.mlir.addressof @cmd_dev_absent_o3 : !llvm.ptr
    %s3 = arith.constant 1 : i64
    %k3 = arith.constant 4 : i64
    %a3 = func.call @step(%a2, %l3, %s3, %o3, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l4 = llvm.mlir.addressof @cmd_dev_absent_l4 : !llvm.ptr
    %o4 = llvm.mlir.addressof @cmd_dev_absent_o4 : !llvm.ptr
    %s4 = arith.constant 1 : i64
    %k4 = arith.constant 5 : i64
    %a4 = func.call @step(%a3, %l4, %s4, %o4, %k4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l5 = llvm.mlir.addressof @cmd_dev_absent_l5 : !llvm.ptr
    %o5 = llvm.mlir.addressof @cmd_dev_absent_o5 : !llvm.ptr
    %s5 = arith.constant 1 : i64
    %k5 = arith.constant 6 : i64
    %a5 = func.call @step(%a4, %l5, %s5, %o5, %k5) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l6 = llvm.mlir.addressof @cmd_dev_absent_l6 : !llvm.ptr
    %o6 = llvm.mlir.addressof @cmd_dev_absent_o6 : !llvm.ptr
    %s6 = arith.constant 1 : i64
    %k6 = arith.constant 7 : i64
    %a6 = func.call @step(%a5, %l6, %s6, %o6, %k6) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l7 = llvm.mlir.addressof @cmd_dev_absent_l7 : !llvm.ptr
    %o7 = llvm.mlir.addressof @cmd_dev_absent_o7 : !llvm.ptr
    %s7 = arith.constant 1 : i64
    %k7 = arith.constant 8 : i64
    %a7 = func.call @step(%a6, %l7, %s7, %o7, %k7) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %l8 = llvm.mlir.addressof @cmd_dev_absent_l8 : !llvm.ptr
    %o8 = llvm.mlir.addressof @sh_usage_fs : !llvm.ptr
    %k8 = arith.constant 9 : i64
    %a8 = func.call @step_usage(%a7, %l8, %o8, %k8) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %l9 = llvm.mlir.addressof @cmd_dev_absent_l9 : !llvm.ptr
    %o9 = llvm.mlir.addressof @sh_usage_fs : !llvm.ptr
    %k9 = arith.constant 10 : i64
    %a9 = func.call @step_usage(%a8, %l9, %o9, %k9) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %l10 = llvm.mlir.addressof @cmd_dev_absent_l10 : !llvm.ptr
    %o10 = llvm.mlir.addressof @sh_usage_gpio : !llvm.ptr
    %k10 = arith.constant 11 : i64
    %a10 = func.call @step_usage(%a9, %l10, %o10, %k10) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %l11 = llvm.mlir.addressof @cmd_dev_absent_l11 : !llvm.ptr
    %o11 = llvm.mlir.addressof @sh_usage_i2c : !llvm.ptr
    %k11 = arith.constant 12 : i64
    %a11 = func.call @step_usage(%a10, %l11, %o11, %k11) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %l12 = llvm.mlir.addressof @cmd_dev_absent_l12 : !llvm.ptr
    %o12 = llvm.mlir.addressof @sh_usage_spi : !llvm.ptr
    %k12 = arith.constant 13 : i64
    %a12 = func.call @step_usage(%a11, %l12, %o12, %k12) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %l13 = llvm.mlir.addressof @cmd_dev_absent_l13 : !llvm.ptr
    %o13 = llvm.mlir.addressof @sh_usage_scmi : !llvm.ptr
    %k13 = arith.constant 14 : i64
    %a13 = func.call @step_usage(%a12, %l13, %o13, %k13) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %l14 = llvm.mlir.addressof @cmd_dev_absent_l14 : !llvm.ptr
    %o14 = llvm.mlir.addressof @sh_usage_nsm : !llvm.ptr
    %k14 = arith.constant 15 : i64
    %a14 = func.call @step_usage(%a13, %l14, %o14, %k14) : (i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %a14 : i64
  }

  llvm.mlir.global internal constant @fs_shell_l0("fs info | grep tag\00")
  llvm.mlir.global internal constant @fs_shell_o0("tag r0fs\0A\00")
  llvm.mlir.global internal constant @fs_shell_l1("fs ls | grep data.bin\00")
  llvm.mlir.global internal constant @fs_shell_o1("- data.bin\0A\00")
  llvm.mlir.global internal constant @fs_shell_l2("fs stat data.bin | grep size\00")
  llvm.mlir.global internal constant @fs_shell_o2("size 20000\0A\00")
  llvm.mlir.global internal constant @fs_shell_l3("fs stat /data.bin | grep type\00")
  llvm.mlir.global internal constant @fs_shell_o3("type file\0A\00")
  llvm.mlir.global internal constant @fs_shell_l4("fs cat data.bin | wc\00")
  llvm.mlir.global internal constant @fs_shell_o4("78 470 20000\0A\00")
  llvm.mlir.global internal constant @fs_shell_l5("fs write rw.bin 13 DINSX\00")
  llvm.mlir.global internal constant @fs_shell_o5("5 bytes written\0A\00")
  llvm.mlir.global internal constant @fs_shell_l6("fs cat rw.bin | wc\00")
  llvm.mlir.global internal constant @fs_shell_o6("16 97 4096\0A\00")
  llvm.mlir.global internal constant @fs_shell_l7("fs stat missing.bin\00")
  llvm.mlir.global internal constant @fs_shell_o7("fs: ENOENT\0A\00")
  llvm.mlir.global internal constant @fs_shell_l8("fs write rw.bin x DINSX\00")
  llvm.mlir.global internal constant @fs_shell_o8("usage: fs info | ls [path] | stat <path> | cat <path> | write <path> <offset> <text> | import <path>\0A\00")
  llvm.mlir.global internal constant @fs_shell_skip("fs: no device\00")
  // virtio-fs export of cases fs and fs-dax (there cat and write go
  // through the DAX window): data.bin (20000 bytes of (13 i + 7) & 0xff)
  // and rw.bin (4096 bytes of (5 i + 3) & 0xff after test_fs_fuse_ops); the
  // write puts back bytes 13..17 unchanged ("DINSX"), so the host-side
  // check of rw.bin still holds.
  func.func @test_fs_shell() -> i64 attributes {test.cases = "fs,fs-dax"} {
    %c0 = arith.constant 0 : i64
    %present = llvm.call @fs_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %l0 = llvm.mlir.addressof @fs_shell_l0 : !llvm.ptr
      %o0 = llvm.mlir.addressof @fs_shell_o0 : !llvm.ptr
      %s0 = arith.constant 0 : i64
      %k0 = arith.constant 1 : i64
      %a0 = func.call @step(%c0, %l0, %s0, %o0, %k0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @fs_shell_l1 : !llvm.ptr
      %o1 = llvm.mlir.addressof @fs_shell_o1 : !llvm.ptr
      %s1 = arith.constant 0 : i64
      %k1 = arith.constant 2 : i64
      %a1 = func.call @step(%a0, %l1, %s1, %o1, %k1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l2 = llvm.mlir.addressof @fs_shell_l2 : !llvm.ptr
      %o2 = llvm.mlir.addressof @fs_shell_o2 : !llvm.ptr
      %s2 = arith.constant 0 : i64
      %k2 = arith.constant 3 : i64
      %a2 = func.call @step(%a1, %l2, %s2, %o2, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l3 = llvm.mlir.addressof @fs_shell_l3 : !llvm.ptr
      %o3 = llvm.mlir.addressof @fs_shell_o3 : !llvm.ptr
      %s3 = arith.constant 0 : i64
      %k3 = arith.constant 4 : i64
      %a3 = func.call @step(%a2, %l3, %s3, %o3, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l4 = llvm.mlir.addressof @fs_shell_l4 : !llvm.ptr
      %o4 = llvm.mlir.addressof @fs_shell_o4 : !llvm.ptr
      %s4 = arith.constant 0 : i64
      %k4 = arith.constant 5 : i64
      %a4 = func.call @step(%a3, %l4, %s4, %o4, %k4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l5 = llvm.mlir.addressof @fs_shell_l5 : !llvm.ptr
      %o5 = llvm.mlir.addressof @fs_shell_o5 : !llvm.ptr
      %s5 = arith.constant 0 : i64
      %k5 = arith.constant 6 : i64
      %a5 = func.call @step(%a4, %l5, %s5, %o5, %k5) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l6 = llvm.mlir.addressof @fs_shell_l6 : !llvm.ptr
      %o6 = llvm.mlir.addressof @fs_shell_o6 : !llvm.ptr
      %s6 = arith.constant 0 : i64
      %k6 = arith.constant 7 : i64
      %a6 = func.call @step(%a5, %l6, %s6, %o6, %k6) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l7 = llvm.mlir.addressof @fs_shell_l7 : !llvm.ptr
      %o7 = llvm.mlir.addressof @fs_shell_o7 : !llvm.ptr
      %s7 = arith.constant 1 : i64
      %k7 = arith.constant 8 : i64
      %a7 = func.call @step(%a6, %l7, %s7, %o7, %k7) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l8 = llvm.mlir.addressof @fs_shell_l8 : !llvm.ptr
      %o8 = llvm.mlir.addressof @fs_shell_o8 : !llvm.ptr
      %s8 = arith.constant 2 : i64
      %k8 = arith.constant 9 : i64
      %a8 = func.call @step(%a7, %l8, %s8, %o8, %k8) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %a8 : i64
    } else {
      %why = llvm.mlir.addressof @fs_shell_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_by_origin(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_origin(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @fs_imp_line("fs import data.bin\00")
  llvm.mlir.global internal constant @fs_imp_tail(" 20000 bytes imported\0A")
  llvm.mlir.global internal constant @fs_imp_tag("r0fs")
  llvm.mlir.global internal constant @fs_imp_path("data.bin")
  llvm.mlir.global internal constant @fs_imp_nostore("fs import: no store or no device\00")
  // `fs import data.bin` (case fs, with the store disk) twice: both runs
  // succeed with the same output line (the same object), the object found
  // by its origin (volume xxh64("r0fs"), id xxh64("data.bin") seeded with
  // the volume) has the file's 20000 bytes and that origin; deleting it
  // removes the origin mapping.
  func.func @test_fs_import() -> i64 attributes {test.cases = "fs"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %c22 = arith.constant 22 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %c20000 = arith.constant 20000 : i64
    %enoent = arith.constant -2 : i64
    %z32 = arith.constant 0 : i32
    %present = llvm.call @fs_present() : () -> i1
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %hasst = llvm.icmp "ne" %st, %z : !llvm.ptr
    %go = arith.andi %present, %hasst : i1
    %r = scf.if %go -> (i64) {
      %line = llvm.mlir.addressof @fs_imp_line : !llvm.ptr
      %o1 = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
      %o2 = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
      %r1:2 = func.call @t_sh_capture(%line, %o1, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %r2:2 = func.call @t_sh_capture(%line, %o2, %c256) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %s1ok = arith.cmpi eq, %r1#0, %c0 : i64
      %s2ok = arith.cmpi eq, %r2#0, %c0 : i64
      %sok = arith.andi %s1ok, %s2ok : i1
      %a0 = func.call @t_expect(%c0, %sok, %c1) : (i64, i1, i64) -> i64
      // Same line both times, ending in the byte count.
      %samel = arith.cmpi eq, %r1#1, %r2#1 : i64
      %longenough = arith.cmpi ugt, %r1#1, %c22 : i64
      %lok = arith.andi %samel, %longenough : i1
      %same = scf.if %lok -> (i1) {
        %m = llvm.call @memcmp(%o1, %o2, %r1#1) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %t0 = arith.subi %r1#1, %c22 : i64
        %tp = llvm.getelementptr %o1[%t0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tail = llvm.mlir.addressof @fs_imp_tail : !llvm.ptr
        %m2 = llvm.call @memcmp(%tp, %tail, %c22) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %e1 = arith.cmpi eq, %m, %z32 : i32
        %e2 = arith.cmpi eq, %m2, %z32 : i32
        %e = arith.andi %e1, %e2 : i1
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %k2 = arith.constant 2 : i64
      %a1 = func.call @t_expect(%a0, %same, %k2) : (i64, i1, i64) -> i64
      %tag = llvm.mlir.addressof @fs_imp_tag : !llvm.ptr
      %vol = llvm.call @xxh64(%tag, %c4, %c0) : (!llvm.ptr, i64, i64) -> i64
      %path = llvm.mlir.addressof @fs_imp_path : !llvm.ptr
      %rid = llvm.call @xxh64(%path, %c8, %vol) : (!llvm.ptr, i64, i64) -> i64
      %oid = llvm.call @obj_by_origin(%st, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
      %found = arith.cmpi sge, %oid, %c0 : i64
      %k3 = arith.constant 3 : i64
      %a2 = func.call @t_expect(%a1, %found, %k3) : (i64, i1, i64) -> i64
      %res = scf.if %found -> (i64) {
        %sz = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
        %k4 = arith.constant 4 : i64
        %b0 = func.call @t_expect_eq(%a2, %sz, %c20000, %k4) : (i64, i64, i64, i64) -> i64
        %ob = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
        %og = llvm.call @obj_origin(%st, %oid, %ob) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %ov = llvm.load %ob : !llvm.ptr -> i64
        %orp = llvm.getelementptr %ob[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %or = llvm.load %orp : !llvm.ptr -> i64
        %g1 = arith.cmpi eq, %og, %c1 : i64
        %g2 = arith.cmpi eq, %ov, %vol : i64
        %g3 = arith.cmpi eq, %or, %rid : i64
        %g12 = arith.andi %g1, %g2 : i1
        %g = arith.andi %g12, %g3 : i1
        %k5 = arith.constant 5 : i64
        %b1 = func.call @t_expect(%b0, %g, %k5) : (i64, i1, i64) -> i64
        // The bytes: (13 i + 7) & 0xff.
        %buf = llvm.call @alloc(%c20000) : (i64) -> !llvm.ptr
        %rd = llvm.call @obj_read(%st, %oid, %c0, %buf, %c20000) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %bad = scf.for %i = %c0 to %c20000 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
          %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %bi = arith.extui %b : i8 to i64
          %w0 = arith.muli %i, %c13 : i64
          %w1 = arith.addi %w0, %c7 : i64
          %w = arith.andi %w1, %c255 : i64
          %ne = arith.cmpi ne, %bi, %w : i64
          %x = arith.extui %ne : i1 to i64
          %n2 = arith.addi %n, %x : i64
          scf.yield %n2 : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        %rdok = arith.cmpi eq, %rd, %c20000 : i64
        %clean = arith.cmpi eq, %bad, %c0 : i64
        %dok = arith.andi %rdok, %clean : i1
        %k6 = arith.constant 6 : i64
        %b2 = func.call @t_expect(%b1, %dok, %k6) : (i64, i1, i64) -> i64
        %d = llvm.call @obj_delete(%st, %oid) : (!llvm.ptr, i64) -> i64
        %shard = arith.shrui %oid, %c56 : i64
        %cm = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
        %gone = llvm.call @obj_by_origin(%st, %vol, %rid) : (!llvm.ptr, i64, i64) -> i64
        %d0 = arith.cmpi eq, %d, %c0 : i64
        %c0ok = arith.cmpi eq, %cm, %c0 : i64
        %gn = arith.cmpi eq, %gone, %enoent : i64
        %dd = arith.andi %d0, %c0ok : i1
        %ddd = arith.andi %dd, %gn : i1
        %k7 = arith.constant 7 : i64
        %b3 = func.call @t_expect(%b2, %ddd, %k7) : (i64, i1, i64) -> i64
        scf.yield %b3 : i64
      } else {
        scf.yield %a2 : i64
      }
      scf.yield %res : i64
    } else {
      %why = llvm.mlir.addressof @fs_imp_nostore : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  llvm.mlir.global internal constant @p9_shell_l0("p9 info | grep tag\00")
  llvm.mlir.global internal constant @p9_shell_o0("tag r0\0A\00")
  llvm.mlir.global internal constant @p9_shell_l1("p9 stat /data.bin\00")
  llvm.mlir.global internal constant @p9_shell_o1("size 20000\0A\00")
  llvm.mlir.global internal constant @p9_shell_l2("p9 cat data.bin | wc\00")
  llvm.mlir.global internal constant @p9_shell_o2("78 470 20000\0A\00")
  llvm.mlir.global internal constant @p9_shell_l3("p9 cat nope/data.bin\00")
  llvm.mlir.global internal constant @p9_shell_o3("p9: ENOENT\0A\00")
  llvm.mlir.global internal constant @p9_shell_skip("p9: no device\00")
  // 9P export of case p9 (tag r0, data.bin 20000 bytes of (13 i + 7) & 0xff).
  func.func @test_p9_shell() -> i64 attributes {test.cases = "p9"} {
    %c0 = arith.constant 0 : i64
    %present = llvm.call @p9_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %l0 = llvm.mlir.addressof @p9_shell_l0 : !llvm.ptr
      %o0 = llvm.mlir.addressof @p9_shell_o0 : !llvm.ptr
      %s0 = arith.constant 0 : i64
      %k0 = arith.constant 1 : i64
      %a0 = func.call @step(%c0, %l0, %s0, %o0, %k0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @p9_shell_l1 : !llvm.ptr
      %o1 = llvm.mlir.addressof @p9_shell_o1 : !llvm.ptr
      %s1 = arith.constant 0 : i64
      %k1 = arith.constant 2 : i64
      %a1 = func.call @step(%a0, %l1, %s1, %o1, %k1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l2 = llvm.mlir.addressof @p9_shell_l2 : !llvm.ptr
      %o2 = llvm.mlir.addressof @p9_shell_o2 : !llvm.ptr
      %s2 = arith.constant 0 : i64
      %k2 = arith.constant 3 : i64
      %a2 = func.call @step(%a1, %l2, %s2, %o2, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l3 = llvm.mlir.addressof @p9_shell_l3 : !llvm.ptr
      %o3 = llvm.mlir.addressof @p9_shell_o3 : !llvm.ptr
      %s3 = arith.constant 1 : i64
      %k3 = arith.constant 4 : i64
      %a3 = func.call @step(%a2, %l3, %s3, %o3, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %a3 : i64
    } else {
      %why = llvm.mlir.addressof @p9_shell_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  llvm.mlir.global internal constant @gpio_shell_l0("gpio ls | grep HOST-PULSE\00")
  llvm.mlir.global internal constant @gpio_shell_o0(" 16 HOST-PULSE   none  0\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l1("gpio ls | grep LOOP-IN7\00")
  llvm.mlir.global internal constant @gpio_shell_o1(" 15 LOOP-IN7     none  0\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l2("gpio ls | wc\00")
  llvm.mlir.global internal constant @gpio_shell_o2("32 128 800\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l3("gpio set 0 0\00")
  llvm.mlir.global internal constant @gpio_shell_o3("0 out 0\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l4("gpio dir 8 in\00")
  llvm.mlir.global internal constant @gpio_shell_o4("8 in 0\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l5("gpio wait 8 rising 5000 3\00")
  llvm.mlir.global internal constant @gpio_shell_o5("8 rising: settled 1 after 3 samples\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l6("gpio get 8\00")
  llvm.mlir.global internal constant @gpio_shell_o6("8 in 1\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l7("gpio dir 0 none\00")
  llvm.mlir.global internal constant @gpio_shell_o7("0 none 0\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l8("gpio dir 8 none\00")
  llvm.mlir.global internal constant @gpio_shell_o8("8 none 0\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l9("gpio get 32\00")
  llvm.mlir.global internal constant @gpio_shell_o9("gpio: EINVAL\0A\00")
  llvm.mlir.global internal constant @gpio_shell_l10("gpio wait 8 sideways\00")
  llvm.mlir.global internal constant @gpio_shell_o10("usage: gpio ls | get <line> | set <line> <0|1> | dir <line> <none|out|in> | wait <line> <rising|falling|both|high|low> [timeout-ms [stable]]\0A\00")
  llvm.mlir.global internal constant @gpio_shell_skip("gpio: no device\00")
  // gpio_backend.py of case gpio (outputs 0-7 wired to inputs 8-15), after
  // test_gpio_device released every line: the table, output 0 driving input
  // 8, and a rising edge on 8 from a task setting output 0 200 ms later,
  // debounced over 3 samples.
  func.func @test_gpio_shell() -> i64 attributes {test.cases = "gpio"} {
    %c0 = arith.constant 0 : i64
    %nlines = llvm.call @gpio_lines() : () -> i64
    %present = arith.cmpi ne, %nlines, %c0 : i64
    %r = scf.if %present -> (i64) {
      %l0 = llvm.mlir.addressof @gpio_shell_l0 : !llvm.ptr
      %o0 = llvm.mlir.addressof @gpio_shell_o0 : !llvm.ptr
      %s0 = arith.constant 0 : i64
      %k0 = arith.constant 1 : i64
      %a0 = func.call @step(%c0, %l0, %s0, %o0, %k0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @gpio_shell_l1 : !llvm.ptr
      %o1 = llvm.mlir.addressof @gpio_shell_o1 : !llvm.ptr
      %s1 = arith.constant 0 : i64
      %k1 = arith.constant 2 : i64
      %a1 = func.call @step(%a0, %l1, %s1, %o1, %k1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l2 = llvm.mlir.addressof @gpio_shell_l2 : !llvm.ptr
      %o2 = llvm.mlir.addressof @gpio_shell_o2 : !llvm.ptr
      %s2 = arith.constant 0 : i64
      %k2 = arith.constant 3 : i64
      %a2 = func.call @step(%a1, %l2, %s2, %o2, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l3 = llvm.mlir.addressof @gpio_shell_l3 : !llvm.ptr
      %o3 = llvm.mlir.addressof @gpio_shell_o3 : !llvm.ptr
      %s3 = arith.constant 0 : i64
      %k3 = arith.constant 4 : i64
      %a3 = func.call @step(%a2, %l3, %s3, %o3, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l4 = llvm.mlir.addressof @gpio_shell_l4 : !llvm.ptr
      %o4 = llvm.mlir.addressof @gpio_shell_o4 : !llvm.ptr
      %s4 = arith.constant 0 : i64
      %k4 = arith.constant 5 : i64
      %a4 = func.call @step(%a3, %l4, %s4, %o4, %k4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %z = llvm.mlir.zero : !llvm.ptr
      %task = work.spawn @gpio_rise(%z) io
      %l5 = llvm.mlir.addressof @gpio_shell_l5 : !llvm.ptr
      %o5 = llvm.mlir.addressof @gpio_shell_o5 : !llvm.ptr
      %s5 = arith.constant 0 : i64
      %k5 = arith.constant 6 : i64
      %a5 = func.call @step(%a4, %l5, %s5, %o5, %k5) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %joined = work.join %task
      %l6 = llvm.mlir.addressof @gpio_shell_l6 : !llvm.ptr
      %o6 = llvm.mlir.addressof @gpio_shell_o6 : !llvm.ptr
      %s6 = arith.constant 0 : i64
      %k6 = arith.constant 7 : i64
      %a6 = func.call @step(%a5, %l6, %s6, %o6, %k6) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l7 = llvm.mlir.addressof @gpio_shell_l7 : !llvm.ptr
      %o7 = llvm.mlir.addressof @gpio_shell_o7 : !llvm.ptr
      %s7 = arith.constant 0 : i64
      %k7 = arith.constant 8 : i64
      %a7 = func.call @step(%a6, %l7, %s7, %o7, %k7) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l8 = llvm.mlir.addressof @gpio_shell_l8 : !llvm.ptr
      %o8 = llvm.mlir.addressof @gpio_shell_o8 : !llvm.ptr
      %s8 = arith.constant 0 : i64
      %k8 = arith.constant 9 : i64
      %a8 = func.call @step(%a7, %l8, %s8, %o8, %k8) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l9 = llvm.mlir.addressof @gpio_shell_l9 : !llvm.ptr
      %o9 = llvm.mlir.addressof @gpio_shell_o9 : !llvm.ptr
      %s9 = arith.constant 1 : i64
      %k9 = arith.constant 10 : i64
      %a9 = func.call @step(%a8, %l9, %s9, %o9, %k9) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l10 = llvm.mlir.addressof @gpio_shell_l10 : !llvm.ptr
      %o10 = llvm.mlir.addressof @gpio_shell_o10 : !llvm.ptr
      %s10 = arith.constant 2 : i64
      %k10 = arith.constant 11 : i64
      %a10 = func.call @step(%a9, %l10, %s10, %o10, %k10) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %a10 : i64
    } else {
      %why = llvm.mlir.addressof @gpio_shell_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  llvm.mlir.global internal constant @i2c_shell_l0("i2c scan\00")
  llvm.mlir.global internal constant @i2c_shell_o0("0x50\0A\00")
  llvm.mlir.global internal constant @i2c_shell_l1("i2c read 0x50 4 0x10\00")
  llvm.mlir.global internal constant @i2c_shell_o1("73 7a 81 88\0A\00")
  llvm.mlir.global internal constant @i2c_shell_l2("i2c read 0x50 2 0x38\00")
  llvm.mlir.global internal constant @i2c_shell_o2("a4 a5\0A\00")
  llvm.mlir.global internal constant @i2c_shell_l3("i2c write 0x51 1 2\00")
  llvm.mlir.global internal constant @i2c_shell_o3("i2c: EIO\0A\00")
  llvm.mlir.global internal constant @i2c_shell_l4("i2c read 0x50 0\00")
  llvm.mlir.global internal constant @i2c_shell_o4("usage: i2c scan | read <addr> <n> [reg] | write <addr> <byte>...\0A\00")
  llvm.mlir.global internal constant @i2c_shell_skip("i2c: no device\00")
  // The AT24C02 at 0x50 of case i2c holding the image test_i2c_at24 left
  // ((7 i + 3) & 0xff, 0x38.. a4 a5 ..): a scan, random reads (no write
  // cycle), a write to the absent 0x51 (NACK).
  func.func @test_i2c_shell() -> i64 attributes {test.cases = "i2c"} {
    %c0 = arith.constant 0 : i64
    %present = llvm.call @i2c_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %l0 = llvm.mlir.addressof @i2c_shell_l0 : !llvm.ptr
      %o0 = llvm.mlir.addressof @i2c_shell_o0 : !llvm.ptr
      %s0 = arith.constant 0 : i64
      %k0 = arith.constant 1 : i64
      %a0 = func.call @step(%c0, %l0, %s0, %o0, %k0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @i2c_shell_l1 : !llvm.ptr
      %o1 = llvm.mlir.addressof @i2c_shell_o1 : !llvm.ptr
      %s1 = arith.constant 0 : i64
      %k1 = arith.constant 2 : i64
      %a1 = func.call @step(%a0, %l1, %s1, %o1, %k1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l2 = llvm.mlir.addressof @i2c_shell_l2 : !llvm.ptr
      %o2 = llvm.mlir.addressof @i2c_shell_o2 : !llvm.ptr
      %s2 = arith.constant 0 : i64
      %k2 = arith.constant 3 : i64
      %a2 = func.call @step(%a1, %l2, %s2, %o2, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l3 = llvm.mlir.addressof @i2c_shell_l3 : !llvm.ptr
      %o3 = llvm.mlir.addressof @i2c_shell_o3 : !llvm.ptr
      %s3 = arith.constant 1 : i64
      %k3 = arith.constant 4 : i64
      %a3 = func.call @step(%a2, %l3, %s3, %o3, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l4 = llvm.mlir.addressof @i2c_shell_l4 : !llvm.ptr
      %o4 = llvm.mlir.addressof @i2c_shell_o4 : !llvm.ptr
      %s4 = arith.constant 2 : i64
      %k4 = arith.constant 5 : i64
      %a4 = func.call @step(%a3, %l4, %s4, %o4, %k4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %a4 : i64
    } else {
      %why = llvm.mlir.addressof @i2c_shell_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  llvm.mlir.global internal constant @spi_shell_l0("spi info | grep chip_selects\00")
  llvm.mlir.global internal constant @spi_shell_o0("chip_selects 2\0A\00")
  llvm.mlir.global internal constant @spi_shell_l1("spi info | grep max_freq_hz\00")
  llvm.mlir.global internal constant @spi_shell_o1("max_freq_hz 50000000\0A\00")
  llvm.mlir.global internal constant @spi_shell_l2("spi xfer 1 0x9f 0 0 0\00")
  llvm.mlir.global internal constant @spi_shell_o2("ff ef 40 14\0A\00")
  llvm.mlir.global internal constant @spi_shell_l3("spi xfer -m 4 0 1\00")
  llvm.mlir.global internal constant @spi_shell_o3("spi: EINVAL\0A\00")
  llvm.mlir.global internal constant @spi_shell_l4("spi xfer -f 100000000 0 1\00")
  llvm.mlir.global internal constant @spi_shell_o4("spi: EINVAL\0A\00")
  llvm.mlir.global internal constant @spi_shell_l5("spi xfer 0\00")
  llvm.mlir.global internal constant @spi_shell_o5("usage: spi info | xfer [-m mode] [-f hz] <cs> <byte>...\0A\00")
  llvm.mlir.global internal constant @spi_shell_skip("spi: no device\00")
  // spi_backend.py of case spi: the W25Q80DV on chip select 1 answers Read
  // JEDEC ID; heads the controller cannot serve (CS_HIGH, 100 MHz) are
  // refused by spi_head_check before reaching the device (its PARAM_ERR
  // count stays exact).
  func.func @test_spi_shell() -> i64 attributes {test.cases = "spi"} {
    %c0 = arith.constant 0 : i64
    %cfg = llvm.call @spi_config() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.icmp "ne" %cfg, %null : !llvm.ptr
    %r = scf.if %present -> (i64) {
      %l0 = llvm.mlir.addressof @spi_shell_l0 : !llvm.ptr
      %o0 = llvm.mlir.addressof @spi_shell_o0 : !llvm.ptr
      %s0 = arith.constant 0 : i64
      %k0 = arith.constant 1 : i64
      %a0 = func.call @step(%c0, %l0, %s0, %o0, %k0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @spi_shell_l1 : !llvm.ptr
      %o1 = llvm.mlir.addressof @spi_shell_o1 : !llvm.ptr
      %s1 = arith.constant 0 : i64
      %k1 = arith.constant 2 : i64
      %a1 = func.call @step(%a0, %l1, %s1, %o1, %k1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l2 = llvm.mlir.addressof @spi_shell_l2 : !llvm.ptr
      %o2 = llvm.mlir.addressof @spi_shell_o2 : !llvm.ptr
      %s2 = arith.constant 0 : i64
      %k2 = arith.constant 3 : i64
      %a2 = func.call @step(%a1, %l2, %s2, %o2, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l3 = llvm.mlir.addressof @spi_shell_l3 : !llvm.ptr
      %o3 = llvm.mlir.addressof @spi_shell_o3 : !llvm.ptr
      %s3 = arith.constant 1 : i64
      %k3 = arith.constant 4 : i64
      %a3 = func.call @step(%a2, %l3, %s3, %o3, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l4 = llvm.mlir.addressof @spi_shell_l4 : !llvm.ptr
      %o4 = llvm.mlir.addressof @spi_shell_o4 : !llvm.ptr
      %s4 = arith.constant 1 : i64
      %k4 = arith.constant 5 : i64
      %a4 = func.call @step(%a3, %l4, %s4, %o4, %k4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l5 = llvm.mlir.addressof @spi_shell_l5 : !llvm.ptr
      %o5 = llvm.mlir.addressof @spi_shell_o5 : !llvm.ptr
      %s5 = arith.constant 2 : i64
      %k5 = arith.constant 6 : i64
      %a5 = func.call @step(%a4, %l5, %s5, %o5, %k5) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %a5 : i64
    } else {
      %why = llvm.mlir.addressof @spi_shell_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  llvm.mlir.global internal constant @scmi_shell_l0("scmi info | head 3\00")
  llvm.mlir.global internal constant @scmi_shell_o0("vendor Ring0\0Asub_vendor vhost-user\0Abase 2.1\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l1("scmi info | grep protocol\00")
  llvm.mlir.global internal constant @scmi_shell_o1("protocol 0x11 3.1 notifications yes\0Aprotocol 0x12 2.1 notifications yes state power-up\0Aprotocol 0x13 4.0 notifications yes\0Aprotocol 0x14 3.0 notifications yes\0Aprotocol 0x15 3.1 notifications yes\0Aprotocol 0x16 3.1 notifications yes\0Aprotocol 0x17 2.1\0Aprotocol 0x18 2.0 notifications yes\0Aprotocol 0x19 1.0 pins 6 groups 2 functions 3\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l2("scmi sensors | grep fan0\00")
  llvm.mlir.global internal constant @scmi_shell_o2("  4 fan0         2400 rpm\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l3("scmi sensors | grep vdd_cpu\00")
  llvm.mlir.global internal constant @scmi_shell_o3("  2 vdd_cpu      0.900 V\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l4("scmi sensors | grep outdoor\00")
  llvm.mlir.global internal constant @scmi_shell_o4("  5 outdoor      -12.500 C\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l5("scmi sensor 3 off\00")
  llvm.mlir.global internal constant @scmi_shell_o5("sensor 3 off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l6("scmi sensors | grep cpu_power\00")
  llvm.mlir.global internal constant @scmi_shell_o6("  3 cpu_power    EPROTO\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l7("scmi sensor 3 on\00")
  llvm.mlir.global internal constant @scmi_shell_o7("sensor 3 on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l8("scmi power 1 notify on\00")
  llvm.mlir.global internal constant @scmi_shell_o8("domain 1 notifications on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l9("scmi power 1 off\00")
  llvm.mlir.global internal constant @scmi_shell_o9("domain 1 off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l10("scmi wait 2000\00")
  llvm.mlir.global internal constant @scmi_shell_o10("power domain 1 off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l11("scmi power 1 on\00")
  llvm.mlir.global internal constant @scmi_shell_o11("domain 1 on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l12("scmi wait 2000\00")
  llvm.mlir.global internal constant @scmi_shell_o12("power domain 1 on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l13("scmi power 1 notify off\00")
  llvm.mlir.global internal constant @scmi_shell_o13("domain 1 notifications off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l14("scmi power 2 off\00")
  llvm.mlir.global internal constant @scmi_shell_o14("scmi: EACCES\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l15("scmi trip 0 0 rising 45000\00")
  llvm.mlir.global internal constant @scmi_shell_o15("sensor 0 trip point 0 rising 45000\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l16("scmi wait 3000\00")
  llvm.mlir.global internal constant @scmi_shell_o16("sensor 0 trip point 0 up\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l17("scmi trip 0 0 off 0\00")
  llvm.mlir.global internal constant @scmi_shell_o17("sensor 0 trip point 0 off 0\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l18("scmi trip 0 0 sideways 1\00")
  llvm.mlir.global internal constant @scmi_shell_o18("usage: scmi info | sensors | sensor <id> <on|off> | trip <id> <tp> <off|rising|falling|both> <value> | power <domain> [on|off|<state> | notify <on|off>] | wait [timeout-ms] | clock [<id> <on|off|hz> | <id> notify <on|off>] | perf [<d> <level> | <d> limits <max> <min> | <d> notify <limits|level> <on|off>] | reset [<d> | <d> notify <on|off>] | voltage [<d> <on|off|uV>] | powercap [<d> <cap> | <d> pai <us> | <d> notify <on|off> | <d> watch <low> <high> | <d> watch off] | pins | pin set <pin> <config|function> <value|none> | pin <request|release> <pin>\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l19("scmi clock\00")
  llvm.mlir.global internal constant @scmi_shell_o19("clock 0 cpu_clk 1200000000 Hz on rates 4\0Aclock 1 uart_clk 48000000 Hz on rates 1000000-100000000/1000000\0Aclock 2 gpu_clk 500000000 Hz on rates 20\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l20("scmi clock 1 25000000\00")
  llvm.mlir.global internal constant @scmi_shell_o20("clock 1 uart_clk 25000000 Hz on rates 1000000-100000000/1000000\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l21("scmi clock 1 off\00")
  llvm.mlir.global internal constant @scmi_shell_o21("clock 1 uart_clk 25000000 Hz off rates 1000000-100000000/1000000\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l22("scmi clock 1 on\00")
  llvm.mlir.global internal constant @scmi_shell_o22("clock 1 uart_clk 25000000 Hz on rates 1000000-100000000/1000000\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l23("scmi clock 1 48000000\00")
  llvm.mlir.global internal constant @scmi_shell_o23("clock 1 uart_clk 48000000 Hz on rates 1000000-100000000/1000000\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l24("scmi clock 0 800000000\00")
  llvm.mlir.global internal constant @scmi_shell_o24("scmi: EACCES\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l25("scmi clock 0 notify on\00")
  llvm.mlir.global internal constant @scmi_shell_o25("clock 0 notifications on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l26("scmi perf 0 400\00")
  llvm.mlir.global internal constant @scmi_shell_o26("perf 0 cpu level 400 limits 100-400 levels 4\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l27("scmi wait 2000\00")
  llvm.mlir.global internal constant @scmi_shell_o27("protocol 0x14 message 0x0 16 bytes\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l28("scmi clock 0 notify off\00")
  llvm.mlir.global internal constant @scmi_shell_o28("clock 0 notifications off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l29("scmi perf\00")
  llvm.mlir.global internal constant @scmi_shell_o29("perf 0 cpu level 400 limits 100-400 levels 4\0Aperf 1 gpu level 400 limits 100-800 levels 8\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l30("scmi perf 0 notify level on\00")
  llvm.mlir.global internal constant @scmi_shell_o30("perf 0 notifications on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l31("scmi perf 0 200\00")
  llvm.mlir.global internal constant @scmi_shell_o31("perf 0 cpu level 200 limits 100-400 levels 4\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l32("scmi wait 2000\00")
  llvm.mlir.global internal constant @scmi_shell_o32("protocol 0x13 message 0x1 12 bytes\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l33("scmi perf 0 notify level off\00")
  llvm.mlir.global internal constant @scmi_shell_o33("perf 0 notifications off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l34("scmi perf 0 limits 300 200\00")
  llvm.mlir.global internal constant @scmi_shell_o34("perf 0 cpu level 200 limits 200-300 levels 4\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l35("scmi perf 0 limits 400 100\00")
  llvm.mlir.global internal constant @scmi_shell_o35("perf 0 cpu level 200 limits 100-400 levels 4\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l36("scmi perf 0 300\00")
  llvm.mlir.global internal constant @scmi_shell_o36("perf 0 cpu level 300 limits 100-400 levels 4\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l37("scmi perf 1 limits 800 100\00")
  llvm.mlir.global internal constant @scmi_shell_o37("scmi: EACCES\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l38("scmi reset\00")
  llvm.mlir.global internal constant @scmi_shell_o38("reset 0 eth0 latency 100 notify yes\0Areset 1 usb latency ? notify yes\0Areset 2 secure latency ? notify no\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l39("scmi reset 0 notify on\00")
  llvm.mlir.global internal constant @scmi_shell_o39("reset 0 notifications on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l40("scmi reset 0\00")
  llvm.mlir.global internal constant @scmi_shell_o40("reset 0 reset\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l41("scmi wait 2000\00")
  llvm.mlir.global internal constant @scmi_shell_o41("protocol 0x16 message 0x0 12 bytes\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l42("scmi reset 0 notify off\00")
  llvm.mlir.global internal constant @scmi_shell_o42("reset 0 notifications off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l43("scmi reset 2\00")
  llvm.mlir.global internal constant @scmi_shell_o43("scmi: EACCES\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l44("scmi voltage\00")
  llvm.mlir.global internal constant @scmi_shell_o44("voltage 0 vdd_cpu 900000 uV on levels 5\0Avoltage 1 vdd_io 3300000 uV on levels 1700000-3300000/100000\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l45("scmi voltage 0 950000\00")
  llvm.mlir.global internal constant @scmi_shell_o45("voltage 0 vdd_cpu 950000 uV on levels 5\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l46("scmi voltage 0 off\00")
  llvm.mlir.global internal constant @scmi_shell_o46("voltage 0 vdd_cpu 950000 uV off levels 5\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l47("scmi voltage 0 on\00")
  llvm.mlir.global internal constant @scmi_shell_o47("voltage 0 vdd_cpu 950000 uV on levels 5\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l48("scmi voltage 0 900000\00")
  llvm.mlir.global internal constant @scmi_shell_o48("voltage 0 vdd_cpu 900000 uV on levels 5\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l49("scmi voltage 0 925000\00")
  llvm.mlir.global internal constant @scmi_shell_o49("scmi: EINVAL\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l50("scmi powercap\00")
  llvm.mlir.global internal constant @scmi_shell_o50("powercap 0 soc cap 8000 pai 10000 power 2000 mW\0Apowercap 1 cpu cap 4000 pai 10000 power 900 mW\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l51("scmi powercap 1 pai 20000\00")
  llvm.mlir.global internal constant @scmi_shell_o51("powercap 1 cpu cap 4000 pai 20000 power 900 mW\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l52("scmi powercap 1 pai 10000\00")
  llvm.mlir.global internal constant @scmi_shell_o52("powercap 1 cpu cap 4000 pai 10000 power 900 mW\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l53("scmi powercap 1 notify on\00")
  llvm.mlir.global internal constant @scmi_shell_o53("powercap 1 notifications on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l54("scmi powercap 0 3000\00")
  llvm.mlir.global internal constant @scmi_shell_o54("powercap 0 soc cap 3000 pai 10000 power 2000 mW\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l55("scmi wait 2000\00")
  llvm.mlir.global internal constant @scmi_shell_o55("protocol 0x18 message 0x0 16 bytes\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l56("scmi powercap 1 notify off\00")
  llvm.mlir.global internal constant @scmi_shell_o56("powercap 1 notifications off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l57("scmi powercap 0 8000\00")
  llvm.mlir.global internal constant @scmi_shell_o57("powercap 0 soc cap 8000 pai 10000 power 2000 mW\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l58("scmi powercap 1 4000\00")
  llvm.mlir.global internal constant @scmi_shell_o58("powercap 1 cpu cap 4000 pai 10000 power 900 mW\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l59("scmi powercap 1 watch 400 1000\00")
  llvm.mlir.global internal constant @scmi_shell_o59("powercap 1 notifications on\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l60("scmi perf 0 100\00")
  llvm.mlir.global internal constant @scmi_shell_o60("perf 0 cpu level 100 limits 100-400 levels 4\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l61("scmi wait 2000\00")
  llvm.mlir.global internal constant @scmi_shell_o61("protocol 0x18 message 0x1 12 bytes\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l62("scmi powercap 1 watch off\00")
  llvm.mlir.global internal constant @scmi_shell_o62("powercap 1 notifications off\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l63("scmi perf 0 300\00")
  llvm.mlir.global internal constant @scmi_shell_o63("perf 0 cpu level 300 limits 100-400 levels 4\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l64("scmi powercap 1 875\00")
  llvm.mlir.global internal constant @scmi_shell_o64("scmi: EINVAL\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l65("scmi pins\00")
  llvm.mlir.global internal constant @scmi_shell_o65("pin 0 pin_uart_tx function f_uart bias-disable 0 bias-pull-up 0 bias-pull-down 0 drive-strength 4000 input-mode 0 input-value 1 output-mode 1 output-value 1\0Apin 1 pin_uart_rx function f_uart bias-disable 0 bias-pull-up 10000 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 1 output-mode 0 output-value 0\0Apin 2 pin_i2c_scl function none bias-disable 0 bias-pull-up 4700 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 1 output-mode 0 output-value 0\0Apin 3 pin_i2c_sda function none bias-disable 0 bias-pull-up 4700 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 1 output-mode 0 output-value 0\0Apin 4 pin_gpio_expander_irq function f_gpio bias-disable 0 bias-pull-up 10000 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 1 output-mode 0 output-value 0\0Apin 5 pin_secure_key function none bias-disable 0 bias-pull-up 0 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 0 output-mode 0 output-value 0\0Agroup 0 grp_uart pins 0 1 function f_uart\0Agroup 1 grp_i2c pins 2 3 function none\0Afunction 0 f_uart groups 0\0Afunction 1 f_i2c groups 1\0Afunction 2 f_gpio gpio pins 0 1 2 3 4\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l66("scmi pin set 2 bias-pull-up 10000\00")
  llvm.mlir.global internal constant @scmi_shell_o66("pin 2 pin_i2c_scl function none bias-disable 0 bias-pull-up 10000 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 1 output-mode 0 output-value 0\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l67("scmi pin set 2 function 2\00")
  llvm.mlir.global internal constant @scmi_shell_o67("pin 2 pin_i2c_scl function f_gpio bias-disable 0 bias-pull-up 10000 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 1 output-mode 0 output-value 0\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l68("scmi pin set 2 function none\00")
  llvm.mlir.global internal constant @scmi_shell_o68("pin 2 pin_i2c_scl function none bias-disable 0 bias-pull-up 10000 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 1 output-mode 0 output-value 0\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l69("scmi pin set 2 bias-pull-up 4700\00")
  llvm.mlir.global internal constant @scmi_shell_o69("pin 2 pin_i2c_scl function none bias-disable 0 bias-pull-up 4700 bias-pull-down 0 drive-strength 4000 input-mode 1 input-value 1 output-mode 0 output-value 0\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l70("scmi pin set 2 input-value 1\00")
  llvm.mlir.global internal constant @scmi_shell_o70("scmi: EINVAL\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l71("scmi pin set 2 sideways 1\00")
  llvm.mlir.global internal constant @scmi_shell_o71("usage: scmi info | sensors | sensor <id> <on|off> | trip <id> <tp> <off|rising|falling|both> <value> | power <domain> [on|off|<state> | notify <on|off>] | wait [timeout-ms] | clock [<id> <on|off|hz> | <id> notify <on|off>] | perf [<d> <level> | <d> limits <max> <min> | <d> notify <limits|level> <on|off>] | reset [<d> | <d> notify <on|off>] | voltage [<d> <on|off|uV>] | powercap [<d> <cap> | <d> pai <us> | <d> notify <on|off> | <d> watch <low> <high> | <d> watch off] | pins | pin set <pin> <config|function> <value|none> | pin <request|release> <pin>\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l72("scmi pin request 5\00")
  llvm.mlir.global internal constant @scmi_shell_o72("scmi: EBUSY\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l73("scmi pin request 2\00")
  llvm.mlir.global internal constant @scmi_shell_o73("pin 2 requested\0A\00")
  llvm.mlir.global internal constant @scmi_shell_l74("scmi pin release 2\00")
  llvm.mlir.global internal constant @scmi_shell_o74("pin 2 released\0A\00")
  llvm.mlir.global internal constant @scmi_shell_skip("scmi: none\00")
  // scmi_backend.py of case scmi after the protocol tests: discovery,
  // readings in their units (cpu_power disabled: PROTOCOL_ERROR), domain 1
  // OFF and ON with POWER_STATE_CHANGED, domain 2 DENIED, a rising trip
  // point on soc_temp (a 1 s triangle 25000..65000) reported going up;
  // clock, performance, reset, voltage and power capping listings and sets
  // (restored afterwards), each protocol's notification seen by `scmi
  // wait` (cpu_clk following the cpu level, a level change, a reset, the
  // platform lowering the cpu cap under the soc cap, a measurement out of
  // its band) and refused requests (a restricted clock, limits on gpu,
  // the secure reset domain, an unsupported voltage, an off-step cap); the
  // system power state and pin counts in `scmi info`, the pin listing,
  // pin set of a pull-up and of a function (restored), refused sets (the
  // read-only input-value, an unknown type), a pin another agent holds
  // and request / release.
  func.func @test_scmi_shell() -> i64 attributes {test.cases = "scmi"} {
    %c0 = arith.constant 0 : i64
    %present = llvm.call @scmi_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %l0 = llvm.mlir.addressof @scmi_shell_l0 : !llvm.ptr
      %o0 = llvm.mlir.addressof @scmi_shell_o0 : !llvm.ptr
      %s0 = arith.constant 0 : i64
      %k0 = arith.constant 1 : i64
      %a0 = func.call @step(%c0, %l0, %s0, %o0, %k0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @scmi_shell_l1 : !llvm.ptr
      %o1 = llvm.mlir.addressof @scmi_shell_o1 : !llvm.ptr
      %s1 = arith.constant 0 : i64
      %k1 = arith.constant 2 : i64
      %a1 = func.call @step(%a0, %l1, %s1, %o1, %k1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l2 = llvm.mlir.addressof @scmi_shell_l2 : !llvm.ptr
      %o2 = llvm.mlir.addressof @scmi_shell_o2 : !llvm.ptr
      %s2 = arith.constant 0 : i64
      %k2 = arith.constant 3 : i64
      %a2 = func.call @step(%a1, %l2, %s2, %o2, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l3 = llvm.mlir.addressof @scmi_shell_l3 : !llvm.ptr
      %o3 = llvm.mlir.addressof @scmi_shell_o3 : !llvm.ptr
      %s3 = arith.constant 0 : i64
      %k3 = arith.constant 4 : i64
      %a3 = func.call @step(%a2, %l3, %s3, %o3, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l4 = llvm.mlir.addressof @scmi_shell_l4 : !llvm.ptr
      %o4 = llvm.mlir.addressof @scmi_shell_o4 : !llvm.ptr
      %s4 = arith.constant 0 : i64
      %k4 = arith.constant 5 : i64
      %a4 = func.call @step(%a3, %l4, %s4, %o4, %k4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l5 = llvm.mlir.addressof @scmi_shell_l5 : !llvm.ptr
      %o5 = llvm.mlir.addressof @scmi_shell_o5 : !llvm.ptr
      %s5 = arith.constant 0 : i64
      %k5 = arith.constant 6 : i64
      %a5 = func.call @step(%a4, %l5, %s5, %o5, %k5) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l6 = llvm.mlir.addressof @scmi_shell_l6 : !llvm.ptr
      %o6 = llvm.mlir.addressof @scmi_shell_o6 : !llvm.ptr
      %s6 = arith.constant 0 : i64
      %k6 = arith.constant 7 : i64
      %a6 = func.call @step(%a5, %l6, %s6, %o6, %k6) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l7 = llvm.mlir.addressof @scmi_shell_l7 : !llvm.ptr
      %o7 = llvm.mlir.addressof @scmi_shell_o7 : !llvm.ptr
      %s7 = arith.constant 0 : i64
      %k7 = arith.constant 8 : i64
      %a7 = func.call @step(%a6, %l7, %s7, %o7, %k7) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l8 = llvm.mlir.addressof @scmi_shell_l8 : !llvm.ptr
      %o8 = llvm.mlir.addressof @scmi_shell_o8 : !llvm.ptr
      %s8 = arith.constant 0 : i64
      %k8 = arith.constant 9 : i64
      %a8 = func.call @step(%a7, %l8, %s8, %o8, %k8) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l9 = llvm.mlir.addressof @scmi_shell_l9 : !llvm.ptr
      %o9 = llvm.mlir.addressof @scmi_shell_o9 : !llvm.ptr
      %s9 = arith.constant 0 : i64
      %k9 = arith.constant 10 : i64
      %a9 = func.call @step(%a8, %l9, %s9, %o9, %k9) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l10 = llvm.mlir.addressof @scmi_shell_l10 : !llvm.ptr
      %o10 = llvm.mlir.addressof @scmi_shell_o10 : !llvm.ptr
      %s10 = arith.constant 0 : i64
      %k10 = arith.constant 11 : i64
      %a10 = func.call @step(%a9, %l10, %s10, %o10, %k10) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l11 = llvm.mlir.addressof @scmi_shell_l11 : !llvm.ptr
      %o11 = llvm.mlir.addressof @scmi_shell_o11 : !llvm.ptr
      %s11 = arith.constant 0 : i64
      %k11 = arith.constant 12 : i64
      %a11 = func.call @step(%a10, %l11, %s11, %o11, %k11) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l12 = llvm.mlir.addressof @scmi_shell_l12 : !llvm.ptr
      %o12 = llvm.mlir.addressof @scmi_shell_o12 : !llvm.ptr
      %s12 = arith.constant 0 : i64
      %k12 = arith.constant 13 : i64
      %a12 = func.call @step(%a11, %l12, %s12, %o12, %k12) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l13 = llvm.mlir.addressof @scmi_shell_l13 : !llvm.ptr
      %o13 = llvm.mlir.addressof @scmi_shell_o13 : !llvm.ptr
      %s13 = arith.constant 0 : i64
      %k13 = arith.constant 14 : i64
      %a13 = func.call @step(%a12, %l13, %s13, %o13, %k13) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l14 = llvm.mlir.addressof @scmi_shell_l14 : !llvm.ptr
      %o14 = llvm.mlir.addressof @scmi_shell_o14 : !llvm.ptr
      %s14 = arith.constant 1 : i64
      %k14 = arith.constant 15 : i64
      %a14 = func.call @step(%a13, %l14, %s14, %o14, %k14) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l15 = llvm.mlir.addressof @scmi_shell_l15 : !llvm.ptr
      %o15 = llvm.mlir.addressof @scmi_shell_o15 : !llvm.ptr
      %s15 = arith.constant 0 : i64
      %k15 = arith.constant 16 : i64
      %a15 = func.call @step(%a14, %l15, %s15, %o15, %k15) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l16 = llvm.mlir.addressof @scmi_shell_l16 : !llvm.ptr
      %o16 = llvm.mlir.addressof @scmi_shell_o16 : !llvm.ptr
      %s16 = arith.constant 0 : i64
      %k16 = arith.constant 17 : i64
      %a16 = func.call @step(%a15, %l16, %s16, %o16, %k16) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l17 = llvm.mlir.addressof @scmi_shell_l17 : !llvm.ptr
      %o17 = llvm.mlir.addressof @scmi_shell_o17 : !llvm.ptr
      %s17 = arith.constant 0 : i64
      %k17 = arith.constant 18 : i64
      %a17 = func.call @step(%a16, %l17, %s17, %o17, %k17) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l18 = llvm.mlir.addressof @scmi_shell_l18 : !llvm.ptr
      %o18 = llvm.mlir.addressof @scmi_shell_o18 : !llvm.ptr
      %s18 = arith.constant 2 : i64
      %k18 = arith.constant 19 : i64
      %a18 = func.call @step(%a17, %l18, %s18, %o18, %k18) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l19 = llvm.mlir.addressof @scmi_shell_l19 : !llvm.ptr
      %o19 = llvm.mlir.addressof @scmi_shell_o19 : !llvm.ptr
      %s19 = arith.constant 0 : i64
      %k19 = arith.constant 20 : i64
      %a19 = func.call @step(%a18, %l19, %s19, %o19, %k19) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l20 = llvm.mlir.addressof @scmi_shell_l20 : !llvm.ptr
      %o20 = llvm.mlir.addressof @scmi_shell_o20 : !llvm.ptr
      %s20 = arith.constant 0 : i64
      %k20 = arith.constant 21 : i64
      %a20 = func.call @step(%a19, %l20, %s20, %o20, %k20) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l21 = llvm.mlir.addressof @scmi_shell_l21 : !llvm.ptr
      %o21 = llvm.mlir.addressof @scmi_shell_o21 : !llvm.ptr
      %s21 = arith.constant 0 : i64
      %k21 = arith.constant 22 : i64
      %a21 = func.call @step(%a20, %l21, %s21, %o21, %k21) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l22 = llvm.mlir.addressof @scmi_shell_l22 : !llvm.ptr
      %o22 = llvm.mlir.addressof @scmi_shell_o22 : !llvm.ptr
      %s22 = arith.constant 0 : i64
      %k22 = arith.constant 23 : i64
      %a22 = func.call @step(%a21, %l22, %s22, %o22, %k22) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l23 = llvm.mlir.addressof @scmi_shell_l23 : !llvm.ptr
      %o23 = llvm.mlir.addressof @scmi_shell_o23 : !llvm.ptr
      %s23 = arith.constant 0 : i64
      %k23 = arith.constant 24 : i64
      %a23 = func.call @step(%a22, %l23, %s23, %o23, %k23) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l24 = llvm.mlir.addressof @scmi_shell_l24 : !llvm.ptr
      %o24 = llvm.mlir.addressof @scmi_shell_o24 : !llvm.ptr
      %s24 = arith.constant 1 : i64
      %k24 = arith.constant 25 : i64
      %a24 = func.call @step(%a23, %l24, %s24, %o24, %k24) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l25 = llvm.mlir.addressof @scmi_shell_l25 : !llvm.ptr
      %o25 = llvm.mlir.addressof @scmi_shell_o25 : !llvm.ptr
      %s25 = arith.constant 0 : i64
      %k25 = arith.constant 26 : i64
      %a25 = func.call @step(%a24, %l25, %s25, %o25, %k25) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l26 = llvm.mlir.addressof @scmi_shell_l26 : !llvm.ptr
      %o26 = llvm.mlir.addressof @scmi_shell_o26 : !llvm.ptr
      %s26 = arith.constant 0 : i64
      %k26 = arith.constant 27 : i64
      %a26 = func.call @step(%a25, %l26, %s26, %o26, %k26) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l27 = llvm.mlir.addressof @scmi_shell_l27 : !llvm.ptr
      %o27 = llvm.mlir.addressof @scmi_shell_o27 : !llvm.ptr
      %s27 = arith.constant 0 : i64
      %k27 = arith.constant 28 : i64
      %a27 = func.call @step(%a26, %l27, %s27, %o27, %k27) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l28 = llvm.mlir.addressof @scmi_shell_l28 : !llvm.ptr
      %o28 = llvm.mlir.addressof @scmi_shell_o28 : !llvm.ptr
      %s28 = arith.constant 0 : i64
      %k28 = arith.constant 29 : i64
      %a28 = func.call @step(%a27, %l28, %s28, %o28, %k28) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l29 = llvm.mlir.addressof @scmi_shell_l29 : !llvm.ptr
      %o29 = llvm.mlir.addressof @scmi_shell_o29 : !llvm.ptr
      %s29 = arith.constant 0 : i64
      %k29 = arith.constant 30 : i64
      %a29 = func.call @step(%a28, %l29, %s29, %o29, %k29) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l30 = llvm.mlir.addressof @scmi_shell_l30 : !llvm.ptr
      %o30 = llvm.mlir.addressof @scmi_shell_o30 : !llvm.ptr
      %s30 = arith.constant 0 : i64
      %k30 = arith.constant 31 : i64
      %a30 = func.call @step(%a29, %l30, %s30, %o30, %k30) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l31 = llvm.mlir.addressof @scmi_shell_l31 : !llvm.ptr
      %o31 = llvm.mlir.addressof @scmi_shell_o31 : !llvm.ptr
      %s31 = arith.constant 0 : i64
      %k31 = arith.constant 32 : i64
      %a31 = func.call @step(%a30, %l31, %s31, %o31, %k31) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l32 = llvm.mlir.addressof @scmi_shell_l32 : !llvm.ptr
      %o32 = llvm.mlir.addressof @scmi_shell_o32 : !llvm.ptr
      %s32 = arith.constant 0 : i64
      %k32 = arith.constant 33 : i64
      %a32 = func.call @step(%a31, %l32, %s32, %o32, %k32) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l33 = llvm.mlir.addressof @scmi_shell_l33 : !llvm.ptr
      %o33 = llvm.mlir.addressof @scmi_shell_o33 : !llvm.ptr
      %s33 = arith.constant 0 : i64
      %k33 = arith.constant 34 : i64
      %a33 = func.call @step(%a32, %l33, %s33, %o33, %k33) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l34 = llvm.mlir.addressof @scmi_shell_l34 : !llvm.ptr
      %o34 = llvm.mlir.addressof @scmi_shell_o34 : !llvm.ptr
      %s34 = arith.constant 0 : i64
      %k34 = arith.constant 35 : i64
      %a34 = func.call @step(%a33, %l34, %s34, %o34, %k34) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l35 = llvm.mlir.addressof @scmi_shell_l35 : !llvm.ptr
      %o35 = llvm.mlir.addressof @scmi_shell_o35 : !llvm.ptr
      %s35 = arith.constant 0 : i64
      %k35 = arith.constant 36 : i64
      %a35 = func.call @step(%a34, %l35, %s35, %o35, %k35) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l36 = llvm.mlir.addressof @scmi_shell_l36 : !llvm.ptr
      %o36 = llvm.mlir.addressof @scmi_shell_o36 : !llvm.ptr
      %s36 = arith.constant 0 : i64
      %k36 = arith.constant 37 : i64
      %a36 = func.call @step(%a35, %l36, %s36, %o36, %k36) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l37 = llvm.mlir.addressof @scmi_shell_l37 : !llvm.ptr
      %o37 = llvm.mlir.addressof @scmi_shell_o37 : !llvm.ptr
      %s37 = arith.constant 1 : i64
      %k37 = arith.constant 38 : i64
      %a37 = func.call @step(%a36, %l37, %s37, %o37, %k37) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l38 = llvm.mlir.addressof @scmi_shell_l38 : !llvm.ptr
      %o38 = llvm.mlir.addressof @scmi_shell_o38 : !llvm.ptr
      %s38 = arith.constant 0 : i64
      %k38 = arith.constant 39 : i64
      %a38 = func.call @step(%a37, %l38, %s38, %o38, %k38) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l39 = llvm.mlir.addressof @scmi_shell_l39 : !llvm.ptr
      %o39 = llvm.mlir.addressof @scmi_shell_o39 : !llvm.ptr
      %s39 = arith.constant 0 : i64
      %k39 = arith.constant 40 : i64
      %a39 = func.call @step(%a38, %l39, %s39, %o39, %k39) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l40 = llvm.mlir.addressof @scmi_shell_l40 : !llvm.ptr
      %o40 = llvm.mlir.addressof @scmi_shell_o40 : !llvm.ptr
      %s40 = arith.constant 0 : i64
      %k40 = arith.constant 41 : i64
      %a40 = func.call @step(%a39, %l40, %s40, %o40, %k40) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l41 = llvm.mlir.addressof @scmi_shell_l41 : !llvm.ptr
      %o41 = llvm.mlir.addressof @scmi_shell_o41 : !llvm.ptr
      %s41 = arith.constant 0 : i64
      %k41 = arith.constant 42 : i64
      %a41 = func.call @step(%a40, %l41, %s41, %o41, %k41) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l42 = llvm.mlir.addressof @scmi_shell_l42 : !llvm.ptr
      %o42 = llvm.mlir.addressof @scmi_shell_o42 : !llvm.ptr
      %s42 = arith.constant 0 : i64
      %k42 = arith.constant 43 : i64
      %a42 = func.call @step(%a41, %l42, %s42, %o42, %k42) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l43 = llvm.mlir.addressof @scmi_shell_l43 : !llvm.ptr
      %o43 = llvm.mlir.addressof @scmi_shell_o43 : !llvm.ptr
      %s43 = arith.constant 1 : i64
      %k43 = arith.constant 44 : i64
      %a43 = func.call @step(%a42, %l43, %s43, %o43, %k43) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l44 = llvm.mlir.addressof @scmi_shell_l44 : !llvm.ptr
      %o44 = llvm.mlir.addressof @scmi_shell_o44 : !llvm.ptr
      %s44 = arith.constant 0 : i64
      %k44 = arith.constant 45 : i64
      %a44 = func.call @step(%a43, %l44, %s44, %o44, %k44) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l45 = llvm.mlir.addressof @scmi_shell_l45 : !llvm.ptr
      %o45 = llvm.mlir.addressof @scmi_shell_o45 : !llvm.ptr
      %s45 = arith.constant 0 : i64
      %k45 = arith.constant 46 : i64
      %a45 = func.call @step(%a44, %l45, %s45, %o45, %k45) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l46 = llvm.mlir.addressof @scmi_shell_l46 : !llvm.ptr
      %o46 = llvm.mlir.addressof @scmi_shell_o46 : !llvm.ptr
      %s46 = arith.constant 0 : i64
      %k46 = arith.constant 47 : i64
      %a46 = func.call @step(%a45, %l46, %s46, %o46, %k46) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l47 = llvm.mlir.addressof @scmi_shell_l47 : !llvm.ptr
      %o47 = llvm.mlir.addressof @scmi_shell_o47 : !llvm.ptr
      %s47 = arith.constant 0 : i64
      %k47 = arith.constant 48 : i64
      %a47 = func.call @step(%a46, %l47, %s47, %o47, %k47) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l48 = llvm.mlir.addressof @scmi_shell_l48 : !llvm.ptr
      %o48 = llvm.mlir.addressof @scmi_shell_o48 : !llvm.ptr
      %s48 = arith.constant 0 : i64
      %k48 = arith.constant 49 : i64
      %a48 = func.call @step(%a47, %l48, %s48, %o48, %k48) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l49 = llvm.mlir.addressof @scmi_shell_l49 : !llvm.ptr
      %o49 = llvm.mlir.addressof @scmi_shell_o49 : !llvm.ptr
      %s49 = arith.constant 1 : i64
      %k49 = arith.constant 50 : i64
      %a49 = func.call @step(%a48, %l49, %s49, %o49, %k49) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l50 = llvm.mlir.addressof @scmi_shell_l50 : !llvm.ptr
      %o50 = llvm.mlir.addressof @scmi_shell_o50 : !llvm.ptr
      %s50 = arith.constant 0 : i64
      %k50 = arith.constant 51 : i64
      %a50 = func.call @step(%a49, %l50, %s50, %o50, %k50) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l51 = llvm.mlir.addressof @scmi_shell_l51 : !llvm.ptr
      %o51 = llvm.mlir.addressof @scmi_shell_o51 : !llvm.ptr
      %s51 = arith.constant 0 : i64
      %k51 = arith.constant 52 : i64
      %a51 = func.call @step(%a50, %l51, %s51, %o51, %k51) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l52 = llvm.mlir.addressof @scmi_shell_l52 : !llvm.ptr
      %o52 = llvm.mlir.addressof @scmi_shell_o52 : !llvm.ptr
      %s52 = arith.constant 0 : i64
      %k52 = arith.constant 53 : i64
      %a52 = func.call @step(%a51, %l52, %s52, %o52, %k52) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l53 = llvm.mlir.addressof @scmi_shell_l53 : !llvm.ptr
      %o53 = llvm.mlir.addressof @scmi_shell_o53 : !llvm.ptr
      %s53 = arith.constant 0 : i64
      %k53 = arith.constant 54 : i64
      %a53 = func.call @step(%a52, %l53, %s53, %o53, %k53) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l54 = llvm.mlir.addressof @scmi_shell_l54 : !llvm.ptr
      %o54 = llvm.mlir.addressof @scmi_shell_o54 : !llvm.ptr
      %s54 = arith.constant 0 : i64
      %k54 = arith.constant 55 : i64
      %a54 = func.call @step(%a53, %l54, %s54, %o54, %k54) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l55 = llvm.mlir.addressof @scmi_shell_l55 : !llvm.ptr
      %o55 = llvm.mlir.addressof @scmi_shell_o55 : !llvm.ptr
      %s55 = arith.constant 0 : i64
      %k55 = arith.constant 56 : i64
      %a55 = func.call @step(%a54, %l55, %s55, %o55, %k55) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l56 = llvm.mlir.addressof @scmi_shell_l56 : !llvm.ptr
      %o56 = llvm.mlir.addressof @scmi_shell_o56 : !llvm.ptr
      %s56 = arith.constant 0 : i64
      %k56 = arith.constant 57 : i64
      %a56 = func.call @step(%a55, %l56, %s56, %o56, %k56) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l57 = llvm.mlir.addressof @scmi_shell_l57 : !llvm.ptr
      %o57 = llvm.mlir.addressof @scmi_shell_o57 : !llvm.ptr
      %s57 = arith.constant 0 : i64
      %k57 = arith.constant 58 : i64
      %a57 = func.call @step(%a56, %l57, %s57, %o57, %k57) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l58 = llvm.mlir.addressof @scmi_shell_l58 : !llvm.ptr
      %o58 = llvm.mlir.addressof @scmi_shell_o58 : !llvm.ptr
      %s58 = arith.constant 0 : i64
      %k58 = arith.constant 59 : i64
      %a58 = func.call @step(%a57, %l58, %s58, %o58, %k58) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l59 = llvm.mlir.addressof @scmi_shell_l59 : !llvm.ptr
      %o59 = llvm.mlir.addressof @scmi_shell_o59 : !llvm.ptr
      %s59 = arith.constant 0 : i64
      %k59 = arith.constant 60 : i64
      %a59 = func.call @step(%a58, %l59, %s59, %o59, %k59) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l60 = llvm.mlir.addressof @scmi_shell_l60 : !llvm.ptr
      %o60 = llvm.mlir.addressof @scmi_shell_o60 : !llvm.ptr
      %s60 = arith.constant 0 : i64
      %k60 = arith.constant 61 : i64
      %a60 = func.call @step(%a59, %l60, %s60, %o60, %k60) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l61 = llvm.mlir.addressof @scmi_shell_l61 : !llvm.ptr
      %o61 = llvm.mlir.addressof @scmi_shell_o61 : !llvm.ptr
      %s61 = arith.constant 0 : i64
      %k61 = arith.constant 62 : i64
      %a61 = func.call @step(%a60, %l61, %s61, %o61, %k61) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l62 = llvm.mlir.addressof @scmi_shell_l62 : !llvm.ptr
      %o62 = llvm.mlir.addressof @scmi_shell_o62 : !llvm.ptr
      %s62 = arith.constant 0 : i64
      %k62 = arith.constant 63 : i64
      %a62 = func.call @step(%a61, %l62, %s62, %o62, %k62) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l63 = llvm.mlir.addressof @scmi_shell_l63 : !llvm.ptr
      %o63 = llvm.mlir.addressof @scmi_shell_o63 : !llvm.ptr
      %s63 = arith.constant 0 : i64
      %k63 = arith.constant 64 : i64
      %a63 = func.call @step(%a62, %l63, %s63, %o63, %k63) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l64 = llvm.mlir.addressof @scmi_shell_l64 : !llvm.ptr
      %o64 = llvm.mlir.addressof @scmi_shell_o64 : !llvm.ptr
      %s64 = arith.constant 1 : i64
      %k64 = arith.constant 65 : i64
      %a64 = func.call @step(%a63, %l64, %s64, %o64, %k64) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l65 = llvm.mlir.addressof @scmi_shell_l65 : !llvm.ptr
      %o65 = llvm.mlir.addressof @scmi_shell_o65 : !llvm.ptr
      %s65 = arith.constant 0 : i64
      %k65 = arith.constant 66 : i64
      %a65 = func.call @step(%a64, %l65, %s65, %o65, %k65) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l66 = llvm.mlir.addressof @scmi_shell_l66 : !llvm.ptr
      %o66 = llvm.mlir.addressof @scmi_shell_o66 : !llvm.ptr
      %s66 = arith.constant 0 : i64
      %k66 = arith.constant 67 : i64
      %a66 = func.call @step(%a65, %l66, %s66, %o66, %k66) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l67 = llvm.mlir.addressof @scmi_shell_l67 : !llvm.ptr
      %o67 = llvm.mlir.addressof @scmi_shell_o67 : !llvm.ptr
      %s67 = arith.constant 0 : i64
      %k67 = arith.constant 68 : i64
      %a67 = func.call @step(%a66, %l67, %s67, %o67, %k67) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l68 = llvm.mlir.addressof @scmi_shell_l68 : !llvm.ptr
      %o68 = llvm.mlir.addressof @scmi_shell_o68 : !llvm.ptr
      %s68 = arith.constant 0 : i64
      %k68 = arith.constant 69 : i64
      %a68 = func.call @step(%a67, %l68, %s68, %o68, %k68) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l69 = llvm.mlir.addressof @scmi_shell_l69 : !llvm.ptr
      %o69 = llvm.mlir.addressof @scmi_shell_o69 : !llvm.ptr
      %s69 = arith.constant 0 : i64
      %k69 = arith.constant 70 : i64
      %a69 = func.call @step(%a68, %l69, %s69, %o69, %k69) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l70 = llvm.mlir.addressof @scmi_shell_l70 : !llvm.ptr
      %o70 = llvm.mlir.addressof @scmi_shell_o70 : !llvm.ptr
      %s70 = arith.constant 1 : i64
      %k70 = arith.constant 71 : i64
      %a70 = func.call @step(%a69, %l70, %s70, %o70, %k70) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l71 = llvm.mlir.addressof @scmi_shell_l71 : !llvm.ptr
      %o71 = llvm.mlir.addressof @scmi_shell_o71 : !llvm.ptr
      %s71 = arith.constant 2 : i64
      %k71 = arith.constant 72 : i64
      %a71 = func.call @step(%a70, %l71, %s71, %o71, %k71) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l72 = llvm.mlir.addressof @scmi_shell_l72 : !llvm.ptr
      %o72 = llvm.mlir.addressof @scmi_shell_o72 : !llvm.ptr
      %s72 = arith.constant 1 : i64
      %k72 = arith.constant 73 : i64
      %a72 = func.call @step(%a71, %l72, %s72, %o72, %k72) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l73 = llvm.mlir.addressof @scmi_shell_l73 : !llvm.ptr
      %o73 = llvm.mlir.addressof @scmi_shell_o73 : !llvm.ptr
      %s73 = arith.constant 0 : i64
      %k73 = arith.constant 74 : i64
      %a73 = func.call @step(%a72, %l73, %s73, %o73, %k73) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l74 = llvm.mlir.addressof @scmi_shell_l74 : !llvm.ptr
      %o74 = llvm.mlir.addressof @scmi_shell_o74 : !llvm.ptr
      %s74 = arith.constant 0 : i64
      %k74 = arith.constant 75 : i64
      %a74 = func.call @step(%a73, %l74, %s74, %o74, %k74) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %a74 : i64
    } else {
      %why = llvm.mlir.addressof @scmi_shell_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }

  llvm.mlir.global internal constant @nsm_shell_l0("nsm describe\00")
  llvm.mlir.global internal constant @nsm_shell_o0("{\22DescribeNSM\22: {\22digest\22: \22SHA384\22, \22max_pcrs\22: 32, \22module_id\22: \22i-234-enc5678\22, \22locked_pcrs\22: [], \22version_major\22: 1, \22version_minor\22: 0, \22version_patch\22: 0}}\0A\00")
  llvm.mlir.global internal constant @nsm_shell_l1("nsm lock 20\00")
  llvm.mlir.global internal constant @nsm_shell_o1("\22LockPCR\22\0A\00")
  llvm.mlir.global internal constant @nsm_shell_l2("nsm lock 20\00")
  llvm.mlir.global internal constant @nsm_shell_o2("nsm: EACCES\0A\00")
  llvm.mlir.global internal constant @nsm_shell_l3("nsm pcr 20\00")
  llvm.mlir.global internal constant @nsm_shell_o3("{\22DescribePCR\22: {\22data\22: h'000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000', \22lock\22: true}}\0A\00")
  llvm.mlir.global internal constant @nsm_shell_l4("nsm pcr 40\00")
  llvm.mlir.global internal constant @nsm_shell_o4("nsm: EINVAL\0A\00")
  llvm.mlir.global internal constant @nsm_shell_l5("nsm lockrange 2\00")
  llvm.mlir.global internal constant @nsm_shell_o5("\22LockPCRs\22\0A\00")
  llvm.mlir.global internal constant @nsm_shell_l6("nsm describe\00")
  llvm.mlir.global internal constant @nsm_shell_o6("{\22DescribeNSM\22: {\22digest\22: \22SHA384\22, \22max_pcrs\22: 32, \22module_id\22: \22i-234-enc5678\22, \22locked_pcrs\22: [0, 1, 20], \22version_major\22: 1, \22version_minor\22: 0, \22version_patch\22: 0}}\0A\00")
  llvm.mlir.global internal constant @nsm_shell_l7("nsm random 8 | wc\00")
  llvm.mlir.global internal constant @nsm_shell_o7("1 1 17\0A\00")
  llvm.mlir.global internal constant @nsm_shell_l8("nsm random 300 | wc\00")
  llvm.mlir.global internal constant @nsm_shell_o8("10 10 610\0A\00")
  llvm.mlir.global internal constant @nsm_shell_skip("nsm: no device\00")
  // QEMU's virtio-nsm-pci of case devices (32 unlocked zero SHA-384 PCRs,
  // module i-234-enc5678): responses in CBOR diagnostic notation, a lock
  // and its ReadOnlyIndex repeat, an out-of-range index (InvalidIndex),
  // random bytes across more than one GetRandom response.
  func.func @test_nsm_shell() -> i64 attributes {test.cases = "devices"} {
    %c0 = arith.constant 0 : i64
    %gq = llvm.mlir.addressof @vnsm_q : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %present -> (i64) {
      %l0 = llvm.mlir.addressof @nsm_shell_l0 : !llvm.ptr
      %o0 = llvm.mlir.addressof @nsm_shell_o0 : !llvm.ptr
      %s0 = arith.constant 0 : i64
      %k0 = arith.constant 1 : i64
      %a0 = func.call @step(%c0, %l0, %s0, %o0, %k0) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l1 = llvm.mlir.addressof @nsm_shell_l1 : !llvm.ptr
      %o1 = llvm.mlir.addressof @nsm_shell_o1 : !llvm.ptr
      %s1 = arith.constant 0 : i64
      %k1 = arith.constant 2 : i64
      %a1 = func.call @step(%a0, %l1, %s1, %o1, %k1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l2 = llvm.mlir.addressof @nsm_shell_l2 : !llvm.ptr
      %o2 = llvm.mlir.addressof @nsm_shell_o2 : !llvm.ptr
      %s2 = arith.constant 1 : i64
      %k2 = arith.constant 3 : i64
      %a2 = func.call @step(%a1, %l2, %s2, %o2, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l3 = llvm.mlir.addressof @nsm_shell_l3 : !llvm.ptr
      %o3 = llvm.mlir.addressof @nsm_shell_o3 : !llvm.ptr
      %s3 = arith.constant 0 : i64
      %k3 = arith.constant 4 : i64
      %a3 = func.call @step(%a2, %l3, %s3, %o3, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l4 = llvm.mlir.addressof @nsm_shell_l4 : !llvm.ptr
      %o4 = llvm.mlir.addressof @nsm_shell_o4 : !llvm.ptr
      %s4 = arith.constant 1 : i64
      %k4 = arith.constant 5 : i64
      %a4 = func.call @step(%a3, %l4, %s4, %o4, %k4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l5 = llvm.mlir.addressof @nsm_shell_l5 : !llvm.ptr
      %o5 = llvm.mlir.addressof @nsm_shell_o5 : !llvm.ptr
      %s5 = arith.constant 0 : i64
      %k5 = arith.constant 6 : i64
      %a5 = func.call @step(%a4, %l5, %s5, %o5, %k5) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l6 = llvm.mlir.addressof @nsm_shell_l6 : !llvm.ptr
      %o6 = llvm.mlir.addressof @nsm_shell_o6 : !llvm.ptr
      %s6 = arith.constant 0 : i64
      %k6 = arith.constant 7 : i64
      %a6 = func.call @step(%a5, %l6, %s6, %o6, %k6) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l7 = llvm.mlir.addressof @nsm_shell_l7 : !llvm.ptr
      %o7 = llvm.mlir.addressof @nsm_shell_o7 : !llvm.ptr
      %s7 = arith.constant 0 : i64
      %k7 = arith.constant 8 : i64
      %a7 = func.call @step(%a6, %l7, %s7, %o7, %k7) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %l8 = llvm.mlir.addressof @nsm_shell_l8 : !llvm.ptr
      %o8 = llvm.mlir.addressof @nsm_shell_o8 : !llvm.ptr
      %s8 = arith.constant 0 : i64
      %k8 = arith.constant 9 : i64
      %a8 = func.call @step(%a7, %l8, %s8, %o8, %k8) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %a8 : i64
    } else {
      %why = llvm.mlir.addressof @nsm_shell_skip : !llvm.ptr
      %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %sk : i64
    }
    return %r : i64
  }
}
