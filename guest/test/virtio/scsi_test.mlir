// virtio/scsi.mlir.  test_scsi_raw_commands drives the host through
// scsi_cmd: INQUIRY, REQUEST SENSE, TEST UNIT READY, READ/WRITE (6),
// SYNCHRONIZE CACHE (10), READ CAPACITY (10), READ/WRITE (10) and
// READ/WRITE (16) on LUN 0; the block API, task management and per-CPU
// queue tests use the disk of tools/verify.sh case scsi (1 MiB, target 0,
// LUN 0, num_queues=4); the CDB builder test needs no device.
// test_scsi_sense parses fixed- and descriptor-format sense samples (SPC-5
// §4.4) and checks the retry/errno policy; test_scsi_sense_device provokes
// ILLEGAL REQUEST sense from QEMU; test_scsi_tmf checks every task
// management function's response and the AN requests; test_scsi_eh times
// out a READ on the case's LUN 1 (a null-co disk with 4 s latency) and
// checks QUERY TASK found it and ABORT TASK recovered it, then drives the
// ladder to I_T NEXUS RESET on an absent LUN; test_scsi_event_reset
// resets the device and checks the event queue gets its eight buffers
// back and LUN 0 still reads.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @putc(i8)
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @putu64(i64)
  llvm.func @scsi_cmd(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @scsi_present() -> i1
  llvm.func @free(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @scsi_cdb_rw16(!llvm.ptr, i1, i64, i64)
  llvm.func @scsi_cdb_read_capacity16(!llvm.ptr, i64)
  llvm.func @scsi_cdb_sync10(!llvm.ptr)
  llvm.func @scsi_cdb_tur(!llvm.ptr)
  llvm.func @scsi_cap16_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scsi_capacity(i64, !llvm.ptr) -> i64
  llvm.func @scsi_read(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scsi_write(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @scsi_sync(i64) -> i64
  llvm.func @scsi_tmf(i64, i64, i64) -> i64
  llvm.func @scsi_an(i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scsi_eh(i64, i64) -> i64
  llvm.func @scsi_eh_stat(i64) -> i64
  llvm.func @scsi_exec_sense(i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @scsi_sense_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @scsi_sense_action(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @scsi_queues() -> !llvm.ptr
  llvm.func @scsi_events_posted() -> i64
  llvm.func @scsi_reset() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  func.func private @t_mq_run(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @si_name("vscsi\00")
  func.func private @be32_ld(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @cdb_r16("\88\00\00\00\00\00\01\02\03\04\00\00\00\10\00\00")
  llvm.mlir.global internal constant @cdb_w16("\8A\00\00\00\00\00\00\00\00\07\00\01\00\00\00\00")
  llvm.mlir.global internal constant @cdb_rc16("\9E\10\00\00\00\00\00\00\00\00\00\00\00\20\00\00")
  llvm.mlir.global internal constant @cap16_data("\00\00\00\00\00\00\07\FF\00\00\10\00")
  llvm.mlir.global internal constant @si_ok("vscsi: ok\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @si_bad("vscsi: BAD\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @si_none("vscsi: none\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @skip_nodisk("vscsi: no disk\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @si_timeout("vscsi: no completion\0A\00") {addr_space = 0 : i32}
  // Sense samples (SPC-5 §4.4.2, §4.4.3).
  // Fixed, current: ILLEGAL REQUEST, INVALID COMMAND OPERATION CODE 20h/00h.
  llvm.mlir.global internal constant @sn_fixed_ill("\70\00\05\00\00\00\00\0A\00\00\00\00\20\00\00\00\00\00")
  // Fixed, deferred: UNIT ATTENTION, POWER ON OR RESET 29h/00h.
  llvm.mlir.global internal constant @sn_fixed_ua("\71\00\06\00\00\00\00\0A\00\00\00\00\29\00\00\00\00\00")
  // Fixed: MEDIUM ERROR 11h/00h, with the VALID bit and an INFORMATION field.
  llvm.mlir.global internal constant @sn_fixed_med("\F0\00\03\00\00\10\00\0A\00\00\00\00\11\00\00\00\00\00")
  // Descriptor, current: NOT READY, BECOMING READY 04h/01h, no descriptors.
  llvm.mlir.global internal constant @sn_desc_nr("\72\02\04\01\00\00\00\00")
  // Descriptor, deferred: ABORTED COMMAND 47h/00h with an information
  // descriptor (type 0, 12 bytes).
  llvm.mlir.global internal constant @sn_desc_ab("\73\0B\47\00\00\00\00\0C\00\0A\80\00\00\00\00\00\00\00\12\34")
  // Descriptor: NOT READY, MEDIUM NOT PRESENT 3Ah/00h.
  llvm.mlir.global internal constant @sn_desc_nm("\72\02\3A\00\00\00\00\00")
  // Descriptor: DATA PROTECT, WRITE PROTECTED 27h/00h.
  llvm.mlir.global internal constant @sn_desc_dp("\72\07\27\00\00\00\00\00")
  // Descriptor: MISCOMPARE 1Dh/00h; HARDWARE ERROR 44h/00h; RECOVERED 17h/01h.
  llvm.mlir.global internal constant @sn_desc_mc("\72\0E\1D\00\00\00\00\00")
  llvm.mlir.global internal constant @sn_desc_hw("\72\04\44\00\00\00\00\00")
  llvm.mlir.global internal constant @sn_desc_rec("\72\01\17\01\00\00\00\00")
  // Response code 7Fh (vendor specific): not sense data this driver reads.
  llvm.mlir.global internal constant @sn_vendor("\7F\00\05\00\00\00\00\0A\00\00\00\00\20\00")
  llvm.mlir.global internal constant @st_tmf("vscsi tmf:\00")
  llvm.mlir.global internal constant @st_eh("vscsi eh: read \00")
  llvm.mlir.global external @si_stage(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64
  llvm.mlir.global external @si_err(0 : i64) {addr_space = 0 : i32, alignment = 8 : i64} : i64

  // Status, response, sense key byte and ASC/ASCQ (@scsi_sense) all zero.
  func.func private @sense_clean(%resp: !llvm.ptr) -> i1 {
    %z = arith.constant 0 : i8
    %v10 = layout.load %resp, @scsi_cmd_resp::@status : !llvm.ptr -> i8
    %v11 = layout.load %resp, @scsi_cmd_resp::@response : !llvm.ptr -> i8
    %sense = layout.addr %resp, @scsi_cmd_resp::@sense : !llvm.ptr
    %v14 = layout.load %sense, @scsi_sense::@key : !llvm.ptr -> i8
    %v24 = layout.load %sense, @scsi_sense::@asc : !llvm.ptr -> i8
    %v25 = layout.load %sense, @scsi_sense::@ascq : !llvm.ptr -> i8
    %o1 = arith.ori %v10, %v11 : i8
    %o2 = arith.ori %o1, %v14 : i8
    %o3 = arith.ori %o2, %v24 : i8
    %o4 = arith.ori %o3, %v25 : i8
    %r = arith.cmpi eq, %o4, %z : i8
    return %r : i1
  }

  // Fresh request (@scsi_cmd_req) for LUN 0 of target 0 with the given tag
  // and opcode, zeroed response; returns the CDB.
  func.func private @si_setup(%req: !llvm.ptr, %resp: !llvm.ptr, %tag: i64, %op: i8) -> !llvm.ptr {
    %c64 = layout.size @scsi_cmd_req
    %c128 = layout.size @scsi_cmd_resp
    %z8 = arith.constant 0 : i8
    %one = arith.constant 1 : i8
    %a = llvm.call @memset(%req, %z8, %c64) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %b = llvm.call @memset(%resp, %z8, %c128) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %one, %req, @scsi_lun::@method : i8, !llvm.ptr
    layout.store %tag, %req, @scsi_cmd_req::@id : i64, !llvm.ptr
    %cdb = layout.addr %req, @scsi_cmd_req::@cdb : !llvm.ptr
    llvm.store %op, %cdb : i8, !llvm.ptr
    return %cdb : !llvm.ptr
  }

  func.func private @si_set(%cdb: !llvm.ptr, %i: i64, %v: i8) {
    %p = llvm.getelementptr %cdb[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %v, %p : i8, !llvm.ptr
    return
  }

  func.func private @si_clear(%data: !llvm.ptr) {
    %c512 = arith.constant 512 : i64
    %z8 = arith.constant 0 : i8
    %a = llvm.call @memset(%data, %z8, %c512) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    return
  }

  // data[i] = i + base for one 512-byte block.
  func.func private @si_fill(%data: !llvm.ptr, %base: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c512 = arith.constant 512 : i64
    scf.for %i = %c0 to %c512 step %c1 : i64 {
      %p = llvm.getelementptr %data[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = arith.addi %i, %base : i64
      %b = arith.trunci %v : i64 to i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    return
  }

  func.func private @si_check(%data: !llvm.ptr, %base: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c512 = arith.constant 512 : i64
    %true = arith.constant true
    %ok = scf.for %i = %c0 to %c512 step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %p = llvm.getelementptr %data[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %got = llvm.load %p : !llvm.ptr -> i8
      %v = arith.addi %i, %base : i64
      %want = arith.trunci %v : i64 to i8
      %eq = arith.cmpi eq, %got, %want : i8
      %n = arith.andi %acc, %eq : i1
      scf.yield %n : i1
    }
    return %ok : i1
  }

  // Issues the command; true when it completed with response OK and
  // status GOOD.
  func.func private @si_run(%req: !llvm.ptr, %resp: !llvm.ptr, %data: !llvm.ptr, %len: i64, %dir: i64, %stage: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %z8 = arith.constant 0 : i8
    %gs = llvm.mlir.addressof @si_stage : !llvm.ptr
    llvm.store %stage, %gs {alignment = 8 : i64} : i64, !llvm.ptr
    %r = llvm.call @scsi_cmd(%req, %resp, %data, %len, %dir) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ge = llvm.mlir.addressof @si_err : !llvm.ptr
    llvm.store %r, %ge {alignment = 8 : i64} : i64, !llvm.ptr
    %done = arith.cmpi sge, %r, %c0 : i64
    %st = layout.load %resp, @scsi_cmd_resp::@status : !llvm.ptr -> i8
    %rs = layout.load %resp, @scsi_cmd_resp::@response : !llvm.ptr -> i8
    %stok = arith.cmpi eq, %st, %z8 : i8
    %rsok = arith.cmpi eq, %rs, %z8 : i8
    %good = arith.andi %stok, %rsok : i1
    %ok = arith.andi %done, %good : i1
    return %ok : i1
  }

  // Step k: 0 passed, 1 failed, 2 no disk behind the host.
  func.func private @si_step(%k: i64, %req: !llvm.ptr, %resp: !llvm.ptr, %data: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c13 = arith.constant 13 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c33 = arith.constant 33 : i64
    %c36 = arith.constant 36 : i64
    %c49 = arith.constant 49 : i64
    %c512 = arith.constant 512 : i64
    %b1 = arith.constant 1 : i8
    %b5 = arith.constant 5 : i8
    %b8 = arith.constant 8 : i8
    %b10 = arith.constant 10 : i8
    %b18 = arith.constant 18 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %stage = arith.addi %k, %c1 : i64
    %idx = arith.index_cast %k : i64 to index
    %ok = scf.index_switch %idx -> i64
    case 0 {
      // INQUIRY, 36-byte standard data; response BAD_TARGET (3) means the
      // host has no disk.
      %op = arith.constant 18 : i8
      %cdb = func.call @si_setup(%req, %resp, %c1, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c4, %b5) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_clear(%data) : (!llvm.ptr) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c36, %c1, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %ge = llvm.mlir.addressof @si_err : !llvm.ptr
      %r = llvm.load %ge {alignment = 8 : i64} : !llvm.ptr -> i64
      %done = arith.cmpi sge, %r, %c0 : i64
      %st = layout.load %resp, @scsi_cmd_resp::@status : !llvm.ptr -> i8
      %rs = layout.load %resp, @scsi_cmd_resp::@response : !llvm.ptr -> i8
      %z8 = arith.constant 0 : i8
      %b3 = arith.constant 3 : i8
      %stok = arith.cmpi eq, %st, %z8 : i8
      %badt = arith.cmpi eq, %rs, %b3 : i8
      %n0 = arith.andi %done, %stok : i1
      %absent = arith.andi %n0, %badt : i1
      %clean = func.call @sense_clean(%resp) : (!llvm.ptr) -> i1
      %pass = arith.andi %good, %clean : i1
      %v = arith.select %pass, %c0, %c1 : i64
      %w = arith.select %absent, %c2, %v : i64
      scf.yield %w : i64
    }
    case 1 {
      // REQUEST SENSE, 18 bytes of fixed-format sense data.
      %op = arith.constant 3 : i8
      %cdb = func.call @si_setup(%req, %resp, %c9, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c4, %b18) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_clear(%data) : (!llvm.ptr) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c18, %c1, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %v = arith.select %good, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 2 {
      // TEST UNIT READY, no data.
      %op = arith.constant 0 : i8
      %cdb = func.call @si_setup(%req, %resp, %c8, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      %good = func.call @si_run(%req, %resp, %null, %c0, %c0, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %v = arith.select %good, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 3 {
      // READ (6) of LBA 0.
      %op = arith.constant 8 : i8
      %cdb = func.call @si_setup(%req, %resp, %c2, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c4, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_clear(%data) : (!llvm.ptr) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c512, %c1, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %v = arith.select %good, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 4 {
      // WRITE (6) of LBA 1 with data[i] = i + 17.
      %c6 = arith.constant 6 : i64
      %op = arith.constant 10 : i8
      %cdb = func.call @si_setup(%req, %resp, %c6, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c3, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_set(%cdb, %c4, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_fill(%data, %c17) : (!llvm.ptr, i64) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c512, %c2, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %v = arith.select %good, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 5 {
      // READ (6) of LBA 1 returns what WRITE (6) stored.
      %c7 = arith.constant 7 : i64
      %op = arith.constant 8 : i8
      %cdb = func.call @si_setup(%req, %resp, %c7, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c3, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_set(%cdb, %c4, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_clear(%data) : (!llvm.ptr) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c512, %c1, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %same = func.call @si_check(%data, %c17) : (!llvm.ptr, i64) -> i1
      %pass = arith.andi %good, %same : i1
      %v = arith.select %pass, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 6 {
      // SYNCHRONIZE CACHE (10).
      %c10 = arith.constant 10 : i64
      %op = arith.constant 53 : i8
      %cdb = func.call @si_setup(%req, %resp, %c10, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c4, %b10) : (!llvm.ptr, i64, i8) -> ()
      %good = func.call @si_run(%req, %resp, %null, %c0, %c0, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %v = arith.select %good, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 7 {
      // READ CAPACITY (10): last LBA > 0, 512-byte blocks.
      %op = arith.constant 37 : i8
      %cdb = func.call @si_setup(%req, %resp, %c13, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c8, %b8) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_clear(%data) : (!llvm.ptr) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c8, %c1, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %lp = layout.addr %data, @scsi_cap10::@last_lba : !llvm.ptr
      %last = func.call @be32_ld(%lp) : (!llvm.ptr) -> i64
      %bsp = layout.addr %data, @scsi_cap10::@block_len : !llvm.ptr
      %bs = func.call @be32_ld(%bsp) : (!llvm.ptr) -> i64
      %lok = arith.cmpi sgt, %last, %c0 : i64
      %bok = arith.cmpi eq, %bs, %c512 : i64
      %cap = arith.andi %lok, %bok : i1
      %pass = arith.andi %good, %cap : i1
      %v = arith.select %pass, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 8 {
      // READ (10) of LBA 1.
      %c14 = arith.constant 14 : i64
      %op = arith.constant 40 : i8
      %cdb = func.call @si_setup(%req, %resp, %c14, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c5, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_set(%cdb, %c8, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_clear(%data) : (!llvm.ptr) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c512, %c1, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %same = func.call @si_check(%data, %c17) : (!llvm.ptr, i64) -> i1
      %pass = arith.andi %good, %same : i1
      %v = arith.select %pass, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 9 {
      // WRITE (10) of LBA 1 with data[i] = i + 33.
      %c15 = arith.constant 15 : i64
      %op = arith.constant 42 : i8
      %cdb = func.call @si_setup(%req, %resp, %c15, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c5, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_set(%cdb, %c8, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_fill(%data, %c33) : (!llvm.ptr, i64) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c512, %c2, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %v = arith.select %good, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 10 {
      // READ (16) of LBA 1.
      %c16 = arith.constant 16 : i64
      %op = arith.constant -120 : i8
      %cdb = func.call @si_setup(%req, %resp, %c16, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c9, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_set(%cdb, %c13, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_clear(%data) : (!llvm.ptr) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c512, %c1, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %same = func.call @si_check(%data, %c33) : (!llvm.ptr, i64) -> i1
      %pass = arith.andi %good, %same : i1
      %v = arith.select %pass, %c0, %c1 : i64
      scf.yield %v : i64
    }
    case 11 {
      // WRITE (16) of LBA 1 with data[i] = i + 49.
      %op = arith.constant -118 : i8
      %cdb = func.call @si_setup(%req, %resp, %c17, %op) : (!llvm.ptr, !llvm.ptr, i64, i8) -> !llvm.ptr
      func.call @si_set(%cdb, %c9, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_set(%cdb, %c13, %b1) : (!llvm.ptr, i64, i8) -> ()
      func.call @si_fill(%data, %c49) : (!llvm.ptr, i64) -> ()
      %good = func.call @si_run(%req, %resp, %data, %c512, %c2, %stage) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i1
      %clean = func.call @sense_clean(%resp) : (!llvm.ptr) -> i1
      %pass = arith.andi %good, %clean : i1
      %v = arith.select %pass, %c0, %c1 : i64
      scf.yield %v : i64
    }
    default {
      scf.yield %c1 : i64
    }
    return %ok : i64
  }

  func.func private @si_report(%resp: !llvm.ptr) {
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %c10 = layout.offset @scsi_cmd_resp::@status
    %c11 = layout.offset @scsi_cmd_resp::@response
    %osense = layout.offset @scsi_cmd_resp::@sense
    %okey = layout.offset @scsi_sense::@key
    %oasc = layout.offset @scsi_sense::@asc
    %oascq = layout.offset @scsi_sense::@ascq
    %c14 = arith.addi %osense, %okey : i64
    %c24 = arith.addi %osense, %oasc : i64
    %c25 = arith.addi %osense, %oascq : i64
    %gs = llvm.mlir.addressof @si_stage : !llvm.ptr
    %stage = llvm.load %gs {alignment = 8 : i64} : !llvm.ptr -> i64
    %m = llvm.mlir.addressof @si_bad : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%stage) : (i64) -> ()
    // status, response, sense key, ASC, ASCQ
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    scf.for %i = %c0 to %c5 step %c1 : i64 {
      %is10 = arith.cmpi eq, %i, %c0 : i64
      %is11 = arith.cmpi eq, %i, %c1 : i64
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %is14 = arith.cmpi eq, %i, %c2 : i64
      %is24 = arith.cmpi eq, %i, %c3 : i64
      %o3 = arith.select %is24, %c24, %c25 : i64
      %o2 = arith.select %is14, %c14, %o3 : i64
      %o1 = arith.select %is11, %c11, %o2 : i64
      %off = arith.select %is10, %c10, %o1 : i64
      %p = llvm.getelementptr %resp[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      llvm.call @putc(%sp) : (i8) -> ()
      llvm.call @putu64(%v) : (i64) -> ()
    }
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  func.func @test_scsi_raw_commands() -> i64 attributes {test.cases = "scsi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c12 = arith.constant 12 : i64
    %c64 = layout.size @scsi_cmd_req
    %c128 = layout.size @scsi_cmd_resp
    %c512 = arith.constant 512 : i64
    %m1 = arith.constant -1 : i64
    %etimedout = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.call @scsi_present() : () -> i1
    %true0 = arith.constant true
    %absent = arith.xori %present, %true0 : i1
    %r = scf.if %absent -> (i64) {
      %why = llvm.mlir.addressof @si_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %req = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
      %resp = llvm.call @alloc_zeroed(%c128) : (i64) -> !llvm.ptr
      %data = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %fin:2 = scf.while (%k = %c0, %st = %c0) : (i64, i64) -> (i64, i64) {
        %passing = arith.cmpi eq, %st, %c0 : i64
        %more = arith.cmpi ult, %k, %c12 : i64
        %go = arith.andi %passing, %more : i1
        scf.condition(%go) %k, %st : i64, i64
      } do {
      ^bb0(%i: i64, %prev: i64):
        %s = func.call @si_step(%i, %req, %resp, %data) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %n = arith.addi %i, %c1 : i64
        scf.yield %n, %s : i64, i64
      }
      %passed = arith.cmpi eq, %fin#1, %c0 : i64
      %nodisk = arith.cmpi eq, %fin#1, %c2 : i64
      %res = scf.if %passed -> (i64) {
        %m = llvm.mlir.addressof @si_ok : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %rr = scf.if %nodisk -> (i64) {
          %why = llvm.mlir.addressof @si_none : !llvm.ptr
          %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
          scf.yield %skipped : i64
        } else {
          %ge = llvm.mlir.addressof @si_err : !llvm.ptr
          %err = llvm.load %ge {alignment = 8 : i64} : !llvm.ptr -> i64
          %timedout = arith.cmpi eq, %err, %etimedout : i64
          scf.if %timedout {
            %m = llvm.mlir.addressof @si_timeout : !llvm.ptr
            llvm.call @puts(%m) : (!llvm.ptr) -> ()
          } else {
            func.call @si_report(%resp) : (!llvm.ptr) -> ()
          }
          scf.yield %m1 : i64
        }
        scf.yield %rr : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }

  func.func private @cdb_is(%cdb: !llvm.ptr, %want: !llvm.ptr) -> i1 {
    %c16 = arith.constant 16 : i64
    %z = arith.constant 0 : i32
    %d = llvm.call @memcmp(%cdb, %want, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %r = arith.cmpi eq, %d, %z : i32
    return %r : i1
  }

  // CDB layouts (SBC-4: READ (16), WRITE (16), READ CAPACITY (16),
  // SYNCHRONIZE CACHE (10), TEST UNIT READY) and capacity parsing.
  func.func @test_scsi_cdb() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %true = arith.constant true
    %false = arith.constant false
    %z8 = arith.constant 0 : i8
    %cdb = llvm.call @alloc_zeroed(%c32) : (i64) -> !llvm.ptr
    %lba = arith.constant 16909060 : i64
    llvm.call @scsi_cdb_rw16(%cdb, %false, %lba, %c16) : (!llvm.ptr, i1, i64, i64) -> ()
    %w1 = llvm.mlir.addressof @cdb_r16 : !llvm.ptr
    %k1 = func.call @cdb_is(%cdb, %w1) : (!llvm.ptr, !llvm.ptr) -> i1
    %a = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %n65536 = arith.constant 65536 : i64
    %c7 = arith.constant 7 : i64
    llvm.call @scsi_cdb_rw16(%cdb, %true, %c7, %n65536) : (!llvm.ptr, i1, i64, i64) -> ()
    %w2 = llvm.mlir.addressof @cdb_w16 : !llvm.ptr
    %k2 = func.call @cdb_is(%cdb, %w2) : (!llvm.ptr, !llvm.ptr) -> i1
    %b = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    llvm.call @scsi_cdb_read_capacity16(%cdb, %c32) : (!llvm.ptr, i64) -> ()
    %w3 = llvm.mlir.addressof @cdb_rc16 : !llvm.ptr
    %k3 = func.call @cdb_is(%cdb, %w3) : (!llvm.ptr, !llvm.ptr) -> i1
    %c = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    llvm.call @scsi_cdb_sync10(%cdb) : (!llvm.ptr) -> ()
    %op = llvm.load %cdb : !llvm.ptr -> i8
    %x35 = arith.constant 53 : i8
    %k4 = arith.cmpi eq, %op, %x35 : i8
    llvm.call @scsi_cdb_tur(%cdb) : (!llvm.ptr) -> ()
    %op2 = llvm.load %cdb : !llvm.ptr -> i8
    %k5 = arith.cmpi eq, %op2, %z8 : i8
    %osz = layout.size @scsi_capacity_out
    %out = llvm.call @alloc_zeroed(%osz) : (i64) -> !llvm.ptr
    %data = llvm.mlir.addressof @cap16_data : !llvm.ptr
    %p = llvm.call @scsi_cap16_parse(%data, %c12, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %blocks = layout.load %out, @scsi_capacity_out::@blocks : !llvm.ptr -> i64
    %bs = layout.load %out, @scsi_capacity_out::@block_bytes : !llvm.ptr -> i64
    %c2048 = arith.constant 2048 : i64
    %c4096 = arith.constant 4096 : i64
    %k6a = arith.cmpi eq, %p, %c0 : i64
    %k6b = arith.cmpi eq, %blocks, %c2048 : i64
    %k6c = arith.cmpi eq, %bs, %c4096 : i64
    %short = llvm.call @scsi_cap16_parse(%data, %c11, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %einval = arith.constant -22 : i64
    %k6d = arith.cmpi eq, %short, %einval : i64
    %a1 = arith.andi %k1, %k2 : i1
    %a2 = arith.andi %a1, %k3 : i1
    %a3 = arith.andi %a2, %k4 : i1
    %a4 = arith.andi %a3, %k5 : i1
    %a5 = arith.andi %a4, %k6a : i1
    %a6 = arith.andi %a5, %k6b : i1
    %a7 = arith.andi %a6, %k6c : i1
    %ok = arith.andi %a7, %k6d : i1
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%cdb) : (!llvm.ptr) -> ()
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }

  // Block API on target 0 LUN 0: capacity of the 1 MiB disk, WRITE (16)
  // then READ (16) of 4 blocks, SYNCHRONIZE CACHE, range check.
  func.func @test_scsi_block() -> i64 attributes {test.cases = "scsi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c2048 = arith.constant 2048 : i64
    %c512 = arith.constant 512 : i64
    %bytes = arith.constant 2048 : i64
    %einval = arith.constant -22 : i64
    %present = llvm.call @scsi_present() : () -> i1
    %capsz = layout.size @scsi_capacity_out
    %cap = llvm.call @alloc_zeroed(%capsz) : (i64) -> !llvm.ptr
    %rc = llvm.call @scsi_capacity(%c0, %cap) : (i64, !llvm.ptr) -> i64
    // A host without a disk answers BAD_TARGET: nothing to test.
    %hasdisk = arith.cmpi eq, %rc, %c0 : i64
    %run = arith.andi %present, %hasdisk : i1
    %r = scf.if %run -> (i64) {
      %blocks = layout.load %cap, @scsi_capacity_out::@blocks : !llvm.ptr -> i64
      %bs = layout.load %cap, @scsi_capacity_out::@block_bytes : !llvm.ptr -> i64
      %k1a = arith.cmpi eq, %blocks, %c2048 : i64
      %k1b = arith.cmpi eq, %bs, %c512 : i64
      %k1 = arith.andi %k1a, %k1b : i1
      %w = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %rd = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %bytes step %c1 : i64 {
        %x = arith.muli %i, %c8 : i64
        %y = arith.addi %x, %c4 : i64
        %b = arith.trunci %y : i64 to i8
        %p = llvm.getelementptr %w[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %p : i8, !llvm.ptr
      }
      %e1 = llvm.call @scsi_write(%c0, %c8, %w, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @scsi_read(%c0, %c8, %rd, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
      %d = llvm.call @memcmp(%w, %rd, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %k2a = arith.cmpi eq, %e1, %c0 : i64
      %k2b = arith.cmpi eq, %e2, %c0 : i64
      %k2c = arith.cmpi eq, %d, %z32 : i32
      %k2d = arith.andi %k2a, %k2b : i1
      %k2 = arith.andi %k2d, %k2c : i1
      %e3 = llvm.call @scsi_sync(%c0) : (i64) -> i64
      %k3 = arith.cmpi eq, %e3, %c0 : i64
      %last = arith.subi %blocks, %c1 : i64
      %e4 = llvm.call @scsi_read(%c0, %last, %rd, %c4) : (i64, i64, !llvm.ptr, i64) -> i64
      %k4 = arith.cmpi eq, %e4, %einval : i64
      %a1 = arith.andi %k1, %k2 : i1
      %a2 = arith.andi %a1, %k3 : i1
      %ok = arith.andi %a2, %k4 : i1
      llvm.call @free(%rd) : (!llvm.ptr) -> ()
      llvm.call @free(%w) : (!llvm.ptr) -> ()
      %v = arith.select %ok, %c0, %c1 : i64
      scf.yield %v : i64
    } else {
      %wnone = llvm.mlir.addressof @si_none : !llvm.ptr
      %wdisk = llvm.mlir.addressof @skip_nodisk : !llvm.ptr
      %why = llvm.select %present, %wdisk, %wnone : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    llvm.call @free(%cap) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Parses sample (len bytes) and checks every field and the policy
  // verdict; codes base + 0..5.
  func.func private @sn_case(%acc: i64, %buf: !llvm.ptr, %len: i64, %key: i64, %asc: i64, %ascq: i64, %flags: i64, %act: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %isz = layout.size @scsi_sense_info
    %info = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = llvm.call @scsi_sense_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a0 = func.call @t_expect_eq(%acc, %r, %c0, %base) : (i64, i64, i64, i64) -> i64
    %k = layout.load %info, @scsi_sense_info::@key : !llvm.ptr -> i64
    %a = layout.load %info, @scsi_sense_info::@asc : !llvm.ptr -> i64
    %q = layout.load %info, @scsi_sense_info::@ascq : !llvm.ptr -> i64
    %f = layout.load %info, @scsi_sense_info::@flags : !llvm.ptr -> i64
    %v = llvm.call @scsi_sense_action(%info) : (!llvm.ptr) -> i64
    %b1 = arith.addi %base, %c1 : i64
    %b2 = arith.addi %base, %c2 : i64
    %b3 = arith.addi %base, %c3 : i64
    %b4 = arith.addi %base, %c4 : i64
    %b5 = arith.addi %base, %c5 : i64
    %a1 = func.call @t_expect_eq(%a0, %k, %key, %b1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %a, %asc, %b2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %q, %ascq, %b3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %f, %flags, %b4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %v, %act, %b5) : (i64, i64, i64, i64) -> i64
    return %a5 : i64
  }

  // Fixed and descriptor sense parsing (SPC-5 §4.4) and the retry/errno
  // policy of scsi_sense_action; malformed sense refused.
  func.func @test_scsi_sense() -> i64 attributes {test.cases = "base,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,scsi,smt,viommu", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c18 = arith.constant 18 : i64
    %c20 = arith.constant 20 : i64
    %x11 = arith.constant 17 : i64
    %x17 = arith.constant 23 : i64
    %x1d = arith.constant 29 : i64
    %x20 = arith.constant 32 : i64
    %x27 = arith.constant 39 : i64
    %x29 = arith.constant 41 : i64
    %x3a = arith.constant 58 : i64
    %x44 = arith.constant 68 : i64
    %x47 = arith.constant 71 : i64
    %eio = arith.constant -5 : i64
    %einval = arith.constant -22 : i64
    %erofs = arith.constant -30 : i64
    %enodata = arith.constant -61 : i64
    %eilseq = arith.constant -84 : i64
    %eopnotsupp = arith.constant -95 : i64
    %enomedium = arith.constant -123 : i64
    %p1 = llvm.mlir.addressof @sn_fixed_ill : !llvm.ptr
    %p2 = llvm.mlir.addressof @sn_fixed_ua : !llvm.ptr
    %p3 = llvm.mlir.addressof @sn_fixed_med : !llvm.ptr
    %p4 = llvm.mlir.addressof @sn_desc_nr : !llvm.ptr
    %p5 = llvm.mlir.addressof @sn_desc_ab : !llvm.ptr
    %p6 = llvm.mlir.addressof @sn_desc_nm : !llvm.ptr
    %p7 = llvm.mlir.addressof @sn_desc_dp : !llvm.ptr
    %p8 = llvm.mlir.addressof @sn_desc_mc : !llvm.ptr
    %p9 = llvm.mlir.addressof @sn_desc_hw : !llvm.ptr
    %p10 = llvm.mlir.addressof @sn_desc_rec : !llvm.ptr
    %p11 = llvm.mlir.addressof @sn_vendor : !llvm.ptr
    %b10 = arith.constant 10 : i64
    %b20 = arith.constant 20 : i64
    %b30 = arith.constant 30 : i64
    %b40 = arith.constant 40 : i64
    %b50 = arith.constant 50 : i64
    %b60 = arith.constant 60 : i64
    %b70 = arith.constant 70 : i64
    %b80 = arith.constant 80 : i64
    %b90 = arith.constant 90 : i64
    %b100 = arith.constant 100 : i64
    %a1 = func.call @sn_case(%c0, %p1, %c18, %c5, %x20, %c0, %c0, %eopnotsupp, %b10) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a2 = func.call @sn_case(%a1, %p2, %c18, %c6, %x29, %c0, %c1, %c1, %b20) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    // Exactly through ASCQ (14 bytes) is enough for the fixed format.
    %a3 = func.call @sn_case(%a2, %p3, %c14, %c3, %x11, %c0, %c0, %enodata, %b30) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a4 = func.call @sn_case(%a3, %p4, %c8, %c2, %c4, %c1, %c2, %c2, %b40) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a5 = func.call @sn_case(%a4, %p5, %c20, %c11, %x47, %c0, %c3, %c1, %b50) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a6 = func.call @sn_case(%a5, %p6, %c4, %c2, %x3a, %c0, %c2, %enomedium, %b60) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a7 = func.call @sn_case(%a6, %p7, %c8, %c7, %x27, %c0, %c2, %erofs, %b70) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a8 = func.call @sn_case(%a7, %p8, %c8, %c14, %x1d, %c0, %c2, %eilseq, %b80) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a9 = func.call @sn_case(%a8, %p9, %c8, %c4, %x44, %c0, %c2, %eio, %b90) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    %a10 = func.call @sn_case(%a9, %p10, %c8, %c1, %x17, %c1, %c2, %c0, %b100) : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    // Malformed: fixed format one byte short of ASCQ, descriptor format of
    // 3 bytes, a vendor-specific response code, no bytes at all.
    %isz = layout.size @scsi_sense_info
    %info = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %m1 = llvm.call @scsi_sense_parse(%p1, %c13, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %m2 = llvm.call @scsi_sense_parse(%p4, %c3, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %m3 = llvm.call @scsi_sense_parse(%p11, %c14, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %m4 = llvm.call @scsi_sense_parse(%p1, %c0, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k1 = arith.constant 111 : i64
    %k2 = arith.constant 112 : i64
    %k3 = arith.constant 113 : i64
    %k4 = arith.constant 114 : i64
    %r1 = func.call @t_expect_eq(%a10, %m1, %einval, %k1) : (i64, i64, i64, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %m2, %einval, %k2) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %m3, %einval, %k3) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @t_expect_eq(%r3, %m4, %einval, %k4) : (i64, i64, i64, i64) -> i64
    return %r4 : i64
  }

  // QEMU's sense for an unknown operation code (ILLEGAL REQUEST 20h/00h:
  // -EOPNOTSUPP) and for READ (16) past the last LBA (ILLEGAL REQUEST,
  // LOGICAL BLOCK ADDRESS OUT OF RANGE 21h/00h: -EINVAL), delivered to the
  // caller through scsi_exec_sense.
  func.func @test_scsi_sense_device() -> i64 attributes {test.cases = "scsi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c512 = arith.constant 512 : i64
    %c2048 = arith.constant 2048 : i64
    %x20 = arith.constant 32 : i64
    %x21 = arith.constant 33 : i64
    %einval = arith.constant -22 : i64
    %eopnotsupp = arith.constant -95 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %present = llvm.call @scsi_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %isz = layout.size @scsi_sense_info
      %info = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %cdb = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      %x = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %bad = arith.constant -1 : i8
      llvm.store %bad, %cdb : i8, !llvm.ptr
      %e1 = llvm.call @scsi_exec_sense(%c0, %cdb, %c6, %null, %c0, %c0, %info) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %k1 = layout.load %info, @scsi_sense_info::@key : !llvm.ptr -> i64
      %s1 = layout.load %info, @scsi_sense_info::@asc : !llvm.ptr -> i64
      %a1 = func.call @t_expect_eq(%c0, %e1, %eopnotsupp, %c1) : (i64, i64, i64, i64) -> i64
      %a2 = func.call @t_expect_eq(%a1, %k1, %c5, %c5) : (i64, i64, i64, i64) -> i64
      %c3 = arith.constant 3 : i64
      %a3 = func.call @t_expect_eq(%a2, %s1, %x20, %c3) : (i64, i64, i64, i64) -> i64
      %y = llvm.call @memset(%cdb, %z8, %c16) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %false = arith.constant false
      llvm.call @scsi_cdb_rw16(%cdb, %false, %c2048, %c1) : (!llvm.ptr, i1, i64, i64) -> ()
      %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %e2 = llvm.call @scsi_exec_sense(%c0, %cdb, %c16, %buf, %c512, %c1, %info) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %k2 = layout.load %info, @scsi_sense_info::@key : !llvm.ptr -> i64
      %s2 = layout.load %info, @scsi_sense_info::@asc : !llvm.ptr -> i64
      %c4 = arith.constant 4 : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %a4 = func.call @t_expect_eq(%a3, %e2, %einval, %c4) : (i64, i64, i64, i64) -> i64
      %a5 = func.call @t_expect_eq(%a4, %k2, %c5, %c7) : (i64, i64, i64, i64) -> i64
      %a6 = func.call @t_expect_eq(%a5, %s2, %x21, %c8) : (i64, i64, i64, i64) -> i64
      scf.yield %a6 : i64
    } else {
      %why = llvm.mlir.addressof @si_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // Every TMF subtype on LUN 0 (virtio 1.2 §5.6.6.2) with the response QEMU
  // gives: FUNCTION COMPLETE except CLEAR ACA, FUNCTION REJECTED (QEMU has
  // no ACA); QUERY TASK of an unknown tag and QUERY TASK SET of an idle LUN
  // are FUNCTION COMPLETE (no such task); ABORT TASK on absent LUN 5 is
  // INCORRECT LUN; a subtype above 7 is refused.  AN_QUERY / AN_SUBSCRIBE
  // answer OK.  The responses are printed ("vscsi tmf: ...", checked by the
  // case).  After the resets the next READ meets UNIT ATTENTION, which the
  // driver retries.
  func.func @test_scsi_tmf() -> i64 attributes {test.cases = "scsi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c512 = arith.constant 512 : i64
    %tag = arith.constant 30583 : i64
    %ev = arith.constant 126 : i64
    %einval = arith.constant -22 : i64
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %present = llvm.call @scsi_present() : () -> i1
    %capsz = layout.size @scsi_capacity_out
    %cap = llvm.call @alloc_zeroed(%capsz) : (i64) -> !llvm.ptr
    %rc = llvm.call @scsi_capacity(%c0, %cap) : (i64, !llvm.ptr) -> i64
    %hasdisk = arith.cmpi eq, %rc, %c0 : i64
    %run = arith.andi %present, %hasdisk : i1
    %r = scf.if %run -> (i64) {
      // The line is printed once every response is in.
      %c13n = arith.constant 13 : i64
      %vals = llvm.alloca %c13n x i64 : (i64) -> !llvm.ptr
      // Responses r0..r7; the expected values in want order.
      %acc = scf.for %k = %c0 to %c8 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %t = llvm.call @scsi_tmf(%c0, %k, %tag) : (i64, i64, i64) -> i64
        %slot = llvm.getelementptr %vals[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %t, %slot : i64, !llvm.ptr
        %aca = arith.cmpi eq, %k, %c2 : i64
        %want = arith.select %aca, %c11, %c0 : i64
        %code = arith.addi %k, %c1 : i64
        %a2 = func.call @t_expect_eq(%a, %t, %want, %code) : (i64, i64, i64, i64) -> i64
        scf.yield %a2 : i64
      }
      %t8 = llvm.call @scsi_tmf(%c0, %c8, %tag) : (i64, i64, i64) -> i64
      %c9 = arith.constant 9 : i64
      %a9 = func.call @t_expect_eq(%acc, %t8, %einval, %c9) : (i64, i64, i64, i64) -> i64
      %t9 = llvm.call @scsi_tmf(%c5, %c0, %tag) : (i64, i64, i64) -> i64
      %s8 = llvm.getelementptr %vals[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %t9, %s8 : i64, !llvm.ptr
      %c10 = arith.constant 10 : i64
      %a10 = func.call @t_expect_eq(%a9, %t9, %c12, %c10) : (i64, i64, i64, i64) -> i64
      %act = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %n1 = llvm.call @scsi_an(%c0, %c1, %ev, %act) : (i64, i64, i64, !llvm.ptr) -> i64
      %v1 = llvm.load %act : !llvm.ptr -> i64
      %n2 = llvm.call @scsi_an(%c0, %c2, %ev, %act) : (i64, i64, i64, !llvm.ptr) -> i64
      %v2 = llvm.load %act : !llvm.ptr -> i64
      %n3 = llvm.call @scsi_an(%c0, %c3, %ev, %act) : (i64, i64, i64, !llvm.ptr) -> i64
      %c9i = arith.constant 9 : i64
      %c10i = arith.constant 10 : i64
      %s9 = llvm.getelementptr %vals[%c9i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %n1, %s9 : i64, !llvm.ptr
      %s10 = llvm.getelementptr %vals[%c10i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v1, %s10 : i64, !llvm.ptr
      %s11 = llvm.getelementptr %vals[%c11] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %n2, %s11 : i64, !llvm.ptr
      %s12 = llvm.getelementptr %vals[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v2, %s12 : i64, !llvm.ptr
      %m = llvm.mlir.addressof @st_tmf : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.for %k = %c0 to %c13n step %c1 : i64 {
        %pv = llvm.getelementptr %vals[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %pv : !llvm.ptr -> i64
        llvm.call @putc(%sp) : (i8) -> ()
        llvm.call @putu64(%v) : (i64) -> ()
      }
      llvm.call @putc(%nl) : (i8) -> ()
      %a11 = func.call @t_expect_eq(%a10, %n1, %c0, %c11) : (i64, i64, i64, i64) -> i64
      %a12 = func.call @t_expect_eq(%a11, %n2, %c0, %c12) : (i64, i64, i64, i64) -> i64
      %c13 = arith.constant 13 : i64
      %a13 = func.call @t_expect_eq(%a12, %n3, %einval, %c13) : (i64, i64, i64, i64) -> i64
      // event_actual is a subset of what was asked.
      %out1 = arith.andi %v1, %ev : i64
      %out2 = arith.andi %v2, %ev : i64
      %sub1 = arith.cmpi eq, %out1, %v1 : i64
      %sub2 = arith.cmpi eq, %out2, %v2 : i64
      %sub = arith.andi %sub1, %sub2 : i1
      %c14 = arith.constant 14 : i64
      %a14 = func.call @t_expect(%a13, %sub, %c14) : (i64, i1, i64) -> i64
      %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %e = llvm.call @scsi_read(%c0, %c0, %buf, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %c15 = arith.constant 15 : i64
      %a15 = func.call @t_expect_eq(%a14, %e, %c0, %c15) : (i64, i64, i64, i64) -> i64
      scf.yield %a15 : i64
    } else {
      %wnone = llvm.mlir.addressof @si_none : !llvm.ptr
      %wdisk = llvm.mlir.addressof @skip_nodisk : !llvm.ptr
      %why = llvm.select %present, %wdisk, %wnone : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    llvm.call @free(%cap) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Command timeout handling: READ of LUN 1 (null-co, 4 s latency) is still
  // pending after the 2 s command timeout; QUERY TASK finds it (FUNCTION
  // SUCCEEDED), ABORT TASK recovers it (QEMU answers once the request has
  // finished) and the read fails with -ETIMEDOUT.  Then the ladder alone on
  // absent LUN 5 escalates past ABORT TASK and LOGICAL UNIT RESET (INCORRECT
  // LUN) to I_T NEXUS RESET, after which LUN 0 still reads.
  func.func @test_scsi_eh() -> i64 attributes {test.cases = "scsi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c512 = arith.constant 512 : i64
    %etimedout = arith.constant -110 : i64
    %present = llvm.call @scsi_present() : () -> i1
    %capsz = layout.size @scsi_capacity_out
    %cap = llvm.call @alloc_zeroed(%capsz) : (i64) -> !llvm.ptr
    %rc = llvm.call @scsi_capacity(%c1, %cap) : (i64, !llvm.ptr) -> i64
    %hasdisk = arith.cmpi eq, %rc, %c0 : i64
    %run = arith.andi %present, %hasdisk : i1
    %r = scf.if %run -> (i64) {
      %s0 = llvm.call @scsi_eh_stat(%c0) : (i64) -> i64
      %s1 = llvm.call @scsi_eh_stat(%c1) : (i64) -> i64
      %s2 = llvm.call @scsi_eh_stat(%c2) : (i64) -> i64
      %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %e = llvm.call @scsi_read(%c1, %c0, %buf, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
      %m = llvm.mlir.addressof @st_eh : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %ne = arith.subi %c0, %e : i64
      llvm.call @putu64(%ne) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
      %t0 = llvm.call @scsi_eh_stat(%c0) : (i64) -> i64
      %t1 = llvm.call @scsi_eh_stat(%c1) : (i64) -> i64
      %t2 = llvm.call @scsi_eh_stat(%c2) : (i64) -> i64
      %d0 = arith.subi %t0, %s0 : i64
      %d1 = arith.subi %t1, %s1 : i64
      %d2 = arith.subi %t2, %s2 : i64
      %a1 = func.call @t_expect_eq(%c0, %e, %etimedout, %c1) : (i64, i64, i64, i64) -> i64
      %a2 = func.call @t_expect_eq(%a1, %d0, %c1, %c2) : (i64, i64, i64, i64) -> i64
      %a3 = func.call @t_expect_eq(%a2, %d1, %c1, %c3) : (i64, i64, i64, i64) -> i64
      %c4 = arith.constant 4 : i64
      %a4 = func.call @t_expect_eq(%a3, %d2, %c1, %c4) : (i64, i64, i64, i64) -> i64
      %tag = arith.constant 9 : i64
      %lvl = llvm.call @scsi_eh(%c5, %tag) : (i64, i64) -> i64
      %a5 = func.call @t_expect_eq(%a4, %lvl, %c3, %c5) : (i64, i64, i64, i64) -> i64
      %e2 = llvm.call @scsi_read(%c0, %c0, %buf, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
      %c6 = arith.constant 6 : i64
      %a6 = func.call @t_expect_eq(%a5, %e2, %c0, %c6) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %a6 : i64
    } else {
      %wnone = llvm.mlir.addressof @si_none : !llvm.ptr
      %wdisk = llvm.mlir.addressof @skip_nodisk : !llvm.ptr
      %why = llvm.select %present, %wdisk, %wnone : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    llvm.call @free(%cap) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // One task of test_scsi_mq: four WRITE (16) / READ (16) round trips on
  // its own blocks 256 + 8 k .. 259 + 8 k, each block a pattern of k and
  // the round.  Returns the failed round trips.
  func.func private @si_mq_work(%arg: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %c256 = arith.constant 256 : i64
    %c512 = arith.constant 512 : i64
    %z32 = arith.constant 0 : i32
    %w = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %rd = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
    %k8 = arith.muli %k, %c8 : i64
    %lba0 = arith.addi %c256, %k8 : i64
    %ks = arith.muli %k, %c13 : i64
    %bad = scf.for %round = %c0 to %c4 step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %base = arith.addi %ks, %round : i64
      func.call @si_fill(%w, %base) : (!llvm.ptr, i64) -> ()
      func.call @si_clear(%rd) : (!llvm.ptr) -> ()
      %lba = arith.addi %lba0, %round : i64
      %e1 = llvm.call @scsi_write(%c0, %lba, %w, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @scsi_read(%c0, %lba, %rd, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
      %d = llvm.call @memcmp(%w, %rd, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %ok1 = arith.cmpi eq, %e1, %c0 : i64
      %ok2 = arith.cmpi eq, %e2, %c0 : i64
      %ok3 = arith.cmpi eq, %d, %z32 : i32
      %ok12 = arith.andi %ok1, %ok2 : i1
      %ok = arith.andi %ok12, %ok3 : i1
      %x = arith.select %ok, %c0, %c1 : i64
      %b1 = arith.addi %b, %x : i64
      scf.yield %b1 : i64
    }
    llvm.call @free(%rd) : (!llvm.ptr) -> ()
    llvm.call @free(%w) : (!llvm.ptr) -> ()
    return %bad : i64
  }

  // Commands from every CPU: each goes to its CPU's request queue, so with
  // several queues and CPUs more than one queue completes commands
  // (test/virtio/mq.mlir checks).
  func.func @test_scsi_mq() -> i64 attributes {test.cases = "scsi"} {
    %c0 = arith.constant 0 : i64
    %present = llvm.call @scsi_present() : () -> i1
    %capsz = layout.size @scsi_capacity_out
    %cap = llvm.call @alloc_zeroed(%capsz) : (i64) -> !llvm.ptr
    %rc = llvm.call @scsi_capacity(%c0, %cap) : (i64, !llvm.ptr) -> i64
    %hasdisk = arith.cmpi eq, %rc, %c0 : i64
    %run = arith.andi %present, %hasdisk : i1
    %r = scf.if %run -> (i64) {
      %name = llvm.mlir.addressof @si_name : !llvm.ptr
      %set = llvm.call @scsi_queues() : () -> !llvm.ptr
      %fn = work.fn_addr @si_mq_work
      %null = llvm.mlir.zero : !llvm.ptr
      %v = func.call @t_mq_run(%name, %set, %fn, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %wnone = llvm.mlir.addressof @si_none : !llvm.ptr
      %wdisk = llvm.mlir.addressof @skip_nodisk : !llvm.ptr
      %why = llvm.select %present, %wdisk, %wnone : i1, !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    llvm.call @free(%cap) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // After a device reset (the error handling's last level) the driver
  // hands its eight event buffers back to the device: before the fix the
  // reset's -ETIMEDOUT completions dropped them and no event arrived
  // again.  LUN 0 reads afterwards (the reset's UNIT ATTENTION retried).
  func.func @test_scsi_event_reset() -> i64 attributes {test.cases = "scsi"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c512 = arith.constant 512 : i64
    %ms = arith.constant 1000000 : i64
    %limit = arith.constant 2000000000 : i64
    %present = llvm.call @scsi_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %p0 = llvm.call @scsi_events_posted() : () -> i64
      %a1 = func.call @t_expect_eq(%c0, %p0, %c8, %c1) : (i64, i64, i64, i64) -> i64
      %rc = llvm.call @scsi_reset() : () -> i64
      %a2 = func.call @t_expect_eq(%a1, %rc, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %end = arith.addi %t0, %limit : i64
      %p1 = scf.while : () -> i64 {
        %p = llvm.call @scsi_events_posted() : () -> i64
        %now = llvm.call @monotonic_ns() : () -> i64
        %short = arith.cmpi ne, %p, %c8 : i64
        %time = arith.cmpi slt, %now, %end : i64
        %more = arith.andi %short, %time : i1
        scf.condition(%more) %p : i64
      } do {
      ^bb0(%p: i64):
        %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
        scf.yield
      }
      %a3 = func.call @t_expect_eq(%a2, %p1, %c8, %c3) : (i64, i64, i64, i64) -> i64
      %buf = llvm.call @alloc_zeroed(%c512) : (i64) -> !llvm.ptr
      %e = llvm.call @scsi_read(%c0, %c0, %buf, %c1) : (i64, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %a4 = func.call @t_expect_eq(%a3, %e, %c0, %c4) : (i64, i64, i64, i64) -> i64
      scf.yield %a4 : i64
    } else {
      %why = llvm.mlir.addressof @si_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
