// virtio-console driver (guest/io/cons.mlir) and the shell's `cons`
// command (apps/cmd_io.mlir) against the verify `devices` case:
// virtconsole "org.ring0.port0" writes to a host file, virtserialport
// "org.ring0.data" is a socket served by tools/vserial_echo.py, which
// sends "RING0 HOST INPUT\n" and stores what the guest sends back.  The
// case's check compares both host files.  Without a console device the
// tests skip with "cons: no device".  test_cons_data_port runs only in
// the cases whose device list has the data port (device_list in
// tools/lib.sh, and cons-emerg's first boot): a port is announced
// asynchronously, so its absence shows only as the 10 s wait expiring.
//
// Emergency output (VIRTIO_CONSOLE_F_EMERG_WRITE) against the verify
// `cons-emerg` case, whose console port writes to a host file:
// test_cons_emerg_write sends a marker line through cons_emerg_write (the
// check finds it in the file); test_cons_emerg_panic (case name
// cons-emerg-panic, the case's second boot) panics, and the check finds
// the panic report, written by serial_panic_write, in that boot's file.
module {
  llvm.func @cons_ports() -> i64
  llvm.func @cons_port_wait(!llvm.ptr, i64, i64) -> i64
  llvm.func @cons_port_flags(i64) -> i64
  llvm.func @cons_console() -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @cons_emerg_write(!llvm.ptr, i64) -> i64
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.mlir.global internal constant @emerg_line("RING0 EMERG WRITE ok\0A\00")
  llvm.mlir.global internal constant @emerg_panic("cons-emerg: panic path test\00")
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.mlir.global internal constant @msg_none("cons: no device\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @name_con("org.ring0.port0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @name_data("org.ring0.data") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @l_conwrite("cons write console RING0 virtio-console ok\00")
  // "X" is replaced by the port id (a single digit: at most 8 ports).
  llvm.mlir.global internal constant @o_wrote24("port X: wrote 24 bytes\0A\00")
  llvm.mlir.global internal constant @l_read("cons read org.ring0.data 10000\00")
  llvm.mlir.global internal constant @o_read("RING0 HOST INPUT\0A\00")
  llvm.mlir.global internal constant @l_echo("cons write org.ring0.data ECHO RING0 HOST INPUT\00")
  llvm.mlir.global internal constant @o_wrote22("port X: wrote 22 bytes\0A\00")
  llvm.mlir.global internal constant @l_list("cons | grep org.ring0.data\00")
  llvm.mlir.global internal constant @o_list("X org.ring0.data host-open guest-open\0A\00")

  func.func private @absent() -> i1 {
    %enodev = arith.constant -19 : i64
    %n = llvm.call @cons_ports() : () -> i64
    %a = arith.cmpi eq, %n, %enodev : i64
    return %a : i1
  }

  // Copy of the NUL-terminated template t (below 64 bytes) in dst with
  // byte `at` set to the digit of id.
  func.func private @with_id(%dst: !llvm.ptr, %t: !llvm.ptr, %at: i64, %id: i64) {
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %n = llvm.call @strlen(%t) : (!llvm.ptr) -> i64
    %n1 = arith.addi %n, %c1 : i64
    "llvm.intr.memcpy"(%dst, %t, %n1) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d = arith.addi %id, %c48 : i64
    %d8 = arith.trunci %d : i64 to i8
    %p = llvm.getelementptr %dst[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %d8, %p : i8, !llvm.ptr
    return
  }

  // The console port is announced by name, flagged CONSOLE and is the
  // port cons_console picks; `cons write console ...` sends the 24-byte
  // line (checked on the host).
  func.func @test_cons_console_port() -> i64 attributes {test.cases = "cons-emerg,cons-emerg-panic,devices,iommu,iommu-fs,viommu"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %ms = arith.constant 10000 : i64
    %a = func.call @absent() : () -> i1
    %r = scf.if %a -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %nm = llvm.mlir.addressof @name_con : !llvm.ptr
      %id = llvm.call @cons_port_wait(%nm, %c15, %ms) : (!llvm.ptr, i64, i64) -> i64
      %found = arith.cmpi sge, %id, %c0 : i64
      %rr = scf.if %found -> (i64) {
        %f = llvm.call @cons_port_flags(%id) : (i64) -> i64
        %cb = arith.andi %f, %c2 : i64
        %iscon = arith.cmpi ne, %cb, %c0 : i64
        %con = llvm.call @cons_console() : () -> i64
        %same = arith.cmpi eq, %con, %id : i64
        %want = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
        %tw = llvm.mlir.addressof @o_wrote24 : !llvm.ptr
        func.call @with_id(%want, %tw, %c5, %id) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %lw = llvm.mlir.addressof @l_conwrite : !llvm.ptr
        %wok = func.call @t_sh_expect(%lw, %c0, %want) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %k1 = arith.andi %iscon, %same : i1
        %ok = arith.andi %k1, %wok : i1
        %e2 = arith.constant 2 : i64
        %v = arith.select %ok, %c0, %e2 : i64
        scf.yield %v : i64
      } else {
        scf.yield %id : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // The data port through the shell: `cons read` opens the guest side and
  // prints the host's line, `cons write` sends "ECHO " + line back, and
  // the listing shows the port open on both sides.
  func.func @test_cons_data_port() -> i64 attributes {test.cases = "devices,iommu,iommu-fs,viommu,cons-emerg"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c14 = arith.constant 14 : i64
    %ms = arith.constant 10000 : i64
    %a = func.call @absent() : () -> i1
    %r = scf.if %a -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %nm = llvm.mlir.addressof @name_data : !llvm.ptr
      %id = llvm.call @cons_port_wait(%nm, %c14, %ms) : (!llvm.ptr, i64, i64) -> i64
      %found = arith.cmpi sge, %id, %c0 : i64
      %rr = scf.if %found -> (i64) {
        %lr = llvm.mlir.addressof @l_read : !llvm.ptr
        %or = llvm.mlir.addressof @o_read : !llvm.ptr
        %k1 = func.call @t_sh_expect(%lr, %c0, %or) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %want = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
        %tw = llvm.mlir.addressof @o_wrote22 : !llvm.ptr
        func.call @with_id(%want, %tw, %c5, %id) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %le = llvm.mlir.addressof @l_echo : !llvm.ptr
        %k2 = func.call @t_sh_expect(%le, %c0, %want) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %wl = llvm.alloca %c1 x !llvm.array<64 x i8> : (i64) -> !llvm.ptr
        %tl = llvm.mlir.addressof @o_list : !llvm.ptr
        func.call @with_id(%wl, %tl, %c0, %id) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
        %ll = llvm.mlir.addressof @l_list : !llvm.ptr
        %k3 = func.call @t_sh_expect(%ll, %c0, %wl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        %k12 = arith.andi %k1, %k2 : i1
        %ok = arith.andi %k12, %k3 : i1
        %e3 = arith.constant 3 : i64
        %v = arith.select %ok, %c0, %e3 : i64
        scf.yield %v : i64
      } else {
        scf.yield %id : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // The marker line leaves through emerg_wr: its full length comes back
  // (-EOPNOTSUPP when EMERG_WRITE was not negotiated).
  func.func @test_cons_emerg_write() -> i64 attributes {test.cases = "cons-emerg"} {
    %a = func.call @absent() : () -> i1
    %r = scf.if %a -> (i64) {
      %why = llvm.mlir.addressof @msg_none : !llvm.ptr
      %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %c0 = arith.constant 0 : i64
      %e1 = arith.constant 1 : i64
      %line = llvm.mlir.addressof @emerg_line : !llvm.ptr
      %n = llvm.call @strlen(%line) : (!llvm.ptr) -> i64
      %w = llvm.call @cons_emerg_write(%line, %n) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %w, %n : i64
      %v = arith.select %ok, %c0, %w : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // A real panic: r0_panic reports through serial_panic_write, which also
  // writes the report to emerg_wr.  Never returns.
  func.func @test_cons_emerg_panic() -> i64 attributes {test.cases = "cons-emerg-panic"} {
    %m = llvm.mlir.addressof @emerg_panic : !llvm.ptr
    %code = arith.constant 42 : i64
    llvm.call @r0_panic(%m, %code) : (!llvm.ptr, i64) -> ()
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }
}
