// test_report_retire (case memio): free page reporting against a hot
// block taken back meanwhile.  A plugged virtio-mem block (one free 2 MiB
// block) is isolated for reporting (phys_report_take, `all`), then
// retired (phys_retire: it holds the reported block, which looks
// allocated, so it stays retired), then the reported blocks come back
// marked REPORTED (phys_report_put).  The retired block's must stay off
// the free lists: the next phys_retire offlines the block (every page
// free) and the free-list audit (phys_check) finds nothing listed in it.
// phys_report_put used to push it onto the hot list, where it stayed
// after the block went offline (its descriptors freed): memory of a
// removed block handed out again.  The block then goes back online and
// is unplugged.  Codes: 1 plug, 2 the block not among the reported ones
// (another CPU allocated from it: skipped), 4 first retire, 8 second
// retire, 16 audit, 32 online again, 64 unplug.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @vmem_present() -> i1
  llvm.func @vmem_config(i64) -> i64
  llvm.func @vmem_plug(i64, i64) -> i64
  llvm.func @vmem_unplug(i64, i64) -> i64
  llvm.func @phys_report_take(!llvm.ptr, i64, i1) -> i64
  llvm.func @phys_report_put(!llvm.ptr, i64, i1)
  llvm.func @phys_retire(i64) -> i64
  llvm.func @phys_online(i64) -> i64
  llvm.func @phys_check(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.mlir.global internal constant @skip_none("report retire: no virtio-mem device\00")
  llvm.mlir.global internal constant @skip_taken("report retire: the plugged block is in use\00")

  func.func @test_report_retire() -> i64 attributes {test.cases = "memio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %two_m = arith.constant 2097152 : i64
    %max = arith.constant 1024 : i64
    %neg = arith.constant -1 : i64
    %true = arith.constant true
    %present = llvm.call @vmem_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %addr = llvm.call @vmem_config(%c2) : (i64) -> i64
      %esz = layout.size @sg
      %bytes = arith.muli %max, %esz : i64
      %sg = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %e1 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %plugged = arith.cmpi eq, %e1, %c0 : i64
      %f1 = func.call @t_expect(%c0, %plugged, %c1) : (i64, i1, i64) -> i64
      %n = llvm.call @phys_report_take(%sg, %max, %true) : (!llvm.ptr, i64, i1) -> i64
      %at = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
        %o = arith.muli %i, %esz : i64
        %e = llvm.getelementptr %sg[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a = layout.load %e, @sg::@addr : !llvm.ptr -> i64
        %l = layout.load %e, @sg::@len : !llvm.ptr -> i64
        %sa = arith.cmpi eq, %a, %addr : i64
        %sl = arith.cmpi eq, %l, %two_m : i64
        %hit = arith.andi %sa, %sl : i1
        %v = arith.select %hit, %i, %acc : i64
        scf.yield %v : i64
      }
      %found = arith.cmpi sge, %at, %c0 : i64
      %res = scf.if %found -> (i64) {
        %rt1 = llvm.call @phys_retire(%addr) : (i64) -> i64
        %retired = arith.cmpi eq, %rt1, %c1 : i64
        %f2 = func.call @t_expect(%f1, %retired, %c4) : (i64, i1, i64) -> i64
        llvm.call @phys_report_put(%sg, %n, %true) : (!llvm.ptr, i64, i1) -> ()
        %rt2 = llvm.call @phys_retire(%addr) : (i64) -> i64
        %offline = arith.cmpi eq, %rt2, %c0 : i64
        %f3 = func.call @t_expect(%f2, %offline, %c8) : (i64, i1, i64) -> i64
        %bp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %pp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %bad = llvm.call @phys_check(%bp, %pp) : (!llvm.ptr, !llvm.ptr) -> i64
        %clean = arith.cmpi eq, %bad, %c0 : i64
        %f4 = func.call @t_expect(%f3, %clean, %c16) : (i64, i1, i64) -> i64
        // Back to the driver's state (online, then unplugged) only from a
        // consistent allocator: onlining a block still listed would list
        // its pages twice.
        %restore = arith.andi %clean, %offline : i1
        %f6 = scf.if %restore -> (i64) {
          %on = llvm.call @phys_online(%addr) : (i64) -> i64
          %onok = arith.cmpi eq, %on, %c0 : i64
          %f5 = func.call @t_expect(%f4, %onok, %c32) : (i64, i1, i64) -> i64
          %un = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
          %unok = arith.cmpi eq, %un, %c0 : i64
          %f = func.call @t_expect(%f5, %unok, %c64) : (i64, i1, i64) -> i64
          scf.yield %f : i64
        } else {
          scf.yield %f4 : i64
        }
        scf.yield %f6 : i64
      } else {
        %false = arith.constant false
        llvm.call @phys_report_put(%sg, %n, %false) : (!llvm.ptr, i64, i1) -> ()
        %un = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
        %m = llvm.mlir.addressof @skip_taken : !llvm.ptr
        %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
        scf.yield %s : i64
      }
      llvm.call @free(%sg) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    } else {
      %m = llvm.mlir.addressof @skip_none : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }
}
