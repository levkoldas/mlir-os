// Sequential-read detection for block read-ahead (spec §15.3): the window
// grows while reads continue where the previous one ended and stops on a
// random access or under memory pressure.
//
// A read that starts at the previous read's end extends the stream; its
// window starts at twice the read's length (at least 8 sectors) and doubles
// with each further sequential read, up to the configured maximum, which
// the joint resource controller halves while memory is tight or the CPUs
// are overloaded (core/resctl.mlir resctl_ra_shift: prefetched data would
// wait in memory).  Any
// other read resets the stream and the window to 0.  Memory pressure (fewer
// than RA_MIN_FREE_PAGES free physical pages) also yields 0 without
// forgetting the stream.  The caller serialises the calls on one @ra (io/blk.mlir: the
// stream slot's lock).
//
//   ra_init(ra, max_sectors)
//   ra_note(ra, sector, nsectors) -> window   sectors to prefetch after
//                                             this read (0: none)
//   ra_reset(ra)                              forget the stream
//
// Object @ra (one per read-ahead stream slot of a blk device):
// guest/layout/blk.mlir.
module {
  llvm.func @phys_free_pages() -> i64
  llvm.func @resctl_ra_shift() -> i64


  func.func @ra_init(%ra: !llvm.ptr, %max: i64) {
    func.call @ra_reset(%ra) : (!llvm.ptr) -> ()
    layout.store %max, %ra, @ra::@max : i64, !llvm.ptr
    return
  }

  func.func @ra_reset(%ra: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    layout.store %m1, %ra, @ra::@last_end : i64, !llvm.ptr
    layout.store %c0, %ra, @ra::@run : i64, !llvm.ptr
    layout.store %c0, %ra, @ra::@window : i64, !llvm.ptr
    return
  }

  func.func @ra_note(%ra: !llvm.ptr, %sector: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    // RA_MIN_FREE_PAGES: 16 MiB of 4 KiB pages.
    %minfree = arith.constant 4096 : i64
    %last = layout.load %ra, @ra::@last_end : !llvm.ptr -> i64
    %seq = arith.cmpi eq, %sector, %last : i64
    %run0 = layout.load %ra, @ra::@run : !llvm.ptr -> i64
    %run1 = arith.addi %run0, %c1 : i64
    %run = arith.select %seq, %run1, %c0 : i64
    %w0 = layout.load %ra, @ra::@window : !llvm.ptr -> i64
    %max0 = layout.load %ra, @ra::@max : !llvm.ptr -> i64
    // The joint resource controller's prefetch-distance limit.
    %rsh = llvm.call @resctl_ra_shift() : () -> i64
    %max = arith.shrui %max0, %rsh : i64
    %n2 = arith.muli %n, %c2 : i64
    %start = arith.maxui %n2, %c8 : i64
    %fresh = arith.cmpi eq, %w0, %c0 : i64
    %dbl = arith.muli %w0, %c2 : i64
    %grown = arith.select %fresh, %start, %dbl : i64
    %capped = arith.minui %grown, %max : i64
    %streaming = arith.cmpi uge, %run, %c1 : i64
    %w = arith.select %streaming, %capped, %c0 : i64
    %end = arith.addi %sector, %n : i64
    layout.store %end, %ra, @ra::@last_end : i64, !llvm.ptr
    layout.store %run, %ra, @ra::@run : i64, !llvm.ptr
    layout.store %w, %ra, @ra::@window : i64, !llvm.ptr
    %want = arith.cmpi ne, %w, %c0 : i64
    %r = scf.if %want -> (i64) {
      %free = llvm.call @phys_free_pages() : () -> i64
      %tight = arith.cmpi ult, %free, %minfree : i64
      %v = arith.select %tight, %c0, %w : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
