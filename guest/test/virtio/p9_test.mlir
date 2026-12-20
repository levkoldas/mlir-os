// virtio/p9.mlir against the export of tools/verify.sh case p9 (mount tag
// "r0"; the host directory holds data.bin, 20000 bytes of
// (13 * i + 7) & 0xff, and big.bin, BIG bytes of the same pattern).  Skips without touching anything when no export
// tagged "r0" is mounted.
module {
  llvm.mlir.global internal constant @tag_r0("r0\00")
  llvm.mlir.global internal constant @path_data("/data.bin\00")
  llvm.mlir.global internal constant @path_big("/big.bin\00")
  llvm.mlir.global internal constant @s_grain("p9 grain \00")
  llvm.mlir.global internal constant @s_ser(" serial MB/s \00")
  llvm.mlir.global internal constant @s_par(" parallel MB/s \00")
  llvm.mlir.global internal constant @s_whole("p9_read whole MB/s \00")
  llvm.func @monotonic_ns() -> i64
  llvm.mlir.global internal constant @path_missing("nope/data.bin\00")
  llvm.mlir.global internal constant @msg_fail("p9 test: failed step \00")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.mlir.global internal constant @skip_none("p9: no export tagged r0\00")
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @p9_present() -> i1
  llvm.func @p9_tag() -> !llvm.ptr
  llvm.func @p9_msize() -> i64
  llvm.func @p9_walk(!llvm.ptr) -> i64
  llvm.func @p9_open(i64, i64) -> i64
  llvm.func @p9_size(i64) -> i64
  llvm.func @p9_read(i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @p9_clunk(i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64

  func.func private @pattern_ok(%buf: !llvm.ptr, %n: i64, %off: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c13 = arith.constant 13 : i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %x = arith.addi %i, %off : i64
      %m = arith.muli %x, %c13 : i64
      %v = arith.addi %m, %c7 : i64
      %w = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %g = llvm.load %p : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %g, %w : i8
      %e = arith.extui %ne : i1 to i64
      %b1 = arith.addi %b, %e : i64
      scf.yield %b1 : i64
    }
    %ok = arith.cmpi eq, %bad, %c0 : i64
    return %ok : i1
  }

  // Version/attach happened at probe; walk, getattr size, whole-file read
  // across several Tread messages, offset read, missing path, clunk.
  func.func @test_p9_read_host_file() -> i64 attributes {test.cases = "p9"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c3s = arith.constant 3 : i64
    %size = arith.constant 20000 : i64
    %cap = arith.constant 32768 : i64
    %enoent = arith.constant -2 : i64
    %z32 = arith.constant 0 : i32
    %present = llvm.call @p9_present() : () -> i1
    %tag = llvm.call @p9_tag() : () -> !llvm.ptr
    %want = llvm.mlir.addressof @tag_r0 : !llvm.ptr
    %d = llvm.call @memcmp(%tag, %want, %c3s) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %istag = arith.cmpi eq, %d, %z32 : i32
    %run = arith.andi %present, %istag : i1
    %r = scf.if %run -> (i64) {
      %ms = llvm.call @p9_msize() : () -> i64
      %c8k = arith.constant 8192 : i64
      %k1 = arith.cmpi ugt, %ms, %c8k : i64
      %f1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
      %path = llvm.mlir.addressof @path_data : !llvm.ptr
      %buf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
      %fid = llvm.call @p9_walk(%path) : (!llvm.ptr) -> i64
      %k3 = arith.cmpi sgt, %fid, %c0 : i64
      %sz = llvm.call @p9_size(%fid) : (i64) -> i64
      %k4 = arith.cmpi eq, %sz, %size : i64
      %io = llvm.call @p9_open(%fid, %c0) : (i64, i64) -> i64
      %n = llvm.call @p9_read(%fid, %c0, %buf, %cap) : (i64, i64, !llvm.ptr, i64) -> i64
      %k2a = arith.cmpi eq, %n, %size : i64
      %k2b = func.call @pattern_ok(%buf, %size, %c0) : (!llvm.ptr, i64, i64) -> i1
      %k2 = arith.andi %k2a, %k2b : i1
      %f2 = func.call @t_expect(%f1, %k2, %c2) : (i64, i1, i64) -> i64
      %f3 = func.call @t_expect(%f2, %k3, %c3) : (i64, i1, i64) -> i64
      %f4 = func.call @t_expect(%f3, %k4, %c4) : (i64, i1, i64) -> i64
      %off = arith.constant 19990 : i64
      %small = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
      %c100 = arith.constant 100 : i64
      %got = llvm.call @p9_read(%fid, %off, %small, %c100) : (i64, i64, !llvm.ptr, i64) -> i64
      %c10 = arith.constant 10 : i64
      %k5a = arith.cmpi sge, %io, %c0 : i64
      %k5b = arith.cmpi eq, %got, %c10 : i64
      %k5c = func.call @pattern_ok(%small, %c10, %off) : (!llvm.ptr, i64, i64) -> i1
      %k5d = arith.andi %k5a, %k5b : i1
      %k5 = arith.andi %k5d, %k5c : i1
      %f5 = func.call @t_expect(%f4, %k5, %c5) : (i64, i1, i64) -> i64
      %cl = llvm.call @p9_clunk(%fid) : (i64) -> i64
      %missing = llvm.mlir.addressof @path_missing : !llvm.ptr
      %m = llvm.call @p9_walk(%missing) : (!llvm.ptr) -> i64
      %k6a = arith.cmpi eq, %cl, %c0 : i64
      %k6b = arith.cmpi eq, %m, %enoent : i64
      %k6 = arith.andi %k6a, %k6b : i1
      %f6 = func.call @t_expect(%f5, %k6, %c6) : (i64, i1, i64) -> i64
      llvm.call @free(%small) : (!llvm.ptr) -> ()
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %failed = arith.cmpi ne, %f6, %c0 : i64
      scf.if %failed {
        %mf = llvm.mlir.addressof @msg_fail : !llvm.ptr
        llvm.call @puts(%mf) : (!llvm.ptr) -> ()
        llvm.call @putu64(%f6) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      %v = arith.select %failed, %c1, %c0 : i64
      scf.yield %v : i64
    } else {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }

  // Tread sizes measured: msize 8192's payload, 32 KiB, 128 KiB, msize
  // 512 KiB's payload.
  llvm.mlir.global internal constant @grains(dense<[8181, 32768, 131072, 524277]> : tensor<4xi64>) : !llvm.array<4 x i64>

  // Reads size bytes of fid into buf as Treads of g bytes (p9_read calls
  // of at most g bytes, each one request): one after another, or all at
  // once as blocking work.parallel_for iterations (p9_read's own split).
  // The bytes read, or -1 when a chunk failed or came back short.
  func.func private @read_split(%fid: i64, %buf: !llvm.ptr, %size: i64, %g: i64, %par: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %gm1 = arith.subi %g, %c1 : i64
    %l1 = arith.addi %size, %gm1 : i64
    %k = arith.divui %l1, %g : i64
    %bytes = arith.muli %k, %c8 : i64
    %res = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    scf.if %par {
      work.parallel_for %c0 to %k grain %c1 blocking {
      ^bb0(%i: i64):
        func.call @read_one(%fid, %buf, %size, %g, %res, %i) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
        work.parallel_yield
      }
    } else {
      scf.for %i = %c0 to %k step %c1 : i64 {
        func.call @read_one(%fid, %buf, %size, %g, %res, %i) : (i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
      }
    }
    %sum = scf.for %i = %c0 to %k step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %r = llvm.load %p : !llvm.ptr -> i64
      %at = arith.muli %i, %g : i64
      %rest = arith.subi %size, %at : i64
      %n = arith.minui %rest, %g : i64
      %full = arith.cmpi eq, %r, %n : i64
      %neg = arith.cmpi slt, %s, %c0 : i64
      %s1 = arith.addi %s, %r : i64
      %s2 = arith.select %full, %s1, %m1 : i64
      %s3 = arith.select %neg, %s, %s2 : i64
      scf.yield %s3 : i64
    }
    llvm.call @free(%res) : (!llvm.ptr) -> ()
    return %sum : i64
  }
  func.func private @read_one(%fid: i64, %buf: !llvm.ptr, %size: i64, %g: i64, %res: !llvm.ptr, %i: i64) {
    %at = arith.muli %i, %g : i64
    %rest = arith.subi %size, %at : i64
    %n = arith.minui %rest, %g : i64
    %dst = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %r = llvm.call @p9_read(%fid, %at, %dst, %n) : (i64, i64, !llvm.ptr, i64) -> i64
    %p = llvm.getelementptr %res[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %r, %p : i64, !llvm.ptr
    return
  }
  // Best of three: MB/s of reading size bytes at grain g (0: one
  // p9_read of the whole file), or 0 when a read failed.
  func.func private @rate(%fid: i64, %buf: !llvm.ptr, %size: i64, %g: i64, %par: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c1000 = arith.constant 1000 : i64
    %max = arith.constant 9223372036854775807 : i64
    %whole = arith.cmpi eq, %g, %c0 : i64
    %best:2 = scf.for %j = %c0 to %c3 step %c1 iter_args(%b = %max, %ok = %c1) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %n = scf.if %whole -> (i64) {
        %x = llvm.call @p9_read(%fid, %c0, %buf, %size) : (i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = func.call @read_split(%fid, %buf, %size, %g, %par) : (i64, !llvm.ptr, i64, i64, i1) -> i64
        scf.yield %x : i64
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %b1 = arith.minui %b, %dt : i64
      %good = arith.cmpi eq, %n, %size : i64
      %ok1 = arith.select %good, %ok, %c0 : i64
      scf.yield %b1, %ok1 : i64, i64
    }
    %kb = arith.muli %size, %c1000 : i64
    %mbs = arith.divui %kb, %best#0 : i64
    %bad = arith.cmpi eq, %best#1, %c0 : i64
    %v = arith.select %bad, %c0, %mbs : i64
    return %v : i64
  }

  // big.bin read whole through p9_read's split (several Treads
  // outstanding at once) and checked byte for byte; then the rate of
  // reading it at each Tread size of @grains, serially and with every
  // chunk outstanding at once, best of three each, printed as
  // "p9 grain G serial MB/s S parallel MB/s P", and of p9_read itself as
  // "p9_read whole MB/s W" (the grain measurement in virtio/p9.mlir).
  func.func @test_p9_read_big() -> i64 attributes {test.cases = "p9"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %true = arith.constant true
    %false = arith.constant false
    %nl = arith.constant 10 : i8
    %present = llvm.call @p9_present() : () -> i1
    %r = scf.if %present -> (i64) {
      %path = llvm.mlir.addressof @path_big : !llvm.ptr
      %fid = llvm.call @p9_walk(%path) : (!llvm.ptr) -> i64
      %size = llvm.call @p9_size(%fid) : (i64) -> i64
      %io = llvm.call @p9_open(%fid, %c0) : (i64, i64) -> i64
      %c1m = arith.constant 1048576 : i64
      %big = arith.cmpi sgt, %size, %c1m : i64
      %opened = arith.cmpi sge, %io, %c0 : i64
      %k1 = arith.andi %big, %opened : i1
      %f1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
      %go = arith.cmpi eq, %f1, %c0 : i64
      %f = scf.if %go -> (i64) {
        %buf = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
        %n = llvm.call @p9_read(%fid, %c0, %buf, %size) : (i64, i64, !llvm.ptr, i64) -> i64
        %k2a = arith.cmpi eq, %n, %size : i64
        %k2b = func.call @pattern_ok(%buf, %size, %c0) : (!llvm.ptr, i64, i64) -> i1
        %k2 = arith.andi %k2a, %k2b : i1
        %f2 = func.call @t_expect(%c0, %k2, %c2) : (i64, i1, i64) -> i64
        %grains = llvm.mlir.addressof @grains : !llvm.ptr
        %f3 = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %f2) -> (i64) : i64 {
          %gp = llvm.getelementptr %grains[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %g = llvm.load %gp : !llvm.ptr -> i64
          %s = func.call @rate(%fid, %buf, %size, %g, %false) : (i64, !llvm.ptr, i64, i64, i1) -> i64
          %p = func.call @rate(%fid, %buf, %size, %g, %true) : (i64, !llvm.ptr, i64, i64, i1) -> i64
          %m0 = llvm.mlir.addressof @s_grain : !llvm.ptr
          llvm.call @puts(%m0) : (!llvm.ptr) -> ()
          llvm.call @putu64(%g) : (i64) -> ()
          %m1 = llvm.mlir.addressof @s_ser : !llvm.ptr
          llvm.call @puts(%m1) : (!llvm.ptr) -> ()
          llvm.call @putu64(%s) : (i64) -> ()
          %m2 = llvm.mlir.addressof @s_par : !llvm.ptr
          llvm.call @puts(%m2) : (!llvm.ptr) -> ()
          llvm.call @putu64(%p) : (i64) -> ()
          llvm.call @putc(%nl) : (i8) -> ()
          %sp = arith.muli %s, %p : i64
          %k = arith.cmpi ne, %sp, %c0 : i64
          %a1 = func.call @t_expect(%acc, %k, %c3) : (i64, i1, i64) -> i64
          scf.yield %a1 : i64
        }
        %w = func.call @rate(%fid, %buf, %size, %c0, %true) : (i64, !llvm.ptr, i64, i64, i1) -> i64
        %m3 = llvm.mlir.addressof @s_whole : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        llvm.call @putu64(%w) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
        %kw = arith.cmpi ne, %w, %c0 : i64
        %f4 = func.call @t_expect(%f3, %kw, %c4) : (i64, i1, i64) -> i64
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %f4 : i64
      } else {
        scf.yield %f1 : i64
      }
      %cl = llvm.call @p9_clunk(%fid) : (i64) -> i64
      %failed = arith.cmpi ne, %f, %c0 : i64
      scf.if %failed {
        %mf = llvm.mlir.addressof @msg_fail : !llvm.ptr
        llvm.call @puts(%mf) : (!llvm.ptr) -> ()
        llvm.call @putu64(%f) : (i64) -> ()
        llvm.call @putc(%nl) : (i8) -> ()
      }
      %v = arith.select %failed, %c1, %c0 : i64
      scf.yield %v : i64
    } else {
      %why = llvm.mlir.addressof @skip_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    }
    return %r : i64
  }
}
