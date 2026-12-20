// Meshing pool (guest/mm/mesh.mlir).
//
// test_mesh_compact: 512 64-byte objects (eight frames' worth), each tagged
// with its index; all but every 16th are freed, leaving sparse frames with
// random occupancy.  mesh_compact meshes at least one pair (the class's
// frames go down by its pairs, at most the pairs of all classes, and the
// meshes counter up by those), every kept object still holds its tag at
// its old address, stays writable, and freeing them all returns the
// class's frames.  The 64-byte class has no other user (the store's
// B+tree handles, which its maintenance task allocates and frees at any
// time, are 48 bytes), so its frame count (mesh_stat(6 + 3)) moves only
// with this test.  The body runs pinned to CPU 0, so the frame the CPU has
// attached is detached by the free that empties it.  free() reaches
// mesh_free for pool addresses.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @mesh_alloc(i64) -> !llvm.ptr
  llvm.func @mesh_compact() -> i64
  llvm.func @mesh_stat(i64) -> i64
  llvm.func @free(!llvm.ptr)

  func.func @test_mesh_compact() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @mesh_compact_body(%z) io on %c0
    %r = work.join %t
    return %r : i64
  }

  func.func private @mesh_compact_body(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c15 = arith.constant 15 : i64
    %c64 = arith.constant 64 : i64
    %n = arith.constant 512 : i64
    // mesh_stat key of the 64-byte class's frames (6 + class 3).
    %kfr = arith.constant 9 : i64
    %salt = arith.constant 6148914691236517205 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %frames_start = llvm.call @mesh_stat(%kfr) : (i64) -> i64
    %objs = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %allok = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c1) -> (i64) : i64 {
      %o = llvm.call @mesh_alloc(%c64) : (i64) -> !llvm.ptr
      %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %o, %sp : !llvm.ptr, !llvm.ptr
      %ok = llvm.icmp "ne" %o, %z : !llvm.ptr
      %v = scf.if %ok -> (i64) {
        %tag = arith.xori %i, %salt : i64
        llvm.store %tag, %o : i64, !llvm.ptr
        %w5 = arith.constant 56 : i64
        %last = llvm.getelementptr %o[%w5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %tag, %last : i64, !llvm.ptr
        scf.yield %acc : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    }
    %got = arith.cmpi eq, %allok, %c1 : i64
    %e1 = llvm.call @t_expect(%c0, %got, %c1) : (i64, i1, i64) -> i64
    // Keep every 16th object.
    scf.for %i = %c0 to %n step %c1 : i64 {
      %m = arith.andi %i, %c15 : i64
      %drop = arith.cmpi ne, %m, %c0 : i64
      scf.if %drop {
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %o = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        llvm.call @free(%o) : (!llvm.ptr) -> ()
      }
    }
    %frames0 = llvm.call @mesh_stat(%kfr) : (i64) -> i64
    %meshes0 = llvm.call @mesh_stat(%c3) : (i64) -> i64
    %k = llvm.call @mesh_compact() : () -> i64
    %frames1 = llvm.call @mesh_stat(%kfr) : (i64) -> i64
    %meshes1 = llvm.call @mesh_stat(%c3) : (i64) -> i64
    %some = arith.cmpi sge, %k, %c1 : i64
    %e2 = llvm.call @t_expect(%e1, %some, %c2) : (i64, i1, i64) -> i64
    %dfr = arith.subi %frames0, %frames1 : i64
    %dme = arith.subi %meshes1, %meshes0 : i64
    %fr_lo = arith.cmpi sge, %dfr, %c1 : i64
    %fr_hi = arith.cmpi sle, %dfr, %k : i64
    %fr_ok = arith.andi %fr_lo, %fr_hi : i1
    %e3 = llvm.call @t_expect(%e2, %fr_ok, %c3) : (i64, i1, i64) -> i64
    %e4 = llvm.call @t_expect_eq(%e3, %dme, %k, %c4) : (i64, i64, i64, i64) -> i64
    // Kept objects: tags intact at both ends, still writable.
    %true = arith.constant true
    %intact = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %m = arith.andi %i, %c15 : i64
      %keep = arith.cmpi eq, %m, %c0 : i64
      %r = scf.if %keep -> (i1) {
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %o = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        %tag = arith.xori %i, %salt : i64
        %v = llvm.load %o : !llvm.ptr -> i64
        %w5 = arith.constant 56 : i64
        %last = llvm.getelementptr %o[%w5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v2 = llvm.load %last : !llvm.ptr -> i64
        %new = arith.addi %tag, %c1 : i64
        llvm.store %new, %o : i64, !llvm.ptr
        %v3 = llvm.load %o : !llvm.ptr -> i64
        %a = arith.cmpi eq, %v, %tag : i64
        %b = arith.cmpi eq, %v2, %tag : i64
        %c = arith.cmpi eq, %v3, %new : i64
        %ab = arith.andi %a, %b : i1
        %abc = arith.andi %ab, %c : i1
        %x = arith.andi %acc, %abc : i1
        llvm.call @free(%o) : (!llvm.ptr) -> ()
        scf.yield %x : i1
      } else {
        scf.yield %acc : i1
      }
      scf.yield %r : i1
    }
    %e5 = llvm.call @t_expect(%e4, %intact, %c5) : (i64, i1, i64) -> i64
    %frames_end = llvm.call @mesh_stat(%kfr) : (i64) -> i64
    %c6 = arith.constant 6 : i64
    %e6 = llvm.call @t_expect_eq(%e5, %frames_end, %frames_start, %c6) : (i64, i64, i64, i64) -> i64
    return %e6 : i64
  }

  // test_mesh_parallel: one task per CPU (up to 8) allocates 200 48-byte
  // objects, tags each with its owner and index, checks every tag, frees
  // them, 20 rounds; meanwhile the first task runs mesh_compact between
  // rounds.  Every tag must survive (no slot handed out twice, meshing
  // moves objects intact).  Prints "bench: mesh alloc <cycles> per object
  // on <tasks> CPUs" (the allocation loops: attached frames and shuffle
  // vectors; frees release emptied frames with a shootdown each).
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_mp("bench: mesh alloc \00")
  llvm.mlir.global internal constant @m_mq(" cycles per object on \00")
  llvm.mlir.global internal constant @m_mr(" CPUs\0A\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  func.func private @mesh_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %n = arith.constant 200 : i64
    %rounds = arith.constant 20 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %id = llvm.ptrtoint %arg : !llvm.ptr to i64
    %c32 = arith.constant 32 : i64
    %hi = arith.shli %id, %c32 : i64
    %objs = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %res:2 = scf.for %r = %c0 to %rounds step %c1 iter_args(%acc = %c0, %cyc = %c0) -> (i64, i64) : i64 {
      %t0 = native.rdtsc
      scf.for %i = %c0 to %n step %c1 : i64 {
        %o = llvm.call @mesh_alloc(%c48) : (i64) -> !llvm.ptr
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %o, %sp : !llvm.ptr, !llvm.ptr
        %ok = llvm.icmp "ne" %o, %z : !llvm.ptr
        scf.if %ok {
          %tag = arith.ori %hi, %i : i64
          llvm.store %tag, %o : i64, !llvm.ptr
        }
      }
      %t1 = native.rdtsc
      %dt = arith.subi %t1, %t0 : i64
      %cyc1 = arith.addi %cyc, %dt : i64
      %first = arith.cmpi eq, %id, %c0 : i64
      scf.if %first {
        %m = llvm.call @mesh_compact() : () -> i64
      }
      %b = scf.for %i = %c0 to %n step %c1 iter_args(%a = %acc) -> (i64) : i64 {
        %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %o = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        %ok = llvm.icmp "ne" %o, %z : !llvm.ptr
        %e = scf.if %ok -> (i64) {
          %v = llvm.load %o : !llvm.ptr -> i64
          %tag = arith.ori %hi, %i : i64
          %same = arith.cmpi eq, %v, %tag : i64
          llvm.call @free(%o) : (!llvm.ptr) -> ()
          %x = arith.select %same, %c0, %c1 : i64
          scf.yield %x : i64
        } else {
          scf.yield %c1 : i64
        }
        %a1 = arith.addi %a, %e : i64
        scf.yield %a1 : i64
      }
      scf.yield %b, %cyc1 : i64, i64
    }
    %bad = arith.addi %res#0, %c0 : i64
    %pairs = arith.muli %n, %rounds : i64
    %per = arith.divui %res#1, %pairs : i64
    %fail = arith.cmpi ne, %bad, %c0 : i64
    %neg = arith.constant -1 : i64
    %r = arith.select %fail, %neg, %per : i64
    return %r : i64
  }

  func.func @test_mesh_parallel() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %neg = arith.constant -1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %nc = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %n = arith.minui %nc, %c8 : i64
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a = llvm.inttoptr %i : i64 to !llvm.ptr
      %t = work.spawn @mesh_worker(%a) io on %i
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0, %sum = %c0) -> (i64, i64) : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
      %bad = arith.cmpi eq, %r, %neg : i64
      %e1 = arith.select %bad, %c1, %e : i64
      %s1 = arith.addi %sum, %r : i64
      scf.yield %e1, %s1 : i64, i64
    }
    %avg = arith.divui %res#1, %n : i64
    %m1 = llvm.mlir.addressof @m_mp : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%avg) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_mq : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_mr : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    return %res#0 : i64
  }

  // test_mesh_compact_bench: 96 frames' worth of objects in each of the 12
  // classes (1152 frames, above MESH_PAR_FRAMES, so mesh_compact searches
  // and merges the classes as a parallel loop), every 16th object kept;
  // times mesh_compact, which must mesh at least one pair, then frees the
  // rest.  Three rounds; prints "bench: mesh_compact 1152 frames us" and
  // each round's time.  Runs pinned to CPU 0 (as test_mesh_compact).
  llvm.mlir.global internal constant @m_mcb("bench: mesh_compact 1152 frames us\00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @mcb_sizes(dense<[16, 32, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512]> : tensor<12xi64>) : !llvm.array<12 x i64>
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  func.func @test_mesh_compact_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %t = work.spawn @mesh_bench_body(%z) io on %c0
    %r = work.join %t
    return %r : i64
  }
  func.func private @mesh_bench_body(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c15 = arith.constant 15 : i64
    %c1000 = arith.constant 1000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    // 96 frames of 4 KiB per class.
    %bytes = arith.constant 393216 : i64
    %sz = llvm.mlir.addressof @mcb_sizes : !llvm.ptr
    // Objects over all classes: sum of 393216 / size.
    %total = scf.for %c = %c0 to %c12 step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %sz[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %size = llvm.load %sp : !llvm.ptr -> i64
      %k = arith.divui %bytes, %size : i64
      %s1 = arith.addi %s, %k : i64
      scf.yield %s1 : i64
    }
    %pb = arith.muli %total, %c8 : i64
    %objs = llvm.call @alloc(%pb) : (i64) -> !llvm.ptr
    %m = llvm.mlir.addressof @m_mcb : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %res = scf.for %round = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      // Allocate every class's objects (a failed one stays null).
      %n = scf.for %c = %c0 to %c12 step %c1 iter_args(%at = %c0) -> (i64) : i64 {
        %sp = llvm.getelementptr %sz[%c] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %size = llvm.load %sp : !llvm.ptr -> i64
        %k = arith.divui %bytes, %size : i64
        scf.for %i = %c0 to %k step %c1 : i64 {
          %o = llvm.call @mesh_alloc(%size) : (i64) -> !llvm.ptr
          %j = arith.addi %at, %i : i64
          %op = llvm.getelementptr %objs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %o, %op : !llvm.ptr, !llvm.ptr
        }
        %at1 = arith.addi %at, %k : i64
        scf.yield %at1 : i64
      }
      // Keep every 16th object.
      scf.for %i = %c0 to %n step %c1 : i64 {
        %mi = arith.andi %i, %c15 : i64
        %drop = arith.cmpi ne, %mi, %c0 : i64
        scf.if %drop {
          %op = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
          %live = llvm.icmp "ne" %o, %z : !llvm.ptr
          scf.if %live {
            llvm.call @free(%o) : (!llvm.ptr) -> ()
          }
        }
      }
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %k = llvm.call @mesh_compact() : () -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %dt = arith.subi %t1, %t0 : i64
      %us = arith.divui %dt, %c1000 : i64
      %msp = llvm.mlir.addressof @m_sp : !llvm.ptr
      llvm.call @puts(%msp) : (!llvm.ptr) -> ()
      llvm.call @putu64(%us) : (i64) -> ()
      scf.for %i = %c0 to %n step %c1 : i64 {
        %mi = arith.andi %i, %c15 : i64
        %keep = arith.cmpi eq, %mi, %c0 : i64
        scf.if %keep {
          %op = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %o = llvm.load %op : !llvm.ptr -> !llvm.ptr
          %live = llvm.icmp "ne" %o, %z : !llvm.ptr
          scf.if %live {
            llvm.call @free(%o) : (!llvm.ptr) -> ()
          }
        }
      }
      %meshed = arith.cmpi sge, %k, %c1 : i64
      %a1 = llvm.call @t_expect(%acc, %meshed, %c1) : (i64, i1, i64) -> i64
      scf.yield %a1 : i64
    }
    %mnl = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mnl) : (!llvm.ptr) -> ()
    llvm.call @free(%objs) : (!llvm.ptr) -> ()
    return %res : i64
  }
}
