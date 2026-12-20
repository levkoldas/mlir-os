// Random generator tests (crypto/rng.mlir).
//
// test_rng_fast_key_erasure: on one CPU with interrupts disabled, a request
// must emit exactly ChaCha20(K, nonce 0) bytes 32.. and replace K with
// keystream bytes 0..31 (Bernstein's fast-key-erasure construction), so the
// old key is gone and a second request uses a third, distinct key.
// test_rng_requests_distinct: consecutive requests and rng_u64 values differ.
// test_rng_cpus_distinct: tasks spread over all CPUs draw 32 bytes each;
// all outputs are pairwise distinct and every seeded per-CPU key differs.
module {
  llvm.mlir.global external @rng_cpu_state() : !llvm.array<8192 x i8>
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @slots(dense<0> : tensor<4096xi8>) {alignment = 64 : i64} : !llvm.array<4096 x i8>
  llvm.mlir.global internal @tasks(dense<0> : tensor<128xi64>) {alignment = 8 : i64} : !llvm.array<128 x i64>
  llvm.mlir.global internal constant @zero_nonce(dense<0> : tensor<12xi8>) {alignment = 4 : i64} : !llvm.array<12 x i8>
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @rng_u64() -> i64
  llvm.func @chacha20_block(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64

  func.func private @differs(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %d = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %r = arith.cmpi ne, %d, %z : i32
    return %r : i1
  }

  func.func @test_rng_fast_key_erasure() -> i64 {
    %one = arith.constant 1 : i32
    %tmp = llvm.alloca %one x !llvm.array<8 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %k0 = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %k1 = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %out = llvm.alloca %one x !llvm.array<96 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %out2 = llvm.alloca %one x !llvm.array<96 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %b0 = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %b1 = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c96 = arith.constant 96 : i64
    %c192 = arith.constant 192 : i64
    %z32 = arith.constant 0 : i32
    %fl = native.irq_save
    llvm.call @rng_bytes(%tmp, %c8) : (!llvm.ptr, i64) -> ()
    %cpu = llvm.call @cpu_id() : () -> i64
    %states = llvm.mlir.addressof @rng_cpu_state : !llvm.ptr
    %ssz = layout.size @rng_cpu
    %so = arith.muli %cpu, %ssz : i64
    %st = llvm.getelementptr %states[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    // Start a fresh reseed epoch so neither checked request reseeds.
    %pb = layout.addr %st, @rng_cpu::@since : !llvm.ptr
    %pt = layout.addr %st, @rng_cpu::@at_ns : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    llvm.store %c0, %pb : i64, !llvm.ptr
    llvm.store %now, %pt : i64, !llvm.ptr
    "llvm.intr.memcpy"(%k0, %st, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @rng_bytes(%out, %c96) : (!llvm.ptr, i64) -> ()
    "llvm.intr.memcpy"(%k1, %st, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %nonce = llvm.mlir.addressof @zero_nonce : !llvm.ptr
    %ctr1 = arith.constant 1 : i32
    llvm.call @chacha20_block(%b0, %k0, %z32, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
    llvm.call @chacha20_block(%b1, %k0, %ctr1, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
    %b0hi = llvm.getelementptr %b0[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %out32 = llvm.getelementptr %out[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %e1 = func.call @differs(%k1, %b0, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e2 = func.call @differs(%out, %b0hi, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %e3 = func.call @differs(%out32, %b1, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %d01 = func.call @differs(%k0, %k1, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    llvm.call @rng_bytes(%out2, %c96) : (!llvm.ptr, i64) -> ()
    %d12 = func.call @differs(%st, %k1, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %d02 = func.call @differs(%st, %k0, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %dout = func.call @differs(%out, %out2, %c96) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %bytes = llvm.load %pb : !llvm.ptr -> i64
    %cnt = arith.cmpi eq, %bytes, %c192 : i64
    native.irq_restore %fl
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %f1 = arith.constant true
    %ok45 = arith.andi %d12, %d02 : i1
    %ok456 = arith.andi %ok45, %dout : i1
    %r6 = arith.select %cnt, %c0, %c6 : i64
    %r5 = arith.select %ok456, %r6, %c5 : i64
    %r4 = arith.select %d01, %r5, %c4 : i64
    %r3 = arith.select %e3, %c3, %r4 : i64
    %r2 = arith.select %e2, %c2, %r3 : i64
    %r1 = arith.select %e1, %c1, %r2 : i64
    return %r1 : i64
  }

  func.func @test_rng_requests_distinct() -> i64 {
    %one = arith.constant 1 : i32
    %a = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %b = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %z = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %z8 = arith.constant 0 : i8
    "llvm.intr.memset"(%z, %z8, %c32) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    llvm.call @rng_bytes(%a, %c32) : (!llvm.ptr, i64) -> ()
    llvm.call @rng_bytes(%b, %c32) : (!llvm.ptr, i64) -> ()
    %dab = func.call @differs(%a, %b, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %daz = func.call @differs(%a, %z, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %u = llvm.call @rng_u64() : () -> i64
    %v = llvm.call @rng_u64() : () -> i64
    %duv = arith.cmpi ne, %u, %v : i64
    %o1 = arith.andi %dab, %daz : i1
    %ok = arith.andi %o1, %duv : i1
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }

  func.func private @draw(%slot: !llvm.ptr) -> i64 {
    %c32 = arith.constant 32 : i64
    llvm.call @rng_bytes(%slot, %c32) : (!llvm.ptr, i64) -> ()
    %cpu = llvm.call @cpu_id() : () -> i64
    return %cpu : i64
  }

  func.func @test_rng_cpus_distinct() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %want = arith.muli %ncpu, %c4 : i64
    %over = arith.cmpi ugt, %want, %c128 : i64
    %n = arith.select %over, %c128, %want : i64
    %slots = llvm.mlir.addressof @slots : !llvm.ptr
    %tasks = llvm.mlir.addressof @tasks : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %so = arith.muli %i, %c32 : i64
      %slot = llvm.getelementptr %slots[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = work.spawn @draw(%slot) batch
      %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %cpu = work.join %t
    }
    // Pairwise distinct outputs.
    %dup = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %io = arith.muli %i, %c32 : i64
      %pi = llvm.getelementptr %slots[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %i1 = arith.addi %i, %c1 : i64
      %inner = scf.for %j = %i1 to %n step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %jo = arith.muli %j, %c32 : i64
        %pj = llvm.getelementptr %slots[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = func.call @differs(%pi, %pj, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %same = arith.extui %d : i1 to i64
        %eq = arith.xori %same, %c1 : i64
        %a3 = arith.ori %acc2, %eq : i64
        scf.yield %a3 : i64
      }
      scf.yield %inner : i64
    }
    // Seeded per-CPU keys pairwise distinct.
    %states = llvm.mlir.addressof @rng_cpu_state : !llvm.ptr
    %res:2 = scf.for %i = %c0 to %ncpu step %c1 iter_args(%keydup = %c0, %seeded = %c0) -> (i64, i64) : i64 {
      %ssz = layout.size @rng_cpu
      %io = arith.muli %i, %ssz : i64
      %si = llvm.getelementptr %states[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sp = layout.addr %si, @rng_cpu::@seeded : !llvm.ptr
      %s = llvm.load %sp : !llvm.ptr -> i64
      %i1 = arith.addi %i, %c1 : i64
      %kd = scf.for %j = %i1 to %ncpu step %c1 iter_args(%acc2 = %keydup) -> (i64) : i64 {
        %jo = arith.muli %j, %ssz : i64
        %sj = llvm.getelementptr %states[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %spj = layout.addr %sj, @rng_cpu::@seeded : !llvm.ptr
        %s2 = llvm.load %spj : !llvm.ptr -> i64
        %both0 = arith.andi %s, %s2 : i64
        %both = arith.cmpi ne, %both0, %c0 : i64
        %d = func.call @differs(%si, %sj, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        %tru = arith.constant true
        %eq = arith.xori %d, %tru : i1
        %clash = arith.andi %both, %eq : i1
        %cl = arith.extui %clash : i1 to i64
        %a3 = arith.ori %acc2, %cl : i64
        scf.yield %a3 : i64
      }
      %ns = arith.addi %seeded, %s : i64
      scf.yield %kd, %ns : i64, i64
    }
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %e1 = arith.cmpi ne, %dup, %c0 : i64
    %e2 = arith.cmpi ne, %res#0, %c0 : i64
    %e3 = arith.cmpi eq, %res#1, %c0 : i64
    %r3 = arith.select %e3, %c3, %c0 : i64
    %r2 = arith.select %e2, %c2, %r3 : i64
    %r1 = arith.select %e1, %c1, %r2 : i64
    return %r1 : i64
  }
}
