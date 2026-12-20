// Cryptographic random bytes (spec §19.3): a root generator seeded from
// host entropy and one ChaCha20 generator per CPU.
//
//   rng_init() -> i64          seed the root from virtio-rng and RDSEED
//                              (core/cpufeat.mlir CPUF_RDSEED); halts when
//                              neither source delivers entropy; records the
//                              VM generation ID.  0 on success.
//   rng_bytes(out, len)        len cryptographically random bytes
//   rng_u64() -> i64
//   rng_stats(out)             out[0] reseeds of all CPUs, out[1] VM
//                              generation-ID changes, out[2] resumes seen
//
// Root: 32-byte ChaCha20 key under @rng_root_lock, initialised as
// BLAKE3-derive_key("ring0 rng root", virtio-rng(32) || RDSEED(32)).
// Per CPU: an @rng_cpu record (guest/layout/rng.mlir), MAX_CPUS of them.
// A CPU (re)seeds on first use, after 2^20 output bytes, after 60 s and
// when the VM generation changed since its last seed:
//   key = BLAKE3-derive_key("ring0 rng cpu", root(32) || fresh(32) || le64(cpu))
// where root(32) is drawn from the root generator and fresh(32) is new
// virtio-rng output XOR RDSEED, gathered under the root lock (the only
// global serialisation; ordinary requests take no lock).
//
// VM generation (spec §19.3): a restored snapshot or clone repeats every
// generator state, so before each request rng_bytes checks two host
// signals and bumps the generation counter @rng_gen when either fired:
//   - the VM generation ID (QEMU vmgenid, acpi/acpi.mlir
//     acpi_vmgenid_guid): the 128-bit GUID differs from the one recorded,
//     which the host changes on snapshot restore and clone;
//   - PVCLOCK_GUEST_STOPPED (flags bit 1 of this CPU's pvclock record,
//     Documentation/virt/kvm/x86/msr.rst), which KVM sets when the VM
//     resumes after being stopped by the host (KVM_KVMCLOCK_CTRL, issued
//     by QEMU on every resume: `cont`, end of an incoming migration or
//     loadvm); it is cleared by the guest here.
// The first reseed in a new generation also refreshes the root:
// root = BLAKE3-derive_key("ring0 rng root", root(32) || fresh(32)), so
// clones diverge in every later derivation.  Cost per request: one byte
// load, two 64-bit loads and compares.
//
// Requests use fast-key-erasure (D. J. Bernstein, "Fast-key-erasure
// random-number generators", 2017): ChaCha20(key, nonce 0) from block 0
// produces 32 bytes that replace the key followed by the output, and the
// old key and keystream buffer are wiped before the request returns, so a
// later state compromise cannot reconstruct earlier outputs.  Requests are
// served in chunks of at most 4064 bytes (one key per chunk, 64 blocks).
// The per-CPU state is only touched with interrupts disabled.  O(len) time,
// O(1) space.
module {
  llvm.mlir.global internal @rng_root_key(dense<0> : tensor<32xi8>) {alignment = 32 : i64} : !llvm.array<32 x i8>
  llvm.mlir.global internal @rng_root_lock(0 : i32) {alignment = 4 : i64} : i32
  llvm.mlir.global external @rng_cpu_state(dense<0> : tensor<8192xi8>) {alignment = 64 : i64} : !llvm.array<8192 x i8>
  // VM generation: counter, the generation the root was refreshed in, the
  // last GUID seen, and the event counts (VM generation ID, resume).
  llvm.mlir.global internal @rng_gen(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @rng_root_gen(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @rng_guid(dense<0> : tensor<2xi64>) {alignment = 16 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal @rng_ev_vmgenid(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @rng_ev_resume(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @acpi_vmgenid_guid() {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @ctx_regen("ring0 rng root") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_vmgenid("rng: vm generation id at 0x\00")
  llvm.mlir.global internal constant @rng_zero_nonce(dense<0> : tensor<12xi8>) {alignment = 4 : i64} : !llvm.array<12 x i8>
  llvm.mlir.global internal constant @ctx_root("ring0 rng root") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @ctx_cpu("ring0 rng cpu") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_seeded("rng: seeded from \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_virtio("virtio-rng \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_rdseed("rdseed\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @msg_noent("rng: no entropy source (virtio-rng or RDSEED)\00")
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.func @chacha20_block(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr)
  llvm.func @blake3_derive_key(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.func @puthex(i64)
  func.func private @cpu_features() -> i64

  // 32 fresh bytes: virtio-rng output XOR four RDSEED words.  Returns a
  // bit set of the sources that contributed (1 virtio-rng, 2 RDSEED).
  // Caller holds the root lock (the device is not reentrant).
  func.func private @rng_gather(%out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%out, %z, %c32) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %got = llvm.call @rng_dev_read(%out, %c32) : (!llvm.ptr, i64) -> i64
    %full = arith.cmpi eq, %got, %c32 : i64
    %dev = arith.select %full, %c1, %c0 : i64
    %rdb = layout.constant @CPUF_RDSEED
    %feat = func.call @cpu_features() : () -> i64
    %has = arith.andi %feat, %rdb : i64
    %hasrd = arith.cmpi ne, %has, %c0 : i64
    %rd = scf.if %hasrd -> (i64) {
      // RDSEED may transiently fail (CF = 0); retry a bounded number of times.
      %limit = arith.constant 1024 : i64
      %okall = scf.for %w = %c0 to %c4 step %c1 iter_args(%acc = %c1) -> (i64) : i64 {
        %res:3 = scf.while (%n = %c0) : (i64) -> (i64, i64, i1) {
          %v, %ok = native.rdseed
          %more = arith.cmpi ult, %n, %limit : i64
          %tru = arith.constant true
          %nok = arith.xori %ok, %tru : i1
          %retry = arith.andi %more, %nok : i1
          scf.condition(%retry) %n, %v, %ok : i64, i64, i1
        } do {
        ^bb0(%n2: i64, %v2: i64, %ok2: i1):
          native.pause
          %n3 = arith.addi %n2, %c1 : i64
          scf.yield %n3 : i64
        }
        %wp = llvm.getelementptr %out[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %old = llvm.load %wp {alignment = 8 : i64} : !llvm.ptr -> i64
        %mixed = arith.xori %old, %res#1 : i64
        llvm.store %mixed, %wp {alignment = 8 : i64} : i64, !llvm.ptr
        %okw = arith.extui %res#2 : i1 to i64
        %nacc = arith.andi %acc, %okw : i64
        scf.yield %nacc : i64
      }
      %bit = arith.muli %okall, %c2 : i64
      scf.yield %bit : i64
    } else {
      scf.yield %c0 : i64
    }
    %src = arith.ori %dev, %rd : i64
    return %src : i64
  }

  // Fast-key-erasure step on `key`: emits n <= 4064 bytes to out and
  // replaces key with the first 32 keystream bytes.
  func.func private @rng_generate(%key: !llvm.ptr, %out: !llvm.ptr, %n: i64) {
    %one = arith.constant 1 : i32
    %blk = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %nk = llvm.alloca %one x !llvm.array<32 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %nonce = llvm.mlir.addressof @rng_zero_nonce : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %z32 = arith.constant 0 : i32
    llvm.call @chacha20_block(%blk, %key, %z32, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
    "llvm.intr.memcpy"(%nk, %blk, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %lt = arith.cmpi ult, %n, %c32 : i64
    %first = arith.select %lt, %n, %c32 : i64
    %b32 = llvm.getelementptr %blk[32] : (!llvm.ptr) -> !llvm.ptr, i8
    "llvm.intr.memcpy"(%out, %b32, %first) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %end = scf.for %off = %first to %n step %c64 iter_args(%ctr = %one) -> (i32) : i64 {
      llvm.call @chacha20_block(%blk, %key, %ctr, %nonce) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr) -> ()
      %left = arith.subi %n, %off : i64
      %small = arith.cmpi ult, %left, %c64 : i64
      %take = arith.select %small, %left, %c64 : i64
      %dst = llvm.getelementptr %out[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%dst, %blk, %take) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %next = arith.addi %ctr, %one : i32
      scf.yield %next : i32
    }
    "llvm.intr.memcpy"(%key, %nk, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%blk, %c64) : (!llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%nk, %c32) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @rng_init() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    // The VM generation ID this boot starts in (before any request).
    %gp = llvm.mlir.addressof @acpi_vmgenid_guid : !llvm.ptr
    %ga = llvm.load %gp {alignment = 8 : i64} : !llvm.ptr -> i64
    %hasg = arith.cmpi ne, %ga, %c0 : i64
    scf.if %hasg {
      %lo, %hi = func.call @guid_read(%ga) : (i64) -> (i64, i64)
      %sg = llvm.mlir.addressof @rng_guid : !llvm.ptr
      %sg1 = llvm.getelementptr %sg[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %lo, %sg {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %hi, %sg1 {alignment = 8 : i64} : i64, !llvm.ptr
      %mg = llvm.mlir.addressof @msg_vmgenid : !llvm.ptr
      llvm.call @puts(%mg) : (!llvm.ptr) -> ()
      llvm.call @puthex(%ga) : (i64) -> ()
      %nlg = arith.constant 10 : i8
      llvm.call @putc(%nlg) : (i8) -> ()
    }
    %one = arith.constant 1 : i32
    %seed = llvm.alloca %one x !llvm.array<64 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %lock = llvm.mlir.addressof @rng_root_lock : !llvm.ptr
    llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
    %src1 = func.call @rng_gather(%seed) : (!llvm.ptr) -> i64
    %s2 = llvm.getelementptr %seed[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %src2 = func.call @rng_gather(%s2) : (!llvm.ptr) -> i64
    %src = arith.ori %src1, %src2 : i64
    %none = arith.cmpi eq, %src, %c0 : i64
    scf.if %none {
      %m = llvm.mlir.addressof @msg_noent : !llvm.ptr
      llvm.call @r0_panic(%m, %src) : (!llvm.ptr, i64) -> ()
    }
    %ctx = llvm.mlir.addressof @ctx_root : !llvm.ptr
    %root = llvm.mlir.addressof @rng_root_key : !llvm.ptr
    llvm.call @blake3_derive_key(%ctx, %c14, %seed, %c64, %root, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    llvm.call @ct_wipe(%seed, %c64) : (!llvm.ptr, i64) -> ()
    %ms = llvm.mlir.addressof @msg_seeded : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    %vbit = arith.andi %src, %c1 : i64
    %hv = arith.cmpi ne, %vbit, %c0 : i64
    scf.if %hv {
      %mv = llvm.mlir.addressof @msg_virtio : !llvm.ptr
      llvm.call @puts(%mv) : (!llvm.ptr) -> ()
    }
    %rbit = arith.andi %src, %c2 : i64
    %hr = arith.cmpi ne, %rbit, %c0 : i64
    scf.if %hr {
      %mr = llvm.mlir.addressof @msg_rdseed : !llvm.ptr
      llvm.call @puts(%mr) : (!llvm.ptr) -> ()
    }
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return %c0 : i64
  }

  // The GUID at physical address a (two little-endian 64-bit halves; the
  // host may rewrite it at any time, so the loads are atomic).
  func.func private @guid_read(%a: i64) -> (i64, i64) {
    %p = llvm.inttoptr %a : i64 to !llvm.ptr
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %lo = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %hi = llvm.load %p1 atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %lo, %hi : i64, i64
  }

  // Checks the VM generation signals (see the header) and returns the
  // current generation.  Interrupts are disabled.
  func.func private @rng_events() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %stopped = arith.constant 2 : i8
    %keep = arith.constant -3 : i8
    %z8 = arith.constant 0 : i8
    %genp = llvm.mlir.addressof @rng_gen : !llvm.ptr
    %rec = work.percpu_ref @percpu::@pvclock
    %fp = layout.addr %rec, @pvclock_info::@flags : !llvm.ptr
    %f = llvm.load %fp atomic monotonic {alignment = 1 : i64} : !llvm.ptr -> i8
    %fs = arith.andi %f, %stopped : i8
    %resumed = arith.cmpi ne, %fs, %z8 : i8
    scf.if %resumed {
      %old = llvm.atomicrmw _and %fp, %keep monotonic : !llvm.ptr, i8
      %ep = llvm.mlir.addressof @rng_ev_resume : !llvm.ptr
      %e0 = llvm.atomicrmw add %ep, %c1 monotonic : !llvm.ptr, i64
      %g0 = llvm.atomicrmw add %genp, %c1 acq_rel : !llvm.ptr, i64
    }
    %gp = llvm.mlir.addressof @acpi_vmgenid_guid : !llvm.ptr
    %ga = llvm.load %gp {alignment = 8 : i64} : !llvm.ptr -> i64
    %hasg = arith.cmpi ne, %ga, %c0 : i64
    scf.if %hasg {
      %lo, %hi = func.call @guid_read(%ga) : (i64) -> (i64, i64)
      %sg = llvm.mlir.addressof @rng_guid : !llvm.ptr
      %sg1 = llvm.getelementptr %sg[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %slo = llvm.load %sg atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %shi = llvm.load %sg1 atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      %dlo = arith.cmpi ne, %lo, %slo : i64
      %dhi = arith.cmpi ne, %hi, %shi : i64
      %changed = arith.ori %dlo, %dhi : i1
      scf.if %changed {
        %lock = llvm.mlir.addressof @rng_root_lock : !llvm.ptr
        llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
        %rlo = llvm.load %sg {alignment = 8 : i64} : !llvm.ptr -> i64
        %rhi = llvm.load %sg1 {alignment = 8 : i64} : !llvm.ptr -> i64
        %elo = arith.cmpi ne, %lo, %rlo : i64
        %ehi = arith.cmpi ne, %hi, %rhi : i64
        %still = arith.ori %elo, %ehi : i1
        scf.if %still {
          llvm.store %lo, %sg atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
          llvm.store %hi, %sg1 atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
          %ep = llvm.mlir.addressof @rng_ev_vmgenid : !llvm.ptr
          %e0 = llvm.atomicrmw add %ep, %c1 monotonic : !llvm.ptr, i64
          %g0 = llvm.atomicrmw add %genp, %c1 acq_rel : !llvm.ptr, i64
        }
        llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
      }
    }
    %g = llvm.load %genp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %g : i64
  }

  // Reseeds the state `st` of CPU `cpu` in generation `gen`.  Interrupts
  // are disabled.
  func.func private @rng_reseed(%st: !llvm.ptr, %cpu: i64, %gen: i64) {
    %one = arith.constant 1 : i32
    %mat = llvm.alloca %one x !llvm.array<72 x i8> {alignment = 16 : i64} : (i32) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c72 = arith.constant 72 : i64
    %lock = llvm.mlir.addressof @rng_root_lock : !llvm.ptr
    %root = llvm.mlir.addressof @rng_root_key : !llvm.ptr
    llvm.call @spin_lock(%lock) : (!llvm.ptr) -> ()
    // First reseed of a new VM generation: refresh the root.
    %rgp = llvm.mlir.addressof @rng_root_gen : !llvm.ptr
    %rg = llvm.load %rgp {alignment = 8 : i64} : !llvm.ptr -> i64
    %stale = arith.cmpi ne, %rg, %gen : i64
    scf.if %stale {
      func.call @rng_generate(%root, %mat, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %f2 = llvm.getelementptr %mat[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %s2 = func.call @rng_gather(%f2) : (!llvm.ptr) -> i64
      %ctxr = llvm.mlir.addressof @ctx_regen : !llvm.ptr
      llvm.call @blake3_derive_key(%ctxr, %c14, %mat, %c64, %root, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.store %gen, %rgp {alignment = 8 : i64} : i64, !llvm.ptr
    }
    func.call @rng_generate(%root, %mat, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %fresh = llvm.getelementptr %mat[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %src = func.call @rng_gather(%fresh) : (!llvm.ptr) -> i64
    llvm.call @spin_unlock(%lock) : (!llvm.ptr) -> ()
    %cp = llvm.getelementptr %mat[64] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %cpu, %cp {alignment = 8 : i64} : i64, !llvm.ptr
    %ctx = llvm.mlir.addressof @ctx_cpu : !llvm.ptr
    %key = layout.addr %st, @rng_cpu::@key : !llvm.ptr
    llvm.call @blake3_derive_key(%ctx, %c13, %mat, %c72, %key, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    llvm.call @ct_wipe(%mat, %c72) : (!llvm.ptr, i64) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    layout.store %c0, %st, @rng_cpu::@since : i64, !llvm.ptr
    layout.store %now, %st, @rng_cpu::@at_ns : i64, !llvm.ptr
    layout.store %c1, %st, @rng_cpu::@seeded : i64, !llvm.ptr
    layout.store %gen, %st, @rng_cpu::@gen : i64, !llvm.ptr
    %n = layout.load %st, @rng_cpu::@reseeds : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %st, @rng_cpu::@reseeds : i64, !llvm.ptr
    return
  }

  func.func @rng_bytes(%out: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %chunk = arith.constant 4064 : i64
    %limit = arith.constant 1048576 : i64
    %period = arith.constant 60000000000 : i64
    %states = llvm.mlir.addressof @rng_cpu_state : !llvm.ptr
    %ssz = layout.size @rng_cpu
    %done = scf.while (%off = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %off, %len : i64
      scf.condition(%more) %off : i64
    } do {
    ^bb0(%o: i64):
      %fl = native.irq_save
      %gen = func.call @rng_events() : () -> i64
      %cpu = llvm.call @cpu_id() : () -> i64
      %so = arith.muli %cpu, %ssz : i64
      %st = llvm.getelementptr %states[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %seeded = layout.load %st, @rng_cpu::@seeded : !llvm.ptr -> i64
      %bytes = layout.load %st, @rng_cpu::@since : !llvm.ptr -> i64
      %last = layout.load %st, @rng_cpu::@at_ns : !llvm.ptr -> i64
      %sgen = layout.load %st, @rng_cpu::@gen : !llvm.ptr -> i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %age = arith.subi %now, %last : i64
      %unseeded = arith.cmpi eq, %seeded, %c0 : i64
      %worn = arith.cmpi uge, %bytes, %limit : i64
      %old = arith.cmpi uge, %age, %period : i64
      %moved = arith.cmpi ne, %sgen, %gen : i64
      %n1 = arith.ori %unseeded, %worn : i1
      %n2 = arith.ori %n1, %old : i1
      %need = arith.ori %n2, %moved : i1
      scf.if %need {
        func.call @rng_reseed(%st, %cpu, %gen) : (!llvm.ptr, i64, i64) -> ()
      }
      %left = arith.subi %len, %o : i64
      %small = arith.cmpi ult, %left, %chunk : i64
      %take = arith.select %small, %left, %chunk : i64
      %dst = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %key = layout.addr %st, @rng_cpu::@key : !llvm.ptr
      func.call @rng_generate(%key, %dst, %take) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %b2 = layout.load %st, @rng_cpu::@since : !llvm.ptr -> i64
      %b3 = arith.addi %b2, %take : i64
      layout.store %b3, %st, @rng_cpu::@since : i64, !llvm.ptr
      native.irq_restore %fl
      %no = arith.addi %o, %take : i64
      scf.yield %no : i64
    }
    return
  }

  func.func @rng_stats(%out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %states = llvm.mlir.addressof @rng_cpu_state : !llvm.ptr
    %ssz = layout.size @rng_cpu
    %maxc = layout.constant @MAX_CPUS
    %tot = scf.for %i = %c0 to %maxc step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %so = arith.muli %i, %ssz : i64
      %st = llvm.getelementptr %states[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = layout.load %st, @rng_cpu::@reseeds : !llvm.ptr -> i64
      %a2 = arith.addi %a, %n : i64
      scf.yield %a2 : i64
    }
    llvm.store %tot, %out {alignment = 8 : i64} : i64, !llvm.ptr
    %v = llvm.mlir.addressof @rng_ev_vmgenid : !llvm.ptr
    %r = llvm.mlir.addressof @rng_ev_resume : !llvm.ptr
    %vv = llvm.load %v atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %rv = llvm.load %r atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %vv, %o1 {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.store %rv, %o2 {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @rng_u64() -> i64 {
    %one = arith.constant 1 : i32
    %buf = llvm.alloca %one x i64 {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %c8 = arith.constant 8 : i64
    func.call @rng_bytes(%buf, %c8) : (!llvm.ptr, i64) -> ()
    %v = llvm.load %buf {alignment = 8 : i64} : !llvm.ptr -> i64
    llvm.call @ct_wipe(%buf, %c8) : (!llvm.ptr, i64) -> ()
    return %v : i64
  }
}
