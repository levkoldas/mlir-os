// Per-CPU blocks (spec 4.2).  Each logical CPU owns one block of
// `layout.struct @percpu` (guest/layout/percpu.mlir, 512 bytes, 512-byte
// aligned) in @percpu_blocks, addressed through GS_BASE: gs:0 holds the
// block's own address.  Fields are reached by name with work.percpu_ref
// (this CPU), work.percpu_ref_of (any CPU) and work.percpu_add.
//
// Logical ids are dense: the BSP is 0, APs are numbered in MADT order.
module {
  // MAX_CPUS x size(@percpu); ring0-lower-layout declares the same type in
  // every module that uses work.percpu_ref_of.
  llvm.mlir.global external @percpu_blocks() {alignment = 512 : i64} : !llvm.array<32768 x i8> {
    %z = llvm.mlir.zero : !llvm.array<32768 x i8>
    llvm.return %z : !llvm.array<32768 x i8>
  }
  llvm.func @lapic_id() -> i32

  // Initialises the block of `cpu` and points this CPU's GS_BASE at it.
  func.func private @percpu_install(%cpu: i64) {
    %blk = work.percpu_ref_of %cpu, @percpu::@self
    layout.store %blk, %blk, @percpu::@self : !llvm.ptr, !llvm.ptr
    layout.store %cpu, %blk, @percpu::@cpu_id : i64, !llvm.ptr
    %apic = llvm.call @lapic_id() : () -> i32
    %apic64 = arith.extui %apic : i32 to i64
    layout.store %apic64, %blk, @percpu::@apic_id : i64, !llvm.ptr
    %self = llvm.ptrtoint %blk : !llvm.ptr to i64
    %gsbase = arith.constant -1073741567 : i32
    native.wrmsr %gsbase, %self
    return
  }

  func.func @percpu_bsp_init() {
    %zero = arith.constant 0 : i64
    func.call @percpu_install(%zero) : (i64) -> ()
    return
  }

  func.func @percpu_ap_init(%cpu: i64) {
    func.call @percpu_install(%cpu) : (i64) -> ()
    return
  }

  func.func @cpu_id() -> i64 {
    %p = work.percpu_ref @percpu::@cpu_id
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @cpu_apic_id(%cpu: i64) -> i64 {
    %ap = work.percpu_ref_of %cpu, @percpu::@apic_id
    %v = llvm.load %ap : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @percpu_set_node(%cpu: i64, %node: i64) {
    %np = work.percpu_ref_of %cpu, @percpu::@node
    llvm.store %node, %np : i64, !llvm.ptr
    return
  }
}
