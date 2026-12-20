// RUN: r0-opt %s | r0-opt | FileCheck %s
// RUN: r0-opt --cse %s | FileCheck %s --check-prefix=CSE

// CHECK-LABEL: llvm.func @ports
llvm.func @ports(%p: i16, %b: i8, %w: i16, %l: i32) {
  // CHECK: native.inb
  %0 = native.inb %p
  // CHECK: native.outb %{{.*}}, %{{.*}}
  native.outb %p, %b
  native.outw %p, %w
  native.outl %p, %l
  llvm.return
}

// CHECK-LABEL: llvm.func @machine
llvm.func @machine(%a: !llvm.ptr, %v: i64, %m: i32, %s: i16) {
  %0 = native.mmio_load %a : i32
  native.mmio_store %a, %0 : i32
  // CHECK: native.fence full
  native.fence full
  native.fence compiler
  %c0, %c1, %c2, %c3 = native.cpuid %m, %m
  %r = native.rdmsr %m
  native.wrmsr %m, %v
  %t = native.rdtsc
  native.xsetbv %m, %v
  %s0, %ok0 = native.rdseed
  native.cli
  native.sti
  native.hlt
  native.pause
  native.sti_hlt
  %f = native.save_flags
  native.lgdt %a
  native.lidt %a
  native.ltr %s
  native.reload_segments %s, %s
  %cr3 = native.cr_read 3
  native.cr_write 4, %v
  native.invlpg %a
  native.clwb %a
  native.clflush %a
  // CHECK: native.rep_movsb %{{.*}}, %{{.*}}, %{{.*}}
  native.rep_movsb %a, %a, %v
  // CHECK: native.rep_stosb %{{.*}}, %{{.*}}, %{{.*}}
  %byte = llvm.mlir.constant(0 : i8) : i8
  native.rep_stosb %a, %byte, %v
  native.context_switch %a, %a
  // CHECK: native.context_init %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}
  native.context_init %a, %a, %a, %v
  llvm.return
}
llvm.func @entry(i64)

// CHECK: native.boot_entry @kmain stack 65536
native.boot_entry @kmain stack 65536
// CHECK: native.ap_trampoline @ap_main at 32768
native.ap_trampoline @ap_main at 32768
llvm.func @kmain(i64)
llvm.func @ap_main()

// cpuid reads state xsetbv writes (leaf 0xD sizes): CSE keeps both.
// CSE-LABEL: llvm.func @cpuid_not_pure
// CSE: native.cpuid
// CSE: native.xsetbv
// CSE: native.cpuid
llvm.func @cpuid_not_pure(%l: i32, %s: i32, %v: i64) -> i32 {
  %a:4 = native.cpuid %l, %s
  native.xsetbv %s, %v
  %b:4 = native.cpuid %l, %s
  %r = llvm.add %a#1, %b#1 : i32
  llvm.return %r : i32
}

// CHECK-LABEL: llvm.func @irq_ops
// CHECK: native.irq_save
// CHECK: native.irq_restore
llvm.func @irq_ops() {
  %f = native.irq_save
  native.irq_restore %f
  llvm.return
}

// CHECK-LABEL: llvm.func @barrier
// CHECK: native.value_barrier %{{.*}} : i32
llvm.func @barrier(%x: i32) -> i32 {
  %b = native.value_barrier %x : i32
  llvm.return %b : i32
}

// CHECK-LABEL: llvm.func @wide
// CHECK: native.udiv128 %{{.*}}, %{{.*}} by %{{.*}}
llvm.func @wide(%h: i64, %l: i64, %d: i64) -> i64 {
  %q, %r = native.udiv128 %h, %l by %d
  llvm.return %q : i64
}
