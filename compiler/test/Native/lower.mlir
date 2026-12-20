// RUN: r0-opt %s --ring0-lower-native | FileCheck %s
// RUN: r0-opt %s --ring0-lower-native | mlir-translate --mlir-to-llvmir | llc -mtriple=x86_64-unknown-none -o - | FileCheck %s --check-prefix=ASM

// Module-level code is emitted ahead of functions.
// Every general register is saved; rbp last, as the frame pointer.
// ASM: r0_isr_14:
// ASM-NOT: pushq $0
// ASM: pushq %rax
// ASM: pushq %r11
// ASM-NEXT: pushq %rbx
// ASM-NEXT: pushq %r12
// ASM-NEXT: pushq %r13
// ASM-NEXT: pushq %r14
// ASM-NEXT: pushq %r15
// ASM-NEXT: pushq %rbp
// ASM-NEXT: movq %rsp, %rbp
// ASM: subq r0_xsavec_size(%rip), %rsp
// The XSAVE header (bytes 512..575) is zeroed for both forms.
// ASM: movq %rax, 512(%rsp)
// ASM: movq %rax, 568(%rsp)
// ASM-NEXT: movl $-1, %eax
// ASM-NEXT: movl $-1, %edx
// ASM-NEXT: cmpq $2, r0_xsave_kind(%rip)
// ASM-NEXT: jne
// ASM-NEXT: xsavec64 (%rsp)
// ASM: xsave64 (%rsp)
// ASM: leaq 8(%rbp), %rdi
// ASM: movabsq $fault, %rax
// ASM-NEXT: callq *%rax
// ASM: xrstor64 (%rsp)
// ASM-NEXT: movq %rbp, %rsp
// ASM-NEXT: popq %rbp
// ASM-NEXT: popq %r15
// ASM-NEXT: popq %r14
// ASM-NEXT: popq %r13
// ASM-NEXT: popq %r12
// ASM-NEXT: popq %rbx
// ASM-NEXT: popq %r11
// ASM: popq %rax
// ASM-NEXT: addq $8, %rsp
// ASM-NEXT: iretq
// ASM: .section r0_isr
// ASM-NEXT: .p2align 3
// ASM-NEXT: .quad 14
// ASM-NEXT: .quad r0_isr_14
// ASM-NEXT: .quad 0
// ASM: r0_isr_32:
// ASM-NEXT: pushq $0
// ASM: movabsq $irq, %rax
// ASM-NEXT: callq *%rax
// ASM: .quad 33
// ASM: .quad 1
// ASM: r0_isr_17:
// ASM-NOT: pushq $0
// ASM: movabsq $irq, %rax
// ASM-NEXT: callq *%rax
// ASM: .quad 17
// ASM-NEXT: .quad r0_isr_17
// ASM-NEXT: .quad 2
// ASM: .long pvh_entry
// ASM: pvh_entry:
// CPU-variant selection, then AVX state for an x86-64-v3 copy.
// ASM: movl $r0_variant_v3_entry, %eax
// ASM: andl $886583809, %ecx
// ASM: jmpl *%ebp
// ASM: movl $r0_variant_avx, %eax
// ASM: xsetbv
// ASM: ljmpl $8, $r0_boot_long
// ASM: movabsq $kmain, %rax
// ASM-NEXT: callq *%rax
// ASM: ap_trampoline:
// ASM: movabsq $ap_main, %rax
// ASM: ap_trampoline_end:

// CHECK: module attributes {llvm.module_asm = [
module {
  // CHECK-LABEL: llvm.func @io
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.inb"(%{{.*}}) : (i16) -> i8
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.outb"(%{{.*}}, %{{.*}}) : (i16, i8) -> ()
  // ASM-LABEL: io:
  // ASM: inb %dx, %al
  // ASM: outb %al, %dx
  llvm.func @io(%p: i16) -> i8 {
    %0 = native.inb %p
    native.outb %p, %0
    llvm.return %0 : i8
  }

  // CHECK-LABEL: llvm.func @io_wide
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.outw"(%{{.*}}, %{{.*}}) : (i16, i16) -> ()
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.outl"(%{{.*}}, %{{.*}}) : (i16, i32) -> ()
  // ASM-LABEL: io_wide:
  // ASM: outw %ax, %dx
  // ASM: outl %eax, %dx
  llvm.func @io_wide(%p: i16, %w: i16, %l: i32) {
    native.outw %p, %w
    native.outl %p, %l
    llvm.return
  }

  // CHECK-LABEL: llvm.func @wide_div
  // CHECK: llvm.inline_asm "divq $4", "={rax},={rdx},0,1,r,~{flags}" %{{.*}}, %{{.*}}, %{{.*}} : (i64, i64, i64) -> !llvm.struct<(i64, i64)>
  // ASM-LABEL: wide_div:
  // ASM: divq
  llvm.func @wide_div(%hi: i64, %lo: i64, %d: i64) -> i64 {
    %q, %r = native.udiv128 %hi, %lo by %d
    %s = llvm.add %q, %r : i64
    llvm.return %s : i64
  }

  // CHECK-LABEL: llvm.func @barrier
  // CHECK: llvm.inline_asm "", "=r,0" %{{.*}} : (i64) -> i64
  // ASM-LABEL: barrier:
  // ASM-NOT: cmov
  // ASM-NOT: j{{[a-z]+}} .LBB
  llvm.func @barrier(%bit: i64, %x: i64, %y: i64) -> i64 {
    // Constant-time select: y ^ ((x ^ y) & -bit) with the mask opaque, so
    // LLVM cannot turn it into a select (cmov) or a branch.
    %z = llvm.mlir.constant(0 : i64) : i64
    %neg = llvm.sub %z, %bit : i64
    %m = native.value_barrier %neg : i64
    %d = llvm.xor %x, %y : i64
    %a = llvm.and %d, %m : i64
    %r = llvm.xor %y, %a : i64
    llvm.return %r : i64
  }

  // CHECK-LABEL: llvm.func @flags
  // CHECK: llvm.call_intrinsic "llvm.x86.flags.read.u64"() : () -> i64
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.cli"()
  // CHECK: llvm.call_intrinsic "llvm.x86.sse2.pause"()
  // CHECK: "hlt", "~{memory}"
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.sti"()
  // ASM-LABEL: flags:
  // ASM: pushfq
  // ASM: cli
  // ASM: pause
  // ASM: hlt
  // ASM: sti
  llvm.func @flags() -> i64 {
    %f = native.save_flags
    native.cli
    native.pause
    native.hlt
    native.sti
    llvm.return %f : i64
  }

  // CHECK-LABEL: llvm.func @irqflags
  // CHECK: llvm.call_intrinsic "llvm.x86.flags.read.u64"() : () -> i64
  // CHECK-NEXT: llvm.call_intrinsic "llvm.x86.ring0.cli"()
  // CHECK: "btq $$9, $0\0A\09jnc 1f\0A\09sti\0A1:", "r,~{memory},~{flags}"
  // ASM-LABEL: irqflags:
  // ASM: pushfq
  // ASM-NEXT: popq [[R:%r[a-z0-9]+]]
  // ASM-NEXT: cli
  // ASM: btq $9, [[R]]
  // ASM-NEXT: jae
  // ASM-NEXT: sti
  llvm.func @irqflags() {
    %f = native.irq_save
    native.irq_restore %f
    llvm.return
  }

  // CHECK-LABEL: llvm.func @tables
  // CHECK: "lgdt ($0)", "r,~{memory}"
  // CHECK: "lidt ($0)", "r,~{memory}"
  // CHECK: "ltr $0", "r,~{memory}"
  // CHECK: llvm.zext
  // CHECK: "movw $1, %ds
  // CHECK-SAME: lretq
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.invlpg"(%{{.*}}) : (!llvm.ptr) -> ()
  // CHECK: "clwb ($0)", "r,~{memory}"
  // CHECK: llvm.call_intrinsic "llvm.x86.sse2.clflush"(%{{.*}}) : (!llvm.ptr) -> ()
  // CHECK: "rep movsb", "={rdi},={rsi},={rcx},0,1,2,~{memory}"
  // CHECK: "rep stosb", "={rdi},={rcx},0,1,{al},~{memory}"
  // CHECK: llvm.call_intrinsic "llvm.x86.xsetbv"(%{{.*}}, %{{.*}}, %{{.*}}) : (i32, i32, i32) -> ()
  // ASM-LABEL: tables:
  // ASM: lgdtq (%
  // ASM: lidtq (%
  // ASM: ltrw %
  // ASM: lretq
  // ASM: invlpg (%
  // ASM: clwb (%
  // ASM: clflush (%
  // ASM: rep movsb
  // ASM: rep stosb
  // ASM: xsetbv
  llvm.func @tables(%d: !llvm.ptr, %sel: i16, %v: i64, %m: i32) {
    native.lgdt %d
    native.lidt %d
    native.ltr %sel
    native.reload_segments %sel, %sel
    native.invlpg %d
    native.clwb %d
    native.clflush %d
    native.rep_movsb %d, %d, %v
    %b = llvm.mlir.constant(7 : i8) : i8
    native.rep_stosb %d, %b, %v
    native.xsetbv %m, %v
    llvm.return
  }

  // CHECK-LABEL: llvm.func @mmio
  // CHECK: llvm.inline_asm has_side_effects "movl ($1), $0", "=r,r,~{memory}" %{{.*}} : (!llvm.ptr) -> i32
  // CHECK: llvm.inline_asm has_side_effects "movl $0, ($1)", "r,r,~{memory}" %{{.*}}, %{{.*}} : (i32, !llvm.ptr) -> ()
  // CHECK: "movb ($1), $0"
  // CHECK: "movq $0, ($1)"
  llvm.func @mmio(%a: !llvm.ptr) {
    %0 = native.mmio_load %a : i32
    native.mmio_store %a, %0 : i32
    %1 = native.mmio_load %a : i8
    %2 = native.mmio_load %a : i64
    native.mmio_store %a, %2 : i64
    llvm.return
  }

  // CHECK-LABEL: llvm.func @msr
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.rdmsr"(%{{.*}}) : (i32) -> i64
  // CHECK: llvm.lshr
  // CHECK: llvm.call_intrinsic "llvm.x86.ring0.wrmsr"(%{{.*}}, %{{.*}}, %{{.*}}) : (i32, i32, i32) -> ()
  // The backend allocates the fixed registers: msr in ecx, the value in
  // edx:eax.
  // ASM-LABEL: msr:
  // ASM: movl %edi, %ecx
  // ASM-NEXT: rdmsr
  // ASM: wrmsr
  llvm.func @msr(%m: i32) {
    %v = native.rdmsr %m
    native.wrmsr %m, %v
    llvm.return
  }

  // CHECK-LABEL: llvm.func @tsc
  // CHECK: llvm.call_intrinsic "llvm.x86.rdtsc"()
  llvm.func @tsc() -> i64 {
    %t = native.rdtsc
    llvm.return %t : i64
  }

  // CHECK-LABEL: llvm.func @fences
  // CHECK: llvm.fence syncscope("singlethread") seq_cst
  // CHECK: llvm.call_intrinsic "llvm.x86.sse2.mfence"()
  // CHECK: llvm.call_intrinsic "llvm.x86.sse2.lfence"()
  // CHECK: llvm.call_intrinsic "llvm.x86.sse.sfence"()
  // ASM-LABEL: fences:
  // ASM: mfence
  // ASM: lfence
  // ASM: sfence
  llvm.func @fences() {
    native.fence compiler
    native.fence full
    native.fence load
    native.fence store
    llvm.return
  }

  // CHECK-LABEL: llvm.func @cpu
  // CHECK: "cpuid", "={eax},={ebx},={ecx},={edx},{eax},{ecx}"
  // CHECK: "movq %cr3, $0"
  // CHECK: "movq $0, %cr4"
  // CHECK: "sti\0A\09hlt"
  // CHECK: "rdseed $0\0A\09setc $1"
  llvm.func @cpu(%l: i32, %v: i64) -> i32 {
    %a, %b, %c, %d = native.cpuid %l, %l
    %cr = native.cr_read 3
    native.cr_write 4, %v
    native.sti_hlt
    %s, %ok = native.rdseed
    llvm.return %a : i32
  }

  // CHECK-LABEL: llvm.func @switch
  // CHECK: llvm.call @__r0_context_switch
  // CHECK: llvm.mlir.addressof @task
  // CHECK: llvm.mlir.addressof @__r0_task_start
  llvm.func @switch(%a: !llvm.ptr, %b: !llvm.ptr, %top: !llvm.ptr, %arg: i64) {
    native.context_switch %a, %b
    %task = llvm.mlir.addressof @task : !llvm.ptr
    native.context_init %b, %top, %task, %arg
    llvm.return
  }
  llvm.func @task(i64)
  // ASM: __r0_context_switch:
  // ASM: movq %rsp, (%rdi)
  // ASM: movq (%rsi), %rsp
  // ASM: retq

  // CHECK-LABEL: llvm.func @fault
  // CHECK-NOT: native.interrupt_entry
  llvm.func @fault(%frame: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 14 : i64, last = 14 : i64, ist = 0 : i64}]} {
    llvm.return
  }
  llvm.func @irq(%frame: !llvm.ptr, %v: i64) attributes {native.interrupt_entry = [{first = 32 : i64, last = 33 : i64, ist = 1 : i64}, {first = 17 : i64, last = 17 : i64, ist = 2 : i64}]} {
    llvm.return
  }

  native.boot_entry @kmain stack 65536
  native.ap_trampoline @ap_main at 32768
  llvm.func @kmain(i64)
  llvm.func @ap_main()
}
// CHECK: llvm.func linkonce_odr @__r0_context_switch
// CHECK-SAME: passthrough = ["naked", "noinline", "nounwind"]
// CHECK: llvm.func linkonce_odr @__r0_task_start
