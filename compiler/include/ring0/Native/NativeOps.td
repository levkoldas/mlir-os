#ifndef RING0_NATIVE_OPS
#define RING0_NATIVE_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def Native_Dialect : Dialect {
  let name = "native";
  let summary = "Exact x86-64 privileged machine operations";
  let description = [{
    CPU state, port and MMIO access, barriers, control registers, extended
    state, context switch and compiler-generated entry code (PVH entry, AP
    trampoline, interrupt stubs).  Lowered by `ring0-lower-native` to LLVM
    intrinsics or compiler-owned inline assembly; guest sources never carry
    assembly strings.
  }];
  let cppNamespace = "::ring0::native";
  let hasOperationAttrVerify = 1;
  let extraClassDeclaration = [{
    /// Function attribute marking an interrupt handler: an array of entries
    /// `{first = V, last = V, ist = N}`, one stub per vector.  Whether the
    /// CPU pushes an error code is a property of the vector (8, 10-14, 17,
    /// 21, 29, 30), not of the entry.
    /// The handler has type `(!llvm.ptr frame, i64 vector) -> ()`.  The
    /// generated stub saves the interrupted extended state with XSAVE (area
    /// size from the guest global `r0_xsave_size`), so handlers may use SIMD
    /// and may switch tasks.  Frame (i64 slots): r15 r14 r13 r12 rbx r11 r10
    /// r9 r8 rdi rsi rdx rcx rax error rip cs rflags rsp ss; the interrupted
    /// rbp is the slot below it.  Each vector gets a descriptor
    /// {vector, stub, ist} in section `r0_isr`.
    static constexpr ::llvm::StringLiteral kInterruptEntry = "native.interrupt_entry";
  }];
}

class Native_Op<string mnemonic, list<Trait> traits = []>
    : Op<Native_Dialect, mnemonic, traits>;

// Machine operations with a global side effect: ordered against every memory
// access and every other such operation (spec 23.3, 24.3).
defvar Ordered = MemoryEffects<[MemRead, MemWrite]>;
// What CPUID reports is a resource of its own (ring0::native::
// CpuidStateResource): CPUID only reads it, and the operations that can
// change it (xsetbv, cr_write, wrmsr) write it besides being Ordered, so
// per-resource analyses (ring0-eqsat) may merge two CPUIDs across plain
// memory accesses but never across one of those.
def Native_CpuidState : Resource<"::ring0::native::CpuidStateResource">;
defvar OrderedCpuidWriter =
    MemoryEffects<[MemRead, MemWrite, MemWrite<Native_CpuidState>]>;

// Per-resource device effects (spec 40.1; ring0::native::PortIoResource,
// MmioResource, TscResource, EntropyResource).  A device read reads and
// changes its device state (read-to-clear registers, FIFO pops); a device
// write changes it and may make the device read memory (a doorbell), so it
// reads memory too.  None writes memory, so per-resource analyses
// (ring0-eqsat) reuse loads across device accesses while device accesses
// keep their order among themselves.  Interrupt-flag, barrier, MSR,
// control-register and descriptor-table operations stay Ordered: they
// delimit critical sections or change how memory is accessed.
def Native_PortIo : Resource<"::ring0::native::PortIoResource">;
def Native_Mmio : Resource<"::ring0::native::MmioResource">;
def Native_Tsc : Resource<"::ring0::native::TscResource">;
def Native_Entropy : Resource<"::ring0::native::EntropyResource">;
defvar PortRead = MemoryEffects<[MemRead<Native_PortIo>, MemWrite<Native_PortIo>]>;
defvar PortWrite = MemoryEffects<[MemRead, MemWrite<Native_PortIo>]>;
defvar MmioRead = MemoryEffects<[MemRead<Native_Mmio>, MemWrite<Native_Mmio>]>;
defvar MmioWrite = MemoryEffects<[MemRead, MemWrite<Native_Mmio>]>;

//===-- Port I/O ---------------------------------------------------------===//

class PortIn<string mnemonic, I width> : Native_Op<mnemonic, [PortRead]> {
  let summary = "port input";
  let arguments = (ins I16:$port);
  let results = (outs width:$value);
  let assemblyFormat = "$port attr-dict";
}
class PortOut<string mnemonic, I width> : Native_Op<mnemonic, [PortWrite]> {
  let summary = "port output";
  let arguments = (ins I16:$port, width:$value);
  let assemblyFormat = "$port `,` $value attr-dict";
}
def Native_InbOp : PortIn<"inb", I8>;
def Native_OutbOp : PortOut<"outb", I8>;
def Native_OutwOp : PortOut<"outw", I16>;
def Native_OutlOp : PortOut<"outl", I32>;

//===-- MMIO -------------------------------------------------------------===//

def Native_MmioLoadOp : Native_Op<"mmio_load", [MmioRead]> {
  let summary = "uncached device register load";
  let description = [{
    One naturally sized `mov` from an uncached device mapping, emitted as
    side-effecting inline assembly with a memory clobber: never merged,
    split, hoisted, treated as loop-invariant or folded into another
    instruction (KVM cannot emulate a VEX-encoded access that traps).
  }];
  let arguments = (ins LLVM_DefaultPointer:$addr);
  let results = (outs AnyTypeOf<[I8, I16, I32, I64]>:$value);
  let assemblyFormat = "$addr attr-dict `:` type($value)";
}
def Native_MmioStoreOp : Native_Op<"mmio_store", [MmioWrite]> {
  let summary = "uncached device register store";
  let arguments = (ins LLVM_DefaultPointer:$addr, AnyTypeOf<[I8, I16, I32, I64]>:$value);
  let assemblyFormat = "$addr `,` $value attr-dict `:` type($value)";
}

//===-- Barriers ---------------------------------------------------------===//

def Native_FenceKind : I32EnumAttr<"FenceKind", "fence kind", [
    I32EnumAttrCase<"compiler", 0>, I32EnumAttrCase<"full", 1>,
    I32EnumAttrCase<"load", 2>, I32EnumAttrCase<"store", 3>]> {
  let cppNamespace = "::ring0::native";
}
def Native_FenceOp : Native_Op<"fence", [Ordered]> {
  let summary = "compiler or CPU memory barrier";
  let arguments = (ins Native_FenceKind:$kind);
  let assemblyFormat = "$kind attr-dict";
}

//===-- CPU identification, MSRs, time -----------------------------------===//

def Native_CpuidOp : Native_Op<"cpuid", [MemoryEffects<[MemRead<Native_CpuidState>]>]> {
  let summary = "CPUID leaf/subleaf";
  let arguments = (ins I32:$leaf, I32:$subleaf);
  let results = (outs I32:$eax, I32:$ebx, I32:$ecx, I32:$edx);
  let assemblyFormat = "$leaf `,` $subleaf attr-dict";
}
def Native_RdmsrOp : Native_Op<"rdmsr", [Ordered]> {
  let arguments = (ins I32:$msr);
  let results = (outs I64:$value);
  let assemblyFormat = "$msr attr-dict";
}
def Native_WrmsrOp : Native_Op<"wrmsr", [OrderedCpuidWriter]> {
  let arguments = (ins I32:$msr, I64:$value);
  let assemblyFormat = "$msr `,` $value attr-dict";
}
def Native_RdtscOp : Native_Op<"rdtsc", [MemoryEffects<[MemRead<Native_Tsc>, MemWrite<Native_Tsc>]>]> {
  let results = (outs I64:$tsc);
  let assemblyFormat = "attr-dict";
}
def Native_XsetbvOp : Native_Op<"xsetbv", [OrderedCpuidWriter]> {
  let arguments = (ins I32:$index, I64:$value);
  let assemblyFormat = "$index `,` $value attr-dict";
}
def Native_RdseedOp : Native_Op<"rdseed", [MemoryEffects<[MemRead<Native_Entropy>, MemWrite<Native_Entropy>]>]> {
  let summary = "hardware seed; ok=false when the entropy source is busy";
  let results = (outs I64:$value, I1:$ok);
  let assemblyFormat = "attr-dict";
}

//===-- Wide division ---------------------------------------------------===//

def Native_Udiv128Op : Native_Op<"udiv128", [NoMemoryEffect]> {
  let summary = "unsigned 128 by 64-bit division: (hi:lo) / d, quotient and remainder";
  let description = [{
    One `div` instruction (RDX:RAX by a 64-bit register).  The caller
    guarantees hi < d, so the quotient fits 64 bits; otherwise the CPU
    raises #DE.  That precondition makes the op not speculatable (it is
    never hoisted above the check that establishes it), but it reads and
    writes no memory.  For a quotient truncated to 64 bits of any 128-bit
    dividend, divide hi first: q = udiv128(hi % d, lo, d).  LLVM has no
    such operation: an `i128` udiv lowers to the compiler runtime's
    __udivti3, which the guest does not link.
  }];
  let arguments = (ins I64:$hi, I64:$lo, I64:$divisor);
  let results = (outs I64:$quotient, I64:$remainder);
  let assemblyFormat = "$hi `,` $lo `by` $divisor attr-dict";
}

//===-- Value barrier -----------------------------------------------------===//

def Native_ValueBarrierOp : Native_Op<"value_barrier",
    [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "the operand, opaque to the optimiser (constant-time code)";
  let description = [{
    Returns `input` unchanged through an empty assembly statement that
    claims to rewrite its register (BoringSSL's value_barrier_w:
    `asm("" : "+r"(x))`), so no optimisation can learn anything about the
    result from the operand: a mask derived from a secret bit stays a mask
    and is never turned into a `select`, a branch or an address-selected
    load.  It emits no instruction, reads no memory and has no side effect,
    so it may be CSE'd with itself or removed when unused.
  }];
  let arguments = (ins AnyTypeOf<[I8, I16, I32, I64]>:$input);
  let results = (outs AnyTypeOf<[I8, I16, I32, I64]>:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

//===-- Interrupt flag and idle ------------------------------------------===//

class Native_Bare<string mnemonic, string sum> : Native_Op<mnemonic, [Ordered]> {
  let summary = sum;
  let assemblyFormat = "attr-dict";
}
def Native_CliOp : Native_Bare<"cli", "disable interrupts">;
def Native_StiOp : Native_Bare<"sti", "enable interrupts">;
def Native_HltOp : Native_Bare<"hlt", "halt until interrupt">;
def Native_PauseOp : Native_Bare<"pause", "spin-wait hint">;
def Native_StiHltOp : Native_Bare<"sti_hlt",
    "enable interrupts and halt in the sti shadow (no lost wakeup)">;
def Native_SaveFlagsOp : Native_Op<"save_flags", [Ordered]> {
  let summary = "read RFLAGS";
  let results = (outs I64:$flags);
  let assemblyFormat = "attr-dict";
}

def Native_IrqSaveOp : Native_Op<"irq_save", [Ordered]> {
  let summary = "read RFLAGS, then disable interrupts";
  let description = [{
    Returns the RFLAGS value from before `cli`; pass it to
    `native.irq_restore` to re-enable interrupts only if they were enabled.
  }];
  let results = (outs I64:$flags);
  let assemblyFormat = "attr-dict";
}
def Native_IrqRestoreOp : Native_Op<"irq_restore", [Ordered]> {
  let summary = "re-enable interrupts if IF (bit 9) is set in saved flags";
  let arguments = (ins I64:$flags);
  let assemblyFormat = "$flags attr-dict";
}

//===-- Descriptor tables and control registers ---------------------------===//

def Native_LgdtOp : Native_Op<"lgdt", [Ordered]> {
  let arguments = (ins LLVM_DefaultPointer:$desc);
  let assemblyFormat = "$desc attr-dict";
}
def Native_LidtOp : Native_Op<"lidt", [Ordered]> {
  let arguments = (ins LLVM_DefaultPointer:$desc);
  let assemblyFormat = "$desc attr-dict";
}
def Native_LtrOp : Native_Op<"ltr", [Ordered]> {
  let arguments = (ins I16:$selector);
  let assemblyFormat = "$selector attr-dict";
}
def Native_ReloadSegmentsOp : Native_Op<"reload_segments", [Ordered]> {
  let summary = "reload CS (far return), DS, ES and SS";
  let description = [{
    FS and GS are left alone: their 64-bit bases live in MSRs (GS_BASE holds
    the per-CPU block) and loading a selector would clear them.
  }];
  let arguments = (ins I16:$code, I16:$data);
  let assemblyFormat = "$code `,` $data attr-dict";
}
def Native_CrReadOp : Native_Op<"cr_read", [Ordered]> {
  let arguments = (ins ConfinedAttr<I32Attr, [IntIsOneOf<[0, 2, 3, 4, 8]>]>:$reg);
  let results = (outs I64:$value);
  let assemblyFormat = "$reg attr-dict";
}
def Native_CrWriteOp : Native_Op<"cr_write", [OrderedCpuidWriter]> {
  let arguments = (ins ConfinedAttr<I32Attr, [IntIsOneOf<[0, 3, 4, 8]>]>:$reg,
                   I64:$value);
  let assemblyFormat = "$reg `,` $value attr-dict";
}
def Native_InvlpgOp : Native_Op<"invlpg", [Ordered]> {
  let arguments = (ins LLVM_DefaultPointer:$addr);
  let assemblyFormat = "$addr attr-dict";
}
def Native_ClwbOp : Native_Op<"clwb", [Ordered]> {
  let summary = "write back one cache line (persistent memory)";
  let arguments = (ins LLVM_DefaultPointer:$addr);
  let assemblyFormat = "$addr attr-dict";
}
def Native_ClflushOp : Native_Op<"clflush", [Ordered]> {
  let summary = "write back and invalidate one cache line (non-snooping DMA)";
  let arguments = (ins LLVM_DefaultPointer:$addr);
  let assemblyFormat = "$addr attr-dict";
}

//===-- String instructions -------------------------------------------------===//

def Native_RepMovsbOp : Native_Op<"rep_movsb", [Ordered]> {
  let summary = "copy n bytes forward with REP MOVSB";
  let description = [{
    The fast-string copy of CPUs with ERMS / FSRM (Intel SDM vol. 1
    §7.3.9.3); the direction flag is clear by the ABI, so the copy runs
    upward and an overlapping destination above the source is not safe.
  }];
  let arguments = (ins LLVM_DefaultPointer:$dst, LLVM_DefaultPointer:$src,
                   I64:$n);
  let assemblyFormat = "$dst `,` $src `,` $n attr-dict";
}
def Native_RepStosbOp : Native_Op<"rep_stosb", [Ordered]> {
  let summary = "store the byte value n times with REP STOSB";
  let arguments = (ins LLVM_DefaultPointer:$dst, I8:$value, I64:$n);
  let assemblyFormat = "$dst `,` $value `,` $n attr-dict";
}

//===-- Context switch ------------------------------------------------------===//

def Native_ContextSwitchOp : Native_Op<"context_switch", [Ordered]> {
  let summary = "switch stacks, preserving callee-saved registers";
  let description = [{
    Stores rbx, rbp, r12-r15 and rsp of the current thread at `from` and
    resumes the thread whose state is at `to`.  Context layout:
    [rsp, rbx, rbp, r12, r13, r14, r15] (56 bytes).  A fresh context is made
    by `native.context_init`.  Returns when another thread switches back.
  }];
  let arguments = (ins LLVM_DefaultPointer:$from, LLVM_DefaultPointer:$to);
  let assemblyFormat = "$from `,` $to attr-dict";
}
def Native_ContextInitOp : Native_Op<"context_init", [Ordered]> {
  let summary = "prepare a context that starts `entry(arg)` on `stack_top`";
  let arguments = (ins LLVM_DefaultPointer:$ctx, LLVM_DefaultPointer:$stack_top,
                   LLVM_DefaultPointer:$entry, I64:$arg);
  let assemblyFormat = "$ctx `,` $stack_top `,` $entry `,` $arg attr-dict";
}

//===-- Compiler-generated entry code ---------------------------------------===//

def Native_BootEntryOp : Native_Op<"boot_entry", []> {
  let summary = "PVH ELF note and 32-bit entry that enters long mode";
  let description = [{
    Emits the Xen PVH note, the 32-bit `pvh_entry` symbol, a 4 GiB 2 MiB-page
    identity map, the boot GDT and long-mode switch, then calls `kernel(rbx)`
    on a `stack_size`-byte boot stack with a 16-byte aligned RSP.
  }];
  let arguments = (ins FlatSymbolRefAttr:$kernel, I64Attr:$stack_size);
  let assemblyFormat = "$kernel `stack` $stack_size attr-dict";
  let hasVerifier = 1;
}
def Native_ApTrampolineOp : Native_Op<"ap_trampoline", []> {
  let summary = "16-bit SIPI trampoline that brings an AP to long mode";
  let description = [{
    Emits `ap_trampoline` (copied by the BSP to `base`, a 4 KiB-aligned
    address below 1 MiB) and `ap_trampoline_end`.  The BSP stores CR3 at
    base+0x7F0 and each AP's stack top at base+0x800+8*apic_id (its initial
    xAPIC id, CPUID.1:EBX[31:24]) before the SIPIs; every AP may run the
    trampoline at once and calls `entry()` on its own stack.
  }];
  let arguments = (ins FlatSymbolRefAttr:$entry, I64Attr:$base);
  let assemblyFormat = "$entry `at` $base attr-dict";
  let hasVerifier = 1;
}

#endif
