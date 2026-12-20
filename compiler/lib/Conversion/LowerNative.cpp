// Lowering of the `native` dialect to the LLVM dialect.
//
// Every machine sequence in the guest image originates here: guest sources
// contain no assembly strings (spec 24.2).  Instructions with an LLVM
// intrinsic use it -- port I/O, MSRs, cli/sti and invlpg through the ring0
// intrinsics the patched X86 backend selects and encodes
// (build/llvm-patches/0001); xsetbv, rdtsc, pause, the flags read, the
// fences and clflush through upstream ones -- so the backend's instruction
// selection, register allocation and MC emit them.  The rest become inline
// assembly with exact register constraints and a memory clobber so they
// stay ordered against memory: control-register moves (the backend has no
// register class it can allocate or copy for CRn), cpuid (it writes EBX,
// which the backend may reserve as the base pointer), hlt (a block
// terminator in the backend's model, so it cannot sit inside a block),
// clwb and rdseed (selectable only under per-function target features the
// baseline image does not assume), the descriptor-table loads, the segment
// reload, the conditional sti of irq_restore and REP MOVSB / REP STOSB (no
// LLVM intrinsic exists for the string instructions with a variable count).
//
// Serial: the interrupt stubs, the boot entry and the AP trampoline become one
// module-level assembly string and module globals (and the ring0.asm_uses
// list), built from every handler of the module.  Measured over the 878 guest
// modules of both images (r0-opt --ring0-guest-lowering --mlir-timing, 4
// modules at a time, 2026-12-18): ring0-lower-native took 1.67 s in all,
// against 1.67 s for ring0-keep-asm-uses (which reads one attribute: the per-
// pass floor of pass bookkeeping and the verifier), so its own work is within
// that floor, against 390 ms of r0-lower per module (346.8 s over 890):
// running it per function cannot shorten a build measurably.

#include "Common.h"
#include "ring0/Dialects.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;
namespace native = ring0::native;

namespace ring0 {
#define GEN_PASS_DEF_LOWERNATIVE
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

/// A call of an LLVM intrinsic; `result` is null for a void intrinsic.
/// llvm.x86.ring0.* are the privileged-instruction intrinsics of the
/// patched toolchain (build/llvm-patches/0001): the X86 backend selects
/// them to the instruction itself with its fixed registers modelled, and
/// they read and write memory, so they stay ordered like the memory-
/// clobbering assembly they replace.
Value intrinsic(OpBuilder &b, Location loc, Type result, StringRef name,
                ValueRange args) {
  if (!result) {
    LLVM::CallIntrinsicOp::create(b, loc, b.getStringAttr(name), args);
    return Value();
  }
  return LLVM::CallIntrinsicOp::create(b, loc, result, b.getStringAttr(name),
                                       args)
      .getResult(0);
}

Value asmOp(OpBuilder &b, Location loc, Type result, ValueRange operands,
            StringRef text, StringRef constraints) {
  auto op = LLVM::InlineAsmOp::create(
      b, loc, result ? TypeRange(result) : TypeRange(), operands, text,
      constraints, /*has_side_effects=*/true, /*is_align_stack=*/false,
      LLVM::TailCallKind::None, LLVM::AsmDialectAttr(), ArrayAttr());
  return result ? op.getResult(0) : Value();
}

/// The AT&T `mov` of one MMIO access of `type` (i8..i64): `$0` is the
/// value register and `$1` the address register of a load; a store takes
/// the value in `$0` and the address in `$1`.
std::string mmioMov(Type type, bool store) {
  char suffix = "bwlq"[llvm::Log2_32(type.getIntOrFloatBitWidth() / 8)];
  std::string mov = std::string("mov") + suffix;
  return store ? mov + " $0, ($1)" : mov + " ($1), $0";
}

Value i64c(OpBuilder &b, Location loc, int64_t v) {
  return LLVM::ConstantOp::create(b, loc, b.getI64Type(), v);
}

/// Splits an i64 into (lo, hi) i32 halves.
std::pair<Value, Value> split64(OpBuilder &b, Location loc, Value v) {
  Value lo = LLVM::TruncOp::create(b, loc, b.getI32Type(), v);
  Value sh = LLVM::LShrOp::create(b, loc, v, i64c(b, loc, 32));
  Value hi = LLVM::TruncOp::create(b, loc, b.getI32Type(), sh);
  return {lo, hi};
}

Type structOf(MLIRContext *ctx, ArrayRef<Type> fields) {
  return LLVM::LLVMStructType::getLiteral(ctx, fields);
}

/// Declares or defines a compiler-owned naked linkonce_odr function whose
/// body is a single assembly block.  Identical copies in several modules
/// fold at link time.
LLVM::LLVMFuncOp nakedHelper(SymbolTable &table, StringRef name,
                             LLVM::LLVMFunctionType type, StringRef body) {
  if (auto fn = table.lookup<LLVM::LLVMFuncOp>(name))
    return fn;
  Operation *module = table.getOp();
  MLIRContext *ctx = module->getContext();
  OpBuilder b(ctx);
  Location loc = module->getLoc();
  auto fn = LLVM::LLVMFuncOp::create(b, loc, name, type,
                                     LLVM::Linkage::LinkonceODR);
  table.insert(fn);
  fn.setPassthroughAttr(b.getArrayAttr(
      {StringAttr::get(ctx, "naked"), StringAttr::get(ctx, "noinline"),
       StringAttr::get(ctx, "nounwind")}));
  Block *entry = fn.addEntryBlock(b);
  b.setInsertionPointToStart(entry);
  asmOp(b, loc, Type(), {}, body, "~{memory}");
  LLVM::UnreachableOp::create(b, loc);
  return fn;
}

constexpr StringLiteral kContextSwitch = "__r0_context_switch";
constexpr StringLiteral kTaskStart = "__r0_task_start";

// Context layout: [rsp, rbx, rbp, r12, r13, r14, r15].
constexpr StringLiteral kContextSwitchBody =
    "movq %rbx, 8(%rdi)\n\tmovq %rbp, 16(%rdi)\n\tmovq %r12, 24(%rdi)\n\t"
    "movq %r13, 32(%rdi)\n\tmovq %r14, 40(%rdi)\n\tmovq %r15, 48(%rdi)\n\t"
    "movq %rsp, 0(%rdi)\n\t"
    "movq 0(%rsi), %rsp\n\tmovq 8(%rsi), %rbx\n\tmovq 16(%rsi), %rbp\n\t"
    "movq 24(%rsi), %r12\n\tmovq 32(%rsi), %r13\n\tmovq 40(%rsi), %r14\n\t"
    "movq 48(%rsi), %r15\n\tret";

// A fresh context returns into this with r12 = entry, r13 = argument.
constexpr StringLiteral kTaskStartBody =
    "movq %r13, %rdi\n\tcallq *%r12\n\tud2";

/// The PVH entry (32-bit protected mode, paging off, ebx = start_info).
///
/// CPU variants (build.sh fat images): the link defines two absolute
/// symbols.  r0_variant_v3_entry is the entry of the image's x86-64-v3 copy
/// (0 in that copy itself and in single-variant links); when it is set and
/// CPUID reports every x86-64-v3 feature (leaf 1 ECX: SSE3, SSSE3, FMA,
/// CMPXCHG16B, SSE4.1/4.2, MOVBE, POPCNT, XSAVE, AVX, F16C; leaf 7 EBX:
/// BMI1, AVX2, BMI2; leaf 0x80000001 ECX: LAHF, LZCNT) the entry jumps
/// there with ebx preserved, after printing which copy runs
/// ("r0: cpu x86-64-v3" / "r0: cpu x86-64") on COM1.  r0_variant_avx = 1
/// marks a copy compiled for AVX: it sets CR4.OSXSAVE and XCR0 = x87|SSE|
/// AVX before any compiled code runs (VEX-encoded SSE would fault
/// otherwise); xstate_init later sets the full XCR0.  The AP trampoline
/// does the same per CPU.
std::string bootEntryAsm(StringRef kernel, uint64_t stackSize) {
  return llvm::formatv(
      R"(.section .note.Xen,"a",@note
.balign 4
.long 4
.long 4
.long 18
.asciz "Xen"
.long pvh_entry
.section .bss.r0boot,"aw",@nobits
.balign 4096
r0_boot_pml4: .zero 4096
r0_boot_pdpt: .zero 4096
r0_boot_pd: .zero 16384
.balign 16
.globl r0_boot_stack
.globl r0_boot_stack_top
r0_boot_stack: .zero {1}
r0_boot_stack_top:
.section .rodata.r0boot,"a",@progbits
r0_cpu_v3_msg: .asciz "r0: cpu x86-64-v3\n"
r0_cpu_base_msg: .asciz "r0: cpu x86-64\n"
.balign 8
r0_boot_gdt:
.quad 0
.quad 0x00AF9A000000FFFF
.quad 0x00CF92000000FFFF
.quad 0x00CF9A000000FFFF
r0_boot_gdtr:
.short 31
.long r0_boot_gdt
.section .r0boot,"a",@progbits
.globl pvh_entry
.code32
pvh_entry:
cli
cld
movl $r0_variant_v3_entry, %eax
testl %eax, %eax
jz 5f
movl %ebx, %esi
movl $1, %eax
xorl %ecx, %ecx
cpuid
andl $0x34D83201, %ecx
cmpl $0x34D83201, %ecx
jne 4f
movl $7, %eax
xorl %ecx, %ecx
cpuid
andl $0x128, %ebx
cmpl $0x128, %ebx
jne 4f
movl $0x80000001, %eax
cpuid
andl $0x21, %ecx
cmpl $0x21, %ecx
jne 4f
movl $r0_cpu_v3_msg, %edi
movl $r0_variant_v3_entry, %ebp
jmp 6f
4:
movl $r0_cpu_base_msg, %edi
xorl %ebp, %ebp
6:
movb (%edi), %cl
testb %cl, %cl
jz 7f
movw $0x3fd, %dx
8:
inb %dx, %al
testb $0x20, %al
jz 8b
movw $0x3f8, %dx
movb %cl, %al
outb %al, %dx
incl %edi
jmp 6b
7:
movl %esi, %ebx
testl %ebp, %ebp
jz 5f
jmp *%ebp
5:
movl $r0_boot_pdpt + 3, r0_boot_pml4
movl $r0_boot_pd + 0x0003, r0_boot_pdpt
movl $r0_boot_pd + 0x1003, r0_boot_pdpt + 8
movl $r0_boot_pd + 0x2003, r0_boot_pdpt + 16
movl $r0_boot_pd + 0x3003, r0_boot_pdpt + 24
movl $r0_boot_pd, %edi
movl $0x83, %eax
xorl %edx, %edx
movl $2048, %ecx
1:
movl %eax, (%edi)
movl %edx, 4(%edi)
addl $0x200000, %eax
adcl $0, %edx
addl $8, %edi
decl %ecx
jnz 1b
lgdt r0_boot_gdtr
movl %cr4, %eax
orl $0x620, %eax
movl %eax, %cr4
movl $r0_variant_avx, %eax
testl %eax, %eax
jz 9f
movl %cr4, %eax
orl $0x40000, %eax
movl %eax, %cr4
xorl %ecx, %ecx
movl $7, %eax
xorl %edx, %edx
xsetbv
9:
movl $r0_boot_pml4, %eax
movl %eax, %cr3
movl $0xC0000080, %ecx
rdmsr
orl $0x100, %eax
wrmsr
movl %cr0, %eax
orl $0x80000001, %eax
movl %eax, %cr0
ljmp $0x08, $r0_boot_long
.code64
r0_boot_long:
movl $0x10, %eax
movl %eax, %ds
movl %eax, %es
movl %eax, %ss
movl %eax, %fs
movl %eax, %gs
leaq r0_boot_stack_top(%rip), %rsp
movl %ebx, %edi
movabsq ${0}, %rax
callq *%rax
2:
hlt
jmp 2b
.text
)",
      kernel, stackSize);
}

/// The SIPI trampoline (layout @ap_page, guest/layout/boot.mlir): code in
/// the first 2032 bytes, CR3 at base + 0x7F0, and from base + 0x800 a
/// 256-entry table of stack tops indexed by xAPIC id.  Every AP runs the
/// same copy at once (parallel bring-up, guest/core/cpu.mlir): each reads
/// its initial APIC id (CPUID.1:EBX[31:24]) in long mode and takes its own
/// stack from the table, so no AP touches memory another one writes and no
/// shared real-mode stack or lock is needed (Linux 6.5 needs its
/// trampoline_lock only because its real-mode code uses a stack).
std::string apTrampolineAsm(StringRef entry, uint64_t base) {
  return llvm::formatv(
      R"(.section .rodata.r0ap,"a",@progbits
.balign 16
.globl ap_trampoline
.globl ap_trampoline_end
ap_trampoline:
.code16
cli
cld
xorw %ax, %ax
movw %ax, %ds
lgdtl r0_ap_gdtr - ap_trampoline + {1}
movl %cr0, %eax
orl $1, %eax
movl %eax, %cr0
ljmpl $0x18, $(r0_ap_prot - ap_trampoline + {1})
.code32
r0_ap_prot:
movl $0x10, %eax
movl %eax, %ds
movl %eax, %es
movl %eax, %ss
movl %cr4, %eax
orl $0x620, %eax
movl %eax, %cr4
movl $r0_variant_avx, %eax
testl %eax, %eax
jz 9f
movl %cr4, %eax
orl $0x40000, %eax
movl %eax, %cr4
xorl %ecx, %ecx
movl $7, %eax
xorl %edx, %edx
xsetbv
9:
movl {1} + 0x7F0, %eax
movl %eax, %cr3
movl $0xC0000080, %ecx
rdmsr
orl $0x100, %eax
wrmsr
movl %cr0, %eax
orl $0x80000000, %eax
movl %eax, %cr0
ljmp $0x08, $(r0_ap_long - ap_trampoline + {1})
.code64
r0_ap_long:
movl $0x10, %eax
movl %eax, %ds
movl %eax, %es
movl %eax, %ss
movl %eax, %fs
movl %eax, %gs
movl $1, %eax
xorl %ecx, %ecx
cpuid
shrl $24, %ebx
movq {1} + 0x800(,%rbx,8), %rsp
andq $-16, %rsp
movabsq ${0}, %rax
callq *%rax
3:
hlt
jmp 3b
.balign 8
r0_ap_gdt:
.quad 0
.quad 0x00AF9A000000FFFF
.quad 0x00CF92000000FFFF
.quad 0x00CF9A000000FFFF
r0_ap_gdtr:
.short 31
.long r0_ap_gdt - ap_trampoline + {1}
ap_trampoline_end:
.text
)",
      entry, base);
}

/// Exception vectors for which the CPU pushes an error code (Intel SDM
/// vol. 3A, table 6-1; AMD APM vol. 2, 8.2: #DF #TS #NP #SS #GP #PF #AC #CP
/// #VC #SX).
bool pushesErrorCode(int64_t vector) {
  switch (vector) {
  case 8: case 10: case 11: case 12: case 13: case 14: case 17: case 21:
  case 29: case 30:
    return true;
  default:
    return false;
  }
}

std::string isrStubAsm(StringRef handler, int64_t vector, int64_t ist) {
  std::string s;
  llvm::raw_string_ostream os(s);
  // Not an executable input section, like the boot stub: the stubs have no
  // function symbols, so BOLT, which rewrites .text with the functions it
  // knows, would drop them (build/linker.ld .boot).  BOLT treats the
  // section as data and updates its absolute references to the code it
  // moves, not PC-relative ones, so the handler is called through an
  // absolute address (as the boot stub calls the kernel entry).
  os << ".section .r0isr,\"a\",@progbits\n"
     << ".balign 16\nr0_isr_" << vector << ":\n";
  if (!pushesErrorCode(vector))
    os << "pushq $0\n";
  // Every general register but rsp/rbp is saved (callee-saved ones too, so
  // the frame is a complete crash-dump record); rbp is pushed last and
  // becomes the frame pointer, so a frame-pointer walk from the handler
  // reaches the interrupted rbp at frame - 8.
  // Extended state: XSAVEC (compacted, init optimisation: components in
  // their initial state are not written) when the CPU has it
  // (r0_xsave_kind == 2, guest/core/xstate.mlir), into r0_xsavec_size
  // bytes; else XSAVE into the standard-format area.  Both write only the
  // header's first 8 (XSAVE) or 16 (XSAVEC) bytes and XRSTOR faults
  // unless the rest is zero, so the stub zeroes the header first (in the
  // standard form also XCOMP_BV, which must be 0).  XRSTOR restores
  // either form (XCOMP_BV bit 63 marks the compacted one).  Never XSAVEOPT:
  // its modified optimisation skips components unchanged since the last
  // XRSTOR from the same address, and a stub's area is stack the
  // interrupted code reuses between interrupts (Intel SDM 13.6).
  os << "pushq %rax\npushq %rcx\npushq %rdx\npushq %rsi\npushq %rdi\n"
        "pushq %r8\npushq %r9\npushq %r10\npushq %r11\n"
        "pushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
        "pushq %rbp\nmovq %rsp, %rbp\n"
        "subq r0_xsavec_size(%rip), %rsp\nandq $-64, %rsp\n"
        "xorl %eax, %eax\n";
  for (int off = 512; off < 576; off += 8)
    os << "movq %rax, " << off << "(%rsp)\n";
  os << "movl $-1, %eax\nmovl $-1, %edx\n"
        "cmpq $2, r0_xsave_kind(%rip)\njne 1f\n"
        "xsavec64 (%rsp)\njmp 2f\n1:\nxsave64 (%rsp)\n2:\n"
        "leaq 8(%rbp), %rdi\nmovl $"
     << vector
     << ", %esi\ncld\nmovabsq $" << handler << ", %rax\ncallq *%rax"
     << "\nmovl $-1, %eax\nmovl $-1, %edx\nxrstor64 (%rsp)\n"
        "movq %rbp, %rsp\npopq %rbp\n"
        "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\n"
        "popq %r11\npopq %r10\npopq %r9\npopq %r8\npopq %rdi\npopq %rsi\n"
        "popq %rdx\npopq %rcx\npopq %rax\naddq $8, %rsp\niretq\n"
     << ".section r0_isr,\"a\",@progbits\n.balign 8\n.quad " << vector
     << "\n.quad r0_isr_" << vector << "\n.quad " << ist << "\n.text\n";
  return s;
}


/// Guest globals (guest/core/xstate.mlir) the interrupt stubs read: the
/// save instruction the CPU offers (2: XSAVEC) and the size of the area
/// it writes.
constexpr StringLiteral kXsaveKind = "r0_xsave_kind";
constexpr StringLiteral kXsaveSize = "r0_xsavec_size";

struct LowerNativePass : ring0::impl::LowerNativeBase<LowerNativePass> {
  void runOnOperation() override;
};

void LowerNativePass::runOnOperation() {
  ModuleOp module = getOperation();
  SymbolTable table(module);
  MLIRContext *ctx = &getContext();
  Type i8 = IntegerType::get(ctx, 8),
       i32 = IntegerType::get(ctx, 32), i64 = IntegerType::get(ctx, 64);
  Type ptr = LLVM::LLVMPointerType::get(ctx);
  SmallVector<std::string> moduleAsm;
  // IR symbols the module assembly references by name; recorded in the
  // module attribute ring0.asm_uses, which ring0-keep-asm-uses turns into
  // @llvm.compiler.used once every function is an llvm.func.
  llvm::SetVector<StringRef> asmUses;
  bool failed = false;

  // Interrupt entry functions: one stub per vector.
  for (Operation &op : module.getBody()->getOperations()) {
    auto fn = dyn_cast<FunctionOpInterface>(&op);
    if (!fn)
      continue;
    auto list =
        op.getAttrOfType<ArrayAttr>(native::NativeDialect::kInterruptEntry);
    if (!list)
      continue;
    for (Attribute a : list) {
      auto dict = cast<DictionaryAttr>(a);
      int64_t first = dict.getAs<IntegerAttr>("first").getInt();
      int64_t last = dict.getAs<IntegerAttr>("last").getInt();
      int64_t ist = dict.getAs<IntegerAttr>("ist").getInt();
      for (int64_t v = first; v <= last; ++v)
        moduleAsm.push_back(isrStubAsm(fn.getName(), v, ist));
      asmUses.insert(fn.getName());
      asmUses.insert(kXsaveKind);
      asmUses.insert(kXsaveSize);
    }
    op.removeAttr(native::NativeDialect::kInterruptEntry);
  }

  SmallVector<Operation *> nativeOps;
  module.walk([&](Operation *op) {
    if (isa<native::NativeDialect>(op->getDialect()))
      nativeOps.push_back(op);
  });

  for (Operation *op : nativeOps) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    auto replace = [&](ValueRange vals) {
      op->replaceAllUsesWith(vals);
      op->erase();
    };
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](native::InbOp o) {
          replace(intrinsic(b, loc, i8, "llvm.x86.ring0.inb", {o.getPort()}));
        })
        .Case([&](native::OutbOp o) {
          intrinsic(b, loc, Type(), "llvm.x86.ring0.outb",
                    {o.getPort(), o.getValue()});
          op->erase();
        })
        .Case([&](native::OutwOp o) {
          intrinsic(b, loc, Type(), "llvm.x86.ring0.outw",
                    {o.getPort(), o.getValue()});
          op->erase();
        })
        .Case([&](native::OutlOp o) {
          intrinsic(b, loc, Type(), "llvm.x86.ring0.outl",
                    {o.getPort(), o.getValue()});
          op->erase();
        })
        // Device registers are accessed by one plain MOV through a register
        // address, never by a volatile LLVM load/store: instruction
        // selection may fold a volatile load into its user (e.g. a BMI2
        // `shrx` with a memory operand on x86-64-v3), and a trapped MMIO
        // access is then emulated by the hypervisor, which cannot decode
        // VEX-encoded instructions (KVM: "emulation failure" on PCI ECAM).
        // As in Linux's readl/writel, the access is a side-effecting
        // assembly statement that also clobbers memory, so ordinary memory
        // accesses (descriptors, DMA buffers) stay on their side of it.
        .Case([&](native::MmioLoadOp o) {
          replace(asmOp(b, loc, o.getValue().getType(), {o.getAddr()},
                        mmioMov(o.getValue().getType(), /*store=*/false),
                        "=r,r,~{memory}"));
        })
        .Case([&](native::MmioStoreOp o) {
          asmOp(b, loc, Type(), {o.getValue(), o.getAddr()},
                mmioMov(o.getValue().getType(), /*store=*/true),
                "r,r,~{memory}");
          op->erase();
        })
        .Case([&](native::FenceOp o) {
          switch (o.getKind()) {
          case native::FenceKind::compiler:
            LLVM::FenceOp::create(b, loc, LLVM::AtomicOrdering::seq_cst,
                                  "singlethread");
            break;
          case native::FenceKind::full:
            intrinsic(b, loc, Type(), "llvm.x86.sse2.mfence", {});
            break;
          case native::FenceKind::load:
            intrinsic(b, loc, Type(), "llvm.x86.sse2.lfence", {});
            break;
          case native::FenceKind::store:
            intrinsic(b, loc, Type(), "llvm.x86.sse.sfence", {});
            break;
          }
          op->erase();
        })
        .Case([&](native::CpuidOp o) {
          Value r = asmOp(b, loc, structOf(ctx, {i32, i32, i32, i32}),
                          {o.getLeaf(), o.getSubleaf()}, "cpuid",
                          "={eax},={ebx},={ecx},={edx},{eax},{ecx}");
          SmallVector<Value> vals;
          for (int64_t i = 0; i < 4; ++i)
            vals.push_back(LLVM::ExtractValueOp::create(b, loc, r, i));
          replace(vals);
        })
        .Case([&](native::RdmsrOp o) {
          replace(intrinsic(b, loc, i64, "llvm.x86.ring0.rdmsr", {o.getMsr()}));
        })
        .Case([&](native::WrmsrOp o) {
          auto [lo, hi] = split64(b, loc, o.getValue());
          intrinsic(b, loc, Type(), "llvm.x86.ring0.wrmsr",
                    {o.getMsr(), hi, lo});
          op->erase();
        })
        .Case([&](native::RdtscOp) {
          replace(LLVM::CallIntrinsicOp::create(
                      b, loc, i64, b.getStringAttr("llvm.x86.rdtsc"),
                      ValueRange{})
                      .getResult(0));
        })
        .Case([&](native::XsetbvOp o) {
          auto [lo, hi] = split64(b, loc, o.getValue());
          intrinsic(b, loc, Type(), "llvm.x86.xsetbv",
                    {o.getIndex(), hi, lo});
          op->erase();
        })
        .Case([&](native::RdseedOp) {
          // (value, carry flag as i1)
          Value r = asmOp(b, loc, structOf(ctx, {i64, i8}), {},
                          "rdseed $0\n\tsetc $1",
                          "=r,=r,~{memory},~{flags}");
          Value c = LLVM::ExtractValueOp::create(b, loc, r, 1);
          replace({LLVM::ExtractValueOp::create(b, loc, r, 0),
                   LLVM::TruncOp::create(b, loc, b.getI1Type(), c)});
        })
        .Case([&](native::Udiv128Op o) {
          // divq: RDX:RAX / r64 -> RAX quotient, RDX remainder.  No side
          // effect (a trap only when the caller broke hi < d).
          auto op = LLVM::InlineAsmOp::create(
              b, loc, TypeRange(structOf(ctx, {i64, i64})),
              ValueRange{o.getLo(), o.getHi(), o.getDivisor()}, "divq $4",
              "={rax},={rdx},0,1,r,~{flags}", /*has_side_effects=*/false,
              /*is_align_stack=*/false, LLVM::TailCallKind::None,
              LLVM::AsmDialectAttr(), ArrayAttr());
          Value r = op.getResult(0);
          replace({LLVM::ExtractValueOp::create(b, loc, r, 0),
                   LLVM::ExtractValueOp::create(b, loc, r, 1)});
        })
        .Case([&](native::ValueBarrierOp o) {
          // No side effects and no memory clobber: an opaque copy that
          // costs no instruction.
          auto op = LLVM::InlineAsmOp::create(
              b, loc, TypeRange(o.getType()), ValueRange{o.getInput()}, "",
              "=r,0", /*has_side_effects=*/false, /*is_align_stack=*/false,
              LLVM::TailCallKind::None, LLVM::AsmDialectAttr(), ArrayAttr());
          replace(op.getResult(0));
        })
        .Case([&](native::CliOp) {
          intrinsic(b, loc, Type(), "llvm.x86.ring0.cli", {});
          op->erase();
        })
        .Case([&](native::StiOp) {
          intrinsic(b, loc, Type(), "llvm.x86.ring0.sti", {});
          op->erase();
        })
        .Case([&](native::HltOp) {
          asmOp(b, loc, Type(), {}, "hlt", "~{memory}");
          op->erase();
        })
        .Case([&](native::PauseOp) {
          intrinsic(b, loc, Type(), "llvm.x86.sse2.pause", {});
          op->erase();
        })
        .Case([&](native::StiHltOp) {
          asmOp(b, loc, Type(), {}, "sti\n\thlt", "~{memory}");
          op->erase();
        })
        .Case([&](native::SaveFlagsOp) {
          replace(intrinsic(b, loc, i64, "llvm.x86.flags.read.u64", {}));
        })
        .Case([&](native::IrqSaveOp) {
          Value flags = intrinsic(b, loc, i64, "llvm.x86.flags.read.u64", {});
          intrinsic(b, loc, Type(), "llvm.x86.ring0.cli", {});
          replace(flags);
        })
        .Case([&](native::IrqRestoreOp o) {
          // `sti` only when IF was set; inline, no call.
          asmOp(b, loc, Type(), {o.getFlags()},
                "btq $$9, $0\n\tjnc 1f\n\tsti\n1:",
                "r,~{memory},~{flags}");
          op->erase();
        })
        .Case([&](native::LgdtOp o) {
          asmOp(b, loc, Type(), {o.getDesc()}, "lgdt ($0)", "r,~{memory}");
          op->erase();
        })
        .Case([&](native::LidtOp o) {
          asmOp(b, loc, Type(), {o.getDesc()}, "lidt ($0)", "r,~{memory}");
          op->erase();
        })
        .Case([&](native::LtrOp o) {
          asmOp(b, loc, Type(), {o.getSelector()}, "ltr $0", "r,~{memory}");
          op->erase();
        })
        .Case([&](native::ReloadSegmentsOp o) {
          Value code = LLVM::ZExtOp::create(b, loc, i64, o.getCode());
          asmOp(b, loc, Type(), {code, o.getData()},
                "movw $1, %ds\n\tmovw $1, %es\n\tmovw $1, %ss\n\t"
                "pushq $0\n\tleaq 1f(%rip), %rax\n\tpushq %rax\n\tlretq\n1:",
                "r,r,~{rax},~{memory}");
          op->erase();
        })
        .Case([&](native::CrReadOp o) {
          std::string text = llvm::formatv("movq %cr{0}, $0", o.getReg());
          replace(asmOp(b, loc, i64, {}, text, "=r,~{memory}"));
        })
        .Case([&](native::CrWriteOp o) {
          std::string text = llvm::formatv("movq $0, %cr{0}", o.getReg());
          asmOp(b, loc, Type(), {o.getValue()}, text, "r,~{memory}");
          op->erase();
        })
        .Case([&](native::InvlpgOp o) {
          intrinsic(b, loc, Type(), "llvm.x86.ring0.invlpg", {o.getAddr()});
          op->erase();
        })
        .Case([&](native::ClwbOp o) {
          asmOp(b, loc, Type(), {o.getAddr()}, "clwb ($0)", "r,~{memory}");
          op->erase();
        })
        .Case([&](native::ClflushOp o) {
          intrinsic(b, loc, Type(), "llvm.x86.sse2.clflush", {o.getAddr()});
          op->erase();
        })
        .Case([&](native::RepMovsbOp o) {
          // rdi, rsi and rcx are consumed: tied in/out operands.
          Value d = LLVM::PtrToIntOp::create(b, loc, i64, o.getDst());
          Value s = LLVM::PtrToIntOp::create(b, loc, i64, o.getSrc());
          asmOp(b, loc, structOf(ctx, {i64, i64, i64}), {d, s, o.getN()},
                "rep movsb", "={rdi},={rsi},={rcx},0,1,2,~{memory}");
          op->erase();
        })
        .Case([&](native::RepStosbOp o) {
          Value d = LLVM::PtrToIntOp::create(b, loc, i64, o.getDst());
          asmOp(b, loc, structOf(ctx, {i64, i64}), {d, o.getN(), o.getValue()},
                "rep stosb", "={rdi},={rcx},0,1,{al},~{memory}");
          op->erase();
        })
        .Case([&](native::ContextSwitchOp o) {
          auto fty = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                                 {ptr, ptr});
          auto fn = nakedHelper(table, kContextSwitch, fty, kContextSwitchBody);
          LLVM::CallOp::create(b, loc, fn, ValueRange{o.getFrom(), o.getTo()});
          op->erase();
        })
        .Case([&](native::ContextInitOp o) {
          auto fty = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                                 {});
          auto start = nakedHelper(table, kTaskStart, fty, kTaskStartBody);
          // slot = (top & ~15) - 8 holds the return address; after `ret`
          // rsp is 16-aligned, so the call in __r0_task_start enters
          // `entry` with the SysV alignment.
          Value top = LLVM::PtrToIntOp::create(b, loc, i64, o.getStackTop());
          Value aligned = LLVM::AndOp::create(b, loc, top, i64c(b, loc, -16));
          Value slot = LLVM::SubOp::create(b, loc, aligned, i64c(b, loc, 8));
          Value slotPtr = LLVM::IntToPtrOp::create(b, loc, ptr, slot);
          Value startAddr =
              LLVM::AddressOfOp::create(b, loc, ptr, start.getSymName());
          LLVM::StoreOp::create(b, loc, startAddr, slotPtr, 8);
          Value entryAddr = o.getEntry();
          Value fields[7] = {slotPtr, i64c(b, loc, 0), i64c(b, loc, 0),
                             entryAddr, o.getArg(), i64c(b, loc, 0),
                             i64c(b, loc, 0)};
          for (int i = 0; i < 7; ++i) {
            Value p = LLVM::GEPOp::create(b, loc, ptr, i64, o.getCtx(),
                                          ArrayRef<LLVM::GEPArg>{i});
            LLVM::StoreOp::create(b, loc, fields[i], p, 8);
          }
          op->erase();
        })
        .Case([&](native::BootEntryOp o) {
          moduleAsm.push_back(
              bootEntryAsm(o.getKernel(), o.getStackSize()));
          asmUses.insert(o.getKernel());
          op->erase();
        })
        .Case([&](native::ApTrampolineOp o) {
          moduleAsm.push_back(apTrampolineAsm(o.getEntry(), o.getBase()));
          asmUses.insert(o.getEntry());
          op->erase();
        })
        .Default([&](Operation *o) {
          o->emitOpError("has no native lowering");
          failed = true;
        });
  }
  if (failed)
    return signalPassFailure();
  if (!asmUses.empty()) {
    // The xstate globals live in guest/core/xstate; declare them where
    // only the stubs name them.
    for (StringLiteral g : {kXsaveKind, kXsaveSize})
      if (asmUses.contains(g) && !table.lookup(g)) {
        OpBuilder gb(ctx);
        table.insert(LLVM::GlobalOp::create(
            gb, module.getLoc(), i64, /*isConstant=*/false,
            LLVM::Linkage::External, g, Attribute(), /*alignment=*/8));
      }
    SmallVector<Attribute> refs;
    for (StringRef name : asmUses) {
      if (!table.lookup(name)) {
        module.emitError("symbol '")
            << name << "' named by native code is not declared";
        return signalPassFailure();
      }
      refs.push_back(FlatSymbolRefAttr::get(ctx, name));
    }
    module->setAttr(ring0::kAsmUsesAttr, ArrayAttr::get(ctx, refs));
  }

  if (!moduleAsm.empty()) {
    SmallVector<Attribute> lines;
    if (auto old = module->getAttrOfType<ArrayAttr>(
            LLVM::LLVMDialect::getModuleLevelAsmAttrName()))
      lines.append(old.begin(), old.end());
    for (const std::string &chunk : moduleAsm)
      lines.push_back(StringAttr::get(ctx, chunk));
    module->setAttr(LLVM::LLVMDialect::getModuleLevelAsmAttrName(),
                    ArrayAttr::get(ctx, lines));
  }
}

} // namespace
