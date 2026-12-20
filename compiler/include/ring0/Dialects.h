#ifndef RING0_DIALECTS_H
#define RING0_DIALECTS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/Mutex.h"

#include <map>
#include <memory>
#include <string>

#include "ring0/Interfaces.h.inc"

namespace ring0::native {
/// The processor state CPUID reports (XCR0-, CR4- and MSR-dependent
/// leaves): a memory-effect resource of its own, the root of its own
/// hierarchy and not addressable, so CPUID is a read of it alone and only
/// the instructions that change what it reports (xsetbv, cr_write, wrmsr)
/// order with it; plain loads and stores do not.
struct CpuidStateResource
    : public mlir::SideEffects::Resource::Base<CpuidStateResource> {
  llvm::StringRef getName() const final { return "native.cpuid_state"; }
  mlir::SideEffects::Resource *getParent() const final { return nullptr; }
  bool isAddressable() const final { return false; }
};

/// Device state behind I/O ports (port I/O, spec 40.1).  A port read may
/// change the device (FIFO pops, read-to-clear status) and a port write may
/// make the device read memory, so `native.in*` read and write this
/// resource and `native.out*` write it and read memory; neither writes
/// memory, so loads are reused across them (ring0-eqsat) while every port
/// access keeps its order relative to the others.  Root of its own
/// hierarchy, not addressable.
struct PortIoResource
    : public mlir::SideEffects::Resource::Base<PortIoResource> {
  llvm::StringRef getName() const final { return "native.port_io"; }
  mlir::SideEffects::Resource *getParent() const final { return nullptr; }
  bool isAddressable() const final { return false; }
};

/// Device registers behind uncached MMIO mappings: as PortIoResource for
/// `native.mmio_load` / `native.mmio_store`, which lower to volatile LLVM
/// accesses (LLVM likewise does not order plain memory against them).
struct MmioResource : public mlir::SideEffects::Resource::Base<MmioResource> {
  llvm::StringRef getName() const final { return "native.mmio"; }
  mlir::SideEffects::Resource *getParent() const final { return nullptr; }
  bool isAddressable() const final { return false; }
};

/// The time-stamp counter: every `native.rdtsc` reads and advances it, so
/// two reads are never one value, but a read does not order memory.
struct TscResource : public mlir::SideEffects::Resource::Base<TscResource> {
  llvm::StringRef getName() const final { return "native.tsc"; }
  mlir::SideEffects::Resource *getParent() const final { return nullptr; }
  bool isAddressable() const final { return false; }
};

/// The hardware entropy source (`native.rdseed`): each draw consumes it.
struct EntropyResource
    : public mlir::SideEffects::Resource::Base<EntropyResource> {
  llvm::StringRef getName() const final { return "native.entropy"; }
  mlir::SideEffects::Resource *getParent() const final { return nullptr; }
  bool isAddressable() const final { return false; }
};
} // namespace ring0::native

#include "ring0/Native/NativeOpsDialect.h.inc"
#include "ring0/Native/NativeOpsEnums.h.inc"
#define GET_OP_CLASSES
#include "ring0/Native/NativeOps.h.inc"

#include "ring0/Work/WorkOpsDialect.h.inc"
#include "ring0/Work/WorkOpsEnums.h.inc"
#define GET_OP_CLASSES
#include "ring0/Work/WorkOps.h.inc"

#include "ring0/IO/IOOpsDialect.h.inc"
#include "ring0/IO/IOOpsEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "ring0/IO/IOOpsTypes.h.inc"
#define GET_OP_CLASSES
#include "ring0/IO/IOOps.h.inc"

#include "ring0/Data/DataOpsDialect.h.inc"
#include "ring0/Data/DataOpsEnums.h.inc"
#define GET_OP_CLASSES
#include "ring0/Data/DataOps.h.inc"

#include "ring0/Algo/AlgoOpsDialect.h.inc"
#include "ring0/Algo/AlgoOpsEnums.h.inc"
#define GET_OP_CLASSES
#include "ring0/Algo/AlgoOps.h.inc"

#include "ring0/Render/RenderOpsDialect.h.inc"
#include "ring0/Render/RenderOpsEnums.h.inc"
#define GET_OP_CLASSES
#include "ring0/Render/RenderOps.h.inc"

#include "ring0/Approx/ApproxOpsDialect.h.inc"
#define GET_OP_CLASSES
#include "ring0/Approx/ApproxOps.h.inc"

#include "ring0/Sync/SyncOpsDialect.h.inc"
#include "ring0/Sync/SyncOpsEnums.h.inc"
#define GET_OP_CLASSES
#include "ring0/Sync/SyncOps.h.inc"

namespace ring0 {
/// Loaded layout definitions (ring0-lower-layout, LowerLayout.cpp).
class LayoutDefs;
} // namespace ring0
#include "ring0/Layout/LayoutOpsDialect.h.inc"
#define GET_OP_CLASSES
#include "ring0/Layout/LayoutOps.h.inc"

namespace ring0 {
void registerDialects(mlir::DialectRegistry &registry);
} // namespace ring0

#endif
