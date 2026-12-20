#ifndef RING0_IO_OPS
#define RING0_IO_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def IO_Dialect : Dialect {
  let name = "io";
  let summary = "Device ordering, DMA direction, virtqueues and scatter-gather spans";
  let description = [{
    Queue operations take the negotiated ring layout as an `i1` operand
    (`packed`: true for the packed layout, false for split); the lowering
    emits one branch per op to the split or packed ring implementation.
    `io.vq_publish` orders every prior store to descriptors and buffers
    before the available index / descriptor flags become visible (release).

    Device observation (spec 40.2) is stated, not implied: `io.device_fence`
    names the order it enforces and the memory domain the device observes,
    and its lowering picks the cheapest x86 sequence that gives it;
    `io.dma_map_sg` names which elements the device reads and which it
    writes.  Requests go through `io.submit` / `io.notify` / `io.complete`
    (submission with a completion token, doorbell, completion delivery).
    Scatter-gather lists are `!io.sg<N>` span values holding at most N
    elements on the stack (ring0-lower-span).
  }];
  let cppNamespace = "::ring0::io";
  let useDefaultTypePrinterParser = 1;
}

class IO_Op<string mnemonic, list<Trait> traits = []>
    : Op<IO_Dialect, mnemonic, traits>;

//===-- device ordering and DMA direction ------------------------------===//

def IO_Order : I32EnumAttr<"Order", "order a device must observe", [
    I32EnumAttrCase<"store_store", 0>, I32EnumAttrCase<"load_load", 1>,
    I32EnumAttrCase<"store_load", 2>]> {
  let cppNamespace = "::ring0::io";
}
// The memory the device (or the persistence domain) observes:
//   coherent         write-back memory the device snoops (dma_alloc_coherent
//                    rings, streaming mappings: x86 DMA is cache-coherent)
//   write_combining  WC mappings (host-visible GPU blobs): stores are weakly
//                    ordered in the WC buffers until an SFENCE
//   uncached         UC MMIO
//   persistent       persistent memory after CLWB: the write-backs are
//                    ordered by SFENCE
def IO_Domain : I32EnumAttr<"Domain", "memory domain a device observes", [
    I32EnumAttrCase<"coherent", 0>, I32EnumAttrCase<"write_combining", 1>,
    I32EnumAttrCase<"uncached", 2>, I32EnumAttrCase<"persistent", 3>]> {
  let cppNamespace = "::ring0::io";
}

def IO_DeviceFenceOp : IO_Op<"device_fence", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "order memory accesses as a device observes them";
  let description = [{
    Every access of the first kind before the fence is observed by the
    device (or made durable, `persistent`) before every access of the
    second kind after it.  The lowering emits only what x86 needs for the
    domain: TSO keeps store-store and load-load order on coherent and
    uncached memory (a compiler fence), store-load order needs MFENCE,
    write-combining stores and CLWB write-backs need SFENCE.  Loads are
    meaningless for `persistent` (the verifier rejects them).
  }];
  let arguments = (ins IO_Order:$order, IO_Domain:$domain);
  let assemblyFormat = "$order $domain attr-dict";
  let hasVerifier = 1;
}

def IO_DmaMapSgOp : IO_Op<"dma_map_sg", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "map a scatter list for the device: device-read then device-written elements";
  let description = [{
    Maps the first `to_device` elements of `sg` device-readable
    (DMA_TO_DEVICE) and the next `from_device` elements device-writable
    (DMA_FROM_DEVICE), writing their device addresses to `dsg`; 0 or a
    negative errno.  Without `from_device` every element is device-read.
  }];
  let arguments = (ins LLVM_DefaultPointer:$dev, LLVM_DefaultPointer:$sg,
                   I64:$to_device, Optional<I64>:$from_device,
                   LLVM_DefaultPointer:$dsg);
  let results = (outs I64:$status);
  let assemblyFormat =
      "$dev `,` $sg `to_device` $to_device (`from_device` $from_device^)? "
      "`into` $dsg attr-dict";
  let hasVerifier = 1;
}

//===-- virtqueues -----------------------------------------------------===//

def IO_VqPublishOp : IO_Op<"vq_publish", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "make the chain starting at `head` available to the device";
  let arguments = (ins LLVM_DefaultPointer:$queue, I16:$head, I1:$packed);
  let assemblyFormat = "$queue `,` $head `,` $packed attr-dict";
}
def IO_VqKickOp : IO_Op<"vq_kick", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "decide (event suppression) whether the device must be notified; true: ring the doorbell";
  let description = [{
    Reads the device's event suppression (EVENT_IDX or the no-notify flag)
    after a store-load fence and returns whether the chains published since
    the last kick need a notification.  The caller rings the doorbell (an
    MMIO exit) itself, so it may do that after releasing the queue's lock
    (Linux's virtqueue_kick_prepare / virtqueue_notify split).
  }];
  let arguments = (ins LLVM_DefaultPointer:$queue, I1:$packed);
  let results = (outs I1:$notify);
  let assemblyFormat = "$queue `,` $packed attr-dict";
}
def IO_VqReapOp : IO_Op<"vq_reap", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "consume one used element; ok=false when none is pending";
  let arguments = (ins LLVM_DefaultPointer:$queue, I1:$packed);
  let results = (outs I16:$head, I32:$len, I1:$ok);
  let assemblyFormat = "$queue `,` $packed attr-dict";
}

//===-- requests -------------------------------------------------------===//

def IO_SubmitOp : IO_Op<"submit", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "post a request on a virtqueue with its completion token";
  let description = [{
    Posts the `out` device-readable then `in` device-writable elements of
    the scatter list `sg` as one request on queue `vq` (mapped for the
    device while in flight); the queue's completion callback later receives
    `token` and the used length.  Returns 0 or a negative errno.  With
    `notify` the device is notified once the request is posted (the
    doorbell rung when its event suppression asks for it); without it the
    caller batches requests and notifies with `io.notify`.
  }];
  let arguments = (ins LLVM_DefaultPointer:$vq, LLVM_DefaultPointer:$sg,
                   I64:$out, I64:$in, I64:$token, UnitAttr:$notify);
  let results = (outs I64:$status);
  let assemblyFormat =
      "$vq `,` $sg `out` $out `in` $in `token` $token (`notify` $notify^)? attr-dict";
  let hasVerifier = 1;
}
def IO_NotifyOp : IO_Op<"notify", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "notify the device of the requests posted on a queue";
  let assemblyFormat = "$vq attr-dict";
  let arguments = (ins LLVM_DefaultPointer:$vq);
}
def IO_CompleteOp : IO_Op<"complete", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "deliver a request's result to its waiter";
  let description = [{
    Stores `result` in the waiter (a `@vq_waiter`), signals it and marks it
    done, waking the task or continuation waiting on it.
  }];
  let arguments = (ins LLVM_DefaultPointer:$waiter, I64:$result);
  let assemblyFormat = "$waiter `,` $result attr-dict";
}

//===-- scatter-gather spans --------------------------------------------===//

def IO_SgType : TypeDef<IO_Dialect, "Sg"> {
  let mnemonic = "sg";
  let summary = "scatter-gather span: at most N {addr, len} elements on the stack";
  let description = [{
    A list of `@sg` elements built by `io.sg_push`, with storage for
    `capacity` elements in the enclosing function's frame.  Span values are
    linear: `io.sg_push` consumes its operand at most once on every path
    (the branches of an `scf.if` may each consume it), never inside a loop,
    and the reads `io.sg_len` / `io.sg_data` must come before it is
    consumed.  So every push runs at most once per `io.sg_new`, and
    ring0-lower-span rejects a chain with more push sites than `capacity`:
    the list provably fits its storage, with no run-time check and no heap.
  }];
  let parameters = (ins "unsigned":$capacity);
  let assemblyFormat = "`<` $capacity `>`";
  let genVerifyDecl = 1;
}

def IO_SgNewOp : IO_Op<"sg_new", [MemoryEffects<[MemAlloc<AutomaticAllocationScopeResource>]>]> {
  let summary = "an empty span with its storage on the stack";
  let results = (outs IO_SgType:$span);
  let assemblyFormat = "attr-dict `:` type($span)";
}
def IO_SgPushOp : IO_Op<"sg_push", [MemoryEffects<[MemRead, MemWrite]>,
    AllTypesMatch<["span", "result"]>]> {
  let summary = "append {addr, len}";
  let arguments = (ins IO_SgType:$span, LLVM_DefaultPointer:$addr, I64:$len);
  let results = (outs IO_SgType:$result);
  let assemblyFormat = "$span `,` $addr `,` $len attr-dict `:` type($span)";
  let hasVerifier = 1;
}
def IO_SgLenOp : IO_Op<"sg_len", [MemoryEffects<[MemRead]>]> {
  let summary = "number of elements";
  let arguments = (ins IO_SgType:$span);
  let results = (outs I64:$len);
  let assemblyFormat = "$span attr-dict `:` type($span)";
}
def IO_SgDataOp : IO_Op<"sg_data", [MemoryEffects<[MemRead]>]> {
  let summary = "the elements as a contiguous @sg array (valid in the enclosing function)";
  let arguments = (ins IO_SgType:$span);
  let results = (outs LLVM_DefaultPointer:$elems);
  let assemblyFormat = "$span attr-dict `:` type($span)";
}

#endif
