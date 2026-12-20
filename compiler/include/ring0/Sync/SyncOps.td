#ifndef RING0_SYNC_OPS
#define RING0_SYNC_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def Sync_Dialect : Dialect {
  let name = "sync";
  let summary = "Shared-object reclamation scopes, protections and retirement";
  let description = [{
    The beginning and end of a protected traversal, each protected load and
    each retirement, as operations on one reclamation scheme (spec 39.4):
    `hazard` is Michael's hazard pointers (guest/sync/hazard.mlir, one
    global domain), `crystal` is Nikolaev and Ravindran's Crystalline-L
    (guest/sync/crystal.mlir, one domain per pool, the domain an operand).
    A record belongs to the task that acquired it, never to a CPU.
    Ordinary loads and stores between the operations stay ordinary.
    ring0-lower-sync elides protections whose source cannot hold a
    retirable object, coalesces adjacent scopes, batches retirement and
    lowers what remains to the runtime calls.
  }];
  let cppNamespace = "::ring0::sync";
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}

def Sync_Scheme : I32EnumAttr<"Scheme", "reclamation scheme", [
    I32EnumAttrCase<"hazard", 0>, I32EnumAttrCase<"crystal", 1>]> {
  let cppNamespace = "::ring0::sync";
}

// Every op reads and writes memory as a whole: a protection publishes with
// a seq_cst store and validates with a seq_cst reload, so no memory access
// may move across it in either direction; a retirement hands the object
// to the reclaimer, so no access to it may move below.
class Sync_Op<string mnemonic, list<Trait> traits = []>
    : Op<Sync_Dialect, mnemonic,
         !listconcat(traits, [MemoryEffects<[MemRead, MemWrite]>])> {
  let hasVerifier = 1;
}

def Sync_AcquireOp : Sync_Op<"acquire"> {
  let summary = "a reclamation record for the calling task (null: none left)";
  let description = [{
    Starts a protected scope: a record of the scheme (of `domain` for
    `crystal`) with every slot empty, owned by the calling task until
    `sync.release`.  Null when the scheme's record limit is reached.
  }];
  let arguments = (ins Sync_Scheme:$scheme,
                   Optional<LLVM_DefaultPointer>:$domain);
  let results = (outs LLVM_DefaultPointer:$record);
  let assemblyFormat = "$scheme (`(` $domain^ `)`)? attr-dict";
}

def Sync_ProtectOp : Sync_Op<"protect"> {
  let summary = "load the shared pointer at `src` and protect it in a slot";
  let description = [{
    Returns *src, published in slot `slot` of `record` such that the
    object it names is not reclaimed while the slot keeps it (hazard: the
    pointer is stored seq_cst and *src re-read until both agree; crystal:
    the slot reserves an era no earlier than the object's birth).  The
    protection covers exactly the returned pointer: a result without uses
    protects nothing the program can reach.
  }];
  let arguments = (ins Sync_Scheme:$scheme,
                   Optional<LLVM_DefaultPointer>:$domain,
                   LLVM_DefaultPointer:$record, I64:$slot,
                   LLVM_DefaultPointer:$src);
  let results = (outs LLVM_DefaultPointer:$result);
  let assemblyFormat = [{
    $scheme (`(` $domain^ `)`)? $record `[` $slot `]` `,` $src attr-dict
  }];
}

def Sync_ClearOp : Sync_Op<"clear"> {
  let summary = "end the protection of one hazard slot";
  let description = [{
    `hazard` only: the slot stops naming its pointer (release store).  An
    era reservation (`crystal`) ends with the slot's next protection or the
    record's release.
  }];
  let arguments = (ins Sync_Scheme:$scheme,
                   Optional<LLVM_DefaultPointer>:$domain,
                   LLVM_DefaultPointer:$record, I64:$slot);
  let assemblyFormat = [{
    $scheme (`(` $domain^ `)`)? $record `[` $slot `]` attr-dict
  }];
}

def Sync_DupOp : Sync_Op<"dup"> {
  let summary = "slot `to` protects what slot `from` protects";
  let description = [{
    `crystal` only: copies `from`'s era reservation to `to` (SCOT's dup,
    Arovi and Nikolaev, PPoPP 2026), so a pointer protected through `from`
    stays protected once `from` moves on.
  }];
  let arguments = (ins Sync_Scheme:$scheme,
                   Optional<LLVM_DefaultPointer>:$domain,
                   LLVM_DefaultPointer:$record, I64:$from, I64:$to);
  let assemblyFormat = [{
    $scheme (`(` $domain^ `)`)? $record `[` $from `]` `to` ` ` `[` $to `]`
    attr-dict
  }];
}

def Sync_ReleaseOp : Sync_Op<"release"> {
  let summary = "end every protection of the record and give it back";
  let arguments = (ins Sync_Scheme:$scheme,
                   Optional<LLVM_DefaultPointer>:$domain,
                   LLVM_DefaultPointer:$record);
  let assemblyFormat = "$scheme (`(` $domain^ `)`)? $record attr-dict";
}

def Sync_RetireOp : Sync_Op<"retire", [AttrSizedOperandSegments]> {
  let summary = "hand an unlinked object to the reclaimer";
  let description = [{
    The object is unreachable from shared memory; `fn(object)` frees it
    once no protection can still name it.  `node` is the scheme's link
    embedded in the object (`@hp_node`, `@cr_node`).  `hazard` names the
    object; `crystal` took it from `cr_birth`, which stamped the node.
    Retirement may be delayed (batched), never advanced.
  }];
  let arguments = (ins Sync_Scheme:$scheme,
                   Optional<LLVM_DefaultPointer>:$domain,
                   LLVM_DefaultPointer:$node,
                   Optional<LLVM_DefaultPointer>:$object,
                   LLVM_DefaultPointer:$fn);
  let assemblyFormat = [{
    $scheme (`(` $domain^ `)`)? $node (`object` $object^)? `fn` $fn attr-dict
  }];
}

#endif
