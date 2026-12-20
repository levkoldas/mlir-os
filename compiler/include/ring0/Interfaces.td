// ring0 op interfaces: the semantic facts the ring0 passes query instead of
// matching op names.
#ifndef RING0_INTERFACES
#define RING0_INTERFACES

include "mlir/IR/OpBase.td"

// Scheduling effect (spec 23.5, 32.5): what an op does to the task or
// continuation that executes it.  ring0-lower-work lowers every `suspends`
// op of a continuation as a coroutine suspension point and rejects
// `blocks` ops there (they would block the executor);
// ring0-insert-yield-checks treats a loop containing a `suspends` op, or a
// `blocks` op, as already yielding.
def Ring0_SchedulingOpInterface : OpInterface<"SchedulingOpInterface"> {
  let cppNamespace = "::ring0";
  let description = [{
    `kind()`: 0 none, 1 suspends (a scheduling point: the continuation
    form suspends, the task form may block), 2 blocks (only valid in a
    stackful task).
  }];
  let methods = [
    InterfaceMethod<"scheduling effect: 0 none, 1 suspends, 2 blocks",
                    "unsigned", "getSchedulingKind", (ins)>,
  ];
  let extraClassDeclaration = [{
    static constexpr unsigned kNone = 0, kSuspends = 1, kBlocks = 2;
  }];
}

// Encoded access (spec 41.3): an op that reads values in an encoded
// representation names the encoding and which predicates evaluate on the
// encoded form without decoding.  The verifier of every implementing op
// and ring0-lower-library ask it.
def Ring0_EncodedAccessOpInterface : OpInterface<"EncodedAccessOpInterface"> {
  let cppNamespace = "::ring0";
  let methods = [
    InterfaceMethod<"name of the encoding", "::llvm::StringRef",
                    "getEncodingName", (ins)>,
    InterfaceMethod<"the encoded buffer", "::mlir::Value", "getEncoded",
                    (ins)>,
    InterfaceMethod<"equality is decided on the encoded bytes",
                    "bool", "isEqualityOnEncoded", (ins)>,
    InterfaceMethod<"order (range predicates) is decided on the encoded "
                    "values", "bool", "isOrderOnEncoded", (ins)>,
  ];
}

#endif
