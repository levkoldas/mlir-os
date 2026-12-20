#ifndef RING0_LAYOUT_OPS
#define RING0_LAYOUT_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Dialect/LLVMIR/LLVMEnums.td"

def Layout_Dialect : Dialect {
  let name = "layout";
  let summary = "Named record layouts and constants shared across guest modules";
  let description = [{
    Records and constants are declared once in the definition modules under
    `guest/layout/` and referenced by name (`@S::f`, `@NAME`) from code.
    `ring0-lower-layout{defs=<dir>}` loads every definition module, computes
    natural C layouts (each field at the next multiple of its alignment;
    struct alignment = max(field alignments, `align`); size rounded up to
    the alignment) and lowers every reference to a constant byte offset.
    Layout computation is one memoised post-order walk over the struct
    graph, O(total fields); reference resolution is an O(1) hash lookup.
  }];
  let cppNamespace = "::ring0::layout";
  let extraClassDeclaration = [{
    /// The definitions ring0-lower-layout loaded from the defs directory
    /// `defs` and the plan `plan`, memoised for the context's lifetime: every
    /// pass-manager run in one context (r0-lower lowers all guest modules in
    /// one context, on many threads) shares one parse of guest/layout.
    /// `load` runs at most once per key while it succeeds (a null result is
    /// a failure and is not memoised).  Thread-safe.
    std::shared_ptr<::ring0::LayoutDefs>
    getOrLoadDefs(::llvm::StringRef defs, ::llvm::StringRef plan,
                  ::llvm::function_ref<std::shared_ptr<::ring0::LayoutDefs>()> load);

  private:
    ::llvm::sys::SmartMutex<true> defsMutex;
    std::map<std::pair<std::string, std::string>,
             std::shared_ptr<::ring0::LayoutDefs>> defsCache;

  public:
  }];
}

class Layout_Op<string mnemonic, list<Trait> traits = []>
    : Op<Layout_Dialect, mnemonic, traits>;

def Layout_StructOp : Layout_Op<"struct", [Symbol, SymbolTable,
    IsolatedFromAbove, NoTerminator, SingleBlock, HasParent<"::mlir::ModuleOp">]> {
  let summary = "named record of fields in declaration order";
  let description = [{
    `expect_size`, when present, must equal the computed size; `align` raises
    the struct's alignment (and so its size and array stride) to a power of
    two.  `repr` selects the representation: "natural" (default: fields in
    declaration order, each at its natural alignment), "reordered" (natural
    alignment, fields by decreasing alignment: least padding), "packed"
    (fields back to back, struct alignment 1 unless `align`; external
    formats), or "auto": ring0-lower-layout prices the candidates against
    the whole-program field access plan and picks the cheapest (spec 23.4).
    `expect_size` pins the declared layout, so "auto" excludes it.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name,
                   OptionalAttr<StrAttr>:$repr,
                   OptionalAttr<I64Attr>:$align,
                   OptionalAttr<I64Attr>:$expect_size);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    $sym_name (`repr` $repr^)? (`align` $align^)? (`expect_size` $expect_size^)? attr-dict-with-keyword $body
  }];
  let hasVerifier = 1;
}

def Layout_FieldOp : Layout_Op<"field", [Symbol, HasParent<"StructOp">]> {
  let summary = "field of a scalar, pointer or struct type, optionally an inline array";
  let description = [{
    `type` is one of i8, i16, i32, i64, f32, f64, !llvm.ptr; `record` names
    another `layout.struct` instead.  `count` is an integer or the name of a
    `layout.const`.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name,
                   OptionalAttr<TypeAttr>:$type,
                   OptionalAttr<FlatSymbolRefAttr>:$record,
                   OptionalAttr<AnyAttrOf<[I64Attr, FlatSymbolRefAttr]>>:$count);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Layout_ConstOp : Layout_Op<"const", [Symbol, HasParent<"::mlir::ModuleOp">]> {
  let summary = "named i64 constant";
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$value);
  let assemblyFormat = "$sym_name `=` $value attr-dict";
}

def Layout_AddrOp : Layout_Op<"addr", [Pure,
    TypesMatchWith<"result has the base pointer's type", "base", "result", "$_self">]> {
  let summary = "address of field `@S::f` (element `index` of an array field)";
  let arguments = (ins LLVM_AnyPointer:$base, SymbolRefAttr:$field,
                   Optional<I64>:$index);
  let results = (outs LLVM_AnyPointer:$result);
  let assemblyFormat = [{
    $base `,` $field (`[` $index^ `]`)? attr-dict `:` qualified(type($base))
  }];
}

def Layout_LoadOp : Layout_Op<"load"> {
  let summary = "load field `@S::f` (array element `index`) at its natural alignment";
  let arguments = (ins Arg<LLVM_AnyPointer, "", [MemRead]>:$base,
                   SymbolRefAttr:$field, Optional<I64>:$index,
                   OptionalAttr<AtomicOrdering>:$ordering);
  let results = (outs AnyType:$result);
  let assemblyFormat = [{
    $base `,` $field (`[` $index^ `]`)? (`atomic` $ordering^)? attr-dict `:`
    qualified(type($base)) `->` type($result)
  }];
}

def Layout_StoreOp : Layout_Op<"store"> {
  let summary = "store field `@S::f` (array element `index`) at its natural alignment";
  let arguments = (ins AnyType:$value, Arg<LLVM_AnyPointer, "", [MemWrite]>:$base,
                   SymbolRefAttr:$field, Optional<I64>:$index,
                   OptionalAttr<AtomicOrdering>:$ordering);
  let assemblyFormat = [{
    $value `,` $base `,` $field (`[` $index^ `]`)? (`atomic` $ordering^)? attr-dict `:`
    type($value) `,` qualified(type($base))
  }];
}

def Layout_SizeOp : Layout_Op<"size", [Pure]> {
  let summary = "size in bytes of a struct";
  let arguments = (ins FlatSymbolRefAttr:$record);
  let results = (outs I64:$result);
  let assemblyFormat = "$record attr-dict";
}

def Layout_OffsetOp : Layout_Op<"offset", [Pure]> {
  let summary = "byte offset of a field";
  let arguments = (ins SymbolRefAttr:$field);
  let results = (outs I64:$result);
  let assemblyFormat = "$field attr-dict";
}

def Layout_ConstantOp : Layout_Op<"constant", [Pure]> {
  let summary = "value of a layout.const";
  let arguments = (ins FlatSymbolRefAttr:$name);
  let results = (outs I64:$result);
  let assemblyFormat = "$name attr-dict";
}

def Layout_ViewOp : Layout_Op<"view", [Pure, AttrSizedOperandSegments]> {
  let summary = "view raw memory as a strided memref (offset 0, no allocation)";
  let description = [{
    `sizes` and `strides` (in elements) give one entry per dimension of the
    result, whose layout must be strided with offset 0.  Lowered to the
    memref descriptor `{p, p, 0, sizes, strides}`.
  }];
  let arguments = (ins LLVM_DefaultPointer:$base, Variadic<I64>:$sizes,
                   Variadic<I64>:$strides);
  let results = (outs AnyStridedMemRef:$result);
  let assemblyFormat = [{
    $base `sizes` `(` $sizes `)` `strides` `(` $strides `)` attr-dict `:` type($result)
  }];
  let hasVerifier = 1;
}

#endif
