#ifndef RING0_DATA_OPS
#define RING0_DATA_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "ring0/Interfaces.td"

def Data_Dialect : Dialect {
  let name = "data";
  let summary = "Persistent commits, batched edits, publication, durability, views and encoded data";
  let description = [{
    `data.cow_commit` makes every change staged on a store shard durable
    with the store's ordered commit (data and copy-on-write tree nodes,
    flush, commit record, flush).  Extent encode/decode carry the codec as
    an attribute, so each lowers to a direct call of the single library
    implementation (raw copies lower inline).  Codec ids are those of the
    store's extent descriptors (guest/store/extent.mlir).
  }];
  let cppNamespace = "::ring0::data";
}

class Data_Op<string mnemonic, list<Trait> traits = []>
    : Op<Data_Dialect, mnemonic, traits>;

def Data_Codec : I32EnumAttr<"Codec", "extent codec", [
    I32EnumAttrCase<"raw", 0>, I32EnumAttrCase<"lz4", 1>,
    I32EnumAttrCase<"zstd", 2>]> {
  let cppNamespace = "::ring0::data";
}

def Data_CowCommitOp : Data_Op<"cow_commit", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "durably commit shard `shard` of the mounted store; 0 or -errno";
  let arguments = (ins LLVM_DefaultPointer:$store, I64:$shard);
  let results = (outs I64:$status);
  let assemblyFormat = "$store `,` $shard attr-dict";
}
def Data_ExtentEncodeOp : Data_Op<"extent_encode", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "encode len bytes of src into dst (cap bytes); stored length or negative";
  let description = [{
    Returns the encoded length, -1 when the output does not fit in `cap`,
    or another negative codec error (zstd: -7 out of work memory).  `level`
    selects the compression level: LZ4 1..9 (default 1, the fast matcher;
    2..9 hash chains searching 2^(level-1) candidates), Zstandard 1..22
    (default 3); raw takes none.
  }];
  let arguments = (ins Data_Codec:$codec, LLVM_DefaultPointer:$dst, I64:$cap,
                   LLVM_DefaultPointer:$src, I64:$len,
                   OptionalAttr<ConfinedAttr<I32Attr, [IntMinValue<1>,
                                                       IntMaxValue<22>]>>:$level);
  let results = (outs I64:$stored);
  let assemblyFormat =
      "$codec (`level` $level^)? $dst `,` $cap `,` $src `,` $len attr-dict";
  let hasVerifier = 1;
}
def Data_ExtentDecodeOp : Data_Op<"extent_decode", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "decode len bytes of src into dst (cap bytes); logical length or negative";
  let description = [{
    Returns the decoded length, or a negative error for malformed input or
    output beyond `cap` (raw: -1 when len > cap).
  }];
  let arguments = (ins Data_Codec:$codec, LLVM_DefaultPointer:$dst, I64:$cap,
                   LLVM_DefaultPointer:$src, I64:$len);
  let results = (outs I64:$logical);
  let assemblyFormat = "$codec $dst `,` $cap `,` $src `,` $len attr-dict";
}


//===-- batched edits, publication, durability, views (spec 34) ---------===//

def Data_EditOp : Data_Op<"edit", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "apply a sorted batch of records to a CoW B+tree";
  let description = [{
    `n` records of a 24-byte key (three native u64 words) and the tree's
    value, keys strictly ascending, inserted or replaced in one batch: one
    root-to-leaf walk per touched leaf, each changed ancestor copied once
    (spec 34.2).  Returns the number of new keys, -EINVAL (nothing applied)
    for unsorted keys, or another negative errno (the records before the
    failing one applied).  The edit is visible to readers of the shard once
    its lock is released and durable with the shard's next commit.
  }];
  let arguments = (ins LLVM_DefaultPointer:$tree, LLVM_DefaultPointer:$records,
                   I64:$n);
  let results = (outs I64:$status);
  let assemblyFormat = "$tree `,` $records `,` $n attr-dict";
  let hasVerifier = 1;
}
def Data_PublishOp : Data_Op<"publish", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "publish every shard's current roots in a checkpoint";
  let description = [{
    Quiesces every shard's commit queue and writes the checkpoint block
    holding all shard roots and the alternate superblock slot (spec 34.4:
    publication of the new roots is a step of its own); 0 or -errno.
  }];
  let arguments = (ins LLVM_DefaultPointer:$store);
  let results = (outs I64:$status);
  let assemblyFormat = "$store attr-dict";
}
def Data_DurableOp : Data_Op<"durable", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "wait until everything staged on every shard is durable";
  let description = [{
    Moves the store's durability frontier past every change staged so far:
    commits every shard (each commit acknowledged only once its record is
    durable), then publishes a checkpoint; 0 or the first -errno.
  }];
  let arguments = (ins LLVM_DefaultPointer:$store);
  let results = (outs I64:$status);
  let assemblyFormat = "$store attr-dict";
}
def Data_ViewDeltaOp : Data_Op<"view_delta", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "the objects a view gained or changed between two times";
  let description = [{
    The incremental delta of the time view: every live object whose head
    changed at a time in [since, until], oldest first, at most `max`, into
    the u64 arrays `oids` and `times`; the count or -errno.  A consumer
    keeping a derived view applies the delta instead of rescanning the
    store; a full batch continues from the last time.
  }];
  let arguments = (ins LLVM_DefaultPointer:$store, I64:$since, I64:$until,
                   LLVM_DefaultPointer:$oids, LLVM_DefaultPointer:$times,
                   I64:$max);
  let results = (outs I64:$count);
  let assemblyFormat =
      "$store `,` $since `to` $until `into` $oids `,` $times `max` $max attr-dict";
  let hasVerifier = 1;
}

//===-- encoded execution (spec 41.3) -----------------------------------===//

def Data_Encoding : I32EnumAttr<"Encoding", "encoded representation", [
    I32EnumAttrCase<"attr_blob", 0>]> {
  let cppNamespace = "::ring0::data";
}
def Data_EncodedMatchOp : Data_Op<"encoded_match", [MemoryEffects<[MemRead, MemWrite]>,
    Ring0_EncodedAccessOpInterface]> {
  let summary = "evaluate a value predicate on one entry of an encoded record without decoding it";
  let description = [{
    `attr_blob`: the attribute blob of guest/store/attr.mlir (varint count;
    per entry a delta-coded key id, a kind byte and a varint- or
    length-prefixed payload; decimals in a trailing ALP column).  Finds key
    id `key` by summing the deltas and skipping payloads by their encoded
    lengths, and compares in place: a string against `lo` byte for byte
    (equality: the encoding is injective, so equal values have equal
    bytes), an integer by decoding that one varint against [lo, hi].
    Returns 1 match (the entry decoded alone into the `@attr_val` `out`, a
    string pointing into the blob), 0 no match or key absent, 2 when the
    entry is a decimal (stored in the ALP column: the caller decodes), or
    -EBADMSG for a malformed blob.  `lo`/`hi` are `@attr_val` records (hi
    null: equality; lo null: any value).  Lowers to the encoding's guest
    evaluator, `attr_blob_match(encoded, len, key, lo, hi, out)`.
  }];
  let arguments = (ins Data_Encoding:$encoding, LLVM_DefaultPointer:$encoded,
                   I64:$len, I64:$key, LLVM_DefaultPointer:$lo,
                   LLVM_DefaultPointer:$hi, LLVM_DefaultPointer:$out);
  let results = (outs I64:$result);
  let assemblyFormat =
      "$encoding $encoded `,` $len `key` $key `in` $lo `,` $hi `into` $out attr-dict";
  let extraClassDeclaration = [{
    ::llvm::StringRef getEncodingName() { return stringifyEncoding(getEncoding()); }
    // Strings are length-prefixed bytes and integers zigzag varints: both
    // injective, neither order-preserving bytewise.
    bool isEqualityOnEncoded() { return true; }
    bool isOrderOnEncoded() { return false; }
  }];
}

#endif
