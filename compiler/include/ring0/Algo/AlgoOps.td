#ifndef RING0_ALGO_OPS
#define RING0_ALGO_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def Algo_Dialect : Dialect {
  let name = "algo";
  let summary = "Checksum, digest, AEAD, sort and media kernel operations";
  let description = [{
    Library operations whose variant is a compile-time attribute, so each
    lowers to a direct call of the single guest implementation (CRC-32C
    with the SSE4.2 instruction, CRC-32/IEEE with PCLMULQDQ folding, the
    AES-NI/PCLMULQDQ AES-GCM, the vector 8x8 inverse DCT, ...).  AEADs are
    keyed once: `aead_init` returns a context that records its kind, and
    `aead_seal`/`aead_open` dispatch on it in the guest library.
  }];
  let cppNamespace = "::ring0::algo";
}

class Algo_Op<string mnemonic, list<Trait> traits = []>
    : Op<Algo_Dialect, mnemonic, traits>;

def Algo_CrcKind : I32EnumAttr<"CrcKind", "CRC-32 variant", [
    I32EnumAttrCase<"crc32", 0>, I32EnumAttrCase<"crc32c", 1>]> {
  let cppNamespace = "::ring0::algo";
}
def Algo_CrcOp : Algo_Op<"crc", [MemoryEffects<[MemRead]>]> {
  let summary = "CRC-32 over a buffer, continuing from `seed`";
  let description = [{
    `crc32` is CRC-32/IEEE (polynomial 0x04C11DB7, reflected, as in
    Ethernet, gzip and PNG); `crc32c` is CRC-32C (Castagnoli, 0x1EDC6F41,
    reflected, as in iSCSI and the store).  `seed` is the CRC of the
    preceding bytes (0 for none); the result is the finished CRC.  Large
    buffers are checksummed in parallel chunks combined by GF(2)
    polynomial multiplication (`guest/lib/crc`); inside a continuation
    ring0-expand-work runs the parallel entry as a group child task the
    frame suspends on when `crc_par_chunks` asks for more than one chunk,
    and the sequential kernel inline otherwise.
  }];
  let arguments = (ins Algo_CrcKind:$kind, I32:$seed,
                   LLVM_DefaultPointer:$data, I64:$len);
  let results = (outs I32:$crc);
  let assemblyFormat = "$kind $seed `,` $data `,` $len attr-dict";
}

def Algo_HashKind : I32EnumAttr<"HashKind", "digest", [
    I32EnumAttrCase<"sha256", 0>, I32EnumAttrCase<"sha384", 1>,
    I32EnumAttrCase<"sha512", 2>, I32EnumAttrCase<"blake3", 3>,
    I32EnumAttrCase<"sha3_256", 4>]> {
  let cppNamespace = "::ring0::algo";
}
def Algo_HashOp : Algo_Op<"hash", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "one-shot digest of data into out";
  let description = [{
    Output sizes: sha256 and sha3_256 32 bytes, sha384 48, sha512 64,
    blake3 32.
  }];
  let arguments = (ins Algo_HashKind:$kind, LLVM_DefaultPointer:$out,
                   LLVM_DefaultPointer:$data, I64:$len);
  let assemblyFormat = "$kind $out `,` $data `,` $len attr-dict";
}

def Algo_AeadKind : I32EnumAttr<"AeadKind", "AEAD", [
    I32EnumAttrCase<"aes128gcm", 0>, I32EnumAttrCase<"aes256gcm", 1>,
    I32EnumAttrCase<"chacha20poly1305", 2>]> {
  let cppNamespace = "::ring0::algo";
}
def Algo_AeadInitOp : Algo_Op<"aead_init", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "expand a key into a heap AEAD context; null when out of memory";
  let description = [{
    `key` is 16 bytes for aes128gcm, 32 for aes256gcm and
    chacha20poly1305.  The context holds everything derived from the key
    (the AES round keys and the GHASH powers H^1..H^8 for GCM), computed
    here once, so `aead_seal`/`aead_open` do no per-call key work.  The
    context records its kind; release it with `aead_free`.
  }];
  let arguments = (ins Algo_AeadKind:$kind, LLVM_DefaultPointer:$key);
  let results = (outs LLVM_DefaultPointer:$ctx);
  let assemblyFormat = "$kind $key attr-dict";
}
def Algo_AeadSealOp : Algo_Op<"aead_seal", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "encrypt len bytes into out and append a 16-byte tag; ok=false when len is too long";
  let description = [{
    `ctx` comes from `aead_init`; `nonce` is 12 bytes.  `in` may equal
    `out`.
  }];
  let arguments = (ins LLVM_DefaultPointer:$ctx, LLVM_DefaultPointer:$nonce,
                   LLVM_DefaultPointer:$aad, I64:$aad_len,
                   LLVM_DefaultPointer:$in, I64:$len, LLVM_DefaultPointer:$out);
  let results = (outs I1:$ok);
  let assemblyFormat = "$ctx `,` $nonce `,` $aad `,` $aad_len `,` $in `,` $len `,` $out attr-dict";
}
def Algo_AeadOpenOp : Algo_Op<"aead_open", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "verify the trailing tag in constant time and decrypt; ok=false on mismatch";
  let description = [{
    `in` holds ciphertext || tag and `len` includes the 16-byte tag; on
    success `out` receives len - 16 plaintext bytes, on failure it is not
    written.
  }];
  let arguments = (ins LLVM_DefaultPointer:$ctx, LLVM_DefaultPointer:$nonce,
                   LLVM_DefaultPointer:$aad, I64:$aad_len,
                   LLVM_DefaultPointer:$in, I64:$len, LLVM_DefaultPointer:$out);
  let results = (outs I1:$ok);
  let assemblyFormat = "$ctx `,` $nonce `,` $aad `,` $aad_len `,` $in `,` $len `,` $out attr-dict";
}
def Algo_AeadFreeOp : Algo_Op<"aead_free", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "wipe and release an AEAD context; null is ignored";
  let arguments = (ins LLVM_DefaultPointer:$ctx);
  let assemblyFormat = "$ctx attr-dict";
}

def Algo_SortOp : Algo_Op<"sort", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "sort n u64 keys ascending in place";
  let description = [{
    In-place parallel samplesort (IPS4o) over batch tasks; below its
    measured size threshold, with one CPU, or where the caller may not
    block (no task, interrupts off, preemption disabled) its sequential base
    case sorts on the calling CPU (sorting network, pdqsort or radix sort
    by size).  Inside a continuation (`work.continuation`, which must not
    block its executor) ring0-expand-work runs IPS4o as a group child task
    the frame suspends on from 2 * IPS_STRIPE_MIN keys, and the base case
    inline below.
  }];
  let arguments = (ins LLVM_DefaultPointer:$data, I64:$n);
  let assemblyFormat = "$data `,` $n attr-dict";
}

//===-- media kernels -------------------------------------------------------===//

def Algo_BlockTransformKind : I32EnumAttr<"BlockTransformKind",
    "block transform", [I32EnumAttrCase<"idct8x8_islow", 0>]> {
  let cppNamespace = "::ring0::algo";
}
def Algo_BlockTransformOp : Algo_Op<"block_transform",
    [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "one 8x8 block from coefficients to clamped 8-bit samples";
  let description = [{
    `idct8x8_islow`: dequantises the 64 i16 coefficients at `coef`
    (natural row-major order) by the 64 i32 steps at `quant`, applies the
    separable integer inverse DCT of IJG libjpeg's jidctint.c (Loeffler,
    Ligtenberg and Moschytz, 13-bit constants, 2 fraction bits between the
    passes), adds 128 and clamps to 0..255, and writes 8 rows of 8 bytes at
    `out`, `stride` bytes apart.  A constant stride below 8 is rejected.
  }];
  let arguments = (ins Algo_BlockTransformKind:$kind,
                   LLVM_DefaultPointer:$coef, LLVM_DefaultPointer:$quant,
                   LLVM_DefaultPointer:$out, I64:$stride);
  let assemblyFormat =
      "$kind $coef `,` $quant `,` $out `,` $stride attr-dict";
  let hasVerifier = 1;
}

def Algo_ColorKind : I32EnumAttr<"ColorKind", "colour conversion", [
    I32EnumAttrCase<"ycc_to_rgb", 0>]> {
  let cppNamespace = "::ring0::algo";
}
def Algo_ColorConvertOp : Algo_Op<"color_convert",
    [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "convert n pixels from three sample rows to 0xFFRRGGBB words";
  let description = [{
    `ycc_to_rgb`: full-range Y'CbCr (ITU-T T.871 7, BT.601 coefficients)
    bytes at `c0` (Y'), `c1` (Cb), `c2` (Cr) to opaque R'G'B' words at
    `out`, with IJG libjpeg's 16.16 fixed-point rounding and clamping.  A
    constant negative `n` is rejected.
  }];
  let arguments = (ins Algo_ColorKind:$kind, LLVM_DefaultPointer:$c0,
                   LLVM_DefaultPointer:$c1, LLVM_DefaultPointer:$c2,
                   LLVM_DefaultPointer:$out, I64:$n);
  let assemblyFormat =
      "$kind $c0 `,` $c1 `,` $c2 `,` $out `,` $n attr-dict";
  let hasVerifier = 1;
}

def Algo_SwizzleKind : I32EnumAttr<"SwizzleKind", "byte-order permutation", [
    I32EnumAttrCase<"rgba_to_bgra", 0>]> {
  let cppNamespace = "::ring0::algo";
}
def Algo_SwizzleOp : Algo_Op<"swizzle", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "permute the bytes of n 4-byte pixels from src into dst";
  let description = [{
    `rgba_to_bgra` exchanges bytes 0 and 2 of every pixel (R, G, B, A
    bytes become the little-endian word 0xAARRGGBB, and back).  `src` may
    equal `dst`.  A constant negative `n` is rejected.
  }];
  let arguments = (ins Algo_SwizzleKind:$kind, LLVM_DefaultPointer:$src,
                   LLVM_DefaultPointer:$dst, I64:$n);
  let assemblyFormat = "$kind $src `,` $dst `,` $n attr-dict";
  let hasVerifier = 1;
}

def Algo_HuffmanKind : I32EnumAttr<"HuffmanKind", "entropy-coded unit", [
    I32EnumAttrCase<"jpeg_block", 0>]> {
  let cppNamespace = "::ring0::algo";
}
def Algo_HuffmanDecodeOp : Algo_Op<"huffman_decode",
    [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "decode one Huffman-coded unit from a bit reader";
  let description = [{
    `jpeg_block`: one sequential-mode block of ITU-T T.81 (F.2.2.1 and
    F.2.2.2) from the JPEG entropy-coded-segment reader `reader`
    (`@jpeg_rd`, guest/layout/jpegpar.mlir) with the DC table `dc` and the
    AC table `ac` (`@jpeg_huff`): all 64 coefficients are written to `blk`
    as i16 in natural order, the DC difference (not yet added to the
    prediction) at index 0.  `status` is 0, or -22 (EINVAL) for a code no
    table entry has or a run past the block's end.  `dc` and `ac` must be
    different values: a table is either a DC or an AC table (B.2.4.2).
  }];
  let arguments = (ins Algo_HuffmanKind:$kind, LLVM_DefaultPointer:$reader,
                   LLVM_DefaultPointer:$dc, LLVM_DefaultPointer:$ac,
                   LLVM_DefaultPointer:$blk);
  let results = (outs I64:$status);
  let assemblyFormat =
      "$kind $reader `,` $dc `,` $ac `,` $blk attr-dict";
  let hasVerifier = 1;
}

#endif
