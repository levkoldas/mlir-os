// r0-gen: build-time generators that evaluate fixed algorithms on the host and
// emit the results as guest MLIR (LLVM dialect globals and functions),
// built with the MLIR builder, verified, and written only on success.
//
//   r0-gen tables FONT... -o FILE  CRC-32C / CRC-32 IEEE slicing-by-8
//                                tables, IMA ADPCM step and index tables,
//                                the sRGB transfer tables of the canvas,
//                                zstd code and predefined FSE decoding
//                                tables, IPv4 and TCP SYN option header
//                                templates, and the TrueType fonts FONT...
//                                as byte tables (the text renderer's
//                                fallback chain) with
//                                their three-stage glyph-index table
//   r0-gen dnsblock LIST -o FILE resolver blocklist: Xor8 prefilter plus
//                                the exact name table in Eytzinger order
//   r0-gen sdf GRAPH -o FILE     static-rate schedules, buffer sharing,
//                                fusion and modes of an SDF graph
//   r0-gen tests DIR -o FILE     test registry: every public
//                                `@test_*() -> i64` defined under DIR
//   r0-gen certs BUNDLE -o FILE  X.509 trust store from a PEM bundle
//   r0-gen mph TABLE -o FILE     shell command table, per-command usage
//                                lines and minimal perfect hash tables
//   r0-gen fft SIZES -o FILE     mixed-radix FFT plans and twiddle tables
//                                for the listed lengths (Fft.cpp)
//   r0-gen profdump -o FILE      the profile-counter hand-off
//                                r0_prof_dump() of instrumented (PGO)
//                                images
//   r0-gen layoutplan DIR [--exclude DIR] -o FILE
//                                whole-program field access plan for
//                                layout representation selection
//   r0-gen ucd DIR LAYOUT -o FILE  Unicode property tables from the UCD
//                                files in DIR, field layout from LAYOUT
//                                (Ucd.cpp)
//   r0-gen ucdtest DIR -o FILE   Unicode conformance test vectors (Ucd.cpp)
//   r0-gen spirv FILE -o OUT [--spv DIR]
//                                SPIR-V words of the `spirv.module`s in
//                                FILE (serialized, then deserialized and
//                                re-verified; Spirv.cpp)
//   r0-gen ksyms --reserve BYTES -o FILE
//                                the zero-filled .ksyms reservation a
//                                guest link holds
//   r0-gen ksyms ELF --capacity BYTES -o FILE
//                                the bytes of the kernel symbol table of
//                                a linked guest ELF (text symbols,
//                                sorted), zero-padded to BYTES, to write
//                                over its reservation
//   r0-gen abi [--lds SCRIPT] [--unused DIR]... LOWERED.mlir...
//   r0-gen abi [--lds SCRIPT] {--set NAME LOWERED.mlir...}...
//                                cross-module symbol checks (Abi.cpp), per
//                                set (image) with one parse of the shared
//                                modules
//
// Nothing here is linked into the guest except the emitted data and code.

#include "Abi.h"
#include "Fft.h"
#include "Gen.h"
#include "Spirv.h"
#include "Ucd.h"

#include "ring0/Dialects.h"
#include "ring0/Target.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/IR/Threading.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/ToolOutputFile.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <numeric>
#include <queue>
#include <string>
#include <vector>

using namespace mlir;
using llvm::errs;
using llvm::raw_ostream;
using llvm::raw_string_ostream;
using llvm::StringRef;
using llvm::Twine;
using llvm::MemoryBuffer;
namespace sys = llvm::sys;

namespace {

using ring0::gen::Gen;

//===-- tables ----------------------------------------------------------------===//

/// Table for a reflected CRC-32 (LSB-first) with reflected polynomial `rpoly`.
std::vector<int32_t> crcReflected(uint32_t rpoly) {
  std::vector<int32_t> t(256);
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k)
      c = (c >> 1) ^ ((c & 1) ? rpoly : 0);
    t[i] = static_cast<int32_t>(c);
  }
  return t;
}

/// Slicing-by-8 tables for a reflected CRC-32 (Kounavis & Berry, "A
/// Systematic Approach to Building High Performance Software-Based CRC
/// Generators", ISCC 2005): eight consecutive 256-entry tables, table k
/// advancing a byte through k further zero bytes.
std::vector<int32_t> crcReflectedSlice8(uint32_t rpoly) {
  std::vector<int32_t> t0 = crcReflected(rpoly);
  std::vector<int32_t> t(8 * 256);
  std::copy(t0.begin(), t0.end(), t.begin());
  for (size_t k = 1; k < 8; ++k)
    for (size_t i = 0; i < 256; ++i) {
      uint32_t prev = static_cast<uint32_t>(t[(k - 1) * 256 + i]);
      t[k * 256 + i] = static_cast<int32_t>(
          (prev >> 8) ^ static_cast<uint32_t>(t0[prev & 0xFF]));
    }
  return t;
}

/// x^(2^k) mod P for k = 0..31 for a reflected CRC-32 polynomial (bit 31 =
/// x^0), the operand table of CRC combination: CRC(A || B) =
/// x^(8 |B|) * CRC(A) + CRC(B) mod P, with x^(8 |B|) assembled from these
/// powers in O(log |B|) multiplications (zlib crc32_combine_gen,
/// x2nmodp; M. Adler).  Entry 0 is x^1.
std::vector<int32_t> crcReflectedX2n(uint32_t rpoly) {
  // a * b mod P, reflected (zlib multmodp).
  auto mul = [rpoly](uint32_t a, uint32_t b) {
    uint32_t m = 1u << 31, p = 0;
    for (;;) {
      if (a & m) {
        p ^= b;
        if ((a & (m - 1)) == 0)
          break;
      }
      m >>= 1;
      b = b & 1 ? (b >> 1) ^ rpoly : b >> 1;
    }
    return p;
  };
  std::vector<int32_t> t(32);
  uint32_t p = 1u << 30; // x^1
  for (int32_t &e : t) {
    e = static_cast<int32_t>(p);
    p = mul(p, p);
  }
  return t;
}

/// Slicing-by-8 tables for an MSB-first (non-reflected) CRC of width
/// w <= 64 whose register is kept left-aligned in 64 bits (`lpoly` = the
/// polynomial without its x^w term, shifted left by 64 - w): table k
/// entry b is the register after byte b followed by k zero bytes (the
/// non-reflected form of Kounavis & Berry, ISCC 2005).  Entries are
/// returned right-aligned (shifted back by 64 - w), so a 16-bit CRC's
/// tables are 16-bit values.
std::vector<int64_t> crcMsbSlice8(uint64_t lpoly, unsigned w) {
  std::vector<uint64_t> t(8 * 256);
  for (uint64_t b = 0; b < 256; ++b) {
    uint64_t c = b << 56;
    for (int k = 0; k < 8; ++k)
      c = (c << 1) ^ ((c >> 63) ? lpoly : 0);
    t[b] = c;
  }
  for (size_t k = 1; k < 8; ++k)
    for (size_t b = 0; b < 256; ++b) {
      uint64_t prev = t[(k - 1) * 256 + b];
      t[k * 256 + b] = (prev << 8) ^ t[prev >> 56];
    }
  std::vector<int64_t> r(t.size());
  for (size_t i = 0; i < t.size(); ++i)
    r[i] = static_cast<int64_t>(t[i] >> (64 - w));
  return r;
}

/// x^(2^k) mod P for k = 0..63 for an MSB-first CRC of width w with
/// polynomial `poly` (without its x^w term; bit w - 1 = x^(w-1)): the
/// operands of the non-reflected CRC combination
/// CRC(A || B) = x^(8 |B|) * CRC(A) + CRC(B) mod P (lib/crc/crcmsb.mlir),
/// valid for |B| < 2^61.  Entry 0 is x^1.
std::vector<int64_t> crcMsbX2n(uint64_t poly, unsigned w) {
  uint64_t mask = ~uint64_t(0) >> (64 - w);
  auto mul = [poly, w, mask](uint64_t a, uint64_t b) {
    uint64_t p = 0;
    for (int i = int(w) - 1; i >= 0; --i) {
      uint64_t top = (p >> (w - 1)) & 1;
      p = ((p << 1) & mask) ^ (top ? poly : 0);
      if ((a >> i) & 1)
        p ^= b;
    }
    return p;
  };
  std::vector<int64_t> t(64);
  uint64_t p = 2; // x^1
  for (int64_t &e : t) {
    e = static_cast<int64_t>(p);
    p = mul(p, p);
  }
  return t;
}

/// sRGB transfer function (IEC 61966-2-1:1999 section 5.2; the piecewise
/// curve with the linear segment below 0.04045 / 0.0031308): encoded value
/// to linear light and back, both in [0, 1].
double srgbToLinear(double e) {
  return e <= 0.04045 ? e / 12.92 : std::pow((e + 0.055) / 1.055, 2.4);
}
double linearToSrgb(double l) {
  return l <= 0.0031308 ? l * 12.92 : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055;
}

/// The canvas's linear-light tables (guest/render/canvas.mlir): decode
/// table v -> round(linear(v / 255) * 16383) for the 256 8-bit codes, and
/// encode table i -> round(srgb(i / 16383) * 255) for the 2^14 linear
/// levels.  No exact value lies within 3e-5 of a rounding tie, so the
/// host libm's last-bit differences never change an entry.
constexpr int kSrgbLinearMax = 16383;
std::vector<int64_t> srgbDecodeTable() {
  std::vector<int64_t> t(256);
  for (int v = 0; v < 256; ++v)
    t[v] = std::lround(srgbToLinear(v / 255.0) * kSrgbLinearMax);
  return t;
}
std::vector<int64_t> srgbEncodeTable() {
  std::vector<int64_t> t(kSrgbLinearMax + 1);
  for (int i = 0; i <= kSrgbLinearMax; ++i)
    t[i] = std::lround(linearToSrgb(static_cast<double>(i) / kSrgbLinearMax) * 255);
  return t;
}

//===-- tables: compression ---------------------------------------------------===//
// zstd (RFC 8878): the Literals_Length / Match_Length code baselines and
// extra bits (3.1.1.3.2.1.1) and the decoding tables of the predefined
// distributions (3.1.1.3.2.2: LL and ML at accuracy 6, OF at accuracy 5),
// built exactly as the reference FSE_buildDTable and the guest's
// fse_build for FSE_Compressed tables (guest/lib/compress/zstd.mlir):
// "less than 1" symbols from the top, the others spread with step
// 5/8 size + 3 skipping those cells, then per cell its state bits and
// next-state base.  Entry: baseline | extra bits << 32 | state bits << 40 |
// next-state base << 48.  The decoder points at these for Predefined mode
// instead of building them per block.  O(table size) each.

constexpr int32_t kZstdLLBase[36] = {
    0,  1,  2,  3,  4,  5,   6,   7,   8,   9,    10,   11,
    12, 13, 14, 15, 16, 18,  20,  22,  24,  28,   32,   40,
    48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
constexpr int8_t kZstdLLBits[36] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3,
                                    4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
constexpr int32_t kZstdMLBase[53] = {
    3,  4,  5,  6,  7,  8,  9,  10, 11, 12,  13,  14,   15,   16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26,  27,  28,   29,   30,
    31, 32, 33, 34, 35, 37, 39, 41, 43, 47,  51,  59,   67,   83,
    99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539};
constexpr int8_t kZstdMLBits[53] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
    2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
constexpr int16_t kZstdLLDefault[36] = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                                        2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2,
                                        2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1};
constexpr int16_t kZstdMLDefault[53] = {
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1,  1,  1,  1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,  1,  1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
constexpr int16_t kZstdOFDefault[29] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1,
                                        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                        1, 1, 1, 1, -1, -1, -1, -1, -1};

enum class ZstdKind { LL, OF, ML };

/// FSE decoding table of accuracy lg for the normalized counts `norm`;
/// empty when the spread does not close (never for the predefined ones).
std::vector<int64_t> zstdDecodingTable(ArrayRef<int16_t> norm, unsigned lg,
                                       ZstdKind kind) {
  uint32_t size = 1u << lg, high = size - 1;
  std::vector<uint32_t> next(norm.size());
  std::vector<uint8_t> spread(size);
  for (size_t s = 0; s < norm.size(); ++s) {
    if (norm[s] == -1) {
      spread[high--] = static_cast<uint8_t>(s);
      next[s] = 1;
    } else {
      next[s] = static_cast<uint32_t>(norm[s]);
    }
  }
  uint32_t step = (size >> 1) + (size >> 3) + 3, mask = size - 1, pos = 0;
  for (size_t s = 0; s < norm.size(); ++s)
    for (int k = 0; k < norm[s]; ++k) {
      spread[pos] = static_cast<uint8_t>(s);
      do
        pos = (pos + step) & mask;
      while (pos > high);
    }
  if (pos != 0)
    return {};
  std::vector<int64_t> t(size);
  for (uint32_t u = 0; u < size; ++u) {
    unsigned sv = spread[u];
    uint32_t ns = next[sv]++;
    unsigned nb = lg - llvm::Log2_32(ns);
    uint64_t st = (uint64_t(ns) << nb) - size;
    uint64_t base, add;
    switch (kind) {
    case ZstdKind::LL:
      base = uint64_t(kZstdLLBase[sv]);
      add = uint64_t(kZstdLLBits[sv]);
      break;
    case ZstdKind::OF:
      base = uint64_t(1) << sv;
      add = sv;
      break;
    case ZstdKind::ML:
      base = uint64_t(kZstdMLBase[sv]);
      add = uint64_t(kZstdMLBits[sv]);
      break;
    }
    t[u] = int64_t(base | add << 32 | uint64_t(nb) << 40 | st << 48);
  }
  return t;
}

//===-- tables: packet templates ----------------------------------------------===//
// Transmit-path header templates (guest/net/ip4.mlir, net/tcp_out.mlir):
// the bytes every packet of a kind carries, the variable fields zero, so a
// sender copies the template and stores only what changes.  For the IPv4
// headers the RFC 1071 one's-complement sum of the template's 16-bit words
// (unfolded) comes with it: the header checksum is then that sum plus the
// variable fields' words, folded, with no pass over the header.
//   IP4_HDR_T     20 bytes: version 4, IHL 5 (RFC 791 3.1)
//   IP4_RA_HDR_T  24 bytes: IHL 6, TOS 0xc0, TTL 1 and the Router Alert
//                 option (type 148, length 4, value 0; RFC 2113), the
//                 IGMP control header (RFC 3376 4, RFC 2236 2)
//   TCP_SYN_OPT_T 8 x 20 bytes, entry k = sack | ts << 1 | ws << 2: the
//                 options of a SYN or SYN-ACK (RFC 9293 3.7.1, RFC 7323,
//                 RFC 2018): MSS (value at byte 2), then SACK-permitted and
//                 timestamps as one 12-byte block (TSval at byte 8, TSecr
//                 at 12) or NOP NOP and either, then NOP and window scale
//                 (shift in the last byte); TCP_SYN_OPT_LEN their lengths.
// TCP's checksum covers the payload and is computed in one pass with it
// (or offloaded), so the TCP options carry no separate partial sum.

std::vector<int64_t> ip4Template(bool routerAlert) {
  std::vector<int64_t> h(routerAlert ? 24 : 20, 0);
  h[0] = routerAlert ? 0x46 : 0x45;
  if (routerAlert) {
    h[1] = 0xc0;
    h[8] = 1;
    h[20] = 0x94;
    h[21] = 0x04;
  }
  return h;
}

int64_t onesSum(ArrayRef<int64_t> bytes) {
  int64_t s = 0;
  for (size_t i = 0; i + 1 < bytes.size(); i += 2)
    s += bytes[i] << 8 | bytes[i + 1];
  return s;
}

void tcpSynOptions(std::vector<int64_t> &all, std::vector<int64_t> &lens) {
  for (unsigned k = 0; k < 8; ++k) {
    bool sack = k & 1, ts = k & 2, ws = k & 4;
    std::vector<int64_t> o = {2, 4, 0, 0};
    if (ts) {
      if (sack)
        o.insert(o.end(), {4, 2, 8, 10});
      else
        o.insert(o.end(), {1, 1, 8, 10});
      o.insert(o.end(), 8, 0);
    } else if (sack) {
      o.insert(o.end(), {1, 1, 4, 2});
    }
    if (ws)
      o.insert(o.end(), {1, 3, 3, 0});
    lens.push_back(int64_t(o.size()));
    o.resize(20, 0);
    all.insert(all.end(), o.begin(), o.end());
  }
}

int genTables(Gen &g) {
  static const int32_t step[89] = {
      7,     8,     9,     10,    11,    12,    13,    14,    16,    17,
      19,    21,    23,    25,    28,    31,    34,    37,    41,    45,
      50,    55,    60,    66,    73,    80,    88,    97,    107,   118,
      130,   143,   157,   173,   190,   209,   230,   253,   279,   307,
      337,   371,   408,   449,   494,   544,   598,   658,   724,   796,
      876,   963,   1060,  1166,  1282,  1411,  1552,  1707,  1878,  2066,
      2272,  2499,  2749,  3024,  3327,  3660,  4026,  4428,  4871,  5358,
      5894,  6484,  7132,  7845,  8630,  9493,  10442, 11487, 12635, 13899,
      15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767};
  static const int8_t index[16] = {-1, -1, -1, -1, 2, 4, 6, 8,
                                   -1, -1, -1, -1, 2, 4, 6, 8};
  g.comment = "// Generated by r0-gen tables.\n";
  auto ints = [](const auto &v) { return std::vector<int64_t>(v.begin(), v.end()); };
  g.array("CRC32C_T", g.i32, ints(crcReflectedSlice8(0x82F63B78u)));
  g.array("CRC32_IEEE_T", g.i32, ints(crcReflectedSlice8(0xEDB88320u)));
  g.array("CRC32C_X2N", g.i32, ints(crcReflectedX2n(0x82F63B78u)));
  g.array("CRC32_IEEE_X2N", g.i32, ints(crcReflectedX2n(0xEDB88320u)));
  // MSB-first CRCs (lib/crc/crc16.mlir, crc64.mlir, crcmsb.mlir):
  // CRC-16/CCITT-FALSE (0x1021), FLAC's CRC-16 (0x8005, RFC 9639 9.3) and
  // CRC-64/ECMA-182 (0x42F0E1EBA9EA3693).
  g.array("CRC16_CCITT_T", g.i16, crcMsbSlice8(uint64_t(0x1021) << 48, 16));
  g.array("CRC16_CCITT_X2N", g.i64, crcMsbX2n(0x1021, 16));
  g.array("FLAC_CRC16_T", g.i16, crcMsbSlice8(uint64_t(0x8005) << 48, 16));
  g.array("CRC64_ECMA_T", g.i64, crcMsbSlice8(0x42F0E1EBA9EA3693ull, 64));
  g.array("CRC64_ECMA_X2N", g.i64, crcMsbX2n(0x42F0E1EBA9EA3693ull, 64));
  g.array("ADPCM_STEP_T", g.i32, std::vector<int64_t>(step, step + 89));
  g.array("ADPCM_INDEX_T", g.i8, std::vector<int64_t>(index, index + 16));
  g.array("SRGB_DEC_T", g.i32, srgbDecodeTable());
  g.array("SRGB_ENC_T", g.i8, srgbEncodeTable());
  // zstd code tables and predefined decoding tables.
  g.array("ZSTD_LL_BASE", g.i32, ints(ArrayRef<int32_t>(kZstdLLBase)));
  g.array("ZSTD_LL_BITS", g.i8, ints(ArrayRef<int8_t>(kZstdLLBits)));
  g.array("ZSTD_ML_BASE", g.i32, ints(ArrayRef<int32_t>(kZstdMLBase)));
  g.array("ZSTD_ML_BITS", g.i8, ints(ArrayRef<int8_t>(kZstdMLBits)));
  struct {
    const char *name;
    ArrayRef<int16_t> norm;
    unsigned lg;
    ZstdKind kind;
  } predef[] = {{"ZSTD_PREDEF_LL", kZstdLLDefault, 6, ZstdKind::LL},
                {"ZSTD_PREDEF_OF", kZstdOFDefault, 5, ZstdKind::OF},
                {"ZSTD_PREDEF_ML", kZstdMLDefault, 6, ZstdKind::ML}};
  for (auto &p : predef) {
    std::vector<int64_t> t = zstdDecodingTable(p.norm, p.lg, p.kind);
    if (t.empty()) {
      errs() << "r0-gen tables: " << p.name << " spread does not close\n";
      return 1;
    }
    g.array(p.name, g.i64, t);
  }
  // Packet templates.
  std::vector<int64_t> ip = ip4Template(false), ipra = ip4Template(true);
  g.array("IP4_HDR_T", g.i8, ip);
  g.scalar("IP4_HDR_SUM", onesSum(ip));
  g.array("IP4_RA_HDR_T", g.i8, ipra);
  g.scalar("IP4_RA_HDR_SUM", onesSum(ipra));
  std::vector<int64_t> syn, synLen;
  tcpSynOptions(syn, synLen);
  g.array("TCP_SYN_OPT_T", g.i8, syn);
  g.array("TCP_SYN_OPT_LEN", g.i8, synLen);
  return 0;
}

//===-- tables: embedded TrueType fonts ---------------------------------------===//
// The text renderer's outline fonts (guest/render/font.mlir parses them)
// are embedded byte for byte in command-line order, font i as @FONT_TTF_i
// with its length in @FONT_TTF_i_LEN; the order is the renderer's fallback
// chain.  The build fails here, not at boot, when a file is not a TrueType font
// whose table directory names every table the guest reads, each inside the
// file (OpenType spec 1.9.1, "Font file": the table directory), or has no
// usable Unicode cmap subtable.
//
// Glyph index: every font's cmap (OpenType 1.9.1 'cmap': a format 12
// subtable, platform 0 or 3/10, preferred as it covers every plane; else
// format 4, platform 0 or 3/1; the first usable one in record order) is
// evaluated for every code point and the results, keyed font << 21 | cp,
// are one three-stage table (Stages, Gen.h) with the fewest bytes:
// @FONT_CMAP_S1/S2/S3 (i16, read unsigned), @FONT_CMAP_HI, @FONT_CMAP_LO;
// a mapped glyph not below numGlyphs ('maxp') is stored as 0.  The guest's
// font_glyph_index is then three loads, O(1), instead of a binary search
// over the groups or segments.  Construction O(fonts * 2^21 * 182) for the
// stage search.

struct FontFile {
  std::unique_ptr<MemoryBuffer> buf;
  StringRef d;
  uint32_t u16(size_t o) const {
    return static_cast<uint32_t>(static_cast<uint8_t>(d[o])) << 8 |
           static_cast<uint8_t>(d[o + 1]);
  }
  uint32_t u32(size_t o) const { return u16(o) << 16 | u16(o + 2); }
};

constexpr uint32_t kCodeSpace = 0x110000;

/// Offset and length of table `tag`, or {0, 0}.
std::pair<uint64_t, uint64_t> fontTable(const FontFile &f, StringRef tag) {
  size_t n = f.u16(4);
  for (size_t i = 0; i < n; ++i) {
    size_t rec = 12 + 16 * i;
    if (f.d.substr(rec, 4) == tag)
      return {f.u32(rec + 8), f.u32(rec + 12)};
  }
  return {0, 0};
}

/// glyphs[cp] for every code point from the font's preferred Unicode
/// subtable; false (after reporting) when it has none or it is truncated.
bool cmapGlyphs(const FontFile &f, StringRef path, std::vector<int64_t> &out) {
  auto bad = [&](const Twine &why) {
    errs() << "r0-gen tables: " << path << ": " << why << "\n";
    return false;
  };
  auto [co, cl] = fontTable(f, "cmap");
  auto [mo, ml] = fontTable(f, "maxp");
  if (cl < 4 || ml < 6)
    return bad("truncated 'cmap' or 'maxp'");
  uint64_t numGlyphs = f.u16(mo + 4);
  uint64_t cend = co + cl;
  size_t nt = f.u16(co + 2);
  if (4 + 8 * uint64_t(nt) > cl)
    return bad("truncated cmap encoding records");
  int64_t o12 = -1, o4 = -1;
  for (size_t i = 0; i < nt; ++i) {
    size_t rec = co + 4 + 8 * i;
    uint32_t pid = f.u16(rec), eid = f.u16(rec + 2);
    uint64_t at = co + f.u32(rec + 4);
    if (at + 4 > cend)
      continue;
    uint32_t fmt = f.u16(at);
    bool uni = pid == 0;
    if (fmt == 12 && o12 < 0 && (uni || (pid == 3 && eid == 10)) &&
        at + 16 <= cend && at + 16 + 12 * uint64_t(f.u32(at + 12)) <= cend)
      o12 = int64_t(at);
    if (fmt == 4 && o4 < 0 && (uni || (pid == 3 && eid == 1)) &&
        at + 14 <= cend) {
      uint64_t send = at + f.u16(at + 2);
      uint64_t segs = f.u16(at + 6) / 2;
      if (send <= cend && segs > 0 && at + 16 + 8 * segs <= send)
        o4 = int64_t(at);
    }
  }
  std::vector<int64_t> g(kCodeSpace, 0);
  auto put = [&](uint64_t cp, uint64_t glyph) {
    if (cp < kCodeSpace)
      g[cp] = glyph < numGlyphs ? int64_t(glyph) : 0;
  };
  if (o12 >= 0) {
    uint64_t at = uint64_t(o12), n = f.u32(at + 12);
    // Ascending groups; a code point takes the first group whose end is >=
    // it, as the guest's search did.
    std::vector<bool> seen(kCodeSpace, false);
    for (uint64_t k = 0; k < n; ++k) {
      uint64_t gp = at + 16 + 12 * k;
      uint64_t start = f.u32(gp), end = f.u32(gp + 4), sg = f.u32(gp + 8);
      for (uint64_t cp = start; cp <= end && cp < kCodeSpace; ++cp)
        if (!seen[cp]) {
          seen[cp] = true;
          put(cp, sg + (cp - start));
        }
    }
  } else if (o4 >= 0) {
    uint64_t at = uint64_t(o4), send = at + f.u16(at + 2);
    uint64_t segs = f.u16(at + 6) / 2;
    uint64_t ends = at + 14, starts = ends + 2 * segs + 2;
    uint64_t deltas = starts + 2 * segs, ranges = deltas + 2 * segs;
    for (uint64_t cp = 0; cp <= 0xFFFF; ++cp) {
      // The first segment whose endCode is >= cp.
      uint64_t lo = 0, hi = segs;
      while (lo < hi) {
        uint64_t mid = (lo + hi) / 2;
        if (f.u16(ends + 2 * mid) < cp)
          lo = mid + 1;
        else
          hi = mid;
      }
      if (lo == segs)
        continue;
      uint64_t start = f.u16(starts + 2 * lo), delta = f.u16(deltas + 2 * lo);
      uint64_t rp = ranges + 2 * lo, ro = f.u16(rp);
      if (start > cp)
        continue;
      if (ro == 0) {
        put(cp, (cp + delta) & 0xFFFF);
        continue;
      }
      uint64_t a = rp + ro + 2 * (cp - start);
      if (a + 2 > send)
        continue;
      uint64_t raw = f.u16(a);
      put(cp, raw == 0 ? 0 : (raw + delta) & 0xFFFF);
    }
  } else {
    return bad("no Unicode cmap subtable of format 12 or 4");
  }
  out.insert(out.end(), g.begin(), g.end());
  return true;
}

int genFonts(ArrayRef<std::string> paths, Gen &g) {
  std::vector<int64_t> keyed;
  for (auto [index, file] : llvm::enumerate(paths)) {
    StringRef path = file; // captured below (structured bindings cannot be)
    FontFile f;
    auto buf = MemoryBuffer::getFile(path);
    if (!buf) {
      errs() << "r0-gen tables: cannot read " << path << "\n";
      return 1;
    }
    f.buf = std::move(*buf);
    f.d = f.buf->getBuffer();
    auto bad = [&](const Twine &why) {
      errs() << "r0-gen tables: " << path << ": " << why << "\n";
      return 1;
    };
    if (f.d.size() < 12 || f.u32(0) != 0x00010000u)
      return bad("not a TrueType font (sfnt version 0x00010000)");
    size_t n = f.u16(4);
    if (f.d.size() < 12 + 16 * n)
      return bad("truncated table directory");
    for (StringRef tag : {"cmap", "glyf", "head", "hhea", "hmtx", "loca",
                          "maxp"}) {
      auto [off, len] = fontTable(f, tag);
      if (len == 0 && off == 0)
        return bad("no '" + tag + "' table");
      if (off + len > f.d.size())
        return bad("table '" + tag + "' extends past the end of the file");
    }
    if (!cmapGlyphs(f, path, keyed))
      return 1;
    // Each font occupies 2^21 keys: pad the code space to it.
    keyed.resize((index + 1) << 21, 0);
    std::string name = ("FONT_TTF_" + Twine(index)).str();
    g.array(name, g.i8,
            std::vector<int64_t>(f.d.bytes_begin(), f.d.bytes_end()));
    g.scalar(name + "_LEN", static_cast<int64_t>(f.d.size()));
  }
  ring0::gen::Stages st = ring0::gen::multistage(keyed);
  if (st.hi == 0) {
    errs() << "r0-gen tables: no three-stage glyph table with u16 entries\n";
    return 1;
  }
  Type i16 = g.b.getI16Type();
  g.array("FONT_CMAP_S1", i16, st.s1);
  g.array("FONT_CMAP_S2", i16, st.s2);
  g.array("FONT_CMAP_S3", i16, st.s3);
  g.scalar("FONT_CMAP_HI", st.hi);
  g.scalar("FONT_CMAP_LO", st.lo);
  g.comment += ("// Glyph index: three-stage table of font << 21 | code point, HI = " +
                Twine(st.hi) + ", LO = " + Twine(st.lo) + ", " +
                Twine(st.bytes) + " bytes.\n")
                   .str();
  return 0;
}

//===-- dnsblock --------------------------------------------------------------===//
// Xor8 construction (Graf & Lemire, "Xor Filters", JEA 2020): 3-way
// hypergraph peeling, O(n) expected time and ~9.84 bits per key.  The
// hash, slot and fingerprint rules are those of the guest query,
// guest/lib/container/xor8filter.mlir `xor8_contains`; the seeds
// (mix64(k + 1) for attempt k), the capacity and the LIFO peel order fix
// the construction.

// splitmix64 output finaliser; guest/lib/hash/mix.mlir `mix64`.
uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
uint64_t rotl64(uint64_t n, unsigned c) { return (n << c) | (n >> (64 - c)); }
uint32_t reduce32(uint32_t h, uint32_t n) {
  return static_cast<uint32_t>((static_cast<uint64_t>(h) * n) >> 32);
}

// FNV-1a 64 (draft-eastlake-fnv); guest/lib/hash/mix.mlir `fnv1a64`.
uint64_t fnv1a64(StringRef s) {
  uint64_t h = 0xCBF29CE484222325ull;
  for (unsigned char c : s)
    h = (h ^ c) * 0x100000001B3ull;
  return h;
}

struct Xor8 {
  uint64_t seed = 0;
  uint32_t block = 0;
  std::vector<uint8_t> fp;
  uint32_t slot(int which, uint64_t hash) const {
    uint64_t r = which == 0 ? hash : rotl64(hash, which * 21);
    return reduce32(static_cast<uint32_t>(r), block) + which * block;
  }
  static uint8_t fingerprint(uint64_t hash) {
    return static_cast<uint8_t>(hash ^ (hash >> 32));
  }
  bool contains(uint64_t key) const {
    uint64_t hash = mix64(key + seed);
    return fingerprint(hash) ==
           (fp[slot(0, hash)] ^ fp[slot(1, hash)] ^ fp[slot(2, hash)]);
  }
};

bool buildXor8(const std::vector<uint64_t> &keys, Xor8 &out) {
  // capacity = 32 + ceil(1.23 n), rounded down to a multiple of 3.
  size_t cap = 32 + (123 * keys.size() + 99) / 100;
  out.block = static_cast<uint32_t>(cap / 3);
  cap = 3 * static_cast<size_t>(out.block);
  out.fp.assign(cap, 0);
  for (uint64_t attempt = 0; attempt < 1024; ++attempt) {
    out.seed = mix64(attempt + 1);
    std::vector<uint64_t> xorH(cap, 0);
    std::vector<uint64_t> count(cap, 0);
    for (uint64_t k : keys) {
      uint64_t hash = mix64(k + out.seed);
      for (int w = 0; w < 3; ++w) {
        uint32_t i = out.slot(w, hash);
        xorH[i] ^= hash;
        ++count[i];
      }
    }
    std::vector<uint32_t> queue;
    for (uint32_t i = 0; i < cap; ++i)
      if (count[i] == 1)
        queue.push_back(i);
    std::vector<std::pair<uint32_t, uint64_t>> stack;
    while (!queue.empty()) {
      uint32_t i = queue.back();
      queue.pop_back();
      if (count[i] != 1)
        continue;
      uint64_t hash = xorH[i];
      stack.push_back({i, hash});
      for (int w = 0; w < 3; ++w) {
        uint32_t j = out.slot(w, hash);
        xorH[j] ^= hash;
        if (--count[j] == 1)
          queue.push_back(j);
      }
    }
    if (stack.size() != keys.size())
      continue;
    std::fill(out.fp.begin(), out.fp.end(), 0);
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
      auto [i, hash] = *it;
      uint8_t v = Xor8::fingerprint(hash);
      for (int w = 0; w < 3; ++w) {
        uint32_t j = out.slot(w, hash);
        if (j != i)
          v ^= out.fp[j];
      }
      out.fp[i] = v;
    }
    return true;
  }
  return false;
}

// The resolver blocklist (guest/net/dns_blocklist.txt) for
// guest/net/dnsblock.mlir.  One host name per line, '#' comments.  A name
// must be lower-case LDH (RFC 1123 §2.1: labels of 1..63 letters, digits
// and inner hyphens), at most 253 characters, with at least two labels and
// a top label that is not all digits (that would be an address literal,
// which the resolver never sees).  key(name) = fnv1a64 of the name's bytes
// in reverse order: the keys of a query name and of all its parent domains
// are then the running hash at each '.' of one right-to-left pass.
// The entries are emitted in the Eytzinger (BFS) order of their keys
// sorted as unsigned (Khuong & Morin, "Array Layouts for Comparison-Based
// Searching", ACM JEA 22, 2017): entry k = 1..N is node k of the implicit
// complete binary search tree with children 2k and 2k + 1, which
// guest/lib/sort/eytzinger.mlir `ez_search` searches.
//   @dns_block_count  : i64                  N
//   @dns_block_key    : array<N+1 x i64>     key of entry k at [k]; [0] unused
//   @dns_block_off    : array<N+1 x i32>     entry k is names[off[k-1], off[k])
//   @dns_block_names  : array<M x i8>        the names in entry order
//   @dns_block_fp     : array<3 block x i8>  Xor8 fingerprints of the keys
//   @dns_block_filter : struct<(i64, i64, ptr)>  {seed, block, fp}: an
//       xor8filter instance, built from the keys in ascending order
// Duplicate names and distinct names with equal keys are errors, so a key
// identifies at most one entry.  O(N) expected construction after the
// O(N log N) sort.

/// Eytzinger order of n sorted items: order[k] (k = 1..n) is the sorted
/// index at node k, filled by an in-order walk of the implicit tree
/// (Khuong & Morin §2.2).  O(n) time; the walk is iterative.
std::vector<size_t> eytzingerOrder(size_t n) {
  std::vector<size_t> order(n + 1, 0);
  size_t next = 0, k = 1;
  std::vector<size_t> stack;
  while (k <= n || !stack.empty()) {
    for (; k <= n; k *= 2)
      stack.push_back(k);
    k = stack.back();
    stack.pop_back();
    order[k] = next++;
    k = 2 * k + 1;
  }
  return order;
}

bool hostNameError(StringRef n, std::string &why) {
  if (n.empty() || n.size() > 253) {
    why = "name length outside 1..253";
    return true;
  }
  SmallVector<StringRef> labels;
  n.split(labels, '.');
  if (labels.size() < 2) {
    why = "fewer than two labels";
    return true;
  }
  for (StringRef l : labels) {
    if (l.empty() || l.size() > 63) {
      why = "label length outside 1..63";
      return true;
    }
    if (!llvm::all_of(l, [](char c) {
          return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-';
        })) {
      why = "not lower-case LDH";
      return true;
    }
    if (l.front() == '-' || l.back() == '-') {
      why = "label starts or ends with '-'";
      return true;
    }
  }
  if (llvm::all_of(labels.back(), [](char c) { return c >= '0' && c <= '9'; })) {
    why = "numeric top label (address literal)";
    return true;
  }
  return false;
}

int genDnsBlock(StringRef path, Gen &g) {
  auto buf = MemoryBuffer::getFile(path);
  if (!buf) {
    errs() << "r0-gen dnsblock: cannot read " << path << "\n";
    return 1;
  }
  struct Entry {
    uint64_t key;
    std::string name;
    size_t line;
  };
  std::vector<Entry> entries;
  SmallVector<StringRef> lines;
  (*buf)->getBuffer().split(lines, '\n');
  for (size_t ln = 0; ln < lines.size(); ++ln) {
    StringRef l = lines[ln].split('#').first.trim();
    if (l.empty())
      continue;
    std::string why;
    if (hostNameError(l, why)) {
      errs() << "r0-gen dnsblock: " << path << ":" << ln + 1 << ": " << why
             << "\n";
      return 1;
    }
    std::string rev(l.rbegin(), l.rend());
    entries.push_back({fnv1a64(rev), l.str(), ln + 1});
  }
  if (entries.empty()) {
    errs() << "r0-gen dnsblock: " << path << ": no names\n";
    return 1;
  }
  llvm::sort(entries, [](const Entry &a, const Entry &b) {
    return a.key != b.key ? a.key < b.key : a.line < b.line;
  });
  for (size_t i = 1; i < entries.size(); ++i)
    if (entries[i].key == entries[i - 1].key) {
      errs() << "r0-gen dnsblock: " << path << ":" << entries[i].line << ": "
             << (entries[i].name == entries[i - 1].name ? "duplicate of"
                                                        : "key collision with")
             << " line " << entries[i - 1].line << "\n";
      return 1;
    }
  std::vector<uint64_t> keys;
  for (const Entry &e : entries)
    keys.push_back(e.key);
  Xor8 x;
  if (!buildXor8(keys, x)) {
    errs() << "r0-gen dnsblock: Xor8 construction failed\n";
    return 1;
  }
  for (uint64_t k : keys)
    if (!x.contains(k)) {
      errs() << "r0-gen dnsblock: key " << k << " missing from the filter\n";
      return 1;
    }
  const size_t n = entries.size();
  std::vector<size_t> order = eytzingerOrder(n);
  std::vector<int64_t> key64{0};
  std::vector<int32_t> off{0};
  std::string names;
  for (size_t k = 1; k <= n; ++k) {
    const Entry &e = entries[order[k]];
    key64.push_back(static_cast<int64_t>(e.key));
    names += e.name;
    off.push_back(static_cast<int32_t>(names.size()));
  }
  g.comment = ("// Generated by r0-gen dnsblock from " + path + ": " +
               Twine(n) + " names, Xor8 block " + Twine(x.block) + ", seed " +
               Twine(static_cast<int64_t>(x.seed)) + ".\n")
                  .str();
  g.scalar("dns_block_count", n);
  g.array("dns_block_key", g.i64, key64);
  g.array("dns_block_off", g.i32, std::vector<int64_t>(off.begin(), off.end()));
  g.bytes("dns_block_names", names, /*external=*/true);
  g.array("dns_block_fp", g.i8, std::vector<int64_t>(x.fp.begin(), x.fp.end()));
  auto st = LLVM::LLVMStructType::getLiteral(g.b.getContext(),
                                             {g.i64, g.i64, g.ptr});
  g.initialized("dns_block_filter", st, 8, [&](OpBuilder &ib) {
    Value v = LLVM::UndefOp::create(ib, g.loc, st);
    v = LLVM::InsertValueOp::create(ib, g.loc, v,
                                    g.c64(ib, static_cast<int64_t>(x.seed)),
                                    ArrayRef<int64_t>{0});
    v = LLVM::InsertValueOp::create(ib, g.loc, v, g.c64(ib, x.block),
                                    ArrayRef<int64_t>{1});
    return LLVM::InsertValueOp::create(ib, g.loc, v,
                                       g.addr(ib, "dns_block_fp"),
                                       ArrayRef<int64_t>{2})
        .getResult();
  });
  return 0;
}

//===-- sdf -------------------------------------------------------------------===//
// Synchronous dataflow (E. A. Lee and D. G. Messerschmitt, "Static Scheduling
// of Synchronous Data Flow Programs for Digital Signal Processing", IEEE
// Trans. Computers 36(1), 1987) compiled into straight-line step functions
// over one statically laid out scratch area.
//
// Graph file: `graph NAME`, `token_bytes N`, and
//   actor ID SYMBOL
//   edge SRC DST CONSUME PRODUCE INITIAL   DST consumes CONSUME and SRC
//                                          produces PRODUCE tokens per
//                                          firing; INITIAL delay tokens
//   fuse A B          consumer B fuses with producer A
//   mode NAME         starts a finite operating mode (spec 42.2)
// Lines before the first `mode` are common to every mode; each mode adds
// its own actors, edges and fusions.  Errors cite the line.
//
// Per mode:
// 1. Repetition vector q from the balance equations q(SRC) PRODUCE =
//    q(DST) CONSUME, by rational propagation over the connected graph
//    (O(V E)).
// 2. Fusion.  `fuse A B` merges the actors (or the fused groups holding
//    them) into one actor whose kernel is SYMBOL_A__SYMBOL_B.  Every edge
//    from A to B must carry no initial tokens and move the same count on
//    both ends, so one firing of A feeds exactly one firing of B, and no
//    other path may lead from A to B (the merge would close a cycle).  The
//    fused edges leave the scratch plan: the buffer disappears when
//    producer and consumer fuse (spec 42.1).
// 3. Candidate periodic schedules of the fused graph (S. S. Bhattacharyya,
//    P. K. Murthy and E. A. Lee, "Software Synthesis from Dataflow Graphs",
//    Kluwer 1996, chapters 3-5):
//      declaration  list schedule: the first ready actor in declaration
//                   order fires next
//      min-buffer   list schedule: the ready actor whose firing adds the
//                   fewest live tokens (produced - consumed) fires next
//      demand       list schedule: the ready actor deepest downstream
//                   (longest delay-free path from a source) fires next, so
//                   tokens are consumed as soon as they can be
//      flat-sas     flat single-appearance schedule: topological order,
//                   each actor fired q times in a row (acyclic graphs)
//      apgan        APGAN single-appearance schedule (Bhattacharyya, Murthy
//                   and Lee, "APGAN and RPMC: Complementary Heuristics for
//                   Translating DSP Block Diagrams into Efficient Software
//                   Implementations", DAES 2(1), 1997): repeatedly cluster
//                   the adjacent pair with the largest gcd of repetitions
//                   whose merge closes no cycle; the cluster tree is the
//                   loop nest, printed in the comment (acyclic graphs;
//                   O(V E (V + E)))
//    Every candidate is simulated from the initial tokens.  Any sequence of
//    ready firings bounded by q completes a period iff the graph has one
//    (Lee and Messerschmitt, section III), so a blocked list schedule means
//    the graph deadlocks.
// 4. Buffer lifetimes and sharing (P. K. Murthy and S. S. Bhattacharyya,
//    "Shared Buffer Implementations of Signal Processing Systems Using
//    Lifetime Analysis Techniques", IEEE TCAD 20(2), 2001).  Tokens get
//    static addresses: an edge's tokens lie contiguously in a buffer
//    instance, read from its head and appended at its tail, so every port
//    of every firing is a constant scratch offset.  An instance lives from
//    the firing that makes its edge non-empty to the firing that empties it,
//    both inclusive (a firing reads its inputs while it writes its outputs).
//    An edge with initial tokens has one instance live the whole period; at
//    the period end its remaining tokens move back to the instance start,
//    where the next period expects them.  Buffers are linear (no
//    wraparound, so no kernel sees a split window): an instance takes the
//    peak tail position it reaches, rounded up to 32 bytes (one
//    vector<8xf32>), and a schedule that empties an edge between bursts
//    lets it start over in a fresh instance.  Offsets come
//    from first-fit dynamic storage allocation over the interval conflict
//    graph in three orders (decreasing size, start firing, decreasing
//    duration: the orderings Murthy and Bhattacharyya compare), keeping the
//    smallest; O(I^2 log I) for I instances.  A checker then asserts that
//    no two instances live at one firing share a byte and every port access
//    stays inside its instance.  The comment gives the plan, the max-live
//    lower bound and the one-buffer-per-edge size it replaces.
// 5. The candidate with the least scratch wins; ties go to the lower
//    latency (firings before the first firing of an actor without outputs),
//    then to the earlier candidate.
//
// An actor kernel is SYMBOL(ctx, ports...) -> i64 with one pointer per
// port: the actor's input edges in declaration order, then its output edges;
// a fused actor lists A's inputs, B's other inputs, A's other outputs, then
// B's outputs.  ctx is passed through unchanged; the result is ignored.
// Each firing is a `work.fire` op carrying the actor's SDF rates (tokens
// consumed per input port, produced per output port), so the rates stay
// in the IR and are checked against the kernel's port count; the moded
// NAME_sdf_step is one `work.mode_dispatch` over the mode steps (the
// finite-mode op); ring0-lower-work turns both into calls and a switch.
// Emitted:
//   NAME_sdf_scratch_bytes : i64   scratch size (every mode)
// without modes
//   NAME_sdf_step(ctx, scratch) -> firings     one period
// with modes (numbered in declaration order)
//   NAME_sdf_modes : i64
//   NAME_sdf_step(ctx, scratch, mode) -> firings | -EINVAL
//   NAME_sdf_transition(scratch, from, to) -> 0 | -EINVAL   called at a
//       period boundary before the first step in `to`.  At a boundary every
//       edge holds exactly its initial tokens, so no produced sample is in
//       flight.  An edge of `to` with initial tokens whose twin in `from`
//       (same actors, rates and initial count, matched in order) exists
//       carries its tokens over, copied through a staging area after the
//       largest mode's scratch when the offsets differ; any other initial
//       tokens of `to` start as zero bytes (fresh delay state), and the
//       rest of `from`'s delay state ends with its mode.
// Steps call only the kernels and memmove, the transition only memcpy and
// memset: nothing allocates.

struct SdfEdge {
  std::string src, dst;
  int64_t consume, produce, initial;
};
struct SdfFuse {
  std::string producer, consumer;
  size_t line;
};
struct SdfMode {
  std::string name;
  std::vector<std::string> actors;
  std::map<std::string, std::string> symbol;
  std::vector<SdfEdge> edges;
  std::vector<SdfFuse> fuses;
};
struct SdfGraph {
  std::string name;
  int64_t tokenBytes = 4;
  bool moded = false;
  std::vector<SdfMode> modes;
};

/// One actor of the fused graph.
struct SdfNode {
  std::vector<std::string> members;
  std::string symbol;
  std::vector<size_t> in, out; // edge indices in port order
  int64_t q;
  size_t decl; // declaration index of the first member
};
/// One buffer instance: an edge's tokens between filling and emptying.
struct SdfInst {
  size_t edge;
  int64_t start, end, peak; // firings (inclusive), peak tokens
  bool delay;
  int64_t bytes = 0, offset = 0;
};
struct SdfSchedule {
  std::string name, note;
  bool ok = false;
  std::vector<size_t> order;
  std::vector<SdfInst> insts;
  /// Per firing, per port: (instance, token position in it).
  std::vector<std::vector<std::pair<size_t, int64_t>>> refs;
  /// Period end: (delay instance, head position) moved back to the start.
  std::vector<std::pair<size_t, int64_t>> moves;
  int64_t scratch = 0, latency = 0, maxLive = 0;
  std::string allocator;
};
struct SdfPlan {
  std::map<std::string, int64_t> reps;
  std::vector<SdfNode> nodes;
  std::map<std::string, size_t> nodeOf;
  std::vector<bool> fused;
  std::vector<SdfSchedule> cands;
  size_t best = 0;
};

constexpr int64_t kSdfAlign = 32;
int64_t sdfRound(int64_t n) { return (n + kSdfAlign - 1) / kSdfAlign * kSdfAlign; }

bool parseGraph(StringRef path, StringRef text, SdfGraph &g) {
  SmallVector<StringRef> lines;
  text.split(lines, '\n');
  auto fail = [&](size_t ln, const Twine &why) {
    errs() << "r0-gen sdf: " << path << ":" << ln + 1 << ": " << why << "\n";
    return false;
  };
  SdfMode common;
  auto scope = [&]() -> SdfMode & { return g.moded ? g.modes.back() : common; };
  for (size_t ln = 0; ln < lines.size(); ++ln) {
    StringRef line = lines[ln].split('#').first.trim();
    if (line.empty())
      continue;
    SmallVector<StringRef> f;
    line.split(f, ' ', -1, false);
    auto num = [](StringRef s, int64_t &v) { return !s.getAsInteger(10, v); };
    if (f[0] == "graph" && f.size() == 2) {
      g.name = f[1].str();
    } else if (f[0] == "token_bytes" && f.size() == 2 &&
               num(f[1], g.tokenBytes) && g.tokenBytes > 0) {
    } else if (f[0] == "mode" && f.size() == 2) {
      if (!llvm::all_of(f[1], [](char c) { return isalnum(c) || c == '_'; }))
        return fail(ln, "mode name must be letters, digits and '_'");
      for (const SdfMode &m : g.modes)
        if (m.name == f[1])
          return fail(ln, "mode '" + f[1] + "' declared twice");
      g.modes.push_back(common);
      g.modes.back().name = f[1].str();
      g.moded = true;
    } else if (f[0] == "actor" && f.size() == 3) {
      SdfMode &m = scope();
      if (m.symbol.count(f[1].str()))
        return fail(ln, "actor '" + f[1] + "' declared twice");
      m.actors.push_back(f[1].str());
      m.symbol[f[1].str()] = f[2].str();
    } else if (f[0] == "edge" && f.size() == 6) {
      SdfMode &m = scope();
      SdfEdge e{f[1].str(), f[2].str(), 0, 0, 0};
      for (StringRef a : {f[1], f[2]})
        if (!m.symbol.count(a.str()))
          return fail(ln, "edge names unknown actor '" + a + "'");
      if (!num(f[3], e.consume) || !num(f[4], e.produce) ||
          !num(f[5], e.initial))
        return fail(ln, "edge rates must be integers");
      if (e.consume <= 0 || e.produce <= 0)
        return fail(ln, "edge rates must be positive");
      if (e.initial < 0)
        return fail(ln, "initial token count must be >= 0");
      m.edges.push_back(e);
    } else if (f[0] == "fuse" && f.size() == 3) {
      SdfMode &m = scope();
      for (StringRef a : {f[1], f[2]})
        if (!m.symbol.count(a.str()))
          return fail(ln, "fuse names unknown actor '" + a + "'");
      m.fuses.push_back({f[1].str(), f[2].str(), ln});
    } else {
      return fail(ln, "bad line: " + line);
    }
  }
  if (!g.moded)
    g.modes.push_back(common);
  bool empty = llvm::any_of(g.modes, [](const SdfMode &m) {
    return m.actors.empty();
  });
  if (g.name.empty() || empty) {
    errs() << "r0-gen sdf: " << path << ": needs a graph name and actors"
           << (g.moded ? " in every mode" : "") << "\n";
    return false;
  }
  return true;
}

/// Smallest positive integer solution of the balance equations.
bool sdfRepetitions(const SdfMode &m, std::map<std::string, int64_t> &reps) {
  std::map<std::string, std::pair<int64_t, int64_t>> rate;
  rate[m.actors[0]] = {1, 1};
  for (bool changed = true; changed;) {
    changed = false;
    for (const SdfEdge &e : m.edges) {
      bool hs = rate.count(e.src), hd = rate.count(e.dst);
      if (hs && !hd) {
        auto [n, d] = rate[e.src];
        rate[e.dst] = {n * e.produce, d * e.consume};
        changed = true;
      } else if (hd && !hs) {
        auto [n, d] = rate[e.dst];
        rate[e.src] = {n * e.consume, d * e.produce};
        changed = true;
      } else if (hs && hd) {
        auto [ns, ds] = rate[e.src];
        auto [nd, dd] = rate[e.dst];
        if (ns * e.produce * dd != nd * e.consume * ds) {
          errs() << "r0-gen sdf: inconsistent rates on " << e.src << "->"
                 << e.dst << "\n";
          return false;
        }
      }
    }
  }
  int64_t lcmDen = 1;
  for (auto &[a, r] : rate) {
    int64_t gd = std::gcd(r.first, r.second);
    r = {r.first / gd, r.second / gd};
    lcmDen = std::lcm(lcmDen, r.second);
  }
  int64_t gcdAll = 0;
  for (const std::string &a : m.actors) {
    if (!rate.count(a)) {
      errs() << "r0-gen sdf: actor " << a << " not connected\n";
      return false;
    }
    reps[a] = rate[a].first * (lcmDen / rate[a].second);
    gcdAll = std::gcd(gcdAll, reps[a]);
  }
  for (auto &[a, r] : reps)
    r /= gcdAll;
  return true;
}

std::string sdfEdgeName(const SdfEdge &e) { return e.src + "->" + e.dst; }
std::string sdfNodeName(const SdfNode &n) { return llvm::join(n.members, "+"); }

/// Applies the mode's `fuse` lines to the one-actor-per-node graph.
bool sdfFuse(StringRef path, const SdfMode &m, SdfPlan &p) {
  size_t E = m.edges.size();
  p.fused.assign(E, false);
  for (size_t i = 0; i < m.actors.size(); ++i) {
    const std::string &a = m.actors[i];
    SdfNode n{{a}, m.symbol.at(a), {}, {}, p.reps[a], i};
    for (size_t e = 0; e < E; ++e) {
      if (m.edges[e].dst == a)
        n.in.push_back(e);
    }
    for (size_t e = 0; e < E; ++e)
      if (m.edges[e].src == a)
        n.out.push_back(e);
    p.nodeOf[a] = p.nodes.size();
    p.nodes.push_back(n);
  }
  std::vector<bool> dead(p.nodes.size(), false);
  for (const SdfFuse &fu : m.fuses) {
    auto fail = [&](const Twine &why) {
      errs() << "r0-gen sdf: " << path << ":" << fu.line + 1 << ": cannot fuse "
             << fu.producer << " " << fu.consumer << ": " << why << "\n";
      return false;
    };
    size_t a = p.nodeOf[fu.producer], b = p.nodeOf[fu.consumer];
    if (a == b)
      return fail("already fused");
    std::vector<size_t> joint;
    for (size_t e = 0; e < E; ++e) {
      if (p.fused[e])
        continue;
      size_t s = p.nodeOf[m.edges[e].src], d = p.nodeOf[m.edges[e].dst];
      if (s == b && d == a)
        return fail("an edge leads back from the consumer");
      if (s == a && d == b)
        joint.push_back(e);
    }
    if (joint.empty())
      return fail("no edge from producer to consumer");
    for (size_t e : joint) {
      if (m.edges[e].initial != 0)
        return fail("edge " + sdfEdgeName(m.edges[e]) + " has initial tokens");
      if (m.edges[e].produce != m.edges[e].consume)
        return fail("edge " + sdfEdgeName(m.edges[e]) +
                    " moves different counts per firing");
    }
    // Another path a -> ... -> b would become a cycle through the merge.
    std::vector<bool> seen(p.nodes.size(), false);
    std::vector<size_t> work{a};
    seen[a] = true;
    while (!work.empty()) {
      size_t u = work.back();
      work.pop_back();
      for (size_t e = 0; e < E; ++e) {
        if (p.fused[e] || llvm::is_contained(joint, e))
          continue;
        size_t s = p.nodeOf[m.edges[e].src], d = p.nodeOf[m.edges[e].dst];
        if (s != u || seen[d])
          continue;
        if (d == b)
          return fail("another path leads from producer to consumer");
        seen[d] = true;
        work.push_back(d);
      }
    }
    SdfNode &na = p.nodes[a];
    const SdfNode &nb = p.nodes[b];
    SdfNode merged{na.members, na.symbol + "__" + nb.symbol, na.in, {},
                   na.q, std::min(na.decl, nb.decl)};
    merged.members.insert(merged.members.end(), nb.members.begin(),
                          nb.members.end());
    for (size_t e : nb.in)
      if (!llvm::is_contained(joint, e))
        merged.in.push_back(e);
    for (size_t e : na.out)
      if (!llvm::is_contained(joint, e))
        merged.out.push_back(e);
    merged.out.insert(merged.out.end(), nb.out.begin(), nb.out.end());
    for (size_t e : joint)
      p.fused[e] = true;
    for (const std::string &x : nb.members)
      p.nodeOf[x] = a;
    na = merged;
    dead[b] = true;
  }
  // Drop the absorbed nodes; list scheduling walks declaration order.
  std::vector<size_t> keep;
  for (size_t i = 0; i < p.nodes.size(); ++i)
    if (!dead[i])
      keep.push_back(i);
  llvm::sort(keep, [&](size_t x, size_t y) {
    return p.nodes[x].decl < p.nodes[y].decl;
  });
  std::vector<SdfNode> nodes;
  for (size_t i : keep)
    nodes.push_back(p.nodes[i]);
  p.nodes = std::move(nodes);
  for (size_t i = 0; i < p.nodes.size(); ++i)
    for (const std::string &x : p.nodes[i].members)
      p.nodeOf[x] = i;
  return true;
}

enum class SdfRule { Declaration, MinBuffer, Demand };

/// List schedule under `rule`: the first ready node in declaration order,
/// the ready node adding the fewest live tokens, or the ready node deepest
/// downstream (longest delay-free path from a source).  Empty when it
/// blocks.  O(F V E) for F firings.
std::vector<size_t> sdfListSchedule(const SdfMode &m, const SdfPlan &p,
                                    SdfRule rule) {
  size_t V = p.nodes.size();
  std::vector<int64_t> depth(V, 0);
  for (size_t round = 0; round < V; ++round)
    for (size_t e = 0; e < m.edges.size(); ++e)
      if (!p.fused[e] && m.edges[e].initial == 0) {
        size_t s = p.nodeOf.at(m.edges[e].src), d = p.nodeOf.at(m.edges[e].dst);
        depth[d] = std::max(depth[d], std::min<int64_t>(depth[s] + 1, V));
      }
  std::vector<int64_t> tokens;
  for (const SdfEdge &e : m.edges)
    tokens.push_back(e.initial);
  std::vector<int64_t> left;
  int64_t total = 0;
  for (const SdfNode &n : p.nodes) {
    left.push_back(n.q);
    total += n.q;
  }
  std::vector<size_t> order;
  while (static_cast<int64_t>(order.size()) < total) {
    long best = -1;
    int64_t bestKey = 0;
    for (size_t k = 0; k < V; ++k) {
      const SdfNode &n = p.nodes[k];
      if (left[k] == 0 || llvm::any_of(n.in, [&](size_t e) {
            return tokens[e] < m.edges[e].consume;
          }))
        continue;
      int64_t key = 0;
      if (rule == SdfRule::MinBuffer) {
        for (size_t e : n.out)
          key += m.edges[e].produce;
        for (size_t e : n.in)
          key -= m.edges[e].consume;
      } else if (rule == SdfRule::Demand) {
        key = -depth[k];
      }
      if (best < 0 || key < bestKey) {
        best = static_cast<long>(k);
        bestKey = key;
      }
      if (rule == SdfRule::Declaration)
        break;
    }
    if (best < 0)
      return {};
    for (size_t e : p.nodes[best].in)
      tokens[e] -= m.edges[e].consume;
    for (size_t e : p.nodes[best].out)
      tokens[e] += m.edges[e].produce;
    --left[best];
    order.push_back(best);
  }
  return order;
}

/// Topological order of the fused graph (earliest declared first among the
/// available nodes); empty when it has a cycle.
std::vector<size_t> sdfTopological(const SdfMode &m, const SdfPlan &p) {
  std::vector<int64_t> indeg(p.nodes.size(), 0);
  for (size_t e = 0; e < m.edges.size(); ++e)
    if (!p.fused[e])
      ++indeg[p.nodeOf.at(m.edges[e].dst)];
  std::vector<size_t> order;
  std::vector<bool> done(p.nodes.size(), false);
  while (order.size() < p.nodes.size()) {
    size_t k = 0;
    while (k < p.nodes.size() && (done[k] || indeg[k] != 0))
      ++k;
    if (k == p.nodes.size())
      return {};
    done[k] = true;
    order.push_back(k);
    for (size_t e : p.nodes[k].out)
      --indeg[p.nodeOf.at(m.edges[e].dst)];
  }
  return order;
}

/// APGAN clustering of an acyclic fused graph: the firing sequence and the
/// loop nest; false when the graph has a cycle.
bool sdfApgan(const SdfMode &m, const SdfPlan &p, std::vector<size_t> &order,
              std::string &nest) {
  struct Cluster {
    int64_t q;
    long node; // leaf: the node; inner: -1
    std::vector<std::pair<size_t, int64_t>> kids; // (cluster, loop count)
  };
  std::vector<Cluster> cl;
  std::vector<size_t> owner;
  std::vector<bool> alive;
  for (size_t k = 0; k < p.nodes.size(); ++k) {
    cl.push_back({p.nodes[k].q, static_cast<long>(k), {}});
    owner.push_back(k);
    alive.push_back(true);
  }
  auto src = [&](size_t e) { return owner[p.nodeOf.at(m.edges[e].src)]; };
  auto dst = [&](size_t e) { return owner[p.nodeOf.at(m.edges[e].dst)]; };
  // A path u -> w -> ... -> v (w != v) other than the direct edges.
  auto indirect = [&](size_t u, size_t v) {
    std::vector<bool> seen(cl.size(), false);
    std::vector<size_t> work{u};
    seen[u] = true;
    while (!work.empty()) {
      size_t x = work.back();
      work.pop_back();
      for (size_t e = 0; e < m.edges.size(); ++e) {
        if (p.fused[e] || src(e) != x || src(e) == dst(e))
          continue;
        size_t y = dst(e);
        if (y == v) {
          if (x != u)
            return true;
          continue;
        }
        if (!seen[y]) {
          seen[y] = true;
          work.push_back(y);
        }
      }
    }
    return false;
  };
  size_t live = p.nodes.size();
  while (live > 1) {
    long bu = -1, bv = -1;
    int64_t bg = 0;
    for (size_t e = 0; e < m.edges.size(); ++e) {
      if (p.fused[e])
        continue;
      size_t u = src(e), v = dst(e);
      if (u == v || indirect(u, v))
        continue;
      int64_t g = std::gcd(cl[u].q, cl[v].q);
      if (g > bg) {
        bg = g;
        bu = static_cast<long>(u);
        bv = static_cast<long>(v);
      }
    }
    if (bu < 0)
      return false;
    Cluster c{bg, -1, {{bu, cl[bu].q / bg}, {bv, cl[bv].q / bg}}};
    size_t ci = cl.size();
    cl.push_back(c);
    alive[bu] = alive[bv] = false;
    alive.push_back(true);
    for (size_t &o : owner)
      if (o == static_cast<size_t>(bu) || o == static_cast<size_t>(bv))
        o = ci;
    --live;
  }
  size_t root = 0;
  while (!alive[root])
    ++root;
  std::function<void(size_t, int64_t)> expand = [&](size_t c, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
      if (cl[c].node >= 0)
        order.push_back(cl[c].node);
      else
        for (auto [k, cnt] : cl[c].kids)
          expand(k, cnt);
    }
  };
  std::function<std::string(size_t, int64_t)> show = [&](size_t c, int64_t n) {
    std::string body;
    if (cl[c].node >= 0) {
      body = sdfNodeName(p.nodes[cl[c].node]);
    } else {
      SmallVector<std::string> parts;
      for (auto [k, cnt] : cl[c].kids)
        parts.push_back(show(k, cnt));
      body = llvm::join(parts, " ");
    }
    return n > 1 ? "(" + std::to_string(n) + " " + body + ")" : body;
  };
  expand(root, cl[root].q);
  nest = show(root, cl[root].q);
  return true;
}

/// Static token addresses of a firing sequence: buffer instances, port
/// references and end-of-period moves.  False when the sequence is not a
/// complete admissible period.
bool sdfSimulate(const SdfMode &m, const SdfPlan &p, SdfSchedule &s) {
  size_t E = m.edges.size();
  int64_t N = s.order.size();
  std::vector<int64_t> head(E, 0), tail(E, 0);
  std::vector<long> cur(E, -1);
  for (size_t e = 0; e < E; ++e)
    if (!p.fused[e] && m.edges[e].initial > 0) {
      cur[e] = s.insts.size();
      s.insts.push_back({e, 0, N - 1, m.edges[e].initial, true});
      tail[e] = m.edges[e].initial;
    }
  for (int64_t f = 0; f < N; ++f) {
    const SdfNode &n = p.nodes[s.order[f]];
    std::vector<std::pair<size_t, int64_t>> r;
    for (size_t e : n.in) {
      if (tail[e] - head[e] < m.edges[e].consume)
        return false;
      r.push_back({static_cast<size_t>(cur[e]), head[e]});
      head[e] += m.edges[e].consume;
    }
    for (size_t e : n.out) {
      if (cur[e] < 0) {
        cur[e] = s.insts.size();
        s.insts.push_back({e, f, -1, 0, false});
      }
      r.push_back({static_cast<size_t>(cur[e]), tail[e]});
      tail[e] += m.edges[e].produce;
      SdfInst &in = s.insts[cur[e]];
      in.peak = std::max(in.peak, tail[e]);
    }
    // An edge emptied by this firing ends its instance (delay instances
    // persist) and refills from its start.
    for (const std::vector<size_t> *ports : {&n.in, &n.out})
      for (size_t e : *ports)
        if (cur[e] >= 0 && head[e] == tail[e]) {
          if (!s.insts[cur[e]].delay) {
            s.insts[cur[e]].end = f;
            cur[e] = -1;
          }
          head[e] = tail[e] = 0;
        }
    s.refs.push_back(std::move(r));
  }
  for (size_t e = 0; e < E; ++e) {
    if (p.fused[e])
      continue;
    if (m.edges[e].initial == 0) {
      if (cur[e] >= 0)
        return false;
    } else {
      if (tail[e] - head[e] != m.edges[e].initial)
        return false;
      if (head[e] > 0)
        s.moves.push_back({static_cast<size_t>(cur[e]), head[e]});
    }
  }
  return true;
}

bool sdfConflict(const SdfInst &a, const SdfInst &b) {
  return a.start <= b.end && b.start <= a.end;
}

/// First-fit placement of the instances in `order`; returns the extent.
int64_t sdfFirstFit(std::vector<SdfInst> &insts,
                    const std::vector<size_t> &order) {
  std::vector<size_t> placed;
  int64_t total = 0;
  for (size_t i : order) {
    std::vector<std::pair<int64_t, int64_t>> busy;
    for (size_t j : placed)
      if (sdfConflict(insts[i], insts[j]))
        busy.push_back({insts[j].offset, insts[j].offset + insts[j].bytes});
    llvm::sort(busy);
    int64_t o = 0;
    for (auto [lo, hi] : busy) {
      if (o + insts[i].bytes <= lo)
        break;
      o = std::max(o, hi);
    }
    insts[i].offset = o;
    total = std::max(total, o + insts[i].bytes);
    placed.push_back(i);
  }
  return total;
}

/// Sizes and places the instances, then checks the plan.
bool sdfAllocate(const SdfMode &m, int64_t tb, SdfSchedule &s) {
  for (SdfInst &in : s.insts)
    in.bytes = sdfRound(in.peak * tb);
  std::vector<size_t> idx(s.insts.size());
  std::iota(idx.begin(), idx.end(), 0);
  auto dur = [&](size_t i) { return s.insts[i].end - s.insts[i].start; };
  struct Order {
    const char *name;
    std::function<bool(size_t, size_t)> less;
  };
  Order orders[] = {
      {"decreasing size",
       [&](size_t a, size_t b) {
         return std::make_tuple(-s.insts[a].bytes, s.insts[a].start, a) <
                std::make_tuple(-s.insts[b].bytes, s.insts[b].start, b);
       }},
      {"start firing",
       [&](size_t a, size_t b) {
         return std::make_tuple(s.insts[a].start, -s.insts[a].bytes, a) <
                std::make_tuple(s.insts[b].start, -s.insts[b].bytes, b);
       }},
      {"decreasing duration",
       [&](size_t a, size_t b) {
         return std::make_tuple(-dur(a), -s.insts[a].bytes, a) <
                std::make_tuple(-dur(b), -s.insts[b].bytes, b);
       }},
  };
  std::vector<SdfInst> best;
  for (Order &o : orders) {
    std::vector<size_t> ord = idx;
    llvm::sort(ord, o.less);
    std::vector<SdfInst> trial = s.insts;
    int64_t total = sdfFirstFit(trial, ord);
    if (best.empty() || total < s.scratch) {
      best = trial;
      s.scratch = total;
      s.allocator = o.name;
    }
  }
  s.insts = best;
  // Checker: instances live at the same firing never share a byte, and
  // every port access lies inside its instance.
  int64_t N = s.order.size();
  for (int64_t f = 0; f < N; ++f) {
    int64_t live = 0;
    for (size_t i = 0; i < s.insts.size(); ++i) {
      const SdfInst &a = s.insts[i];
      if (a.start > f || a.end < f)
        continue;
      live += a.bytes;
      for (size_t j = i + 1; j < s.insts.size(); ++j) {
        const SdfInst &b = s.insts[j];
        if (b.start > f || b.end < f)
          continue;
        if (a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes) {
          errs() << "r0-gen sdf: internal error: buffers of "
                 << sdfEdgeName(m.edges[a.edge]) << " and "
                 << sdfEdgeName(m.edges[b.edge]) << " overlap at firing " << f
                 << "\n";
          return false;
        }
      }
    }
    s.maxLive = std::max(s.maxLive, live);
  }
  return true;
}

/// Checks that every port access stays inside its instance.
bool sdfCheckPorts(const SdfMode &m, const SdfPlan &p, int64_t tb,
                   const SdfSchedule &s) {
  for (size_t f = 0; f < s.order.size(); ++f) {
    const SdfNode &n = p.nodes[s.order[f]];
    size_t k = 0;
    for (const std::vector<size_t> *ports : {&n.in, &n.out})
      for (size_t e : *ports) {
        auto [inst, pos] = s.refs[f][k++];
        int64_t count =
            ports == &n.in ? m.edges[e].consume : m.edges[e].produce;
        const SdfInst &in = s.insts[inst];
        if (in.edge != e || pos < 0 || (pos + count) * tb > in.bytes ||
            in.offset + in.bytes > s.scratch) {
          errs() << "r0-gen sdf: internal error: port " << sdfEdgeName(m.edges[e])
                 << " of firing " << f << " leaves its buffer\n";
          return false;
        }
      }
  }
  return true;
}

/// Repetitions, fusion, candidate schedules and the chosen plan of a mode.
bool sdfCompile(StringRef path, const SdfMode &m, int64_t tb, SdfPlan &p) {
  if (!sdfRepetitions(m, p.reps) || !sdfFuse(path, m, p))
    return false;
  auto add = [&](const char *name, std::vector<size_t> order,
                 std::string note) {
    SdfSchedule s;
    s.name = name;
    s.note = std::move(note);
    s.order = std::move(order);
    p.cands.push_back(std::move(s));
  };
  add("declaration", sdfListSchedule(m, p, SdfRule::Declaration), "");
  add("min-buffer", sdfListSchedule(m, p, SdfRule::MinBuffer), "");
  add("demand", sdfListSchedule(m, p, SdfRule::Demand), "");
  std::vector<size_t> topo = sdfTopological(m, p);
  if (topo.empty()) {
    add("flat-sas", {}, "n/a: cyclic");
    add("apgan", {}, "n/a: cyclic");
  } else {
    std::vector<size_t> flat;
    for (size_t k : topo)
      flat.insert(flat.end(), p.nodes[k].q, k);
    add("flat-sas", flat, "");
    std::vector<size_t> ap;
    std::string nest;
    if (sdfApgan(m, p, ap, nest))
      add("apgan", ap, "schedule " + nest);
    else
      add("apgan", {}, "n/a: no clusterable pair");
  }
  if (p.cands[0].order.empty()) {
    errs() << "r0-gen sdf: graph deadlocks"
           << (m.name.empty() ? "" : " in mode " + m.name) << "\n";
    return false;
  }
  bool have = false;
  for (size_t c = 0; c < p.cands.size(); ++c) {
    SdfSchedule &s = p.cands[c];
    if (s.order.empty())
      continue;
    if (!sdfSimulate(m, p, s)) {
      errs() << "r0-gen sdf: internal error: candidate " << s.name
             << " is not an admissible period\n";
      return false;
    }
    if (!sdfAllocate(m, tb, s) || !sdfCheckPorts(m, p, tb, s))
      return false;
    s.ok = true;
    s.latency = static_cast<int64_t>(s.order.size());
    for (size_t f = 0; f < s.order.size(); ++f)
      if (p.nodes[s.order[f]].out.empty()) {
        s.latency = f;
        break;
      }
    if (llvm::none_of(p.nodes, [](const SdfNode &n) { return n.out.empty(); }))
      s.latency = 0;
    const SdfSchedule &b = p.cands[p.best];
    if (!have || std::make_pair(s.scratch, s.latency) <
                     std::make_pair(b.scratch, b.latency))
      p.best = c;
    have = true;
  }
  return true;
}

/// The comment block describing a mode's plan.
std::string sdfDescribe(const SdfMode &m, const SdfPlan &p, int64_t tb) {
  std::string out;
  raw_string_ostream os(out);
  os << "// Repetitions:";
  for (const std::string &a : m.actors)
    os << " " << a << " " << p.reps.at(a);
  os << "\n";
  for (const SdfNode &n : p.nodes) {
    if (n.members.size() < 2)
      continue;
    os << "// Fused: " << sdfNodeName(n) << " -> " << n.symbol;
    for (size_t e = 0; e < m.edges.size(); ++e)
      if (p.fused[e] && p.nodeOf.at(m.edges[e].src) ==
                            p.nodeOf.at(n.members.front()))
        os << ", edge " << sdfEdgeName(m.edges[e]) << " removed ("
           << sdfRound(m.edges[e].produce * tb) << " B)";
    os << "\n";
  }
  os << "// Candidates (scratch after buffer reuse, latency = firings before "
        "the first sink firing):\n";
  for (const SdfSchedule &s : p.cands) {
    os << "//   " << llvm::left_justify(s.name, 12);
    if (s.ok)
      os << " " << s.scratch << " B, latency " << s.latency;
    if (!s.note.empty())
      os << (s.ok ? "; " : " ") << s.note;
    os << "\n";
  }
  const SdfSchedule &s = p.cands[p.best];
  os << "// Chosen: " << s.name << "\n// Firing order:";
  for (size_t k : s.order)
    os << " " << sdfNodeName(p.nodes[k]);
  os << "\n// Buffers (edge: live firings, bytes @ offset):\n";
  std::map<size_t, int64_t> perEdge;
  for (const SdfInst &in : s.insts) {
    os << "//   " << sdfEdgeName(m.edges[in.edge]) << ": " << in.start << ".."
       << in.end << (in.delay ? " (delay)" : "") << ", " << in.bytes << " B @ "
       << in.offset << "\n";
    perEdge[in.edge] = std::max(perEdge[in.edge], in.bytes);
  }
  int64_t disjoint = 0;
  for (auto [e, b] : perEdge)
    disjoint += b;
  os << "// Scratch " << s.scratch << " B (first-fit by " << s.allocator
     << "; max live " << s.maxLive << " B; one buffer per edge " << disjoint
     << " B)\n";
  return out;
}

/// Emits a mode's step function: one kernel call per firing, then the
/// moves that return delay tokens to their instance start.
bool sdfEmitStep(Gen &gen, StringRef name, bool internal, const SdfMode &m,
                 const SdfPlan &p, int64_t tb,
                 std::map<std::string, size_t> &arity) {
  const SdfSchedule &s = p.cands[p.best];
  for (const SdfNode &n : p.nodes) {
    size_t ports = n.in.size() + n.out.size();
    auto [it, fresh] = arity.emplace(n.symbol, ports);
    if (!fresh && it->second != ports) {
      errs() << "r0-gen sdf: kernel " << n.symbol << " used with "
             << it->second << " and " << ports << " ports\n";
      return false;
    }
    gen.declare(n.symbol, gen.i64, SmallVector<Type>(ports + 1, gen.ptr));
  }
  if (!s.moves.empty())
    gen.declare("memmove", gen.ptr, {gen.ptr, gen.ptr, gen.i64});
  auto fn = LLVM::LLVMFuncOp::create(
      gen.b, gen.loc, name,
      LLVM::LLVMFunctionType::get(gen.i64, {gen.ptr, gen.ptr}),
      internal ? LLVM::Linkage::Internal : LLVM::Linkage::External);
  OpBuilder fb(gen.b.getContext());
  Block *entry = fn.addEntryBlock(fb);
  fb.setInsertionPointToStart(entry);
  Value ctx = entry->getArgument(0), scr = entry->getArgument(1);
  auto at = [&](int64_t off) -> Value {
    if (off == 0)
      return scr;
    return LLVM::GEPOp::create(fb, gen.loc, gen.ptr, gen.i8, scr,
                               ArrayRef<LLVM::GEPArg>{
                                   static_cast<int32_t>(off)});
  };
  // One work.fire per firing: the kernel, its ports and their SDF rates.
  for (size_t f = 0; f < s.order.size(); ++f) {
    const SdfNode &node = p.nodes[s.order[f]];
    SmallVector<Value> ports;
    for (auto [inst, pos] : s.refs[f])
      ports.push_back(at(s.insts[inst].offset + pos * tb));
    SmallVector<int64_t> consume, produce;
    for (size_t e : node.in)
      consume.push_back(m.edges[e].consume);
    for (size_t e : node.out)
      produce.push_back(m.edges[e].produce);
    ring0::work::FireOp::create(
        fb, gen.loc, FlatSymbolRefAttr::get(gen.b.getContext(), node.symbol),
        ctx, ports, fb.getDenseI64ArrayAttr(consume),
        fb.getDenseI64ArrayAttr(produce));
  }
  for (auto [inst, headPos] : s.moves) {
    const SdfInst &in = s.insts[inst];
    LLVM::CallOp::create(
        fb, gen.loc,
        cast<LLVM::LLVMFuncOp>(
            SymbolTable::lookupSymbolIn(*gen.module, "memmove")),
        ValueRange{at(in.offset), at(in.offset + headPos * tb),
                   gen.c64(fb, m.edges[in.edge].initial * tb)});
  }
  LLVM::ReturnOp::create(fb, gen.loc,
                         gen.c64(fb, static_cast<int64_t>(s.order.size())));
  return true;
}

int genSdf(StringRef path, Gen &gen) {
  auto buf = MemoryBuffer::getFile(path);
  if (!buf) {
    errs() << "r0-gen sdf: cannot read " << path << "\n";
    return 1;
  }
  SdfGraph g;
  if (!parseGraph(path, (*buf)->getBuffer(), g))
    return 1;
  int64_t tb = g.tokenBytes;
  std::vector<SdfPlan> plans(g.modes.size());
  int64_t scratch = 0;
  for (size_t i = 0; i < g.modes.size(); ++i) {
    if (!sdfCompile(path, g.modes[i], tb, plans[i]))
      return 1;
    scratch = std::max(scratch, plans[i].cands[plans[i].best].scratch);
  }
  std::string comment = ("// Generated by r0-gen sdf from " + path + ".\n").str();
  for (size_t i = 0; i < g.modes.size(); ++i) {
    if (g.moded)
      comment += "// Mode " + g.modes[i].name + " (" + std::to_string(i) +
                 "):\n";
    comment += sdfDescribe(g.modes[i], plans[i], tb);
  }

  // Transitions: per ordered pair of modes, the delay edges of `to` that
  // carry their tokens from `from` and those that start zeroed.
  struct Copy {
    int64_t src, dst, bytes;
  };
  struct Transition {
    size_t from, to;
    std::vector<Copy> carry, moved; // moved: carry with differing offsets
    std::vector<std::pair<int64_t, int64_t>> zero; // (offset, bytes)
  };
  std::vector<Transition> trans;
  int64_t staging = 0;
  if (g.moded) {
    auto delayOffset = [&](size_t mi, size_t e) {
      for (const SdfInst &in : plans[mi].cands[plans[mi].best].insts)
        if (in.delay && in.edge == e)
          return in.offset;
      llvm_unreachable("delay edge without its instance");
    };
    for (size_t a = 0; a < g.modes.size(); ++a)
      for (size_t b = 0; b < g.modes.size(); ++b) {
        if (a == b)
          continue;
        const SdfMode &ma = g.modes[a], &mb = g.modes[b];
        Transition t{a, b, {}, {}, {}};
        std::vector<bool> used(ma.edges.size(), false);
        for (size_t eb = 0; eb < mb.edges.size(); ++eb) {
          const SdfEdge &x = mb.edges[eb];
          if (x.initial == 0)
            continue;
          int64_t bytes = x.initial * tb, dst = delayOffset(b, eb);
          long twin = -1;
          for (size_t ea = 0; ea < ma.edges.size() && twin < 0; ++ea) {
            const SdfEdge &y = ma.edges[ea];
            if (!used[ea] && y.src == x.src && y.dst == x.dst &&
                y.produce == x.produce && y.consume == x.consume &&
                y.initial == x.initial)
              twin = static_cast<long>(ea);
          }
          if (twin < 0) {
            t.zero.push_back({dst, bytes});
            continue;
          }
          used[twin] = true;
          Copy c{delayOffset(a, twin), dst, bytes};
          (c.src == c.dst ? t.carry : t.moved).push_back(c);
        }
        int64_t stage = 0;
        for (const Copy &c : t.moved)
          stage += sdfRound(c.bytes);
        staging = std::max(staging, stage);
        if (!t.carry.empty() || !t.moved.empty() || !t.zero.empty())
          trans.push_back(std::move(t));
      }
    if (trans.empty())
      comment += "// Transitions: no mode has delay tokens; every edge is "
                 "empty at a period boundary.\n";
    for (const Transition &t : trans) {
      comment += "// Transition " + g.modes[t.from].name + " -> " +
                 g.modes[t.to].name + ":";
      for (const Copy &c : t.carry)
        comment += " keep " + std::to_string(c.bytes) + " B @ " +
                   std::to_string(c.dst) + ";";
      for (const Copy &c : t.moved)
        comment += " carry " + std::to_string(c.bytes) + " B " +
                   std::to_string(c.src) + " -> " + std::to_string(c.dst) +
                   ";";
      for (auto [off, bytes] : t.zero)
        comment += " zero " + std::to_string(bytes) + " B @ " +
                   std::to_string(off) + ";";
      comment += "\n";
    }
    if (staging)
      comment += "// Staging: " + std::to_string(staging) + " B @ " +
                 std::to_string(scratch) + "\n";
  }
  if (scratch + staging > INT32_MAX) {
    errs() << "r0-gen sdf: scratch area exceeds 2 GiB\n";
    return 1;
  }
  gen.comment = comment;
  gen.scalar(g.name + "_sdf_scratch_bytes", scratch + staging);
  std::map<std::string, size_t> arity;
  if (!g.moded)
    return sdfEmitStep(gen, g.name + "_sdf_step", false, g.modes[0], plans[0],
                       tb, arity)
               ? 0
               : 1;

  int64_t M = g.modes.size();
  gen.scalar(g.name + "_sdf_modes", M);
  std::vector<LLVM::LLVMFuncOp> steps;
  for (size_t i = 0; i < g.modes.size(); ++i) {
    std::string name = g.name + "_sdf_step_" + g.modes[i].name;
    if (!sdfEmitStep(gen, name, true, g.modes[i], plans[i], tb, arity))
      return 1;
    steps.push_back(
        cast<LLVM::LLVMFuncOp>(SymbolTable::lookupSymbolIn(*gen.module, name)));
  }
  OpBuilder fb(gen.b.getContext());
  Location loc = gen.loc;
  // NAME_sdf_step(ctx, scratch, mode): the finite-mode dispatch to the
  // mode's step (work.mode_dispatch: -EINVAL for an unknown mode).
  {
    auto fn = LLVM::LLVMFuncOp::create(
        gen.b, loc, g.name + "_sdf_step",
        LLVM::LLVMFunctionType::get(gen.i64, {gen.ptr, gen.ptr, gen.i64}));
    Block *entry = fn.addEntryBlock(fb);
    fb.setInsertionPointToEnd(entry);
    SmallVector<Attribute> modes;
    for (LLVM::LLVMFuncOp step : steps)
      modes.push_back(FlatSymbolRefAttr::get(step.getSymNameAttr()));
    Value r = ring0::work::ModeDispatchOp::create(
        fb, loc, gen.i64, entry->getArgument(2), fb.getArrayAttr(modes),
        ValueRange{entry->getArgument(0), entry->getArgument(1)});
    LLVM::ReturnOp::create(fb, loc, r);
  }
  // NAME_sdf_transition(scratch, from, to).
  auto libc = [&](StringRef name, ArrayRef<Type> args) {
    gen.declare(name, gen.ptr, args);
    return cast<LLVM::LLVMFuncOp>(SymbolTable::lookupSymbolIn(*gen.module, name));
  };
  auto fn = LLVM::LLVMFuncOp::create(
      gen.b, loc, g.name + "_sdf_transition",
      LLVM::LLVMFunctionType::get(gen.i64, {gen.ptr, gen.i64, gen.i64}));
  Block *entry = fn.addEntryBlock(fb);
  Region &body = fn.getBody();
  Value scr = entry->getArgument(0), from = entry->getArgument(1),
        to = entry->getArgument(2);
  Block *bad = fb.createBlock(&body, body.end());
  LLVM::ReturnOp::create(fb, loc, gen.c64(fb, -22));
  Block *done = fb.createBlock(&body, body.end());
  LLVM::ReturnOp::create(fb, loc, gen.c64(fb, 0));
  auto at = [&](int64_t off) -> Value {
    if (off == 0)
      return scr;
    return LLVM::GEPOp::create(fb, loc, gen.ptr, gen.i8, scr,
                               ArrayRef<LLVM::GEPArg>{
                                   static_cast<int32_t>(off)});
  };
  SmallVector<APInt> cases;
  SmallVector<Block *> dests;
  for (const Transition &t : trans) {
    Block *blk = fb.createBlock(&body, body.end());
    int64_t stage = scratch;
    std::vector<int64_t> slots;
    auto memcpy = [&] { return libc("memcpy", {gen.ptr, gen.ptr, gen.i64}); };
    for (const Copy &c : t.moved) {
      slots.push_back(stage);
      LLVM::CallOp::create(fb, loc, memcpy(),
                           ValueRange{at(stage), at(c.src),
                                      gen.c64(fb, c.bytes)});
      stage += sdfRound(c.bytes);
    }
    for (auto [off, bytes] : t.zero)
      LLVM::CallOp::create(
          fb, loc, libc("memset", {gen.ptr, gen.i8, gen.i64}),
          ValueRange{at(off), LLVM::ConstantOp::create(fb, loc, gen.i8, 0),
                     gen.c64(fb, bytes)});
    for (size_t k = 0; k < t.moved.size(); ++k)
      LLVM::CallOp::create(fb, loc, memcpy(),
                           ValueRange{at(t.moved[k].dst), at(slots[k]),
                                      gen.c64(fb, t.moved[k].bytes)});
    LLVM::BrOp::create(fb, loc, ValueRange{}, done);
    cases.push_back(APInt(64, t.from * M + t.to));
    dests.push_back(blk);
  }
  // Without delay tokens in any mode a valid transition has nothing to do.
  Block *dispatch = done;
  if (!trans.empty()) {
    dispatch = fb.createBlock(&body, body.end());
    Value key = LLVM::AddOp::create(
        fb, loc, LLVM::MulOp::create(fb, loc, from, gen.c64(fb, M)), to);
    LLVM::SwitchOp::create(fb, loc, key, done, ValueRange{},
                           ArrayRef<APInt>(cases), BlockRange(dests),
                           SmallVector<ValueRange>(dests.size(), ValueRange{}));
  }
  fb.setInsertionPointToEnd(entry);
  Value mc = gen.c64(fb, M);
  Value okFrom = LLVM::ICmpOp::create(fb, loc, LLVM::ICmpPredicate::ult, from, mc);
  Value okTo = LLVM::ICmpOp::create(fb, loc, LLVM::ICmpPredicate::ult, to, mc);
  LLVM::CondBrOp::create(fb, loc, LLVM::AndOp::create(fb, loc, okFrom, okTo),
                         dispatch, bad);
  return 0;
}

//===-- tests -----------------------------------------------------------------===//

// Test registry: every public `test_*` function of type () -> i64 defined
// in a module under DIR (parsed as MLIR), sorted by name.  Any other
// function named test_* (wrong type, private) is an error.  Emits
//   @r0_test_count : i64
//   @r0_tests : array<N x struct<(ptr name, ptr fn, ptr cases, i64 timeout_ms,
//                                 i64 flags)>>
// `cases` is the function's `test.cases = "a,b"` attribute as a C string
// (the verify cases that run it), null when absent: a generic test, run
// only by the full-suite cases (base and the other `suite=full` cases of
// tools/cases; a device case boots with suite=own and runs only the tests
// that name it, guest/test/runner.mlir).
// `timeout_ms` is its `test.timeout_ms = N : i64` attribute (the runner's
// watchdog limit for the test, N > 0), 0 when absent (the runner's
// default); any other value or type is an error.  `flags` holds the unit
// attributes the function carries: bit 0 `test.pure` (the runner may run
// it concurrently with other pure tests), bit 1 `test.exclusive` (a
// timing-sensitive or stateful test: a sharded verify boot runs it in
// shard 0 only); guest/test/runner.mlir reads both.  Either attribute with
// a value is an error.
int genTests(StringRef dir, Gen &g) {
  struct Test {
    std::string name, cases;
    int64_t timeoutMs;
    int64_t flags;
  };
  std::vector<Test> tests;
  std::vector<std::string> files;
  std::error_code ec;
  for (sys::fs::recursive_directory_iterator it(dir, ec), end; it != end && !ec;
       it.increment(ec))
    if (StringRef(it->path()).ends_with(".mlir"))
      files.push_back(it->path());
  if (ec) {
    errs() << "r0-gen tests: " << dir << ": " << ec.message() << "\n";
    return 1;
  }
  llvm::sort(files);
  // One task per module on the context's thread pool: each parses its file
  // and collects its own tests; the lists concatenate in sorted file order
  // and are then sorted by name, so the registry does not depend on the
  // schedule.  Diagnostics go through a ParallelDiagnosticHandler keyed by
  // file index, so they print in the order a sequential pass would.
  MLIRContext *ctx = g.b.getContext();
  ParserConfig config(ctx);
  std::vector<std::vector<Test>> perFile(files.size());
  std::vector<char> badFile(files.size(), 0);
  ParallelDiagnosticHandler diags(ctx);
  LogicalResult parsed =
      failableParallelForEachN(ctx, 0, files.size(), [&](size_t i) {
    diags.setOrderIDForThread(i);
    llvm::scope_exit done([&] { diags.eraseOrderIDForThread(); });
    OwningOpRef<ModuleOp> m = parseSourceFile<ModuleOp>(files[i], config);
    if (!m)
      return failure();
    for (Operation &op : *m->getBody()) {
      auto fn = dyn_cast<FunctionOpInterface>(op);
      if (!fn || !fn.getName().starts_with("test_") || fn.isExternal())
        continue;
      auto lf = dyn_cast<LLVM::LLVMFuncOp>(op);
      bool isPublic = cast<SymbolOpInterface>(op).isPublic() &&
                      (!lf || lf.getLinkage() == LLVM::Linkage::External);
      bool typeOk = fn.getArgumentTypes().empty() &&
                    fn.getResultTypes().size() == 1 &&
                    fn.getResultTypes()[0].isInteger(64);
      if (!isPublic || !typeOk) {
        op.emitError("test function '")
            << fn.getName() << "' must be public with type () -> i64";
        badFile[i] = 1;
        continue;
      }
      auto cases = op.getAttrOfType<StringAttr>("test.cases");
      int64_t timeoutMs = 0;
      if (Attribute t = op.getAttr("test.timeout_ms")) {
        auto ia = dyn_cast<IntegerAttr>(t);
        if (!ia || !ia.getType().isInteger(64) || ia.getInt() <= 0) {
          op.emitError("test.timeout_ms of '")
              << fn.getName() << "' must be a positive i64";
          badFile[i] = 1;
          continue;
        }
        timeoutMs = ia.getInt();
      }
      // Flag bit i: the unit attribute kFlagAttrs[i].
      static constexpr const char *kFlagAttrs[] = {"test.pure", "test.exclusive"};
      int64_t flags = 0;
      bool badFlag = false;
      for (auto [bit, name] : llvm::enumerate(kFlagAttrs)) {
        Attribute f = op.getAttr(name);
        if (!f)
          continue;
        if (!isa<UnitAttr>(f)) {
          op.emitError(name) << " of '" << fn.getName()
                             << "' must be a unit attribute";
          badFlag = true;
        }
        flags |= int64_t(1) << bit;
      }
      if (badFlag) {
        badFile[i] = 1;
        continue;
      }
      perFile[i].push_back(
          {fn.getName().str(), cases ? cases.str() : "", timeoutMs, flags});
    }
    return success();
  });
  if (failed(parsed) || llvm::is_contained(badFile, 1))
    return 1;
  for (std::vector<Test> &local : perFile)
    tests.insert(tests.end(), std::make_move_iterator(local.begin()),
                 std::make_move_iterator(local.end()));
  llvm::sort(tests, [](const Test &a, const Test &b) { return a.name < b.name; });
  for (size_t i = 1; i < tests.size(); ++i)
    if (tests[i].name == tests[i - 1].name) {
      errs() << "r0-gen tests: duplicate test name " << tests[i].name << "\n";
      return 1;
    }
  size_t n = tests.size();
  g.comment = ("// Generated by r0-gen tests: registry of " + Twine(n) +
               " tests.\n")
                  .str();
  for (size_t i = 0; i < n; ++i) {
    g.declare(tests[i].name, g.i64, {});
    g.bytes(("r0_test_name" + Twine(i)).str(), tests[i].name + '\0',
            /*external=*/false);
    if (!tests[i].cases.empty())
      g.bytes(("r0_test_cases" + Twine(i)).str(), tests[i].cases + '\0',
              /*external=*/false);
  }
  g.scalar("r0_test_count", n);
  auto st = LLVM::LLVMStructType::getLiteral(g.b.getContext(),
                                             {g.ptr, g.ptr, g.ptr, g.i64, g.i64});
  g.structTable("r0_tests", st, n, [&](OpBuilder &ib, size_t i) {
    Value cases = tests[i].cases.empty()
                      ? g.null(ib)
                      : g.addr(ib, ("r0_test_cases" + Twine(i)).str());
    return SmallVector<Value>{g.addr(ib, ("r0_test_name" + Twine(i)).str()),
                              g.addr(ib, tests[i].name), cases,
                              g.c64(ib, tests[i].timeoutMs),
                              g.c64(ib, tests[i].flags)};
  });
  return 0;
}

//===-- certs -----------------------------------------------------------------===//
// Trust store for guest/crypto/x509.mlir: every `BEGIN CERTIFICATE` block of
// a PEM bundle (RFC 7468 §5) is base64-decoded and its DER walked far enough
// (RFC 5280 §4.1: Certificate -> TBSCertificate -> subject, SPKI) to record
// where the subject Name and the public key sit.  Output, per certificate i:
//   @x509_root_<i>                      the DER bytes
// and
//   @x509_trust_count : i64
//   @x509_trust_store : array<N x struct<(ptr, i64, i64, i64, i64, i64, i64)>>
//     {der, der_len, subject_off, subject_len, key_alg, key_off, key_len}
// subject_off/len span the whole Name TLV; key_off/len the subjectPublicKey
// BIT STRING contents after the unused-bits octet.  key_alg (as
// guest/crypto/x509.mlir): 0 unknown, 1 Ed25519, 2 ECDSA P-256, 3 RSA
// (rsaEncryption), 4 ECDSA P-384, 5 ECDSA P-521, 6 RSASSA-PSS key, 7 other
// EC curve.  A
// certificate that does not parse fails the build.  O(bundle size).

struct Tlv {
  unsigned tag = 0;
  size_t start = 0, body = 0, end = 0; // TLV start, contents start, end
};

/// Reads the DER TLV at `pos` (< `limit`); single-octet tags only (all that
/// RFC 5280 certificates use), definite lengths up to 4 octets.
bool readTlv(const std::vector<uint8_t> &b, size_t pos, size_t limit,
             Tlv &t) {
  if (pos + 2 > limit || (b[pos] & 0x1F) == 0x1F)
    return false;
  t.tag = b[pos];
  t.start = pos;
  size_t len = b[pos + 1], p = pos + 2;
  if (len & 0x80) {
    size_t n = len & 0x7F;
    if (n == 0 || n > 4 || p + n > limit)
      return false;
    len = 0;
    for (size_t i = 0; i < n; ++i)
      len = (len << 8) | b[p + i];
    p += n;
  }
  if (len > limit - p)
    return false;
  t.body = p;
  t.end = p + len;
  return true;
}

bool base64Decode(StringRef text, std::vector<uint8_t> &out) {
  uint32_t acc = 0;
  int bits = 0;
  size_t pad = 0;
  for (char c : text) {
    int v;
    if (c >= 'A' && c <= 'Z')
      v = c - 'A';
    else if (c >= 'a' && c <= 'z')
      v = c - 'a' + 26;
    else if (c >= '0' && c <= '9')
      v = c - '0' + 52;
    else if (c == '+')
      v = 62;
    else if (c == '/')
      v = 63;
    else if (c == '=') {
      ++pad;
      continue;
    } else if (isspace(static_cast<unsigned char>(c)))
      continue;
    else
      return false;
    if (pad)
      return false;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>(acc >> bits));
    }
  }
  // n data characters leave (6n mod 8) bits: 0, 2 or 4, padded by 0, 1 or 2 '='.
  return bits < 6 && pad == static_cast<size_t>(bits / 2) &&
         (acc & ((1u << bits) - 1)) == 0;
}

struct Anchor {
  std::vector<uint8_t> der;
  size_t subjOff = 0, subjLen = 0, keyOff = 0, keyLen = 0;
  int keyAlg = 0;
};

bool oidIs(const std::vector<uint8_t> &b, const Tlv &t,
           std::initializer_list<uint8_t> want) {
  return t.tag == 0x06 && t.end - t.body == want.size() &&
         std::equal(want.begin(), want.end(), b.begin() + t.body);
}

bool parseAnchor(Anchor &a) {
  const std::vector<uint8_t> &b = a.der;
  Tlv cert, tbs, f;
  if (!readTlv(b, 0, b.size(), cert) || cert.tag != 0x30 ||
      cert.end != b.size() || !readTlv(b, cert.body, cert.end, tbs) ||
      tbs.tag != 0x30)
    return false;
  size_t p = tbs.body;
  if (!readTlv(b, p, tbs.end, f))
    return false;
  if (f.tag == 0xA0) // [0] EXPLICIT version
    p = f.end;
  // serialNumber, signature, issuer, validity, subject.
  static const unsigned order[5] = {0x02, 0x30, 0x30, 0x30, 0x30};
  for (unsigned want : order) {
    if (!readTlv(b, p, tbs.end, f) || f.tag != want)
      return false;
    p = f.end;
  }
  a.subjOff = f.start;
  a.subjLen = f.end - f.start;
  Tlv spki, algId, oid, param, key;
  if (!readTlv(b, p, tbs.end, spki) || spki.tag != 0x30 ||
      !readTlv(b, spki.body, spki.end, algId) || algId.tag != 0x30 ||
      !readTlv(b, algId.body, algId.end, oid) || oid.tag != 0x06 ||
      !readTlv(b, algId.end, spki.end, key) || key.tag != 0x03 ||
      key.end == key.body || b[key.body] != 0)
    return false;
  a.keyOff = key.body + 1;
  a.keyLen = key.end - a.keyOff;
  if (oidIs(b, oid, {0x2B, 0x65, 0x70})) {
    a.keyAlg = 1;
  } else if (oidIs(b, oid, {0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01,
                            0x01})) {
    a.keyAlg = 3;
  } else if (oidIs(b, oid, {0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01,
                            0x0A})) {
    a.keyAlg = 6;
  } else if (oidIs(b, oid, {0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01})) {
    if (!readTlv(b, oid.end, algId.end, param))
      return false;
    if (oidIs(b, param, {0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07}))
      a.keyAlg = 2;
    else if (oidIs(b, param, {0x2B, 0x81, 0x04, 0x00, 0x22}))
      a.keyAlg = 4;
    else if (oidIs(b, param, {0x2B, 0x81, 0x04, 0x00, 0x23}))
      a.keyAlg = 5;
    else
      a.keyAlg = 7;
  }
  return true;
}

int genCerts(StringRef path, Gen &g) {
  auto buf = MemoryBuffer::getFile(path);
  if (!buf) {
    errs() << "r0-gen certs: cannot read " << path << "\n";
    return 1;
  }
  static constexpr StringRef kBegin = "-----BEGIN CERTIFICATE-----";
  static constexpr StringRef kEnd = "-----END CERTIFICATE-----";
  std::vector<Anchor> anchors;
  StringRef rest = (*buf)->getBuffer();
  for (size_t at; (at = rest.find(kBegin)) != StringRef::npos;) {
    rest = rest.drop_front(at + kBegin.size());
    size_t end = rest.find(kEnd);
    Anchor a;
    if (end == StringRef::npos || !base64Decode(rest.take_front(end), a.der) ||
        !parseAnchor(a)) {
      errs() << "r0-gen certs: " << path << ": certificate "
             << anchors.size() << " is malformed\n";
      return 1;
    }
    rest = rest.drop_front(end + kEnd.size());
    anchors.push_back(std::move(a));
  }
  size_t n = anchors.size();
  g.comment = ("// Generated by r0-gen certs from " + path + ": " + Twine(n) +
               " trust anchors.\n")
                  .str();
  for (size_t i = 0; i < n; ++i)
    g.bytes(("x509_root_" + Twine(i)).str(),
            StringRef(reinterpret_cast<const char *>(anchors[i].der.data()),
                      anchors[i].der.size()),
            /*external=*/false);
  g.scalar("x509_trust_count", n);
  SmallVector<Type> fields{g.ptr};
  fields.append(6, g.i64);
  auto st = LLVM::LLVMStructType::getLiteral(g.b.getContext(), fields);
  g.structTable("x509_trust_store", st, n, [&](OpBuilder &ib, size_t i) {
    const Anchor &a = anchors[i];
    SmallVector<Value> v{g.addr(ib, ("x509_root_" + Twine(i)).str())};
    for (uint64_t w : {static_cast<uint64_t>(a.der.size()), a.subjOff,
                       a.subjLen, static_cast<uint64_t>(a.keyAlg), a.keyOff,
                       a.keyLen})
      v.push_back(g.c64(ib, static_cast<int64_t>(w)));
    return v;
  });
  return 0;
}

//===-- mph -------------------------------------------------------------------===//
// Shell command registry (guest/apps/commands.txt): one command per line,
//   NAME SYMBOL HELP...
// ('#' starts a comment line; blank lines are skipped).  NAME is the typed
// word ([a-z0-9_-]+), SYMBOL the guest function `(!llvm.ptr) -> i64` that
// runs it, HELP the rest of the line.  HELP may start with the command's
// synopsis: when it starts with NAME followed by a space, ':' or its end,
// the synopsis is HELP up to the first ": " (or all of it).  A command
// without a synopsis takes no checked arguments and gets no usage line.
// Emits
//   @sh_cmd_count : i64
//   @sh_cmd_table : array<N x struct<(ptr name, i64 len, ptr fn, ptr help)>>
//       in minimal perfect hash order: entry v is the command whose name
//       hashes to v
//   @sh_cmd_order : array<N x i8>, the table index of each command in file
//       order (what `help`, completion and suggestions walk)
//   @sh_usage_<NAME> : "usage: <synopsis>" (NUL-terminated, public; '-' in
//       NAME becomes '_'), for commands with a synopsis only, which the
//       command's module passes to sh_usage
// and the PtrHash parameters guest/apps/shell.mlir `sh_cmd_lookup` probes.
// PtrHash (R. Groot Koerkamp, "PtrHash: Minimal Perfect Hashing at RAM
// Throughput", SEA 2025, arXiv:2502.15539), single part:
//   x = mix64(fnv1a64(name) ^ seed)                     one hash per key
//   b = x < split ? mulhi(x, mul_lo)                    skewed buckets: 60%
//                 : buckets_lo + mulhi(x - split, mul_hi)  of the keys go to
//                                                       30% of the buckets
//   s = mulhi((x << 32) ^ (pilots[b] * 0x517CC1B727220A95), slots)
//   v = s < N ? s : remap[s - N]
// mulhi(a, m) = (a * m) >> 64 maps a 64-bit value uniformly onto [0, m)
// without a division (Lemire's fast range reduction); buckets use the high
// half of x and slots the low half.  Pilots are 8 bits (@sh_mph_pilots, one
// byte per bucket); slots = ceil(N / alpha) and the used slots >= N are
// remapped onto the free slots below N (@sh_mph_remap, slots - N bytes) so
// the result is minimal; v is the table index, accepted only when its name
// equals the input.  Construction (ibid., section 3): buckets are taken
// largest first from a priority queue; a bucket gets the first pilot whose
// slots are distinct and free, else the pilot whose slots are distinct and
// whose occupants (none of the 16 most recently placed buckets) have the
// least sum of squared sizes; those are evicted and requeued (cuckoo-style).
// A seed whose placement exceeds 64 N evictions, or with no usable pilot
// for a bucket, is replaced by the next.  Parameters: alpha = 0.99 and
// lambda = 3 keys per bucket, PtrHash's defaults: alpha just below 1 keeps
// the remap table to a byte or two, and lambda = 3 keeps the pilot table
// at N / 3 bytes while 256 pilots per bucket still place the largest
// buckets; for the 50 commands that is 51 slots (one remap byte) and 17
// pilot bytes, and seed 0 places every bucket without an eviction.  Space:
// N / 3 pilot bytes, slots - N remap bytes and N order bytes besides the
// table.  Expected O(N) construction (ibid.); lookup
// is one FNV-1a pass over the name, one mix64, two multiply-highs, one
// pilot byte load (a remap byte load when s >= N), the table entry and one
// compare.  Measured against the hash-and-displace table it replaced
// (Belazzougui, Botelho, Dietzfelbinger, ESA 2009: two 64-bit divisions,
// two mix64 and a slot-map load), both called indirectly in the same boot
// over all 50 commands and 11 rejected words: 16.3-16.7 ns per hit and
// 11.6-12.0 ns per miss against 19.1-19.7 and 14.1-14.5 ns (medians of
// the quiet boots; faster in 84 of 100 interleaved passes each).

struct Command {
  std::string name, symbol, help;

  bool hasSynopsis() const {
    StringRef h = help;
    return h.starts_with(name) &&
           (h.size() == name.size() || h[name.size()] == ' ' ||
            h[name.size()] == ':');
  }
  std::string synopsis() const {
    return StringRef(help).substr(0, StringRef(help).find(": ")).str();
  }
  std::string usageSymbol() const {
    std::string s = "sh_usage_" + name;
    std::replace(s.begin(), s.end(), '-', '_');
    return s;
  }
};

bool parseCommands(StringRef path, StringRef text, std::vector<Command> &cmds) {
  SmallVector<StringRef> lines;
  text.split(lines, '\n');
  for (size_t ln = 0; ln < lines.size(); ++ln) {
    StringRef l = lines[ln].trim();
    if (l.empty() || l.starts_with("#"))
      continue;
    auto [name, r1] = l.split(' ');
    StringRef rest = r1.ltrim();
    auto [symbol, r2] = rest.split(' ');
    StringRef help = r2.trim();
    auto bad = [&](const char *why) {
      errs() << "r0-gen mph: " << path << ":" << ln + 1 << ": " << why << "\n";
      return false;
    };
    if (name.empty() || symbol.empty() || help.empty())
      return bad("expected NAME SYMBOL HELP");
    if (!llvm::all_of(name, [](char c) {
          return islower(static_cast<unsigned char>(c)) ||
                 isdigit(static_cast<unsigned char>(c)) || c == '_' || c == '-';
        }))
      return bad("command names are [a-z0-9_-]+");
    if (!llvm::all_of(symbol, [](char c) {
          return isalnum(static_cast<unsigned char>(c)) || c == '_';
        }) || isdigit(static_cast<unsigned char>(symbol[0])))
      return bad("bad function symbol");
    Command cmd{name.str(), symbol.str(), help.str()};
    for (const Command &c : cmds) {
      if (c.name == name)
        return bad("duplicate command name");
      if (c.usageSymbol() == cmd.usageSymbol())
        return bad("command names differ only in '-' and '_'");
    }
    cmds.push_back(std::move(cmd));
  }
  if (cmds.empty()) {
    errs() << "r0-gen mph: " << path << ": no commands\n";
    return false;
  }
  return true;
}

uint64_t mulhi(uint64_t a, uint64_t m) {
  return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * m) >> 64);
}

/// Single-part PtrHash over N keys (see above).
struct PtrHash {
  static constexpr uint64_t kPilotMul = 0x517CC1B727220A95ull;
  static constexpr size_t kRecent = 16;
  uint64_t n, seed = 0, split, mulLo, mulHi, bucketsLo, buckets, slots;
  std::vector<int64_t> pilots, remap;

  explicit PtrHash(uint64_t keys) : n(keys) {
    using u128 = unsigned __int128;
    const u128 two64 = u128(1) << 64;
    buckets = std::max<uint64_t>(2, (n + 2) / 3); // lambda = 3
    bucketsLo = (3 * buckets + 9) / 10;            // 30% of the buckets
    slots = (100 * n + 98) / 99;                   // alpha = 0.99
    split = static_cast<uint64_t>(two64 * 3 / 5);  // 60% of the keys
    mulLo = static_cast<uint64_t>((u128(bucketsLo) << 64) / split);
    mulHi = static_cast<uint64_t>((u128(buckets - bucketsLo) << 64) /
                                  (two64 - split));
  }
  uint64_t hash(StringRef name) const { return mix64(fnv1a64(name) ^ seed); }
  uint64_t bucket(uint64_t x) const {
    return x < split ? mulhi(x, mulLo) : bucketsLo + mulhi(x - split, mulHi);
  }
  uint64_t slot(uint64_t x, uint64_t pilot) const {
    return mulhi((x << 32) ^ (pilot * kPilotMul), slots);
  }
  uint64_t index(uint64_t x) const {
    uint64_t s = slot(x, pilots[bucket(x)]);
    return s < n ? s : remap[s - n];
  }

  /// Chooses the pilots and the remap table for the key hashes xs under
  /// the current seed; false when some bucket has no pilot with distinct
  /// slots outside the recently placed buckets, or after 64 N evictions.
  bool place(ArrayRef<uint64_t> xs) {
    std::vector<SmallVector<uint64_t, 4>> keys(buckets);
    for (uint64_t i = 0; i < xs.size(); ++i)
      keys[bucket(xs[i])].push_back(i);
    pilots.assign(buckets, 0);
    std::vector<int64_t> taken(slots, -1); // the bucket in each slot
    std::priority_queue<std::pair<uint64_t, int64_t>> queue; // largest first
    for (uint64_t b = 0; b < buckets; ++b)
      if (!keys[b].empty())
        queue.push({keys[b].size(), static_cast<int64_t>(b)});
    std::deque<int64_t> recent;
    uint64_t evictions = 0;
    SmallVector<uint64_t, 8> used;
    SmallVector<int64_t, 8> victims, evict;
    while (!queue.empty()) {
      int64_t b = queue.top().second;
      queue.pop();
      int64_t best = -1;
      uint64_t bestCost = UINT64_MAX;
      for (uint64_t p = 0; p < 256 && bestCost != 0; ++p) {
        used.clear();
        victims.clear();
        bool usable = true;
        uint64_t cost = 0;
        for (uint64_t k : keys[b]) {
          uint64_t s = slot(xs[k], p);
          int64_t o = taken[s];
          if (llvm::is_contained(used, s) || llvm::is_contained(recent, o)) {
            usable = false;
            break;
          }
          used.push_back(s);
          if (o >= 0 && !llvm::is_contained(victims, o)) {
            victims.push_back(o);
            cost += keys[o].size() * keys[o].size();
          }
        }
        if (usable && cost < bestCost) {
          best = static_cast<int64_t>(p);
          bestCost = cost;
          evict = victims;
        }
      }
      if (best < 0)
        return false;
      for (int64_t v : evict) {
        for (uint64_t k : keys[v])
          taken[slot(xs[k], pilots[v])] = -1;
        queue.push({keys[v].size(), v});
      }
      evictions += evict.size();
      if (evictions > 64 * xs.size())
        return false;
      pilots[b] = best;
      for (uint64_t k : keys[b])
        taken[slot(xs[k], best)] = b;
      recent.push_back(b);
      if (recent.size() > kRecent)
        recent.pop_front();
    }
    // Used slots >= N move to the free slots below N, as many of each.
    std::vector<int64_t> freeLow;
    for (uint64_t s = 0; s < n; ++s)
      if (taken[s] < 0)
        freeLow.push_back(static_cast<int64_t>(s));
    remap.assign(slots - n, 0);
    size_t next = 0;
    for (uint64_t s = n; s < slots; ++s)
      if (taken[s] >= 0)
        remap[s - n] = freeLow[next++];
    return true;
  }
};

/// PtrHash of the command names under the first seed below 2^16 that
/// places every bucket; false if none does (practically impossible for
/// distinct names).
bool buildMph(const std::vector<Command> &cmds, PtrHash &ph) {
  std::vector<uint64_t> xs(cmds.size());
  for (ph.seed = 0; ph.seed < (1u << 16); ++ph.seed) {
    for (size_t i = 0; i < cmds.size(); ++i)
      xs[i] = ph.hash(cmds[i].name);
    if (ph.place(xs))
      return true;
  }
  return false;
}

int genMph(StringRef path, Gen &g) {
  auto buf = MemoryBuffer::getFile(path);
  if (!buf) {
    errs() << "r0-gen mph: cannot read " << path << "\n";
    return 1;
  }
  std::vector<Command> cmds;
  if (!parseCommands(path, (*buf)->getBuffer(), cmds))
    return 1;
  const size_t n = cmds.size();
  if (n > 256) {
    errs() << "r0-gen mph: " << path
           << ": more than 256 commands (table indices are bytes)\n";
    return 1;
  }
  PtrHash ph(n);
  if (!buildMph(cmds, ph)) {
    errs() << "r0-gen mph: " << path << ": no perfect hash found\n";
    return 1;
  }
  // order[i]: table index of command i; at[v]: command at table index v.
  std::vector<int64_t> order(n);
  std::vector<size_t> at(n, n);
  for (size_t i = 0; i < n; ++i) {
    uint64_t v = ph.index(ph.hash(cmds[i].name));
    if (v >= n || at[v] != n) {
      errs() << "r0-gen mph: " << path << ": hash is not a bijection\n";
      return 1;
    }
    at[v] = i;
    order[i] = static_cast<int64_t>(v);
  }
  g.comment = ("// Generated by r0-gen mph from " + path + ": " + Twine(n) +
               " commands, " + Twine(ph.buckets) + " buckets, " +
               Twine(ph.slots) + " slots, seed " + Twine(ph.seed) + ".\n")
                  .str();
  for (const Command &c : cmds)
    g.declare(c.symbol, g.i64, {g.ptr});
  for (size_t i = 0; i < n; ++i) {
    g.bytes(("sh_cmd_name" + Twine(i)).str(), cmds[i].name + '\0', false);
    g.bytes(("sh_cmd_help" + Twine(i)).str(), cmds[i].help + '\0', false);
    if (cmds[i].hasSynopsis())
      g.bytes(cmds[i].usageSymbol(), "usage: " + cmds[i].synopsis() + '\0',
              /*external=*/true);
  }
  g.array("sh_mph_pilots", g.i8, ph.pilots);
  g.array("sh_mph_remap", g.i8, ph.remap);
  g.array("sh_cmd_order", g.i8, order);
  g.scalar("sh_mph_seed", static_cast<int64_t>(ph.seed));
  g.scalar("sh_mph_split", static_cast<int64_t>(ph.split));
  g.scalar("sh_mph_mul_lo", static_cast<int64_t>(ph.mulLo));
  g.scalar("sh_mph_mul_hi", static_cast<int64_t>(ph.mulHi));
  g.scalar("sh_mph_buckets_lo", static_cast<int64_t>(ph.bucketsLo));
  g.scalar("sh_mph_slots", static_cast<int64_t>(ph.slots));
  g.scalar("sh_cmd_count", n);
  auto st = LLVM::LLVMStructType::getLiteral(g.b.getContext(),
                                             {g.ptr, g.i64, g.ptr, g.ptr});
  g.structTable("sh_cmd_table", st, n, [&](OpBuilder &ib, size_t v) {
    size_t i = at[v];
    return SmallVector<Value>{
        g.addr(ib, ("sh_cmd_name" + Twine(i)).str()),
        g.c64(ib, cmds[i].name.size()), g.addr(ib, cmds[i].symbol),
        g.addr(ib, ("sh_cmd_help" + Twine(i)).str())};
  });
  return 0;
}

//===-- profdump --------------------------------------------------------------===//
// r0_prof_dump(): hands the IR-level PGO counters of an instrumented image
// (build.sh pgo; `opt -pgo-kind=pgo-instr-gen-pipeline`) to the host at
// exit.  It writes one console line with serial_panic_write (no buffer, no
// lock: it runs at exit)
//   PRF SECTION <counter section address> <counters>
// (hex; the section bounds come from build/linker.ld, __r0_prf_cnts_start
// / _end; the kernel image is identity-mapped, so the address is also
// physical) and then halts this CPU for good (cli; hlt).  The host reads
// the section itself through QMP (tools/pgo_profile.py fetch: stop,
// pmemsave of the section, quit; tools/lib.sh boot with R0_PRF_DIR), so
// the counters leave at memory speed, not console speed, and several
// instrumented boots profile at once.  An image built without
// instrumentation has an empty section: r0_prof_dump returns at once.
// O(1).

int genProfDump(Gen &g) {
  OpBuilder &b = g.b;
  Location loc = g.loc;
  Type i8 = g.i8, i64 = g.i64, ptr = g.ptr;
  g.comment = "// Generated by r0-gen profdump: PGO counter hand-off.\n";
  for (StringRef sym : {"__r0_prf_cnts_start", "__r0_prf_cnts_end"})
    LLVM::GlobalOp::create(b, loc, i8, /*isConstant=*/false,
                           LLVM::Linkage::External, sym, Attribute());
  g.declare("serial_panic_write", LLVM::LLVMVoidType::get(b.getContext()),
            {ptr, i64});
  g.bytes("prf_digits", "0123456789abcdef", /*external=*/false);
  g.bytes("prf_section", "PRF SECTION", /*external=*/false);

  auto c = [&](OpBuilder &ob, int64_t v, Type t) -> Value {
    return arith::ConstantOp::create(ob, loc, t, ob.getIntegerAttr(t, v));
  };
  auto storeByte = [&](OpBuilder &ob, Value buf, Value pos, int64_t byte) {
    Value p = LLVM::GEPOp::create(ob, loc, ptr, i8, buf, ValueRange{pos});
    LLVM::StoreOp::create(ob, loc, c(ob, byte, i8), p);
  };
  // hex(buf, pos, v) -> pos': appends " " and v in lower-case hex without
  // leading zeros.
  auto hex = [&](OpBuilder &fb, Value buf, Value pos, Value v) -> Value {
    storeByte(fb, buf, pos, ' ');
    Value start = arith::AddIOp::create(fb, loc, pos, c(fb, 1, i64));
    Value lz = LLVM::CountLeadingZerosOp::create(fb, loc, i64, v,
                                                 /*is_zero_poison=*/false);
    Value digits = arith::DivUIOp::create(
        fb, loc, arith::SubIOp::create(fb, loc, c(fb, 67, i64), lz),
        c(fb, 4, i64));
    Value n = arith::MaxUIOp::create(fb, loc, digits, c(fb, 1, i64));
    Value table = g.addr(fb, "prf_digits");
    scf::ForOp::create(
        fb, loc, c(fb, 0, i64), n, c(fb, 1, i64), ValueRange{},
        [&](OpBuilder &lb, Location, Value k, ValueRange) {
          Value shift = arith::MulIOp::create(
              lb, loc,
              arith::SubIOp::create(
                  lb, loc, arith::SubIOp::create(lb, loc, n, k),
                  c(lb, 1, i64)),
              c(lb, 4, i64));
          Value nib = arith::AndIOp::create(
              lb, loc, arith::ShRUIOp::create(lb, loc, v, shift),
              c(lb, 15, i64));
          Value dp = LLVM::GEPOp::create(lb, loc, ptr, i8, table,
                                         ValueRange{nib});
          Value d = LLVM::LoadOp::create(lb, loc, i8, dp);
          Value at = arith::AddIOp::create(lb, loc, start, k);
          LLVM::StoreOp::create(
              lb, loc, d, LLVM::GEPOp::create(lb, loc, ptr, i8, buf,
                                              ValueRange{at}));
          scf::YieldOp::create(lb, loc);
        });
    return arith::AddIOp::create(fb, loc, start, n);
  };

  auto dump = func::FuncOp::create(b, loc, "r0_prof_dump",
                                   b.getFunctionType({}, {}));
  OpBuilder fb(dump.getBody());
  Block *entry = fb.createBlock(&dump.getBody());
  fb.setInsertionPointToStart(entry);
  Value lo = LLVM::PtrToIntOp::create(fb, loc, i64,
                                      g.addr(fb, "__r0_prf_cnts_start"));
  Value hi =
      LLVM::PtrToIntOp::create(fb, loc, i64, g.addr(fb, "__r0_prf_cnts_end"));
  Value count = arith::ShRUIOp::create(
      fb, loc, arith::SubIOp::create(fb, loc, hi, lo), c(fb, 3, i64));
  Value any = arith::CmpIOp::create(fb, loc, arith::CmpIPredicate::ne, count,
                                    c(fb, 0, i64));
  auto ifAny = scf::IfOp::create(fb, loc, any, /*withElse=*/false);
  {
    OpBuilder ib = ifAny.getThenBodyBuilder();
    // "PRF SECTION" + 2 x (" " + 16 digits) + "\n" fits in 64 bytes.
    Value buf = LLVM::AllocaOp::create(ib, loc, ptr, i8, c(ib, 64, i64));
    LLVM::MemcpyOp::create(ib, loc, buf, g.addr(ib, "prf_section"),
                           c(ib, 11, i64), /*isVolatile=*/false);
    Value pos = hex(ib, buf, c(ib, 11, i64), lo);
    pos = hex(ib, buf, pos, count);
    storeByte(ib, buf, pos, '\n');
    LLVM::CallOp::create(
        ib, loc, TypeRange{}, "serial_panic_write",
        ValueRange{buf, arith::AddIOp::create(ib, loc, pos, c(ib, 1, i64))});
    // The host stops the machine, copies the section and quits QEMU.
    ring0::native::CliOp::create(ib, loc);
    auto park = scf::WhileOp::create(ib, loc, TypeRange{}, ValueRange{});
    {
      Block *before = ib.createBlock(&park.getBefore());
      OpBuilder wb = OpBuilder::atBlockEnd(before);
      ring0::native::HltOp::create(wb, loc);
      scf::ConditionOp::create(
          wb, loc, arith::ConstantOp::create(wb, loc, wb.getBoolAttr(true)),
          ValueRange{});
      Block *after = ib.createBlock(&park.getAfter());
      OpBuilder ab = OpBuilder::atBlockEnd(after);
      scf::YieldOp::create(ab, loc);
    }
  }
  fb.setInsertionPointToEnd(entry);
  func::ReturnOp::create(fb, loc);
  return 0;
}

//===-- layoutplan ------------------------------------------------------------===//
// The whole-program field access plan ring0-lower-layout prices "auto"
// layout representations with (LowerLayout.cpp): one line per accessed
// field,
//   <struct> <field> <weight> <atomic|addr|->
// weight = sum over its accesses (layout.load/store/addr, work.percpu_*)
// of 8^d for an access inside d enclosing loops (scf.for/while/parallel,
// affine.for; capped at 6): the classic static frequency estimate of
// loop-nest depth (Wu and Larus, MICRO 1994).  `atomic`: some access has
// an atomic ordering or is a work.percpu_add; `addr`: layout.addr takes
// the field's address (its later uses are not visible here, so it must
// stay naturally aligned).  Modules under an --exclude directory (tests)
// do not count.  O(total ops) work, parsed and walked one task per module
// on all CPUs (MLIR's parallel-for over the context's thread pool), then
// merged in O(fields log fields).

int genLayoutPlan(StringRef dir, ArrayRef<std::string> exclude, StringRef out,
                  MLIRContext &ctx) {
  std::vector<std::string> files;
  std::error_code ec;
  for (sys::fs::recursive_directory_iterator it(dir, ec), end; it != end && !ec;
       it.increment(ec)) {
    StringRef path = it->path();
    if (!path.ends_with(".mlir"))
      continue;
    if (llvm::any_of(exclude, [&](const std::string &x) {
          return path.starts_with(x);
        }))
      continue;
    files.push_back(path.str());
  }
  if (ec) {
    errs() << "r0-gen layoutplan: " << dir << ": " << ec.message() << "\n";
    return 1;
  }
  llvm::sort(files);
  struct Use {
    double weight = 0;
    bool atomic = false, addr = false;
  };
  using Uses = std::map<std::pair<std::string, std::string>, Use>;
  // One task per module on the context's thread pool: each parses its file
  // and collects its own map; the maps merge in sorted file order.  The
  // weights are sums of powers of 8, exact in a double below 2^53, so the
  // merged plan does not depend on the order (deterministic output).
  std::vector<Uses> perFile(files.size());
  ParserConfig config(&ctx);
  if (failed(failableParallelForEachN(&ctx, 0, files.size(), [&](size_t i) {
        OwningOpRef<ModuleOp> m = parseSourceFile<ModuleOp>(files[i], config);
        if (!m)
          return failure();
        Uses &local = perFile[i];
        m->walk([&](Operation *op) {
          SymbolRefAttr ref;
          bool atomic = false, addr = false;
          if (auto l = dyn_cast<ring0::layout::LoadOp>(op)) {
            ref = l.getField();
            atomic = l.getOrdering().has_value();
          } else if (auto st = dyn_cast<ring0::layout::StoreOp>(op)) {
            ref = st.getField();
            atomic = st.getOrdering().has_value();
          } else if (auto a = dyn_cast<ring0::layout::AddrOp>(op)) {
            ref = a.getField();
            addr = true;
          } else if (auto r = dyn_cast<ring0::work::PercpuRefOp>(op)) {
            ref = r.getField();
          } else if (auto r = dyn_cast<ring0::work::PercpuRefOfOp>(op)) {
            ref = r.getField();
          } else if (auto r = dyn_cast<ring0::work::PercpuAddOp>(op)) {
            ref = r.getField();
            atomic = true;
          } else {
            return;
          }
          if (ref.getNestedReferences().size() != 1)
            return;
          int depth = 0;
          for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
            if (p->getName().getStringRef() == "scf.for" ||
                p->getName().getStringRef() == "scf.while" ||
                p->getName().getStringRef() == "scf.parallel" ||
                p->getName().getStringRef() == "affine.for")
              ++depth;
          Use &u = local[{ref.getRootReference().str(),
                         ref.getLeafReference().getValue().str()}];
          u.weight += std::pow(8.0, std::min(depth, 6));
          u.atomic |= atomic;
          u.addr |= addr;
        });
        return success();
      })))
    return 1;
  Uses uses;
  for (Uses &local : perFile)
    for (auto &[key, v] : local) {
      Use &u = uses[key];
      u.weight += v.weight;
      u.atomic |= v.atomic;
      u.addr |= v.addr;
    }
  std::string err;
  auto file = openOutputFile(out, &err);
  if (!file) {
    errs() << "r0-gen: " << err << "\n";
    return 1;
  }
  for (auto &[key, u] : uses)
    file->os() << key.first << " " << key.second << " "
               << static_cast<uint64_t>(u.weight) << " "
               << (u.atomic ? "atomic" : u.addr ? "addr" : "-") << "\n";
  file->keep();
  return 0;
}

//===-- ksyms -----------------------------------------------------------------===//
//
// Kernel symbol table for symbolic stack traces, kallsyms-style (Linux
// scripts/kallsyms.c): every named STT_FUNC / STT_NOTYPE symbol defined in
// an executable section of the linked ELF (assembly labels such as the
// interrupt stubs included), sorted by address; at one address a function
// symbol wins over a label, then the smaller name.  The bytes of the
// output section .ksyms (build/linker.ld, from __ksyms; read by
// guest/core/ksyms.mlir):
//   n               i64        number of symbols (0: empty table)
//   addrs           [n x i64]  addresses, ascending
//   name offsets    [n x i32]  offset of each name in the blob
//   names           [m x i8]   NUL-terminated names
// then zeros up to the reservation.  The image is linked once with the
// section zero-filled (`--reserve BYTES`: an external constant byte array
// in input section .ksyms); build.sh then writes this table over it
// (`ELF --capacity BYTES`, llvm-objcopy --update-section), so the table
// never moves code.  A table larger than the reservation fails.  The
// guest binary-searches the addresses, O(log n); building the table is
// O(n log n) in the ELF's symbols.

int genKsymsReserve(uint64_t bytes, Gen &g) {
  if (bytes < 8 || bytes % 8 != 0) {
    errs() << "r0-gen ksyms: --reserve " << bytes
           << ": need a nonzero multiple of 8 bytes\n";
    return 1;
  }
  g.comment = ("// Generated by r0-gen ksyms: a " + Twine(bytes) +
               "-byte zero-filled kernel symbol table reservation.\n")
                  .str();
  auto t = LLVM::LLVMArrayType::get(g.i8, bytes);
  g.global("ksyms", t, g.b.getZeroAttr(RankedTensorType::get(
                           {static_cast<int64_t>(bytes)}, g.i8)),
           /*external=*/true, 8)
      .setSection(".ksyms");
  return 0;
}

int genKsyms(StringRef path, uint64_t capacity, StringRef out) {
  struct Sym {
    uint64_t addr;
    bool func;
    std::string name;
  };
  std::vector<Sym> syms;
  auto bin = llvm::object::ObjectFile::createObjectFile(path);
  if (!bin) {
    errs() << "r0-gen ksyms: " << path << ": "
           << llvm::toString(bin.takeError()) << "\n";
    return 1;
  }
  auto *elf = dyn_cast<llvm::object::ELF64LEObjectFile>(bin->getBinary());
  if (!elf || elf->getELFFile().getHeader().e_type != llvm::ELF::ET_EXEC) {
    errs() << "r0-gen ksyms: " << path
           << ": not a linked 64-bit little-endian ELF executable\n";
    return 1;
  }
  for (const llvm::object::ELFSymbolRef &s : elf->symbols()) {
    uint8_t type = s.getELFType();
    if (type != llvm::ELF::STT_FUNC && type != llvm::ELF::STT_NOTYPE)
      continue;
    auto sec = s.getSection();
    auto name = s.getName();
    auto addr = s.getAddress();
    if (!sec || !name || !addr) {
      errs() << "r0-gen ksyms: " << path << ": malformed symbol table\n";
      llvm::consumeError(sec.takeError());
      llvm::consumeError(name.takeError());
      llvm::consumeError(addr.takeError());
      return 1;
    }
    if (*sec == elf->section_end() || !(*sec)->isText() || name->empty())
      continue;
    syms.push_back({*addr, type == llvm::ELF::STT_FUNC, name->str()});
  }
  llvm::sort(syms, [](const Sym &a, const Sym &b) {
    if (a.addr != b.addr)
      return a.addr < b.addr;
    if (a.func != b.func)
      return a.func;
    return a.name < b.name;
  });
  syms.erase(std::unique(syms.begin(), syms.end(),
                         [](const Sym &a, const Sym &b) {
                           return a.addr == b.addr;
                         }),
             syms.end());
  std::string table;
  auto le = [&](uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i)
      table += static_cast<char>((v >> (8 * i)) & 0xff);
  };
  le(syms.size(), 8);
  for (const Sym &s : syms)
    le(s.addr, 8);
  uint64_t off = 0;
  for (const Sym &s : syms) {
    if (off > INT32_MAX) {
      errs() << "r0-gen ksyms: " << path << ": names exceed 2 GiB\n";
      return 1;
    }
    le(off, 4);
    off += s.name.size() + 1;
  }
  for (const Sym &s : syms) {
    table += s.name;
    table += '\0';
  }
  if (table.size() > capacity) {
    errs() << "r0-gen ksyms: " << path << ": the table (" << table.size()
           << " bytes, " << syms.size()
           << " symbols) exceeds the reservation of " << capacity
           << " bytes\n";
    return 1;
  }
  table.resize(capacity, '\0');
  std::string err;
  auto file = openOutputFile(out, &err);
  if (!file) {
    errs() << "r0-gen: " << err << "\n";
    return 1;
  }
  file->os() << table;
  file->keep();
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    errs() << "usage: r0-gen {tables FONT...|dnsblock LIST|sdf GRAPH|tests DIR|"
              "certs BUNDLE|mph TABLE|ucd DIR LAYOUT|ucdtest DIR|"
              "ksyms --reserve BYTES|fft SIZES|profdump} -o FILE\n"
              "       r0-gen ksyms ELF --capacity BYTES -o FILE\n"
              "       r0-gen spirv SHADERS.mlir -o FILE [--spv DIR]\n"
              "       r0-gen layoutplan DIR [--exclude DIR]... -o FILE\n"
              "       r0-gen abi [--lds SCRIPT] [--unused DIR]... "
              "{LOWERED.mlir... | {--set NAME LOWERED.mlir...}...}\n";
    return 2;
  }
  StringRef cmd = argv[1];
  if (cmd == "abi") {
    std::vector<ring0::gen::AbiSet> sets;
    std::vector<std::string> testDirs;
    std::string lds;
    for (int i = 2; i < argc; ++i) {
      StringRef a = argv[i];
      if (a == "--unused" && i + 1 < argc)
        testDirs.push_back(argv[++i]);
      else if (a == "--lds" && i + 1 < argc)
        lds = argv[++i];
      else if (a == "--set" && i + 1 < argc)
        sets.push_back({argv[++i], {}});
      else {
        if (sets.empty())
          sets.push_back({"", {}});
        sets.back().files.push_back(a.str());
      }
    }
    if (sets.empty() || llvm::any_of(sets, [](const ring0::gen::AbiSet &s) {
          return s.files.empty();
        })) {
      errs() << "usage: r0-gen abi [--lds SCRIPT] [--unused DIR]... "
                "{LOWERED.mlir... | {--set NAME LOWERED.mlir...}...}\n";
      return 2;
    }
    return ring0::gen::runAbi(sets, testDirs, lds, !testDirs.empty(),
                              llvm::outs());
  }
  std::string out, spvDir;
  std::vector<std::string> inputs, exclude;
  uint64_t reserve = 0, capacity = 0;
  for (int i = 2; i < argc; ++i) {
    StringRef a = argv[i];
    if (a == "-o" && i + 1 < argc)
      out = argv[++i];
    else if (a == "--exclude" && i + 1 < argc)
      exclude.push_back(argv[++i]);
    else if ((a == "--reserve" || a == "--capacity") && i + 1 < argc) {
      uint64_t &v = a == "--reserve" ? reserve : capacity;
      if (StringRef(argv[++i]).getAsInteger(10, v) || v == 0) {
        errs() << "r0-gen: " << a << " needs a positive byte count\n";
        return 2;
      }
    }
    else if (a == "--spv" && i + 1 < argc)
      spvDir = argv[++i];
    else
      inputs.push_back(a.str());
  }
  std::string input = inputs.size() == 1 ? inputs[0] : std::string();
  if (out.empty()) {
    errs() << "r0-gen: missing -o FILE\n";
    return 2;
  }
  // Every dialect a guest module may use: `tests` parses guest sources.
  DialectRegistry registry;
  registerAllDialects(registry);
  ring0::registerDialects(registry);
  MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  Gen g(ctx);
  int rc = -1;
  if (cmd == "tables" && !inputs.empty()) {
    rc = genTables(g);
    if (rc == 0)
      rc = genFonts(inputs, g);
  }
  else if (cmd == "dnsblock" && !input.empty())
    rc = genDnsBlock(input, g);
  else if (cmd == "sdf" && !input.empty())
    rc = genSdf(input, g);
  else if (cmd == "tests" && !input.empty())
    rc = genTests(input, g);
  else if (cmd == "certs" && !input.empty())
    rc = genCerts(input, g);
  else if (cmd == "mph" && !input.empty())
    rc = genMph(input, g);
  else if (cmd == "fft" && !input.empty())
    rc = ring0::gen::genFft(input, g.b, g.loc, g.comment);
  else if (cmd == "ucd" && inputs.size() == 2)
    rc = ring0::gen::genUcd(inputs[0], inputs[1], g);
  else if (cmd == "ucdtest" && !input.empty())
    rc = ring0::gen::genUcdTest(input, g);
  else if (cmd == "spirv" && !input.empty())
    rc = ring0::gen::genSpirv(input, spvDir, g);
  else if (cmd == "profdump" && inputs.empty())
    rc = genProfDump(g);
  else if (cmd == "layoutplan" && !input.empty())
    return genLayoutPlan(input, exclude, out, ctx);
  else if (cmd == "ksyms" && reserve && inputs.empty() && !capacity)
    rc = genKsymsReserve(reserve, g);
  else if (cmd == "ksyms" && !input.empty() && capacity && !reserve)
    return genKsyms(input, capacity, out);
  if (rc == 0)
    return g.write(out);
  if (rc > 0)
    return rc;
  errs() << "r0-gen: unknown command " << cmd << "\n";
  return 2;
}
