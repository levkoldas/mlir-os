// r0-gen ucd DIR LAYOUT -o FILE: the Unicode property tables of the guest's
// text layer (guest/lib/text/ucd.mlir), from the Unicode Character
// Database files in DIR (UAX #44 file formats: `range ; field ; ...`
// lines, `# @missing:` default lines applied in file order before the data
// lines, UAX #44 §4.2.10).
//
// Every code point gets one packed i64 record: field P lies at
// LAYOUT's @UCD_<P>_SHIFT with mask @UCD_<P>_MASK and holds the value
// @UCD_<P>_<alias> named by the property value's short alias in
// PropertyValueAliases.txt (CCC raw, EXTPICT one bit).  LAYOUT
// (guest/layout/ucd.mlir) is the single definition of those numbers; a UCD
// value without a constant, a value wider than its field or overlapping
// fields are errors.  Properties and their files:
//   GC DerivedGeneralCategory     BC DerivedBidiClass
//   LB LineBreak                  EA EastAsianWidth
//   SC Scripts                    CCC DerivedCombiningClass
//   GCB GraphemeBreakProperty     WB WordBreakProperty
//   INCB DerivedCoreProperties    EXTPICT emoji-data
//   BPT BidiBrackets (default n)
//   JT ArabicShaping; unlisted code points are T when GC is Mn, Me or Cf
//      and U otherwise (ArabicShaping.txt header, Unicode Standard §9.2)
// The records are deduplicated and looked up through a three-stage table
// (Unicode Standard 18.0 §5.1, "Data Structures for Character
// Conversion": multistage tables with shared blocks):
//   rec = records[s3[(s2[(s1[cp >> HI] << (HI - LO)) | ((cp >> LO) &
//                       (2^(HI-LO) - 1))] << LO) | (cp & (2^LO - 1))]]
// with u16 stage entries.  HI and LO are chosen by exhaustive search over
// 3 <= LO < HI <= 16 for the fewest table bytes; the header comment of the
// output states the choice and the sizes.  O(2^21 * 14) construction.
// Emitted: @ucd_stage1/2/3 (i16, read unsigned), @ucd_records (i64),
// @ucd_shift_hi, @ucd_shift_lo, and the sorted search keys
//   @ucd_mirror_key[@ucd_mirror_count]   cp << 21 | Bidi_Mirroring_Glyph
//   @ucd_bracket_key[@ucd_bracket_count] cp << 21 | id
// where id, equal for both brackets of a pair, is the canonical equivalent
// of the pair's opening bracket (UnicodeData decomposition field), so that
// UAX #9 BD16 pairs U+2329 with U+3009 like U+3008.
// Canonical normalization data (UAX #15, Unicode §3.11): from the
// canonical mappings of UnicodeData and Full_Composition_Exclusion of
// DerivedNormalizationProps,
//   @ucd_decomp_key[@ucd_decomp_count]  cp << 21 | offset << 3 | length
//   @ucd_decomp_pool                    i32: the full canonical
//                                       decompositions, canonically ordered
//   @ucd_comp_key[@ucd_comp_count]      a << 42 | b << 21 | primary
//                                       composite of the pair (a, b)
// (Hangul syllables are algorithmic, Unicode §3.12, and not in them).
// Simple case folding (CaseFolding statuses C + S, Unicode §5.18):
//   @ucd_fold_key[@ucd_fold_count]      cp << 21 | its simple case fold
// (code points not listed fold to themselves).
//
// r0-gen ucdtest DIR -o FILE: the conformance vectors of
// GraphemeBreakTest, WordBreakTest and LineBreakTest (suites gb, wb, lb:
// `÷`/`×` between hexadecimal code points) and BidiCharacterTest (bidi)
// for the test image:
//   @ucdt_S_count      cases
//   @ucdt_S_off        i32[count+1]: case i is cp[off[i], off[i+1])
//   @ucdt_S_cp         i32 code points
//   @ucdt_S_brk        i8: case i has off[i+1]-off[i]+1 entries from
//                      off[i]+i, 1 = break (÷) before that code point
//   @ucdt_bidi_dir     i8 per case: 0 LTR, 1 RTL, -1 auto (P2-P3)
//   @ucdt_bidi_para    i8 per case: resolved paragraph level
//   @ucdt_bidi_lev     i8 per code point: resolved level, -1 for X9-removed
//   @ucdt_bidi_ordoff  i32[count+1], @ucdt_bidi_ord i32: visual order
//                      (logical indices, X9-removed skipped)
// and NormalizationTest (nf): @ucdt_nf_count cases, @ucdt_nf_off i32 with
// five entries per case (columns source, NFC, NFD, NFKC, NFKD of case i
// are cp[off[5i+k], off[5i+k+1])), @ucdt_nf_cp, and the sorted distinct
// Part 1 sources @ucdt_nf_part1[@ucdt_nf_part1_count] (every other code
// point is its own NFC and NFD).
// Malformed lines are errors that cite the line.  O(file size).
// Parallelism: the 12 property files of `ucd` load one task per file (each
// fills only its own per-code-point array), the stage-size search runs one
// task per LO and then one per (LO, HI) pair (Gen.h multistage), and the
// five suites of `ucdtest` parse one task per file; diagnostics are
// buffered per task and printed in the fixed file order, and IR is built
// on one thread afterwards (OpBuilder is not thread-safe), so the output
// equals a sequential run's.

#include "Ucd.h"

#include "ring0/Dialects.h"

#include "mlir/Parser/Parser.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/Path.h"

#include <map>
#include <memory>
#include <vector>

namespace ring0::gen {
namespace {

using llvm::MemoryBuffer;
using llvm::Twine;

constexpr uint32_t kCodeSpace = 0x110000;
// Hangul syllables U+AC00.., decomposed algorithmically (Unicode §3.12).
constexpr uint32_t kHangulBase = 0xAC00, kHangulCount = 11172;

/// A UCD text file split into lines.
struct UcdFile {
  std::string path;
  std::unique_ptr<MemoryBuffer> buf;
  SmallVector<StringRef> lines;
  /// Where diagnostics go: a file loaded on a worker thread reports into
  /// its own buffer, printed in a fixed order afterwards.
  llvm::raw_ostream *diag = &errs();

  bool error(size_t line, const Twine &msg) const {
    *diag << path << ":" << line + 1 << ": " << msg << "\n";
    return false;
  }
  /// error() for the generators' int exit codes.
  int fail(size_t line, const Twine &msg) const {
    error(line, msg);
    return 1;
  }
};

/// Loads DIR/NAME.  A first line `# NAME-V.txt` must name the same Unicode
/// version V as every other file loaded (`version`, set by the first).
bool load(StringRef dir, StringRef name, std::string &version, UcdFile &f) {
  SmallString<256> p(dir);
  llvm::sys::path::append(p, name);
  f.path = std::string(p.str());
  auto b = MemoryBuffer::getFile(f.path);
  if (!b) {
    *f.diag << "r0-gen ucd: cannot read " << f.path << "\n";
    return false;
  }
  f.buf = std::move(*b);
  f.buf->getBuffer().split(f.lines, '\n');
  StringRef stem = name.drop_back(4); // ".txt"
  StringRef first = f.lines.empty() ? StringRef() : f.lines[0].trim();
  std::string prefix = ("# " + stem + "-").str();
  if (first.starts_with(prefix) && first.ends_with(".txt")) {
    std::string v = first.drop_front(prefix.size()).drop_back(4).str();
    if (version.empty())
      version = v;
    else if (v != version)
      return f.error(0, "Unicode version " + v + ", expected " + version);
  }
  return true;
}

/// Semicolon-separated fields of `s`, trimmed.
SmallVector<StringRef> fields(StringRef s) {
  SmallVector<StringRef> out;
  s.split(out, ';');
  for (StringRef &x : out)
    x = x.trim();
  return out;
}

/// `XXXX` or `XXXX..YYYY` inside the code space.
bool parseRange(StringRef s, uint32_t &lo, uint32_t &hi) {
  auto [a, b] = s.split("..");
  if (a.empty() || a.getAsInteger(16, lo))
    return false;
  if (s.contains("..")) {
    if (b.empty() || b.getAsInteger(16, hi))
      return false;
  } else {
    hi = lo;
  }
  return lo <= hi && hi < kCodeSpace;
}

/// One `range ; fields...` line.
struct Entry {
  uint32_t lo, hi;
  SmallVector<StringRef> f; // fields after the range
  size_t line;
};

/// Parses a UCD property file: `# @missing:` lines into `missing`, data
/// lines (comments stripped) into `data`.  Every line needs at least
/// `nfields` fields after the range.
bool parseUcd(const UcdFile &file, unsigned nfields,
              std::vector<Entry> &missing, std::vector<Entry> &data) {
  for (auto [i, raw] : llvm::enumerate(file.lines)) {
    StringRef line = raw.trim();
    std::vector<Entry> *into = &data;
    if (line.consume_front("#")) {
      line = line.ltrim();
      if (!line.consume_front("@missing:"))
        continue;
      into = &missing;
    }
    line = line.split('#').first.trim();
    if (line.empty())
      continue;
    SmallVector<StringRef> fs = fields(line);
    Entry e;
    e.line = i;
    if (!parseRange(fs[0], e.lo, e.hi))
      return file.error(i, "bad code point range '" + fs[0] + "'");
    if (fs.size() < nfields + 1)
      return file.error(i, "expected " + Twine(nfields) + " field(s) after " +
                               "the code point range");
    e.f.assign(fs.begin() + 1, fs.end());
    into->push_back(std::move(e));
  }
  return true;
}

/// PropertyValueAliases.txt: (property, any alias) -> short alias.
using Aliases = std::map<std::pair<std::string, std::string>, std::string>;

bool parseAliases(const UcdFile &file, Aliases &out) {
  for (auto [i, raw] : llvm::enumerate(file.lines)) {
    StringRef line = raw.split('#').first.trim();
    if (line.empty())
      continue;
    SmallVector<StringRef> fs = fields(line);
    if (fs.size() < 3)
      return file.error(i, "expected property; short; long aliases");
    for (StringRef a : llvm::ArrayRef(fs).drop_front(1))
      out[{fs[0].str(), a.str()}] = fs[1].str();
  }
  return true;
}

/// The packed record's fields as LAYOUT defines them.
struct Layout {
  llvm::StringMap<int64_t> consts;
  std::string path;

  bool get(StringRef name, int64_t &v,
           llvm::raw_ostream &diag = errs()) const {
    auto it = consts.find(name);
    if (it == consts.end()) {
      diag << path << ": missing layout.const @" << name << "\n";
      return false;
    }
    v = it->second;
    return true;
  }
};

bool parseLayout(StringRef path, MLIRContext *ctx, Layout &out) {
  ParserConfig config(ctx);
  OwningOpRef<ModuleOp> m = parseSourceFile<ModuleOp>(path, config);
  if (!m)
    return false;
  out.path = path.str();
  for (Operation &op : *m->getBody())
    if (auto c = dyn_cast<ring0::layout::ConstOp>(op))
      out.consts[c.getSymName()] = c.getValue();
  return true;
}

/// One record field.
struct Field {
  const char *key;  // P of @UCD_<P>_*
  const char *file; // UCD file
  const char *pva;  // PropertyValueAliases property; null: binary property
  const char *select; // required first field (multi-property files) or null
  unsigned field;   // index of the value among the fields after the range
  bool numeric;     // the short alias is the stored number (ccc)
  int64_t shift = 0, mask = 0;
  std::vector<int32_t> value; // per code point, -1 unset
  std::string version;        // the file's Unicode version, if it names one
  std::string diag;           // loadField's diagnostics

  Field(const char *key, const char *file, const char *pva,
        const char *select, unsigned field, bool numeric)
      : key(key), file(file), pva(pva), select(select), field(field),
        numeric(numeric) {}
};

/// Fills `fd.value` from its file: @missing lines first, then data lines.
/// `version` is the version every file must name (empty: not known yet;
/// the file's own version goes to fd.version).  Diagnostics go to fd.diag.
/// Thread-safe: it writes only `fd`.
bool loadField(StringRef dir, StringRef version, const Aliases &aliases,
               const Layout &layout, Field &fd) {
  llvm::raw_string_ostream diag(fd.diag);
  UcdFile file;
  file.diag = &diag;
  fd.version = version.str();
  if (!load(dir, fd.file, fd.version, file))
    return false;
  // A multi-property file's lines of other properties may have fewer
  // fields; the value field is checked once the selector matches.
  std::vector<Entry> missing, data;
  unsigned need = fd.select ? 1 : (fd.pva ? fd.field + 1 : 0);
  if (!parseUcd(file, need, missing, data))
    return false;
  fd.value.assign(kCodeSpace, -1);
  std::map<std::string, int32_t> cache;
  for (const std::vector<Entry> *list : {&missing, &data}) {
    for (const Entry &e : *list) {
      if (fd.select && e.f[0] != fd.select)
        continue;
      int32_t v = 1;
      if (fd.pva && e.f.size() <= fd.field)
        return file.error(e.line, "expected " + Twine(fd.field + 1) +
                                      " field(s) after the code point range");
      if (fd.pva) {
        std::string text = e.f[fd.field].str();
        auto c = cache.find(text);
        if (c != cache.end()) {
          v = c->second;
        } else {
          auto a = aliases.find({fd.pva, text});
          if (a == aliases.end())
            return file.error(e.line, Twine("unknown ") + fd.pva + " value '" +
                                          text + "'");
          int64_t n;
          if (fd.numeric) {
            if (StringRef(a->second).getAsInteger(10, n))
              return file.error(e.line, "non-numeric " + Twine(fd.pva) +
                                            " value '" + text + "'");
          } else if (!layout.get(("UCD_" + Twine(fd.key) + "_" + a->second)
                                     .str(),
                                 n, diag)) {
            return file.error(e.line, "no layout constant for " +
                                          Twine(fd.key) + " value '" + text +
                                          "'");
          }
          if (n < 0 || n > fd.mask)
            return file.error(e.line, Twine(fd.key) + " value " + Twine(n) +
                                          " does not fit mask " +
                                          Twine(fd.mask));
          v = static_cast<int32_t>(n);
          cache[text] = v;
        }
      }
      for (uint32_t cp = e.lo; cp <= e.hi; ++cp)
        fd.value[cp] = v;
    }
  }
  return true;
}

int genUcdImpl(StringRef dir, StringRef layoutPath, Gen &g) {
  Layout layout;
  if (!parseLayout(layoutPath, g.b.getContext(), layout))
    return 1;
  std::string version;
  UcdFile pvaFile;
  Aliases aliases;
  if (!load(dir, "PropertyValueAliases.txt", version, pvaFile) ||
      !parseAliases(pvaFile, aliases))
    return 1;

  std::vector<Field> fieldsList = {
      {"GC", "DerivedGeneralCategory.txt", "gc", nullptr, 0, false},
      {"BC", "DerivedBidiClass.txt", "bc", nullptr, 0, false},
      {"LB", "LineBreak.txt", "lb", nullptr, 0, false},
      {"GCB", "GraphemeBreakProperty.txt", "GCB", nullptr, 0, false},
      {"WB", "WordBreakProperty.txt", "WB", nullptr, 0, false},
      {"EA", "EastAsianWidth.txt", "ea", nullptr, 0, false},
      {"JT", "ArabicShaping.txt", "jt", nullptr, 1, false},
      {"BPT", "BidiBrackets.txt", "bpt", nullptr, 1, false},
      {"INCB", "DerivedCoreProperties.txt", "InCB", "InCB", 1, false},
      {"EXTPICT", "emoji-data.txt", nullptr, "Extended_Pictographic", 0,
       false},
      {"CCC", "DerivedCombiningClass.txt", "ccc", nullptr, 0, true},
      {"SC", "Scripts.txt", "sc", nullptr, 0, false},
  };
  // Field positions: masks are 2^k - 1, fields disjoint inside 63 bits.
  uint64_t used = 0;
  for (Field &fd : fieldsList) {
    if (!layout.get(("UCD_" + Twine(fd.key) + "_SHIFT").str(), fd.shift) ||
        !layout.get(("UCD_" + Twine(fd.key) + "_MASK").str(), fd.mask))
      return 1;
    if (fd.mask <= 0 || (fd.mask & (fd.mask + 1)) != 0 || fd.shift < 0 ||
        fd.shift + llvm::popcount(uint64_t(fd.mask)) > 63) {
      errs() << layoutPath << ": bad field " << fd.key << " (shift "
             << fd.shift << ", mask " << fd.mask << ")\n";
      return 1;
    }
    uint64_t bits = uint64_t(fd.mask) << fd.shift;
    if (used & bits) {
      errs() << layoutPath << ": field " << fd.key << " overlaps another\n";
      return 1;
    }
    used |= bits;
  }
  // The 12 property files are independent and each fills only its own
  // 1.1M-entry array: one task per file on all CPUs; diagnostics and the
  // version agreement are checked afterwards in field order.
  std::vector<char> ok(fieldsList.size());
  llvm::parallelFor(0, fieldsList.size(), [&](size_t i) {
    ok[i] = loadField(dir, version, aliases, layout, fieldsList[i]);
  });
  for (auto [i, fd] : llvm::enumerate(fieldsList)) {
    errs() << fd.diag;
    if (!ok[i])
      return 1;
    if (version.empty())
      version = fd.version;
    else if (!fd.version.empty() && fd.version != version) {
      errs() << dir << "/" << fd.file << ":1: Unicode version " << fd.version
             << ", expected " << version << "\n";
      return 1;
    }
  }
  auto field = [&](StringRef key) -> Field & {
    return *llvm::find_if(fieldsList,
                          [&](const Field &f) { return key == f.key; });
  };
  // Defaults of the files without a whole-code-space @missing line.
  int64_t jtT, jtU, bptN, gcMn, gcMe, gcCf;
  if (!layout.get("UCD_JT_T", jtT) || !layout.get("UCD_JT_U", jtU) ||
      !layout.get("UCD_BPT_n", bptN) || !layout.get("UCD_GC_Mn", gcMn) ||
      !layout.get("UCD_GC_Me", gcMe) || !layout.get("UCD_GC_Cf", gcCf))
    return 1;
  Field &gc = field("GC"), &jt = field("JT"), &bpt = field("BPT"),
        &ext = field("EXTPICT");
  for (uint32_t cp = 0; cp < kCodeSpace; ++cp) {
    if (jt.value[cp] < 0) {
      int32_t c = gc.value[cp];
      jt.value[cp] = (c == gcMn || c == gcMe || c == gcCf) ? jtT : jtU;
    }
    if (bpt.value[cp] < 0)
      bpt.value[cp] = bptN;
    if (ext.value[cp] < 0)
      ext.value[cp] = 0;
  }
  for (const Field &fd : fieldsList)
    for (uint32_t cp = 0; cp < kCodeSpace; ++cp)
      if (fd.value[cp] < 0) {
        errs() << "r0-gen ucd: " << fd.file << " assigns no " << fd.key
               << " value to U+" << llvm::format_hex_no_prefix(cp, 4, true)
               << "\n";
        return 1;
      }

  // Records, numbered by first occurrence.
  std::vector<int64_t> records, recIndex(kCodeSpace);
  std::map<uint64_t, int64_t> recSeen;
  for (uint32_t cp = 0; cp < kCodeSpace; ++cp) {
    uint64_t r = 0;
    for (const Field &fd : fieldsList)
      r |= uint64_t(fd.value[cp]) << fd.shift;
    auto [it, fresh] = recSeen.try_emplace(r, int64_t(records.size()));
    if (fresh)
      records.push_back(int64_t(r));
    recIndex[cp] = it->second;
  }

  // Exhaustive stage-size search.
  if (records.size() > 65536) {
    errs() << "r0-gen ucd: more than 65536 distinct records\n";
    return 1;
  }
  Stages best = multistage(recIndex);
  if (best.hi == 0) {
    errs() << "r0-gen ucd: no multistage split with u16 entries\n";
    return 1;
  }

  // Bidi_Mirroring_Glyph.
  std::vector<Entry> missing, data;
  UcdFile mirFile;
  if (!load(dir, "BidiMirroring.txt", version, mirFile) ||
      !parseUcd(mirFile, 1, missing, data))
    return 1;
  std::map<uint32_t, uint32_t> mirror;
  for (const Entry &e : data) {
    uint32_t to;
    if (e.lo != e.hi || e.f[0].getAsInteger(16, to) || to >= kCodeSpace)
      return mirFile.fail(e.line, "expected 'code point; mirrored glyph'");
    if (!mirror.emplace(e.lo, to).second)
      return mirFile.fail(e.line, "duplicate code point");
  }

  // Simple case folding: the C and S mappings (one code point each); F
  // and T lines are full and Turkic foldings, not used.
  missing.clear();
  data.clear();
  UcdFile cfFile;
  if (!load(dir, "CaseFolding.txt", version, cfFile) ||
      !parseUcd(cfFile, 2, missing, data))
    return 1;
  std::map<uint32_t, uint32_t> fold;
  for (const Entry &e : data) {
    if (e.f[0] != "C" && e.f[0] != "S")
      continue;
    uint32_t to;
    if (e.lo != e.hi || e.f[1].getAsInteger(16, to) || to >= kCodeSpace)
      return cfFile.fail(e.line, "expected 'code point; C|S; folded code point'");
    if (!fold.emplace(e.lo, to).second)
      return cfFile.fail(e.line, "two simple case foldings");
  }
  std::vector<int64_t> foldKeys;
  for (auto [cp, to] : fold)
    foldKeys.push_back(int64_t(cp) << 21 | to);

  // Canonical decomposition mappings (UnicodeData field 6; compatibility
  // mappings carry a <tag> and are skipped).
  UcdFile udFile;
  if (!load(dir, "UnicodeData.txt", version, udFile))
    return 1;
  std::map<uint32_t, std::vector<uint32_t>> decomp;
  for (auto [i, raw] : llvm::enumerate(udFile.lines)) {
    if (raw.trim().empty())
      continue;
    SmallVector<StringRef> fs = fields(raw);
    uint32_t cp;
    if (fs.size() < 6 || fs[0].getAsInteger(16, cp) || cp >= kCodeSpace)
      return udFile.fail(i, "expected a UnicodeData record");
    if (fs[5].empty() || fs[5].starts_with("<"))
      continue;
    SmallVector<StringRef> parts;
    fs[5].split(parts, ' ', -1, /*KeepEmpty=*/false);
    std::vector<uint32_t> &d = decomp[cp];
    for (StringRef x : parts) {
      uint32_t to;
      if (x.getAsInteger(16, to) || to >= kCodeSpace)
        return udFile.fail(i, "bad decomposition '" + fs[5] + "'");
      d.push_back(to);
    }
    if (d.empty() || d.size() > 2)
      return udFile.fail(i, "a canonical mapping has one or two code points");
    if (cp >= kHangulBase && cp < kHangulBase + kHangulCount)
      return udFile.fail(i, "Hangul syllables decompose algorithmically");
  }
  auto canonOf = [&](uint32_t cp) {
    auto it = decomp.find(cp);
    return it == decomp.end() || it->second.size() != 1 ? cp
                                                        : it->second[0];
  };

  // Full_Composition_Exclusion (UAX #15 §5, Table 2 plus singletons and
  // non-starter decompositions).
  missing.clear();
  data.clear();
  UcdFile nfFile;
  if (!load(dir, "DerivedNormalizationProps.txt", version, nfFile) ||
      !parseUcd(nfFile, 1, missing, data))
    return 1;
  std::vector<bool> excluded(kCodeSpace, false);
  for (const Entry &e : data)
    if (e.f[0] == "Full_Composition_Exclusion")
      for (uint32_t cp = e.lo; cp <= e.hi; ++cp)
        excluded[cp] = true;

  // Full canonical decompositions (the mappings applied recursively, UAX
  // #15 D68), in canonical order (stable by Canonical_Combining_Class,
  // starters fixed: Unicode §3.11 D108), into one pool; keys
  // cp << 21 | offset << 3 | length.  Primary composites (canonical
  // two-code-point mappings not excluded): keys a << 42 | b << 21 | cp.
  const std::vector<int32_t> &ccc = field("CCC").value;
  std::vector<int64_t> decompKeys, decompPool, compKeys;
  for (const auto &[cp, d] : decomp) {
    std::vector<uint32_t> full = {cp};
    for (int depth = 0;; ++depth) {
      std::vector<uint32_t> next;
      bool changed = false;
      for (uint32_t x : full) {
        auto it = decomp.find(x);
        if (it == decomp.end()) {
          next.push_back(x);
          continue;
        }
        next.insert(next.end(), it->second.begin(), it->second.end());
        changed = true;
      }
      full = std::move(next);
      if (!changed)
        break;
      if (depth == 8) {
        errs() << udFile.path << ": decomposition of U+"
               << llvm::format_hex_no_prefix(cp, 4, true) << " does not end\n";
        return 1;
      }
    }
    for (size_t i = 1; i < full.size(); ++i)
      for (size_t j = i; j > 0 && ccc[full[j]] != 0 &&
                         ccc[full[j - 1]] > ccc[full[j]];
           --j)
        std::swap(full[j - 1], full[j]);
    size_t off = decompPool.size();
    if (full.size() > 7 || off >= (size_t(1) << 18)) {
      errs() << "r0-gen ucd: decomposition pool overflow at U+"
             << llvm::format_hex_no_prefix(cp, 4, true) << "\n";
      return 1;
    }
    decompPool.insert(decompPool.end(), full.begin(), full.end());
    decompKeys.push_back(int64_t(cp) << 21 | int64_t(off) << 3 |
                         int64_t(full.size()));
    if (d.size() == 2 && !excluded[cp])
      compKeys.push_back(int64_t(d[0]) << 42 | int64_t(d[1]) << 21 | cp);
  }
  llvm::sort(compKeys);
  for (size_t i = 1; i < compKeys.size(); ++i)
    if (compKeys[i] >> 21 == compKeys[i - 1] >> 21) {
      errs() << udFile.path << ": two primary composites of U+"
             << llvm::format_hex_no_prefix(uint64_t(compKeys[i]) >> 42, 4, true)
             << " U+"
             << llvm::format_hex_no_prefix((compKeys[i] >> 21) & 0x1FFFFF, 4,
                                           true)
             << "\n";
      return 1;
    }

  // Bidi_Paired_Bracket: reciprocal pairs of an opening and a closing one.
  missing.clear();
  data.clear();
  UcdFile brFile;
  if (!load(dir, "BidiBrackets.txt", version, brFile) ||
      !parseUcd(brFile, 2, missing, data))
    return 1;
  std::map<uint32_t, std::pair<uint32_t, bool>> brackets; // cp -> (pair, open)
  for (const Entry &e : data) {
    uint32_t to;
    if (e.lo != e.hi || e.f[0].getAsInteger(16, to) || to >= kCodeSpace ||
        (e.f[1] != "o" && e.f[1] != "c"))
      return brFile.fail(e.line, "expected 'code point; pair; o|c'");
    if (!brackets.emplace(e.lo, std::make_pair(to, e.f[1] == "o")).second)
      return brFile.fail(e.line, "duplicate code point");
  }
  std::vector<int64_t> bracketKeys;
  for (auto [cp, v] : brackets) {
    auto other = brackets.find(v.first);
    if (other == brackets.end() || other->second.first != cp ||
        other->second.second == v.second) {
      errs() << brFile.path << ": U+" << llvm::format_hex_no_prefix(cp, 4, true)
             << " has no reciprocal paired bracket of the other type\n";
      return 1;
    }
    uint32_t id = canonOf(v.second ? cp : v.first);
    bracketKeys.push_back(int64_t(cp) << 21 | id);
  }
  std::vector<int64_t> mirrorKeys;
  for (auto [cp, to] : mirror)
    mirrorKeys.push_back(int64_t(cp) << 21 | to);

  size_t tableBytes = best.bytes + 8 * records.size();
  g.comment =
      ("// Generated by r0-gen ucd from " + dir + " (Unicode " + version +
       ") and " + layoutPath + ".\n// " + Twine(records.size()) +
       " distinct property records; three-stage lookup with HI = " +
       Twine(best.hi) + ", LO = " + Twine(best.lo) + " (fewest bytes of\n// " +
       "3 <= LO < HI <= 16): stage1 " + Twine(best.s1.size()) + ", stage2 " +
       Twine(best.s2.size()) + ", stage3 " + Twine(best.s3.size()) +
       " u16 entries, " + Twine(tableBytes) + " bytes with the records.\n// " +
       Twine(mirrorKeys.size()) + " mirrored glyphs, " +
       Twine(bracketKeys.size()) + " paired brackets; " +
       Twine(decompKeys.size()) + " canonical decompositions (" +
       Twine(decompPool.size()) + " code points), " + Twine(compKeys.size()) +
       " primary composites: " +
       Twine(8 * (decompKeys.size() + compKeys.size()) +
             4 * decompPool.size()) +
       " bytes; " + Twine(foldKeys.size()) + " simple case foldings.\n")
          .str();
  Type i16 = g.b.getI16Type();
  g.array("ucd_stage1", i16, best.s1);
  g.array("ucd_stage2", i16, best.s2);
  g.array("ucd_stage3", i16, best.s3);
  g.array("ucd_records", g.i64, records);
  g.scalar("ucd_shift_hi", best.hi);
  g.scalar("ucd_shift_lo", best.lo);
  g.array("ucd_mirror_key", g.i64, mirrorKeys);
  g.scalar("ucd_mirror_count", int64_t(mirrorKeys.size()));
  g.array("ucd_bracket_key", g.i64, bracketKeys);
  g.scalar("ucd_bracket_count", int64_t(bracketKeys.size()));
  g.array("ucd_decomp_key", g.i64, decompKeys);
  g.scalar("ucd_decomp_count", int64_t(decompKeys.size()));
  g.array("ucd_decomp_pool", g.i32, decompPool);
  g.array("ucd_comp_key", g.i64, compKeys);
  g.scalar("ucd_comp_count", int64_t(compKeys.size()));
  g.array("ucd_fold_key", g.i64, foldKeys);
  g.scalar("ucd_fold_count", int64_t(foldKeys.size()));
  return 0;
}

//===-- ucdtest ---------------------------------------------------------------===//

/// One conformance suite's vectors.
struct Suite {
  std::vector<int64_t> off{0}, cp, brk;
};

/// `÷ 0041 × 0308 ÷` lines: marks and code points alternate, starting
/// and ending with a mark.
bool parseBreakTest(const UcdFile &file, Suite &s) {
  for (auto [i, raw] : llvm::enumerate(file.lines)) {
    StringRef line = raw.split('#').first.trim();
    if (line.empty())
      continue;
    SmallVector<StringRef> toks;
    line.split(toks, ' ', -1, /*KeepEmpty=*/false);
    bool wantMark = true;
    size_t ncp = 0;
    for (StringRef t : toks) {
      t = t.trim();
      if (t.empty())
        continue;
      bool isMark = t == "÷" || t == "×";
      if (isMark != wantMark)
        return file.error(i, "expected " +
                                 Twine(wantMark ? "÷ or ×" : "a code point") +
                                 ", got '" + t + "'");
      if (isMark) {
        s.brk.push_back(t == "÷");
      } else {
        uint32_t cp;
        if (t.getAsInteger(16, cp) || cp >= kCodeSpace)
          return file.error(i, "bad code point '" + t + "'");
        s.cp.push_back(cp);
        ++ncp;
      }
      wantMark = !wantMark;
    }
    if (ncp == 0 || wantMark)
      return file.error(i,
                        "a case is marks and code points ending with a mark");
    s.off.push_back(int64_t(s.cp.size()));
  }
  return true;
}

void emitSuite(Gen &g, StringRef name, const Suite &s) {
  std::string p = ("ucdt_" + name + "_").str();
  g.scalar(p + "count", int64_t(s.off.size() - 1));
  g.array(p + "off", g.i32, s.off);
  g.array(p + "cp", g.i32, s.cp);
  if (!s.brk.empty())
    g.array(p + "brk", g.i8, s.brk);
}

/// BidiCharacterTest vectors.
struct BidiVectors {
  Suite s;
  std::vector<int64_t> dirs, paras, levels, ordOff{0}, ord;
};

/// BidiCharacterTest: cps; dir (0, 1, 2 = auto); para; levels; order.
bool parseBidiTest(const UcdFile &file, BidiVectors &r) {
  for (auto [i, raw] : llvm::enumerate(file.lines)) {
    StringRef line = raw.split('#').first.trim();
    if (line.empty())
      continue;
    SmallVector<StringRef> fs = fields(line);
    if (fs.size() != 5)
      return file.error(i, "expected 5 fields");
    SmallVector<StringRef> cps, lev, order;
    fs[0].split(cps, ' ', -1, false);
    fs[3].split(lev, ' ', -1, false);
    fs[4].split(order, ' ', -1, false);
    int64_t d, para;
    if (fs[1].getAsInteger(10, d) || d < 0 || d > 2 ||
        fs[2].getAsInteger(10, para) || para < 0 || para > 1)
      return file.error(i, "bad paragraph direction or level");
    if (cps.empty() || lev.size() != cps.size())
      return file.error(i, "one level per code point expected");
    size_t kept = 0;
    for (auto [cpText, levText] : llvm::zip(cps, lev)) {
      uint32_t cp;
      int64_t l = -1;
      if (cpText.getAsInteger(16, cp) || cp >= kCodeSpace)
        return file.error(i, "bad code point '" + cpText + "'");
      if (levText != "x" && (levText.getAsInteger(10, l) || l < 0 || l > 126))
        return file.error(i, "bad level '" + levText + "'");
      r.s.cp.push_back(cp);
      r.levels.push_back(l);
      kept += l >= 0;
    }
    if (order.size() != kept)
      return file.error(i, "the order lists every non-removed character once");
    for (StringRef o : order) {
      int64_t k;
      if (o.getAsInteger(10, k) || k < 0 || size_t(k) >= cps.size() ||
          r.levels[r.levels.size() - cps.size() + k] < 0)
        return file.error(i, "bad order index '" + o + "'");
      r.ord.push_back(k);
    }
    r.s.off.push_back(int64_t(r.s.cp.size()));
    r.dirs.push_back(d == 2 ? -1 : d);
    r.paras.push_back(para);
    r.ordOff.push_back(int64_t(r.ord.size()));
  }
  return true;
}

/// NormalizationTest vectors.
struct NormVectors {
  Suite nf;
  std::vector<int64_t> part1;
};

/// NormalizationTest: `@PartN` lines, then source; NFC; NFD; NFKC; NFKD.
bool parseNormTest(const UcdFile &nfFile, NormVectors &r) {
  int part = -1;
  for (auto [i, raw] : llvm::enumerate(nfFile.lines)) {
    StringRef line = raw.split('#').first.trim();
    if (line.empty())
      continue;
    if (line.consume_front("@Part")) {
      if (line.split(' ').first.getAsInteger(10, part))
        return nfFile.error(i, "bad part line");
      continue;
    }
    SmallVector<StringRef> fs = fields(line);
    if (fs.size() < 5 || (fs.size() > 5 && !fs[5].empty()) || fs.size() > 6)
      return nfFile.error(i, "expected 5 columns");
    if (part < 0)
      return nfFile.error(i, "a case before the first @Part line");
    for (StringRef col : llvm::ArrayRef(fs).take_front(5)) {
      SmallVector<StringRef> cps;
      col.split(cps, ' ', -1, false);
      if (cps.empty())
        return nfFile.error(i, "empty column");
      for (StringRef t : cps) {
        uint32_t cp;
        if (t.getAsInteger(16, cp) || cp >= kCodeSpace)
          return nfFile.error(i, "bad code point '" + t + "'");
        r.nf.cp.push_back(cp);
      }
      r.nf.off.push_back(int64_t(r.nf.cp.size()));
    }
    if (part == 1) {
      if (r.nf.off[r.nf.off.size() - 5] - r.nf.off[r.nf.off.size() - 6] != 1)
        return nfFile.error(i, "a Part 1 source is one code point");
      r.part1.push_back(r.nf.cp[r.nf.off[r.nf.off.size() - 6]]);
    }
  }
  llvm::sort(r.part1);
  r.part1.erase(std::unique(r.part1.begin(), r.part1.end()), r.part1.end());
  return true;
}

int genUcdTestImpl(StringRef dir, Gen &g) {
  // The five suites parse in parallel (one task per file, each into its
  // own vectors and diagnostics buffer); emission, which builds IR, and
  // the version agreement run afterwards in suite order.
  const char *names[] = {"gb", "wb", "lb", "bidi", "nf"};
  const char *fileNames[] = {"GraphemeBreakTest.txt", "WordBreakTest.txt",
                             "LineBreakTest.txt", "BidiCharacterTest.txt",
                             "NormalizationTest.txt"};
  constexpr size_t kSuites = 5;
  Suite breaks[3];
  BidiVectors bidi;
  NormVectors norm;
  std::string versions[kSuites], diags[kSuites];
  std::vector<char> ok(kSuites);
  llvm::parallelFor(0, kSuites, [&](size_t k) {
    llvm::raw_string_ostream diag(diags[k]);
    UcdFile file;
    file.diag = &diag;
    if (!load(dir, fileNames[k], versions[k], file))
      return;
    ok[k] = k < 3   ? parseBreakTest(file, breaks[k])
            : k == 3 ? parseBidiTest(file, bidi)
                     : parseNormTest(file, norm);
  });
  std::string version;
  for (size_t k = 0; k < kSuites; ++k) {
    errs() << diags[k];
    if (!ok[k])
      return 1;
    if (version.empty())
      version = versions[k];
    else if (!versions[k].empty() && versions[k] != version) {
      errs() << dir << "/" << fileNames[k] << ":1: Unicode version "
             << versions[k] << ", expected " << version << "\n";
      return 1;
    }
  }
  std::string counts;
  for (size_t k = 0; k < 3; ++k) {
    emitSuite(g, names[k], breaks[k]);
    counts += (Twine(" ") + names[k] + " " +
               Twine(breaks[k].off.size() - 1)).str();
  }
  emitSuite(g, "bidi", bidi.s);
  g.array("ucdt_bidi_dir", g.i8, bidi.dirs);
  g.array("ucdt_bidi_para", g.i8, bidi.paras);
  g.array("ucdt_bidi_lev", g.i8, bidi.levels);
  g.array("ucdt_bidi_ordoff", g.i32, bidi.ordOff);
  g.array("ucdt_bidi_ord", g.i32, bidi.ord);
  counts += " bidi " + std::to_string(bidi.dirs.size());
  Suite &nf = norm.nf;
  std::vector<int64_t> &part1 = norm.part1;
  // @ucdt_nf_off has 5 entries per case: column k of case i is
  // cp[off[5i+k], off[5i+k+1]).
  g.scalar("ucdt_nf_count", int64_t((nf.off.size() - 1) / 5));
  g.array("ucdt_nf_off", g.i32, nf.off);
  g.array("ucdt_nf_cp", g.i32, nf.cp);
  g.array("ucdt_nf_part1", g.i32, part1);
  g.scalar("ucdt_nf_part1_count", int64_t(part1.size()));
  counts += " nf " + std::to_string((nf.off.size() - 1) / 5);
  g.comment = ("// Generated by r0-gen ucdtest from " + dir + " (Unicode " +
               version + "): cases" + counts + ".\n")
                  .str();
  return 0;
}

} // namespace

int genUcd(StringRef dir, StringRef layout, Gen &g) {
  return genUcdImpl(dir, layout, g);
}

int genUcdTest(StringRef dir, Gen &g) { return genUcdTestImpl(dir, g); }

} // namespace ring0::gen
