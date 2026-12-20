// r0-gen abi: cross-module symbol checks over lowered (LLVM dialect) guest
// modules, run by build.sh (abi_check) beside the link of each image.
//
//   r0-gen abi [--lds SCRIPT] FILE...  every declaration's type equals its
//                                      single definition's type
//   r0-gen abi [--lds SCRIPT] --set NAME FILE... [--set NAME FILE...]...
//                                      the same check for each set (one
//                                      image's modules) on its own;
//                                      diagnostics name the set
//   r0-gen abi --unused DIR FILE...    public symbols defined outside the DIRs
//                                      and referenced only from modules under
//                                      them (or not at all), by defining file
//
// Sets: the images share most modules (lower_sets hard-links one lowered
// module into every image's object directory), so a file of several sets
// (the same inode) is parsed and summarised once and its summary merged
// into each set: one run over the test and production images parses
// their union instead of each image's modules.  Measured (2026-12-18, on
// host CPUs 12-19 of the loaded development host, 5 rounds): the test
// image's 888 and the production image's 467 lowered modules in one run
// took 4.7-6.1 s wall and 9.1-10.3 s CPU, against 5.3-7.1 s wall and
// 16.2-16.9 s CPU for two runs side by side.
// --unused takes the lowered modules of every image at once (production and
// test): a module whose `ring0.source` was already read is skipped, so a
// source lowered into both images counts once, and a reference from any
// module outside the DIRs (e.g. boot.mlir, production image only) counts as
// production use.
// Each module carries its source path in `ring0.source` (set by
// ring0-contract).  The modules are parsed and summarised (definitions,
// declarations, assembly labels, referenced symbols) one task per distinct
// file on all CPUs; each set's summaries merge in argument order into
// symbol -> definitions and symbol -> declarations hash maps, so the result
// and the order of the diagnostics equal a sequential pass over that set.
// O(distinct files' symbols + uses) parsing, O(symbols) per set merge.
//
// A symbol with no definition is accepted when it is an LLVM intrinsic
// (`llvm.*`), a label defined in some module's assembly (`llvm.module_asm`,
// e.g. pvh_entry), a symbol the linker script assigns, or a linker-generated
// section bound (`__start_X` / `__stop_X`).  Several definitions are accepted
// only with linkonce/weak linkage, and their types must agree.  A global
// declared as `!llvm.array<0 x T>` (C's `extern T x[]`, for generated tables
// whose length the user reads from another symbol) matches a definition of
// type `!llvm.array<N x T>`.

#include "Abi.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Threading.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Regex.h"

#include <map>
#include <set>

using namespace mlir;

namespace {

struct Def {
  Type type;
  std::string file;
  LLVM::Linkage linkage;
};
struct Decl {
  Type type;
  std::string file;
};

bool isLocal(LLVM::Linkage l) {
  return l == LLVM::Linkage::Internal || l == LLVM::Linkage::Private;
}
bool mayRepeat(LLVM::Linkage l) {
  switch (l) {
  case LLVM::Linkage::Linkonce:
  case LLVM::Linkage::LinkonceODR:
  case LLVM::Linkage::Weak:
  case LLVM::Linkage::WeakODR:
  case LLVM::Linkage::Common:
    return true;
  default:
    return false;
  }
}

/// Declaration type `decl` is compatible with definition type `def`.
bool compatible(Type decl, Type def) {
  if (decl == def)
    return true;
  auto d = dyn_cast<LLVM::LLVMArrayType>(decl);
  auto f = dyn_cast<LLVM::LLVMArrayType>(def);
  return d && f && d.getNumElements() == 0 &&
         d.getElementType() == f.getElementType();
}

bool underAny(StringRef file, ArrayRef<std::string> dirs) {
  for (const std::string &d : dirs) {
    StringRef dir = StringRef(d).rtrim('/');
    if (file == dir || (file.starts_with(dir) && file.size() > dir.size() &&
                        file[dir.size()] == '/'))
      return true;
  }
  return false;
}

} // namespace

int ring0::gen::runAbi(ArrayRef<AbiSet> sets, ArrayRef<std::string> testDirs,
                       StringRef lds, bool unused, llvm::raw_ostream &os) {
  DialectRegistry registry;
  registry.insert<LLVM::LLVMDialect>();
  MLIRContext ctx(registry);
  ctx.allowUnregisteredDialects(); // ring0.* discardable module attributes
  ctx.loadAllAvailableDialects(); // before the parallel parse below
  ParserConfig config(&ctx);

  llvm::StringSet<> ldsLabels; // linker-script assignments
  if (!lds.empty()) {
    auto buf = llvm::MemoryBuffer::getFile(lds);
    if (!buf) {
      os << "abi: " << lds << ": " << buf.getError().message() << "\n";
      return 1;
    }
    llvm::Regex assign("^[ \t]*([A-Za-z_][A-Za-z0-9_]*)[ \t]*=");
    SmallVector<StringRef> ls;
    (*buf)->getBuffer().split(ls, '\n');
    for (StringRef l : ls) {
      SmallVector<StringRef> g;
      if (assign.match(l, &g))
        ldsLabels.insert(g[1]);
    }
  }

  // The distinct files (by inode: the images' object directories hold hard
  // links to one lowered module) and each set's files as indices into them.
  std::vector<std::string> files;
  std::vector<std::vector<size_t>> members(sets.size());
  std::map<llvm::sys::fs::UniqueID, size_t> fileIndex;
  for (auto [k, set] : llvm::enumerate(sets))
    for (const std::string &path : set.files) {
      llvm::sys::fs::UniqueID id;
      if (std::error_code ec = llvm::sys::fs::getUniqueID(path, id)) {
        os << "abi: " << path << ": " << ec.message() << "\n";
        return 1;
      }
      auto [it, fresh] = fileIndex.try_emplace(id, files.size());
      if (fresh)
        files.push_back(path);
      members[k].push_back(it->second);
    }

  // What one lowered module contributes.  Types are uniqued in the shared
  // context, so a summary outlives its module.
  struct Summary {
    std::string file;
    std::vector<std::pair<std::string, Def>> defs;
    std::vector<std::pair<std::string, Decl>> decls;
    std::vector<std::string> labels;
    llvm::StringSet<> refs;
  };
  // Parse and summarise one task per distinct file on all CPUs; each set
  // then merges its summaries in argument order, so maps fill and
  // diagnostics print exactly as a sequential pass over the set would.
  std::vector<Summary> sums(files.size());
  if (failed(failableParallelForEachN(&ctx, 0, files.size(), [&](size_t i) {
        const std::string &path = files[i];
        llvm::Regex label("^[ \t]*([A-Za-z_.][A-Za-z0-9_.$]*):");
        OwningOpRef<ModuleOp> m = parseSourceFile<ModuleOp>(path, config);
        if (!m)
          return failure();
        Summary &sum = sums[i];
        auto src = (*m)->getAttrOfType<StringAttr>("ring0.source");
        sum.file = src ? src.str() : path;
        std::string &file = sum.file;
        if (auto lines = (*m)->getAttrOfType<ArrayAttr>(
                LLVM::LLVMDialect::getModuleLevelAsmAttrName()))
          for (auto chunk : lines.getAsRange<StringAttr>()) {
            SmallVector<StringRef> ls;
            chunk.getValue().split(ls, '\n');
            for (StringRef l : ls) {
              SmallVector<StringRef> g;
              if (label.match(l, &g))
                sum.labels.push_back(g[1].str());
            }
          }
        for (Operation &op : *m->getBody()) {
          if (auto fn = dyn_cast<LLVM::LLVMFuncOp>(op)) {
            if (fn.isExternal())
              sum.decls.push_back(
                  {fn.getName().str(), {fn.getFunctionType(), file}});
            else if (!isLocal(fn.getLinkage()))
              sum.defs.push_back({fn.getName().str(),
                                  {fn.getFunctionType(), file,
                                   fn.getLinkage()}});
          } else if (auto g = dyn_cast<LLVM::GlobalOp>(op)) {
            if (g.getLinkage() == LLVM::Linkage::Appending)
              continue;
            bool isDecl = !g.getValueOrNull() && !g.getInitializerBlock() &&
                          g.getLinkage() == LLVM::Linkage::External;
            if (isDecl)
              sum.decls.push_back(
                  {g.getSymName().str(), {g.getGlobalType(), file}});
            else if (!isLocal(g.getLinkage()))
              sum.defs.push_back({g.getSymName().str(),
                                  {g.getGlobalType(), file, g.getLinkage()}});
          }
        }
        m->walk([&](Operation *op) {
          op->getAttrDictionary().walk([&](SymbolRefAttr ref) {
            sum.refs.insert(ref.getRootReference().getValue());
          });
        });
        return success();
      })))
    return 1;

  if (unused) {
    // Every set's modules at once; a module whose ring0.source was already
    // read is skipped, so a source lowered into several images counts once.
    llvm::StringMap<std::vector<Def>> defs;
    llvm::StringMap<std::set<std::string>> refs; // symbol -> referencing files
    llvm::StringSet<> seen;
    for (const std::vector<size_t> &m : members)
      for (size_t i : m) {
        Summary &sum = sums[i];
        if (!seen.insert(sum.file).second)
          continue;
        for (auto &[name, d] : sum.defs)
          defs[name].push_back(d);
        for (auto &r : sum.refs)
          refs[r.getKey()].insert(sum.file);
      }
    // defining file -> symbols
    std::map<std::string, std::vector<std::string>> report;
    for (auto &e : defs) {
      const Def &d = e.second.front();
      if (underAny(d.file, testDirs))
        continue;
      bool production = false;
      auto it = refs.find(e.first());
      if (it != refs.end())
        for (const std::string &f : it->second)
          production |= !underAny(f, testDirs);
      if (!production)
        report[d.file].push_back(e.first().str());
    }
    for (auto &[file, syms] : report) {
      llvm::sort(syms);
      os << file << ":\n";
      for (const std::string &s : syms)
        os << "  " << s << "\n";
    }
    return 0;
  }

  bool bad = false;
  for (auto [k, set] : llvm::enumerate(sets)) {
    std::string prefix =
        sets.size() > 1 ? "abi (" + set.name + "): " : std::string("abi: ");
    llvm::StringMap<std::vector<Def>> defs;
    llvm::StringMap<std::vector<Decl>> decls;
    llvm::StringSet<> asmLabels = ldsLabels;
    for (size_t i : members[k]) {
      const Summary &sum = sums[i];
      for (const std::string &l : sum.labels)
        asmLabels.insert(l);
      for (auto &[name, d] : sum.decls)
        decls[name].push_back(d);
      for (auto &[name, d] : sum.defs)
        defs[name].push_back(d);
    }
    for (auto &e : defs) {
      const std::vector<Def> &ds = e.second;
      if (ds.size() > 1) {
        bool repeatOk =
            llvm::all_of(ds, [](const Def &d) { return mayRepeat(d.linkage); });
        if (!repeatOk) {
          os << prefix << "'" << e.first() << "' is defined " << ds.size()
             << " times:";
          for (const Def &d : ds)
            os << " " << d.file;
          os << "\n";
          bad = true;
          continue;
        }
      }
      for (const Def &d : ds)
        if (d.type != ds.front().type) {
          os << prefix << "'" << e.first() << "' defined as " << ds.front().type
             << " in " << ds.front().file << " and as " << d.type << " in "
             << d.file << "\n";
          bad = true;
        }
    }
    for (auto &e : decls) {
      StringRef name = e.first();
      auto it = defs.find(name);
      if (it == defs.end()) {
        if (name.starts_with("llvm.") || asmLabels.contains(name) ||
            name.starts_with("__start_") || name.starts_with("__stop_"))
          continue;
        os << prefix << "'" << name << "' is declared in "
           << e.second.front().file << " but never defined\n";
        bad = true;
        continue;
      }
      const Def &d = it->second.front();
      for (const Decl &x : e.second)
        if (!compatible(x.type, d.type)) {
          os << prefix << "'" << name << "' declared as " << x.type << " in "
             << x.file << ", defined as " << d.type << " in " << d.file << "\n";
          bad = true;
        }
    }
  }
  return bad ? 1 : 0;
}
