// r0-lower: the batch driver of the guest build (build/build.sh lower_sets).
//
//   r0-lower --obj DIR --root DIR --defs DIR [--plan FILE] [--schedules DIR]
//            [--pgo-gen FILE | --pgo-use FILE] [--cache DIR] [-j N]
//            FILE... | @LIST
//
// Lowers every guest module FILE, in one process and one MLIRContext, to
//   DIR/<name>.mlir  the module in the LLVM dialect (r0-gen abi reads it)
//   DIR/<name>.ll    its LLVM IR, `source_filename` = ModuleID = <rel>
//   DIR/<name>.bc    ThinLTO bitcode with module summary (lld --thinlto)
//   DIR/<name>.roots the symbols of its @llvm.compiler.used, one per line
//                    (named by compiler-generated assembly: build.sh
//                    link_image passes them to the thin link as roots)
// where <rel> is FILE relative to --root and <name> is <rel> without
// `.mlir` and with `/` -> `_`.  Per module:
//   1. parse (the context's dialects are all loaded up front, so parsing
//      on many threads only reads the dialect table);
//   2. its Transform schedule when the module names one
//      (`ring0.schedule = "<s>"`: --schedules/<s>.mlir, parsed once,
//      cloned per module and applied with the transform interpreter's
//      named-sequence entry point; canonicalize and CSE follow);
//   3. ring0::buildGuestLowering (layout definitions parsed once per run,
//      memoised in the layout dialect), the result verified once (not
//      after every pass);
//   4. translation to LLVM IR, printed as the .ll;
//   5. the .ll text parsed into a fresh LLVMContext (the optimiser input is
//      exactly the .ll on disk), then thinlto-pre-link<O2> with the target
//      machine of the module triple, IR PGO instrumentation (--pgo-gen,
//      counters to the named profraw) or profile use (--pgo-use), the
//      verifier, and the ThinLTO bitcode writer -- what
//      `opt -passes='thinlto-pre-link<O2>' --thinlto-bc` does.
// Modules are independent, so they run as tasks of one thread pool
// (MLIR's failable parallel-for over the context's llvm::ThreadPool, -j
// threads, default all CPUs); the passes of one module use the same pool
// for their own function-parallel work (nested task groups), so one pool
// bounds the whole run.  This replaces four processes per module
// (r0-opt, mlir-translate, sed, opt) and one parse of guest/layout per
// module with one process and one parse.  Every output file is written
// through a temporary and renamed, so a failed module leaves no partial
// output; diagnostics of every failing module are reported (the run does
// not stop at the first failure).
//
// Content-addressed cache (--cache DIR, like ccache or Bazel's action
// cache): a module's outputs are keyed by the xxh3-128 digest of
// (r0-lower binary, options, layout definitions, plan, schedules, profile,
// <rel>, source bytes); a hit hard-links the three cached files into --obj
// instead of lowering.  The test and production images share their
// production modules through it, as do repeated builds.  Entries are
// touched on use and the least recently used are evicted when the cache
// exceeds --cache-max-mb.
//
// Order: modules start longest expected lowering first (LPT list
// scheduling, Graham 1969: makespan within 4/3 - 1/(3m) of optimal on m
// threads), the expectation being the module's lowering time recorded in
// the cache directory's `times` file by earlier runs, else its source size
// at the median recorded rate.
// Cost: O(sum of module sizes) work spread over -j threads; the critical
// path is the largest module.

#include "ring0/Dialects.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/Transforms/TransformInterpreterUtils.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Threading.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/RuntimeLibcallInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/Bitcode/BitcodeWriterPass.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/xxhash.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/IPO/ThinLTOBitcodeWriter.h"
#include "llvm/Transforms/IPO/WholeProgramDevirt.h"
#include "llvm/Transforms/Utils/AssignGUID.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

#include <atomic>
#include <chrono>
#include <cstdio>

using namespace mlir;
namespace cl = llvm::cl;

namespace {

cl::list<std::string> inputs(cl::Positional, cl::desc("<guest modules>"),
                             cl::OneOrMore);
cl::opt<std::string> objDir("obj", cl::desc("output directory"),
                            cl::Required);
cl::opt<std::string> rootDir("root",
                             cl::desc("checkout root: module names are "
                                      "paths relative to it"),
                             cl::Required);
cl::opt<std::string> defsDir("defs",
                             cl::desc("layout definition modules "
                                      "(guest/layout)"),
                             cl::Required);
cl::opt<std::string> planFile("plan",
                              cl::desc("field access plan (r0-gen "
                                       "layoutplan)"),
                              cl::init(""));
cl::opt<std::string> schedulesDir("schedules",
                                  cl::desc("directory of Transform schedule "
                                           "instances <name>.mlir"),
                                  cl::init(""));
cl::opt<std::string> pgoGen("pgo-gen",
                            cl::desc("IR PGO instrumentation writing this "
                                     "profraw name"),
                            cl::init(""));
cl::opt<std::string> pgoUse("pgo-use",
                            cl::desc("IR PGO profile use (indexed profile)"),
                            cl::init(""));
cl::opt<std::string> cacheDir("cache",
                              cl::desc("content-addressed output cache"),
                              cl::init(""));
cl::opt<uint64_t> cacheMaxMb("cache-max-mb",
                             cl::desc("evict least recently used cache "
                                      "entries above this size"),
                             cl::init(8192));
cl::opt<unsigned> jobs("j", cl::desc("threads (default: all CPUs)"),
                       cl::init(0));

// The code-generation flags opt registers (its target machine reads them).
llvm::codegen::RegisterCodeGenFlags codegenFlags;
llvm::codegen::RegisterMTuneFlag mtuneFlag;

using Digest = llvm::XXH128_hash_t;

/// Digest of a byte string.
Digest digestOf(llvm::StringRef bytes) {
  return llvm::xxh3_128bits(reinterpret_cast<const uint8_t *>(bytes.data()),
                            bytes.size());
}

/// Appends a digest's bytes to a key under construction.
void mix(std::string &key, const Digest &d) {
  key.append(reinterpret_cast<const char *>(&d.low64), 8);
  key.append(reinterpret_cast<const char *>(&d.high64), 8);
}

/// Digest of a file's contents (and its name, for directory digests).
llvm::Expected<Digest> fileDigest(llvm::StringRef path) {
  auto buf = llvm::MemoryBuffer::getFile(path, /*IsText=*/false,
                                         /*RequiresNullTerminator=*/false);
  if (!buf)
    return llvm::createFileError(path, buf.getError());
  return digestOf((*buf)->getBuffer());
}

/// Digest of every `*.mlir` file of a directory, by name.
llvm::Expected<Digest> dirDigest(llvm::StringRef dir) {
  std::error_code ec;
  std::vector<std::string> files;
  for (llvm::sys::fs::directory_iterator it(dir, ec), end; it != end && !ec;
       it.increment(ec))
    if (llvm::sys::path::extension(it->path()) == ".mlir")
      files.push_back(it->path());
  if (ec)
    return llvm::createFileError(dir, ec);
  llvm::sort(files);
  std::string key;
  for (const std::string &f : files) {
    key += llvm::sys::path::filename(f);
    key += '\0';
    llvm::Expected<Digest> d = fileDigest(f);
    if (!d)
      return d.takeError();
    mix(key, *d);
  }
  return digestOf(key);
}

std::string hex(const Digest &d) {
  return llvm::formatv("{0:x-16}{1:x-16}", d.high64, d.low64).str();
}

/// Writes `bytes` to `path` through a temporary in the same directory and
/// a rename, so readers never see a partial file.
LogicalResult writeAtomically(llvm::StringRef path, llvm::StringRef bytes) {
  llvm::SmallString<256> tmp;
  int fd;
  if (std::error_code ec = llvm::sys::fs::createUniqueFile(
          path + ".tmp%%%%%%", fd, tmp)) {
    llvm::errs() << "r0-lower: " << path << ": " << ec.message() << "\n";
    return failure();
  }
  {
    llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
    os << bytes;
    os.close();
    if (os.has_error()) {
      llvm::errs() << "r0-lower: " << tmp << ": " << os.error().message()
                   << "\n";
      os.clear_error();
      llvm::sys::fs::remove(tmp);
      return failure();
    }
  }
  if (std::error_code ec = llvm::sys::fs::rename(tmp, path)) {
    llvm::errs() << "r0-lower: " << path << ": " << ec.message() << "\n";
    llvm::sys::fs::remove(tmp);
    return failure();
  }
  return success();
}

/// Hard-links `from` to `to` (replacing it), copying when the two are on
/// different file systems.
LogicalResult linkOrCopy(llvm::StringRef from, llvm::StringRef to) {
  llvm::sys::fs::remove(to);
  if (!llvm::sys::fs::create_hard_link(from, to))
    return success();
  if (std::error_code ec = llvm::sys::fs::copy_file(from, to)) {
    llvm::errs() << "r0-lower: " << from << " -> " << to << ": "
                 << ec.message() << "\n";
    return failure();
  }
  return success();
}

const std::string kExts[] = {".mlir", ".ll", ".bc", ".roots"};

/// The run's shared, read-only state.
struct Driver {
  MLIRContext &ctx;
  llvm::StringMap<OwningOpRef<ModuleOp>> schedules;
  std::string configKey; // digest bytes of everything but the module
  std::optional<llvm::PGOOptions> pgo;

  /// The bitcode of `ll` after thinlto-pre-link<O2>, as `opt
  /// -passes='thinlto-pre-link<O2>' --thinlto-bc` makes it.
  FailureOr<std::string> optimise(llvm::StringRef ll, llvm::StringRef rel) {
    llvm::LLVMContext llctx;
    llvm::SMDiagnostic err;
    std::unique_ptr<llvm::Module> m = llvm::parseAssemblyString(ll, err, llctx);
    if (!m) {
      std::string msg;
      llvm::raw_string_ostream os(msg);
      err.print(rel.str().c_str(), os);
      llvm::errs() << msg;
      return failure();
    }
    if (llvm::verifyModule(*m, &llvm::errs())) {
      llvm::errs() << "r0-lower: " << rel << ": broken LLVM IR\n";
      return failure();
    }
    llvm::updateVCallVisibilityInModule(
        *m, /*WholeProgramVisibilityEnabledInLTO=*/false,
        /*DynamicExportSymbols=*/{},
        /*ValidateAllVtablesHaveTypeInfos=*/false,
        /*IsVisibleToRegularObj=*/[](llvm::StringRef) { return true; });

    llvm::Triple triple(m->getTargetTriple());
    std::string cpu = llvm::codegen::getCPUStr();
    std::string tuneCpu = llvm::codegen::getTuneCPUStr();
    std::string features = llvm::codegen::getFeaturesStr();
    llvm::Expected<std::unique_ptr<llvm::TargetMachine>> tm =
        llvm::codegen::createTargetMachineForTriple(
            triple, llvm::CodeGenOptLevel::None); // as opt (no -O to codegen)
    if (!tm) {
      llvm::errs() << "r0-lower: " << rel << ": no target machine for '"
                   << triple.str() << "': " << toString(tm.takeError())
                   << "\n";
      return failure();
    }
    llvm::codegen::setFunctionAttributes(*m, cpu, features, tuneCpu);
    m->addModuleFlag(llvm::Module::Error, "EnableSplitLTOUnit", 0u);
    llvm::TargetLibraryInfoImpl tlii(triple, (*tm)->Options.VecLib);

    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    (*tm)->setPGOOption(pgo);
    mam.registerPass([&] {
      const llvm::TargetOptions &o = (*tm)->Options;
      return llvm::RuntimeLibraryAnalysis(triple, o.ExceptionModel,
                                          o.FloatABIType, o.EABIVersion,
                                          o.MCOptions.ABIName, o.VecLib);
    });
    llvm::PassInstrumentationCallbacks pic;
    llvm::PrintPassOptions printOpts;
    llvm::StandardInstrumentations si(llctx, /*DebugLogging=*/false,
                                      /*VerifyEach=*/false, printOpts);
    si.registerCallbacks(pic, &mam);
    llvm::PipelineTuningOptions pto;
    pto.LoopUnrolling = true;
    pto.UnifiedLTO = false;
    pto.LoopFusion = false;
    llvm::PassBuilder pb(tm->get(), pto, pgo, &pic);
    llvm::AAManager aa;
    if (llvm::Error e = pb.parseAAPipeline(aa, "default")) {
      llvm::errs() << "r0-lower: " << toString(std::move(e)) << "\n";
      return failure();
    }
    fam.registerPass([&] { return std::move(aa); });
    fam.registerPass([&] { return llvm::TargetLibraryAnalysis(tlii); });
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    std::string bc;
    llvm::raw_string_ostream bcOs(bc);
    llvm::ModulePassManager mpm;
    if (llvm::Error e = pb.parsePassPipeline(mpm, "thinlto-pre-link<O2>")) {
      llvm::errs() << "r0-lower: " << toString(std::move(e)) << "\n";
      return failure();
    }
    mpm.addPass(llvm::VerifierPass());
    mpm.addPass(llvm::AssignGUIDPass());
    mpm.addPass(llvm::ThinLTOBitcodeWriterPass(
        bcOs, /*ThinLinkOS=*/nullptr, /*ShouldPreserveUseListOrder=*/true));
    mpm.run(*m, mam);
    if (auto *dh = llctx.getDiagHandlerPtr(); dh && dh->HasErrors)
      return failure();
    return bc;
  }

  /// `src` relative to the checkout root.
  static std::string relName(llvm::StringRef src) {
    llvm::StringRef root = rootDir;
    if (src.starts_with(root) && src.drop_front(root.size()).starts_with("/"))
      return src.drop_front(root.size() + 1).str();
    return src.str();
  }

  /// Lowers one module, or takes its outputs from the cache (`hit`).
  LogicalResult lowerOne(llvm::StringRef src, bool &hit) {
    std::string rel = relName(src);
    std::string name = llvm::StringRef(rel).drop_back(
        llvm::StringRef(rel).ends_with(".mlir") ? 5 : 0).str();
    std::replace(name.begin(), name.end(), '/', '_');
    std::string base = objDir + "/" + name;

    auto buf = llvm::MemoryBuffer::getFile(src);
    if (!buf) {
      llvm::errs() << "r0-lower: " << src << ": " << buf.getError().message()
                   << "\n";
      return failure();
    }
    std::string key = configKey;
    mix(key, digestOf(rel));
    mix(key, digestOf((*buf)->getBuffer()));
    std::string cached;
    if (!cacheDir.empty()) {
      cached = cacheDir + "/" + hex(digestOf(key));
      if (llvm::all_of(kExts, [&](const std::string &e) {
            return llvm::sys::fs::exists(cached + e);
          })) {
        for (const std::string &e : kExts) {
          (void)llvm::sys::fs::setLastAccessAndModificationTime(
              cached + e, std::chrono::system_clock::now());
          if (failed(linkOrCopy(cached + e, base + e)))
            return failure();
        }
        hit = true;
        return success();
      }
    }

    auto sm = std::make_shared<llvm::SourceMgr>();
    sm->AddNewSourceBuffer(std::move(*buf), llvm::SMLoc());
    ParserConfig config(&ctx);
    OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(sm, config);
    if (!module)
      return failure();

    // The module is verified once, after the whole pipeline, instead of
    // after every pass (the pass manager's default): r0-opt and the lit
    // tests keep per-pass verification for diagnosing a pass, and invalid
    // IR still stops the build here.  Measured on 50 of the largest test-
    // image modules (-j 4, no cache, 2026-12-19): 68.2 -> 54.1 G user
    // instructions (-21 %), 34.8 -> 28.9 s CPU, identical bitcode.
    PassManager pm(&ctx);
    pm.enableVerifier(false);
    if (auto s = (*module)->getAttrOfType<StringAttr>("ring0.schedule")) {
      auto it = schedules.find(s.getValue());
      if (it == schedules.end())
        return (*module)->emitError("no Transform schedule '")
               << s.getValue() << "' in " << schedulesDir;
      OwningOpRef<ModuleOp> lib = it->second->clone();
      Operation *entry = transform::detail::findTransformEntryPoint(
          *module, *lib,
          transform::TransformDialect::kTransformEntryPointSymbolName);
      if (!entry)
        return failure();
      transform::TransformOptions options;
      options.enableExpensiveChecks(true);
      if (failed(transform::applyTransformNamedSequence(*module, entry, *lib,
                                                        options)))
        return failure();
      OpPassManager &fpm = pm.nestAny(); // per function, concurrently
      fpm.addPass(createCanonicalizerPass());
      fpm.addPass(createCSEPass());
    }
    if (failed(ring0::buildGuestLowering(pm, defsDir, planFile)) ||
        failed(pm.run(*module)) || failed(verify(*module)))
      return failure();

    std::string lowered;
    {
      llvm::raw_string_ostream os(lowered);
      AsmState state(*module, OpPrintingFlags());
      (*module)->print(os, state);
      os << '\n';
    }
    std::string ll, roots;
    {
      llvm::LLVMContext llctx;
      std::unique_ptr<llvm::Module> m =
          translateModuleToLLVMIR(*module, llctx, rel);
      if (!m)
        return failure();
      llvm::raw_string_ostream os(ll);
      m->print(os, nullptr);
      if (llvm::GlobalVariable *used = m->getNamedGlobal("llvm.compiler.used"))
        if (auto *list =
                llvm::dyn_cast<llvm::ConstantArray>(used->getInitializer()))
          for (llvm::Value *v : list->operands())
            roots += (v->stripPointerCasts()->getName() + "\n").str();
    }
    module = nullptr; // release the IR before the LLVM pipeline
    FailureOr<std::string> bc = optimise(ll, rel);
    if (failed(bc))
      return failure();

    const std::string *bytes[] = {&lowered, &ll, &*bc, &roots};
    for (auto [e, b] : llvm::zip(kExts, bytes))
      if (failed(writeAtomically(base + e, *b)))
        return failure();
    if (!cached.empty()) {
      // Publish the entry file by file; a lookup needs all of them, and the
      // .roots goes last, so a concurrent build never takes a partial entry.
      for (const std::string &e : kExts) {
        llvm::SmallString<256> tmp;
        if (llvm::sys::fs::createUniqueFile(cached + e + ".tmp%%%%%%", tmp))
          return success(); // the cache is an optimisation; outputs exist
        llvm::sys::fs::remove(tmp);
        if (llvm::sys::fs::create_hard_link(base + e, tmp) ||
            llvm::sys::fs::rename(tmp, cached + e)) {
          llvm::sys::fs::remove(tmp);
          return success();
        }
      }
    }
    return success();
  }
};

/// Evicts the least recently used cache entries until the cache holds at
/// most `maxBytes` (90 % of it after an eviction, so it does not run every
/// build).  O(e log e) for e entries.
void pruneCache(llvm::StringRef dir, uint64_t maxBytes) {
  struct Entry {
    std::string base;
    llvm::sys::TimePoint<> used;
    uint64_t bytes = 0;
  };
  llvm::StringMap<Entry> entries;
  uint64_t total = 0;
  std::error_code ec;
  for (llvm::sys::fs::directory_iterator it(dir, ec), end; it != end && !ec;
       it.increment(ec)) {
    llvm::sys::fs::file_status st;
    if (it->status().getError() || llvm::sys::fs::status(it->path(), st))
      continue;
    llvm::StringRef path = it->path();
    // `times` and subdirectories (build.sh's ThinLTO backend cache,
    // pruned by lld) are not entries.
    if (llvm::sys::path::filename(path) == "times" ||
        st.type() == llvm::sys::fs::file_type::directory_file)
      continue;
    llvm::StringRef base = path.substr(0, path.rfind('.'));
    Entry &e = entries[base];
    e.base = base.str();
    e.used = std::max(e.used, st.getLastModificationTime());
    e.bytes += st.getSize();
    total += st.getSize();
  }
  if (total <= maxBytes)
    return;
  std::vector<Entry *> order;
  for (auto &e : entries)
    order.push_back(&e.second);
  llvm::sort(order, [](Entry *a, Entry *b) { return a->used < b->used; });
  for (Entry *e : order) {
    if (total <= maxBytes / 10 * 9)
      break;
    for (const std::string &x : kExts)
      llvm::sys::fs::remove(e->base + x);
    total -= e->bytes;
  }
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  llvm::InitializeAllTargets();
  llvm::InitializeAllTargetMCs();
  // As opt: module summaries collect the symbols of module-level assembly
  // (ring0-lower-native), which needs the target's assembly parser.
  llvm::InitializeAllAsmPrinters();
  llvm::InitializeAllAsmParsers();
  registerAllPasses();
  ring0::registerPasses();
  cl::ParseCommandLineOptions(argc, argv,
                              "ring0 guest module batch lowering\n");
  if (!pgoGen.empty() && !pgoUse.empty()) {
    llvm::errs() << "r0-lower: --pgo-gen and --pgo-use exclude each other\n";
    return 2;
  }

  DialectRegistry registry;
  registerAllDialects(registry);
  registerAllExtensions(registry);
  registerAllToLLVMIRTranslations(registry);
  ring0::registerDialects(registry);
  MLIRContext ctx(registry, MLIRContext::Threading::DISABLED);
  ctx.loadAllAvailableDialects();
  llvm::DefaultThreadPool pool(llvm::hardware_concurrency(jobs));
  ctx.setThreadPool(pool);

  Driver d{ctx, {}, {}, std::nullopt};
  if (!pgoGen.empty())
    d.pgo = llvm::PGOOptions(pgoGen, "", "", "", llvm::PGOOptions::IRInstr,
                             llvm::PGOOptions::NoCSAction);
  else if (!pgoUse.empty())
    d.pgo = llvm::PGOOptions(pgoUse, "", "", "", llvm::PGOOptions::IRUse,
                             llvm::PGOOptions::NoCSAction);

  if (!schedulesDir.empty()) {
    std::error_code ec;
    for (llvm::sys::fs::directory_iterator it(schedulesDir, ec), end;
         it != end && !ec; it.increment(ec)) {
      if (llvm::sys::path::extension(it->path()) != ".mlir")
        continue;
      OwningOpRef<ModuleOp> lib;
      if (failed(transform::detail::assembleTransformLibraryFromPaths(
              &ctx, {it->path()}, lib)))
        return 1;
      d.schedules[llvm::sys::path::stem(it->path())] = std::move(lib);
    }
    if (ec) {
      llvm::errs() << "r0-lower: " << schedulesDir << ": " << ec.message()
                   << "\n";
      return 1;
    }
  }

  if (!cacheDir.empty()) {
    // Everything an output depends on besides the module itself: this
    // binary, the options that reach the IR (the LLVM cl options too),
    // the definitions, plan, schedules and profile contents.
    std::string key;
    auto add = [&](llvm::Expected<Digest> d) -> bool {
      if (!d) {
        llvm::errs() << "r0-lower: " << toString(d.takeError()) << "\n";
        return false;
      }
      mix(key, *d);
      return true;
    };
    std::string exe = llvm::sys::fs::getMainExecutable(argv[0],
                                                       (void *)&main);
    if (!add(fileDigest(exe)) || !add(dirDigest(defsDir)) ||
        (!planFile.empty() && !add(fileDigest(planFile))) ||
        (!schedulesDir.empty() && !add(dirDigest(schedulesDir))) ||
        (!pgoUse.empty() && !add(fileDigest(pgoUse))))
      return 1;
    std::string opts;
    for (int i = 1; i < argc; ++i) {
      llvm::StringRef a = argv[i];
      if (!a.starts_with("-") || a.starts_with("--obj") ||
          a.starts_with("--cache") || a.starts_with("-j") ||
          a.starts_with("--root") || a.starts_with("--defs") ||
          a.starts_with("--plan") || a.starts_with("--schedules") ||
          a.starts_with("--pgo-use"))
        continue; // inputs, locations and contents digested above
      opts += a;
      opts += '\0';
    }
    mix(key, digestOf(opts));
    d.configKey = std::move(key);
    if (std::error_code ec = llvm::sys::fs::create_directories(cacheDir)) {
      llvm::errs() << "r0-lower: " << cacheDir << ": " << ec.message()
                   << "\n";
      return 1;
    }
  }
  if (std::error_code ec = llvm::sys::fs::create_directories(objDir)) {
    llvm::errs() << "r0-lower: " << objDir << ": " << ec.message() << "\n";
    return 1;
  }

  // LPT order: longest expected lowering first, so the largest modules do
  // not start last and form the tail.  The expectation is the module's
  // recorded lowering time (cacheDir/times, "<ms> <rel>" lines from earlier
  // runs), else its source size at the median recorded rate.
  llvm::StringMap<double> recorded;
  std::string timesPath = cacheDir.empty() ? "" : cacheDir + "/times";
  if (!timesPath.empty())
    if (auto buf = llvm::MemoryBuffer::getFile(timesPath)) {
      SmallVector<llvm::StringRef> lines;
      (*buf)->getBuffer().split(lines, '\n', -1, false);
      for (llvm::StringRef line : lines) {
        auto [ms, rel] = line.split(' ');
        double v;
        if (!ms.getAsDouble(v) && !rel.empty())
          recorded[rel] = v;
      }
    }
  struct Task {
    std::string src, rel;
    double expect;
    double ms = -1; // lowered (not a cache hit): its time
  };
  std::vector<Task> tasks;
  std::vector<double> rates; // ms per source byte
  for (const std::string &src : inputs) {
    Task t{src, d.relName(src), 0};
    uint64_t size = 0;
    llvm::sys::fs::file_size(src, size);
    t.expect = double(size);
    if (auto it = recorded.find(t.rel); it != recorded.end()) {
      t.expect = -it->second; // marked: known time, fixed up below
      if (size)
        rates.push_back(it->second / double(size));
    }
    tasks.push_back(std::move(t));
  }
  double rate = 1;
  if (!rates.empty()) {
    std::nth_element(rates.begin(), rates.begin() + rates.size() / 2,
                     rates.end());
    rate = rates[rates.size() / 2];
  }
  for (Task &t : tasks)
    t.expect = t.expect < 0 ? -t.expect : t.expect * rate;
  llvm::stable_sort(tasks, [](const Task &a, const Task &b) {
    return a.expect > b.expect;
  });

  std::atomic<unsigned> failures{0};
  parallelForEach(&ctx, tasks, [&](Task &t) {
    auto start = std::chrono::steady_clock::now();
    bool hit = false;
    if (failed(d.lowerOne(t.src, hit)))
      ++failures;
    else if (!hit)
      t.ms = std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - start)
                 .count();
  });
  if (!cacheDir.empty()) {
    for (const Task &t : tasks)
      if (t.ms >= 0)
        recorded[t.rel] = t.ms;
    std::vector<std::string> lines;
    for (auto &e : recorded)
      lines.push_back(llvm::formatv("{0:f1} {1}", e.second, e.first()).str());
    llvm::sort(lines, [](const std::string &a, const std::string &b) {
      return a.substr(a.find(' ')) < b.substr(b.find(' '));
    });
    std::string text;
    for (const std::string &l : lines)
      text += l + "\n";
    if (failed(writeAtomically(timesPath, text)))
      return 1;
    pruneCache(cacheDir, cacheMaxMb * (uint64_t(1) << 20));
  }
  if (failures) {
    llvm::errs() << "r0-lower: " << failures << " of " << inputs.size()
                 << " modules failed\n";
    return 1;
  }
  return 0;
}
