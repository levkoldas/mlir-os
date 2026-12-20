// r0-gen spirv FILE -o OUT [--spv DIR]: the guest's SPIR-V shaders,
// compiled at build time by the toolchain's own MLIR (spec 16.4, 37.3).
//
// FILE is MLIR holding one or more `spirv.module @name` ops (the `spirv`
// dialect: structured control flow, explicit capabilities and interface
// variables).  Each module is verified, serialized with
// mlir::spirv::serialize (SPIR-V binary, no debug names: the guest needs
// only the entry point names, which OpEntryPoint carries), and the binary
// is checked by deserializing it again (mlir::spirv::deserialize) and
// verifying the result, so a module the serializer accepted but encoded
// inconsistently fails the build instead of the host's driver.  The guest
// gets, per module (external constants, 16-byte aligned words):
//   @spv_<name> : [N x i32]   the SPIR-V words (magic 0x07230203 first)
//   @spv_<name>_words : i64   N
// render/vkrender.mlir hands the words to vkCreateShaderModule over the
// Venus protocol.  --spv DIR also writes DIR/<name>.spv (the lit tests run
// spirv-val on them when the host has it).
//
// Cost: linear in the module size (one serialization and one
// deserialization per module).

#include "Spirv.h"

#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Target/SPIRV/Deserialization.h"
#include "mlir/Target/SPIRV/Serialization.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include <cstdint>

namespace ring0::gen {

int genSpirv(StringRef path, StringRef spvDir, Gen &g) {
  MLIRContext *ctx = g.b.getContext();
  ParserConfig config(ctx);
  OwningOpRef<ModuleOp> m = parseSourceFile<ModuleOp>(path, config);
  if (!m)
    return 1;
  if (failed(verify(*m)))
    return 1;
  unsigned count = 0;
  g.comment = "// SPIR-V modules of " + path.str() + " (r0-gen spirv).\n";
  for (auto sm : m->getBody()->getOps<spirv::ModuleOp>()) {
    std::optional<StringRef> name = sm.getName();
    if (!name) {
      errs() << "r0-gen: " << path << ": spirv.module without a name\n";
      return 1;
    }
    SmallVector<uint32_t, 0> words;
    spirv::SerializationOptions opts;
    opts.emitSymbolName = false;
    if (failed(spirv::serialize(sm, words, opts))) {
      errs() << "r0-gen: " << path << ": cannot serialize @" << *name << "\n";
      return 1;
    }
    OwningOpRef<spirv::ModuleOp> back = spirv::deserialize(words, ctx);
    if (!back || failed(verify(*back))) {
      errs() << "r0-gen: " << path << ": @" << *name
             << " does not deserialize to a valid module\n";
      return 1;
    }
    if (!spvDir.empty()) {
      SmallString<256> file(spvDir);
      llvm::sys::path::append(file, *name + ".spv");
      std::error_code ec;
      llvm::raw_fd_ostream os(file, ec, llvm::sys::fs::OF_None);
      if (ec) {
        errs() << "r0-gen: " << file << ": " << ec.message() << "\n";
        return 1;
      }
      os.write(reinterpret_cast<const char *>(words.data()),
               words.size() * sizeof(uint32_t));
    }
    SmallVector<int64_t> v(words.begin(), words.end());
    g.array(("spv_" + *name).str(), g.i32, v);
    g.scalar(("spv_" + *name + "_words").str(),
             static_cast<int64_t>(words.size()));
    g.comment += "//   @spv_" + name->str() + ": " +
                 std::to_string(words.size()) + " words\n";
    ++count;
  }
  if (count == 0) {
    errs() << "r0-gen: " << path << ": no spirv.module\n";
    return 1;
  }
  return 0;
}

} // namespace ring0::gen
