// Lowerings of io, data, algo and render ops to the single guest library
// implementation of each concern.  Compile-time attributes (codec, CRC
// variant, digest, cipher) select the callee; virtqueue ops take the
// negotiated ring layout as an i1 operand and branch once per op to the
// split or packed implementation.  Guest ABI:
//
//   vq_{split,packed}_publish(ptr q, i16 head)          io/vring.mlir
//   vq_{split,packed}_kick(ptr q) -> i1  ; true: ring the doorbell
//   vq_{split,packed}_reap(ptr q) -> i64   ; -1 or (len << 16) | head
//   store_commit(ptr store, i64 shard) -> i64           store/store_log.mlir
//   lz4_{encode,decode}(ptr dst, i64 cap, ptr src, i64 len) -> i64
//   zstd_encode(ptr dst, i64 cap, ptr src, i64 len, i64 level) -> i64
//   zstd_decode(ptr dst, i64 cap, ptr src, i64 len) -> i64    lib/compress
//   crc32 / crc32c(i32 seed, ptr data, i64 len) -> i32  lib/crc (parallel
//                                                       above its cutoff;
//                                                       continuations:
//                                                       ring0-expand-work)
//   {sha256,sha384,sha512,blake3}_digest(ptr out, ptr data, i64 len)
//                                                       (blake3: parallel
//                                                       above its cutoff;
//                                                       continuations:
//                                                       ring0-expand-work)
//   sha3_256(ptr out, ptr data, i64 len)                crypto
//   aead_new(i64 kind, ptr key) -> ptr                 crypto/aead.mlir
//       kind = the AeadKind value (0 aes128gcm, 1 aes256gcm,
//       2 chacha20poly1305); null when out of memory
//   aead_{seal,open}(ctx, nonce, aad, i64 aad_len, in, i64 len, out)
//       -> i32 (0 = success)
//   aead_free(ctx)
//   sort_u64_par(ptr, i64)                              lib/sort/ips4o
//                                                       (continuations:
//                                                       ring0-expand-work)
//   idct8x8_islow(ptr coef, ptr quant, ptr out, i64 stride)
//   swizzle_rgba_to_bgra(ptr src, ptr dst, i64 n)       media/pixkern.mlir
//   ycc_to_rgb_row(ptr y, ptr cb, ptr cr, ptr out, i64 n) media/yuv.mlir
//   jpeg_huff_block(ptr reader, ptr dc, ptr ac, ptr blk) -> i64
//                                                       media/codec/jpeg.mlir
//   render_tile(scene, surface, i64 x, i64 y, i64 size) render/scene.mlir
//   render_blit(dst, src, i64 x, i64 y, i64 w, i64 h)   render/canvas.mlir
//   dma_map_sg(dev, sg, n, n_out, dsg) -> i64           io/dma.mlir
//   vq_submit(q, sg, out, in, token) -> i64, vq_kick(q),
//   vq_waiter_complete(w, i64)                          io/virtio.mlir
//   bpt_put_batch(t, recs, n), store_checkpoint(st), store_sync(st),
//   view_by_time(st, lo, hi, oids, times, max) -> i64   store
//   <encoding>_match(encoded, operands...) -> i64       (attr_blob_match,
//                                                       store/attr.mlir)
//   rg_dep(g, before, after) -> i64                     render/rendergraph
//   gpu_surface_scanout(s, 0), gpu_surface_id(s), gpu_resource_flush(id,
//   0, 0, w, h, fence), gpu_status(r, OK_NODATA)        virtio/gpu.mlir
// io.device_fence lowers inline (lowerDeviceFence).
// Raw extents lower inline: n = len <= cap ? len : -1, memcpy of len or 0
// bytes.

#include "Common.h"
#include "ring0/Dialects.h"
#include "ring0/Parallel.h"
#include "ring0/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using ring0::collect;
using ring0::GuestCalls;
namespace io = ring0::io;
namespace data = ring0::data;
namespace algo = ring0::algo;
namespace render = ring0::render;

namespace ring0 {
#define GEN_PASS_DEF_LOWERLIBRARY
#include "ring0/Passes.h.inc"
} // namespace ring0

namespace {

//===-- io --------------------------------------------------------------------===//

/// Emits `cond ? genPacked() : genSplit()` as one conditional branch around
/// `op`, which must sit in a multi-block (CFG) region.  Returns the merged
/// value (null when `result` is null).
Value branchOnLayout(Operation *op, Value cond, Type result,
                     function_ref<Value(OpBuilder &, bool packed)> gen) {
  Location loc = op->getLoc();
  Block *head = op->getBlock();
  Block *tail = head->splitBlock(op);
  Value merged = result ? tail->addArgument(result, loc) : Value();
  OpBuilder b(op->getContext());
  Block *arms[2];
  for (bool packed : {true, false}) {
    Block *arm = b.createBlock(tail);
    Value v = gen(b, packed);
    LLVM::BrOp::create(b, loc, v ? ValueRange(v) : ValueRange(), tail);
    arms[packed ? 0 : 1] = arm;
  }
  b.setInsertionPointToEnd(head);
  LLVM::CondBrOp::create(b, loc, cond, arms[0], arms[1]);
  return merged;
}

/// The cheapest x86 sequence giving `order` as the device observes
/// `domain` (Intel SDM vol. 3A 9.2 memory ordering, 12.3 memory types):
/// TSO keeps store-store and load-load order on write-back and UC memory
/// (a compiler fence: LLVM release / acquire fences emit no instruction on
/// x86), store-load order needs MFENCE (LLVM seq_cst fence), WC stores sit
/// in the write-combining buffers until SFENCE, WC loads (non-temporal)
/// are ordered by LFENCE, and CLWB write-backs reach the persistence
/// domain in order of an SFENCE.
void lowerDeviceFence(OpBuilder &b, Location loc, io::Order order,
                      io::Domain domain) {
  auto llvmFence = [&](LLVM::AtomicOrdering o) {
    LLVM::FenceOp::create(b, loc, o, StringRef());
  };
  auto intrinsic = [&](StringRef name) {
    LLVM::CallIntrinsicOp::create(b, loc, b.getStringAttr(name), ValueRange{});
  };
  if (order == io::Order::store_load) {
    llvmFence(LLVM::AtomicOrdering::seq_cst);
    return;
  }
  bool stores = order == io::Order::store_store;
  switch (domain) {
  case io::Domain::coherent:
  case io::Domain::uncached:
    llvmFence(stores ? LLVM::AtomicOrdering::release
                     : LLVM::AtomicOrdering::acquire);
    return;
  case io::Domain::write_combining:
    intrinsic(stores ? "llvm.x86.sse.sfence" : "llvm.x86.sse2.lfence");
    llvmFence(stores ? LLVM::AtomicOrdering::release
                     : LLVM::AtomicOrdering::acquire);
    return;
  case io::Domain::persistent:
    intrinsic("llvm.x86.sse.sfence");
    llvmFence(LLVM::AtomicOrdering::release);
    return;
  }
}

LogicalResult lowerIO(Operation *root, GuestCalls &calls) {
  MLIRContext *ctx = root->getContext();
  Type i16 = IntegerType::get(ctx, 16), i32 = IntegerType::get(ctx, 32),
       i64 = IntegerType::get(ctx, 64);
  auto name = [](bool packed, StringRef op) {
    return ((packed ? "vq_packed_" : "vq_split_") + op).str();
  };
  for (Operation *op : collect<io::IODialect>(root)) {
    // Branching needs a CFG region; the pipeline runs convert-scf-to-cf
    // first.
    bool branches = isa<io::VqPublishOp, io::VqKickOp, io::VqReapOp>(op) ||
                    (isa<io::SubmitOp>(op) && cast<io::SubmitOp>(op).getNotify());
    if (branches && op->getParentRegion()->hasOneBlock() &&
        !isa<FunctionOpInterface>(op->getParentOp()))
      return op->emitOpError("must be in CFG form (run convert-scf-to-cf)");
    Location loc = op->getLoc();
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](io::VqPublishOp o) {
          branchOnLayout(o, o.getPacked(), Type(), [&](OpBuilder &b, bool p) {
            return calls.call(b, loc, name(p, "publish"), Type(),
                              {o.getQueue(), o.getHead()});
          });
        })
        .Case([&](io::VqKickOp o) {
          o.getNotify().replaceAllUsesWith(branchOnLayout(
              o, o.getPacked(), IntegerType::get(ctx, 1),
              [&](OpBuilder &b, bool p) {
                return calls.call(b, loc, name(p, "kick"),
                                  IntegerType::get(ctx, 1), {o.getQueue()});
              }));
        })
        .Case([&](io::DeviceFenceOp o) {
          OpBuilder b(o);
          lowerDeviceFence(b, loc, o.getOrder(), o.getDomain());
        })
        .Case([&](io::DmaMapSgOp o) {
          OpBuilder b(o);
          Value nout = o.getToDevice();
          Value n = nout;
          if (Value nin = o.getFromDevice())
            n = LLVM::AddOp::create(b, loc, nout, nin);
          o.getStatus().replaceAllUsesWith(calls.call(
              b, loc, "dma_map_sg", i64,
              {o.getDev(), o.getSg(), n, nout, o.getDsg()}));
        })
        .Case([&](io::SubmitOp o) {
          OpBuilder b(o);
          Value st = calls.call(b, loc, "vq_submit", i64,
                                {o.getVq(), o.getSg(), o.getOut(), o.getIn(),
                                 o.getToken()});
          o.getStatus().replaceAllUsesWith(st);
          if (o.getNotify()) {
            Value zero = LLVM::ConstantOp::create(b, loc, i64, 0);
            Value posted =
                LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, st, zero);
            Block *head = o->getBlock();
            Block *tail = head->splitBlock(o);
            Block *kick = b.createBlock(tail);
            calls.call(b, loc, "vq_kick", Type(), {o.getVq()});
            LLVM::BrOp::create(b, loc, ValueRange{}, tail);
            b.setInsertionPointToEnd(head);
            LLVM::CondBrOp::create(b, loc, posted, kick, tail);
          }
        })
        .Case([&](io::NotifyOp o) {
          OpBuilder b(o);
          calls.call(b, loc, "vq_kick", Type(), {o.getVq()});
        })
        .Case([&](io::CompleteOp o) {
          OpBuilder b(o);
          calls.call(b, loc, "vq_waiter_complete", Type(),
                     {o.getWaiter(), o.getResult()});
        })
        .Case([&](io::VqReapOp o) {
          Value r =
              branchOnLayout(o, o.getPacked(), i64, [&](OpBuilder &b, bool p) {
                return calls.call(b, loc, name(p, "reap"), i64, {o.getQueue()});
              });
          OpBuilder b(o);
          Value neg = LLVM::ConstantOp::create(b, loc, i64, -1);
          Value ok =
              LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ne, r, neg);
          Value head = LLVM::TruncOp::create(b, loc, i16, r);
          Value sh = LLVM::LShrOp::create(
              b, loc, r, LLVM::ConstantOp::create(b, loc, i64, 16));
          Value len = LLVM::TruncOp::create(b, loc, i32, sh);
          o.getHead().replaceAllUsesWith(head);
          o.getLen().replaceAllUsesWith(len);
          o.getOk().replaceAllUsesWith(ok);
        });
    op->erase();
  }
  return success();
}

//===-- data ------------------------------------------------------------------===//

void lowerData(Operation *root, GuestCalls &calls) {
  MLIRContext *ctx = root->getContext();
  Type i64 = IntegerType::get(ctx, 64);
  for (Operation *op : collect<data::DataDialect>(root)) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    // (dst, cap, src, len) -> i64; lz4 and zstd encoding add the level.
    auto codec = [&](data::Codec c, bool encode, Value dst, Value cap,
                     Value src, Value len, int64_t level) -> Value {
      if (c == data::Codec::raw) {
        Value fits =
            LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ule, len, cap);
        Value zero = LLVM::ConstantOp::create(b, loc, i64, 0);
        Value neg = LLVM::ConstantOp::create(b, loc, i64, -1);
        Value n = LLVM::SelectOp::create(b, loc, fits, len, zero);
        LLVM::MemcpyOp::create(b, loc, dst, src, n, false);
        return LLVM::SelectOp::create(b, loc, fits, len, neg);
      }
      if (!encode)
        return calls.call(b, loc,
                          c == data::Codec::lz4 ? "lz4_decode" : "zstd_decode",
                          i64, {dst, cap, src, len});
      Value lv = LLVM::ConstantOp::create(b, loc, i64, level);
      return calls.call(b, loc,
                        c == data::Codec::lz4 ? "lz4_encode" : "zstd_encode",
                        i64, {dst, cap, src, len, lv});
    };
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](data::CowCommitOp o) {
          o.getStatus().replaceAllUsesWith(calls.call(
              b, loc, "store_commit", i64, {o.getStore(), o.getShard()}));
        })
        .Case([&](data::EditOp o) {
          o.getStatus().replaceAllUsesWith(calls.call(
              b, loc, "bpt_put_batch", i64,
              {o.getTree(), o.getRecords(), o.getN()}));
        })
        .Case([&](data::PublishOp o) {
          o.getStatus().replaceAllUsesWith(
              calls.call(b, loc, "store_checkpoint", i64, {o.getStore()}));
        })
        .Case([&](data::DurableOp o) {
          o.getStatus().replaceAllUsesWith(
              calls.call(b, loc, "store_sync", i64, {o.getStore()}));
        })
        .Case([&](data::ViewDeltaOp o) {
          o.getCount().replaceAllUsesWith(calls.call(
              b, loc, "view_by_time", i64,
              {o.getStore(), o.getSince(), o.getUntil(), o.getOids(),
               o.getTimes(), o.getMax()}));
        })
        .Case([&](data::ExtentEncodeOp o) {
          int64_t deflt = o.getCodec() == data::Codec::lz4 ? 1 : 3;
          int64_t level = o.getLevel() ? int64_t(*o.getLevel()) : deflt;
          o.getStored().replaceAllUsesWith(codec(o.getCodec(), true, o.getDst(),
                                                 o.getCap(), o.getSrc(),
                                                 o.getLen(), level));
        })
        .Case([&](data::ExtentDecodeOp o) {
          o.getLogical().replaceAllUsesWith(codec(o.getCodec(), false,
                                                  o.getDst(), o.getCap(),
                                                  o.getSrc(), o.getLen(), 0));
        })
        .Case([&](ring0::EncodedAccessOpInterface e) {
          // `<encoding>_match(encoded, operands...) -> i64`: the guest's
          // in-place evaluator of the encoding.
          SmallVector<Value> args(op->getOperands());
          op->getResult(0).replaceAllUsesWith(calls.call(
              b, loc, (e.getEncodingName() + "_match").str(), i64, args));
        });
    op->erase();
  }
}

//===-- algo ------------------------------------------------------------------===//

StringRef digestName(algo::HashKind k) {
  switch (k) {
  case algo::HashKind::sha256:
    return "sha256_digest";
  case algo::HashKind::sha384:
    return "sha384_digest";
  case algo::HashKind::sha512:
    return "sha512_digest";
  case algo::HashKind::blake3:
    return "blake3_digest";
  case algo::HashKind::sha3_256:
    return "sha3_256";
  }
  llvm_unreachable("digest");
}

StringRef huffmanName(algo::HuffmanKind k) {
  switch (k) {
  case algo::HuffmanKind::jpeg_block:
    return "jpeg_huff_block";
  }
  llvm_unreachable("huffman unit");
}

void lowerAlgo(Operation *root, GuestCalls &calls) {
  MLIRContext *ctx = root->getContext();
  Type i32 = IntegerType::get(ctx, 32);
  Type i64 = IntegerType::get(ctx, 64);
  for (Operation *op : collect<algo::AlgoDialect>(root)) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    // AEAD seal/open return 0 on success.
    auto aead = [&](StringRef name, ValueRange args) {
      Value r = calls.call(b, loc, name, i32, args);
      Value zero = LLVM::ConstantOp::create(b, loc, i32, 0);
      return LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, r, zero)
          .getResult();
    };
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](algo::CrcOp o) {
          // The entry checksums large buffers in parallel tasks.
          o.getCrc().replaceAllUsesWith(
              calls.call(b, loc, algo::stringifyCrcKind(o.getKind()), i32,
                         {o.getSeed(), o.getData(), o.getLen()}));
        })
        .Case([&](algo::HashOp o) {
          // BLAKE3 hashes large inputs as a tree of parallel tasks (in a
          // continuation: ring0-expand-work).
          calls.call(b, loc, digestName(o.getKind()), Type(),
                     {o.getOut(), o.getData(), o.getLen()});
        })
        .Case([&](algo::AeadInitOp o) {
          Value kind = LLVM::ConstantOp::create(
              b, loc, i64, static_cast<int64_t>(o.getKind()));
          o.getCtx().replaceAllUsesWith(calls.call(
              b, loc, "aead_new", LLVM::LLVMPointerType::get(ctx),
              {kind, o.getKey()}));
        })
        .Case([&](algo::AeadSealOp o) {
          o.getOk().replaceAllUsesWith(aead("aead_seal", o.getOperands()));
        })
        .Case([&](algo::AeadOpenOp o) {
          o.getOk().replaceAllUsesWith(aead("aead_open", o.getOperands()));
        })
        .Case([&](algo::AeadFreeOp o) {
          calls.call(b, loc, "aead_free", Type(), {o.getCtx()});
        })
        .Case([&](algo::SortOp o) {
          // IPS4o, whose own cutoff falls back to the sequential base case.
          calls.call(b, loc, "sort_u64_par", Type(), {o.getData(), o.getN()});
        })
        .Case([&](algo::BlockTransformOp o) {
          calls.call(b, loc, algo::stringifyBlockTransformKind(o.getKind()),
                     Type(),
                     {o.getCoef(), o.getQuant(), o.getOut(), o.getStride()});
        })
        .Case([&](algo::ColorConvertOp o) {
          calls.call(b, loc,
                     (algo::stringifyColorKind(o.getKind()) + "_row").str(),
                     Type(),
                     {o.getC0(), o.getC1(), o.getC2(), o.getOut(), o.getN()});
        })
        .Case([&](algo::SwizzleOp o) {
          calls.call(b, loc,
                     ("swizzle_" + algo::stringifySwizzleKind(o.getKind())).str(),
                     Type(), {o.getSrc(), o.getDst(), o.getN()});
        })
        .Case([&](algo::HuffmanDecodeOp o) {
          o.getStatus().replaceAllUsesWith(calls.call(
              b, loc, huffmanName(o.getKind()), i64,
              {o.getReader(), o.getDc(), o.getAc(), o.getBlk()}));
        });
    op->erase();
  }
}

//===-- render ----------------------------------------------------------------===//

/// Frame-graph dependencies from the resource uses of each block, in
/// program order: per (graph, resource) the last writer pass and the
/// readers since; a read depends on the last writer (RAW), a write on every
/// reader of the previous version (WAR), or on the last writer when nobody
/// read it (WAW; with readers it follows them transitively).  Each use
/// returns the first nonzero status of its rg_dep calls (0 when it adds
/// none).  O(uses + edges).
void lowerUses(Operation *root, GuestCalls &calls) {
  MLIRContext *ctx = root->getContext();
  Type i64 = IntegerType::get(ctx, 64);
  DenseSet<Block *> blocks;
  root->walk([&](render::UseOp u) { blocks.insert(u->getBlock()); });
  for (Block *block : blocks) {
    struct State {
      Value writer;
      SmallVector<Value> readers;
    };
    DenseMap<std::pair<Value, Value>, State> state;
    for (Operation &op : llvm::make_early_inc_range(*block)) {
      auto u = dyn_cast<render::UseOp>(op);
      if (!u)
        continue;
      OpBuilder b(u);
      Location loc = u.getLoc();
      Value pass = u.getPass(), graph = u.getGraph();
      State &st = state[{graph, u.getResource()}];
      Value status = LLVM::ConstantOp::create(b, loc, i64, 0);
      auto dep = [&](Value before) {
        if (before == pass)
          return;
        Value r = calls.call(b, loc, "rg_dep", i64, {graph, before, pass});
        Value zero = LLVM::ConstantOp::create(b, loc, i64, 0);
        Value clean = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq,
                                           status, zero);
        status = LLVM::SelectOp::create(b, loc, clean, r, status);
      };
      if (u.getAccess() == render::Access::reads) {
        if (st.writer)
          dep(st.writer);
        if (!llvm::is_contained(st.readers, pass))
          st.readers.push_back(pass);
      } else {
        if (st.readers.empty() && st.writer)
          dep(st.writer);
        for (Value r : st.readers)
          dep(r);
        st.writer = pass;
        st.readers.clear();
      }
      u.getStatus().replaceAllUsesWith(status);
      u.erase();
    }
  }
}

LogicalResult lowerRender(Operation *root, GuestCalls &calls) {
  MLIRContext *ctx = root->getContext();
  Type i64 = IntegerType::get(ctx, 64);
  Type i1 = IntegerType::get(ctx, 1);
  lowerUses(root, calls);
  bool failed = false;
  for (Operation *op : collect<render::RenderDialect>(root)) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](render::TileOp o) {
          Value size = LLVM::ConstantOp::create(
              b, loc, i64, static_cast<int64_t>(o.getTileSize()));
          calls.call(
              b, loc, "render_tile", Type(),
              {o.getScene(), o.getSurface(), o.getTileX(), o.getTileY(), size});
        })
        .Case([&](render::BlitOp o) {
          calls.call(
              b, loc, "render_blit", Type(),
              {o.getDst(), o.getSrc(), o.getX(), o.getY(), o.getW(), o.getH()});
        })
        .Case([&](render::PresentOp o) {
          // scanout; ok ? (status of the fenced flush, true) : (err, false)
          if (o->getParentRegion()->hasOneBlock() &&
              !isa<FunctionOpInterface>(o->getParentOp())) {
            o.emitOpError("must be in CFG form (run convert-scf-to-cf)");
            failed = true;
            return;
          }
          Value zero = LLVM::ConstantOp::create(b, loc, i64, 0);
          Value rs = calls.call(b, loc, "gpu_surface_scanout", i64,
                                {o.getSurface(), zero});
          Value ok = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, rs,
                                          zero);
          Block *head = o->getBlock();
          Block *tail = head->splitBlock(o);
          Value status = tail->addArgument(i64, loc);
          Value shown = tail->addArgument(i1, loc);
          Block *flush = b.createBlock(tail);
          Value id = calls.call(b, loc, "gpu_surface_id", i64, {o.getSurface()});
          Value tf = calls.call(b, loc, "gpu_resource_flush", i64,
                                {id, zero, zero, o.getW(), o.getH(),
                                 o.getFence()});
          // VIRTIO_GPU_RESP_OK_NODATA (virtio 1.2 5.7.6.7).
          Value okNoData = LLVM::ConstantOp::create(b, loc, i64, 0x1100);
          Value st = calls.call(b, loc, "gpu_status", i64, {tf, okNoData});
          Value yes = LLVM::ConstantOp::create(b, loc, i1, 1);
          LLVM::BrOp::create(b, loc, ValueRange{st, yes}, tail);
          b.setInsertionPointToEnd(head);
          Value no = LLVM::ConstantOp::create(b, loc, i1, 0);
          LLVM::CondBrOp::create(b, loc, ok, flush, ValueRange{}, tail,
                                 ValueRange{rs, no});
          o.getStatus().replaceAllUsesWith(status);
          o.getShown().replaceAllUsesWith(shown);
        });
    if (failed)
      return failure();
    op->erase();
  }
  return success();
}

struct LowerLibraryPass : ring0::impl::LowerLibraryBase<LowerLibraryPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable table(module);
    GuestCalls calls(table);
    // Every rewrite stays inside the function holding the op (the render
    // dependencies of lowerUses inside one block), so the top-level ops
    // lower concurrently; the guest declarations they call are inserted
    // afterwards (GuestCalls::flush, in name order).
    calls.beginConcurrent();
    LogicalResult lowered =
        ring0::forEachTopLevelOp(module, [&](Operation *top) -> LogicalResult {
          if (failed(lowerIO(top, calls)))
            return failure();
          lowerData(top, calls);
          lowerAlgo(top, calls);
          return lowerRender(top, calls);
        });
    calls.flush();
    if (failed(lowered) || calls.failed())
      signalPassFailure();
  }
};

} // namespace
