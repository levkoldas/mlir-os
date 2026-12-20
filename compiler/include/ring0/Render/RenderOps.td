#ifndef RING0_RENDER_OPS
#define RING0_RENDER_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def Render_Dialect : Dialect {
  let name = "render";
  let summary = "Tiles, blits, frame-graph resource uses and presentation";
  let description = [{
    Surfaces are `{pixels ptr, width, height, stride}` structures owned by
    guest/render.  Tile and blit lower to the CPU kernels in guest/render.
    `render.use` declares which resources a frame-graph pass reads and
    writes; ring0-lower-library derives the pass dependencies from them.
    `render.present` shows a finished surface on the scanout.
  }];
  let cppNamespace = "::ring0::render";
}

class Render_Op<string mnemonic, list<Trait> traits = []>
    : Op<Render_Dialect, mnemonic, traits>;

def Render_TileOp : Render_Op<"tile", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "rasterise the scene into one tile of the surface";
  let arguments = (ins LLVM_DefaultPointer:$scene, LLVM_DefaultPointer:$surface,
                   I64:$tile_x, I64:$tile_y, I64Attr:$tile_size);
  let assemblyFormat = "$scene `,` $surface `,` $tile_x `,` $tile_y `size` $tile_size attr-dict";
}
def Render_BlitOp : Render_Op<"blit", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "copy a rectangle between surfaces";
  let arguments = (ins LLVM_DefaultPointer:$dst, LLVM_DefaultPointer:$src,
                   I64:$x, I64:$y, I64:$w, I64:$h);
  let assemblyFormat = "$dst `,` $src `,` $x `,` $y `,` $w `,` $h attr-dict";
}


def Render_Access : I32EnumAttr<"Access", "resource access of a pass", [
    I32EnumAttrCase<"reads", 0>, I32EnumAttrCase<"writes", 1>]> {
  let cppNamespace = "::ring0::render";
}
def Render_UseOp : Render_Op<"use", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "pass `pass` of frame graph `graph` reads or writes `resource`";
  let description = [{
    Declares a resource use of a render-graph pass (guest/render/
    rendergraph.mlir; frame graphs, O'Donnell, GDC 2017).  A resource is
    any SSA value naming it (a target id or pointer).  ring0-lower-library
    walks the uses of a block in order and emits the dependency edges
    they imply with `rg_dep(graph, before, after)`: read after write (the
    reader runs after the last writer), write after read (a writer runs
    after every reader of the previous version) and write after write;
    uses of one resource by one pass add no edge.  Uses are related
    within one block, in program order; resources and passes are compared
    as SSA values (one value per resource and per pass).  `status` is the
    first failing `rg_dep` of the use (-EINVAL, -ENOMEM) or 0.
  }];
  let arguments = (ins LLVM_DefaultPointer:$graph, I64:$pass,
                   Render_Access:$access, AnyType:$resource);
  let results = (outs I64:$status);
  let assemblyFormat =
      "$graph `,` $pass $access $resource attr-dict `:` type($resource)";
}
def Render_PresentOp : Render_Op<"present", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "make a rendered virtio-gpu surface the scanout and flush it, fenced";
  let description = [{
    Sets scanout 0 to the surface (SET_SCANOUT, `gpu_surface_scanout`),
    then flushes its `w` x `h` pixels with fence `fence` (RESOURCE_FLUSH of
    the surface's resource, `gpu_resource_flush`, its response checked by
    `gpu_status`); the flush is skipped when the scanout fails.  Returns
    0 or the first error, and whether the scanout now shows the surface.
    The surface's damaged pixels must already be on the host resource.
  }];
  let arguments = (ins LLVM_DefaultPointer:$surface, I64:$w, I64:$h,
                   I64:$fence);
  let results = (outs I64:$status, I1:$shown);
  let assemblyFormat = "$surface `size` $w `x` $h `fence` $fence attr-dict";
}

#endif
