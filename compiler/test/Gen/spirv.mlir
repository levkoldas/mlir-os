// RUN: rm -rf %t.d && mkdir %t.d
// RUN: r0-gen spirv %s -o %t --spv %t.d && FileCheck %s < %t && r0-opt %t > /dev/null
// RUN: %if spirv-val %{ spirv-val --target-env vulkan1.0 %t.d/fill.spv %}
// RUN: r0-gen spirv %guest/render/shaders/compositor.mlir -o %t.comp --spv %t.d && FileCheck --check-prefix=COMP %s < %t.comp
// RUN: %if spirv-val %{ spirv-val --target-env vulkan1.0 %t.d/compositor.spv %}
// RUN: r0-gen spirv %guest/render/shaders/tcol.mlir -o %t.tcol --spv %t.d && FileCheck --check-prefix=TCOL %s < %t.tcol
// RUN: %if spirv-val %{ spirv-val --target-env vulkan1.1 %t.d/tcol.spv %}
// RUN: not r0-gen spirv %S/Inputs/spirv-unnamed.mlir -o %t.bad 2>&1 | FileCheck --check-prefix=BAD %s
// RUN: not ls %t.bad
// A named spirv.module becomes its SPIR-V words (magic 0x07230203 =
// 119734787, version 1.0 = 65536) and their count; the binary is
// deserialized and re-verified by the generator, and spirv-val checks it
// for the Vulkan 1.0 environment when the host has SPIRV-Tools.  The
// compositor's shaders (vertex shader and thirteen fragment entry points
// of the Venus renderer) go through the same path, and so does the
// typed-column decode kernel (GLCompute, SPIR-V 1.3 = 66304, validated
// for Vulkan 1.1).
// CHECK: //   @spv_fill: [[N:[0-9]+]] words
// CHECK: llvm.mlir.global external constant @spv_fill(dense<[119734787, 65536,
// CHECK-SAME: alignment = 16 : i64
// CHECK: llvm.mlir.global external constant @spv_fill_words([[N]] : i64)
// COMP: @spv_compositor(dense<[119734787, 65536,
// COMP: @spv_compositor_words(
// TCOL: @spv_tcol(dense<[119734787, 66304,
// TCOL: @spv_tcol_words(
// BAD: spirv.module without a name

spirv.module @fill Logical GLSL450 requires #spirv.vce<v1.0, [Shader], []> {
  spirv.GlobalVariable @colour {location = 0 : i32} : !spirv.ptr<vector<4xf32>, Output>
  spirv.func @main() "None" {
    %c = spirv.Constant dense<[1.0, 0.5, 0.25, 1.0]> : vector<4xf32>
    %p = spirv.mlir.addressof @colour : !spirv.ptr<vector<4xf32>, Output>
    spirv.Store "Output" %p, %c : vector<4xf32>
    spirv.Return
  }
  spirv.EntryPoint "Fragment" @main, @colour
  spirv.ExecutionMode @main "OriginUpperLeft"
}
