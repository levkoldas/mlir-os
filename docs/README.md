# ring0 documentation

[Project overview](../README.md) · [Source tree](SPEC.md#30-source-tree-and-build) · [Screenshots](screenshots/)

## Run and explore

| Start here | What you'll find |
| --- | --- |
| [Build and run](BUILD.md) | Host prerequisites, toolchain, serial boot, fullscreen desktop, persistent storage and local web services |
| [Desktop and shell](USAGE.md) | Window controls, shell pipelines, object snapshots, typed data, media and the command directory |
| [Measurements](MEASUREMENTS.md) | Image sizes, memory accounting, benchmark inputs, raw results and reproduction commands |
| [Verify the guest](VERIFY.md) | Compiler checks, choosing QEMU cases, reading logs and measuring repeated runs |

## Study the implementation

- **[Architecture](SPEC.md)** follows boot, scheduling, memory, I/O, networking, storage, rendering and the compiler. Numbered sections match references in the source.
- **[Dialects and guest APIs](DIALECTS.md)** describes operation syntax, verification, lowering and [module interfaces](DIALECTS.md#guest-module-api-by-directory).
- **[Virtio coverage](VIRTIO_COVERAGE.md)** separates requested features, required features, backend limitations and test coverage by device ID.
- **[Desktop brief](PRODUCT.md)** describes the intended user and interaction model. **[Design system](DESIGN.md)** defines the visual tokens, components, layout and motion.

## Follow one operation

**From a shell command to a snapshot.** Start with the [command registry](../guest/apps/commands.txt) and [`obj` implementation](../guest/apps/cmd_obj.mlir). Follow the [store API](../guest/store/store_api.mlir) into [copy-on-write and recovery](SPEC.md#13-cow-layout-transactions-and-crash-recovery). The [recovery case](../tools/cases/store-recovery.sh) shows what must survive a reboot.

**From a column to a GPU.** The [`obj col` commands](../guest/apps/cmd_objc.mlir) call the [typed-column store](../guest/store/tcol.mlir). Compare the [SPIR-V kernel](../guest/render/shaders/tcol.mlir) with the [Venus compute submission path](../guest/render/vkcompute.mlir) and its [QEMU case](../tools/cases/gpu-venus.sh).

**From a boot operation to machine code.** The [production entry](../guest/boot/boot.mlir) uses `native.boot_entry`. Its [operation definition](../compiler/include/ring0/Native/NativeOps.td), [lowering](../compiler/lib/Conversion/LowerNative.cpp), [linker script](../build/linker.ld) and [ELF combiner](../build/fatelf.py) together determine what QEMU loads.
