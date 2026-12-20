# What the numbers measure

[Documentation](README.md) · [Build and run](BUILD.md) · [Verification](VERIFY.md)

These are observations from one Linux host with a 13th Gen Intel Core i7-1370P, QEMU 11.1.4 and KVM. The file inventory is from a standard `./build/build.sh all` build. The matched comparison used pinned CPUs. The separate guest memory and CPU kernel measurements below are from the earlier baseline, with Q35, `-cpu host`, four unpinned vCPUs and 1 GiB of RAM. The boot log selected `x86-64-v3`.

## Files and coverage

| Artifact or inventory | Observed value | Scope |
| --- | ---: | --- |
| `build/out/os.elf` | 13,839,976 bytes (13.20 MiB) | Bootable production ELF with baseline and v3 load segments, built-in applications and assets |
| `build/out/test/os.elf` | 28,633,784 bytes (27.31 MiB) | Separate bootable test image with runner and fixtures |
| Guest test registry | 1,654 | Generated test declarations, not tests executed on every boot |
| Compiler tests | 105 | Tests discovered and passed by `check-ring0` in this build |
| Verification cases | 103 | Host configurations and workflows, some with several boots |
| Shell commands | 57 | Top-level entries, not counting subcommands |
| Virtio device types | 22 | [Guest driver IDs](VIRTIO_COVERAGE.md), not devices attached by default |

From the repository root after building:

```sh
stat -c '%n %s' build/out/os.elf build/out/test/os.elf
grep -c '^  llvm.func @test_' build/out/gen/test/test_table.mlir
tail -n 2 build/out/check.log
find tools/cases -maxdepth 1 -name '*.sh' | wc -l
grep -c '^[a-z]' guest/apps/commands.txt
```

A file size is not a memory footprint. The [ELF combiner](../build/fatelf.py) keeps the baseline section and symbol tables and appends the alternative variant's loadable segments. The loader also zero-fills memory not backed by file bytes.

## Matched KVM comparison

The [throughput table](../README.md#linux-and-ring0-on-the-same-machine) compares the previous ring0 implementation (d832103), the updated implementation and Linux. Both ring0 test builds included the same measurement driver and static HTTP fixture. Neither used PGO or BOLT. The timing runs preceded a separate fix that rejects oversized display requests before copying pixels. None of these workloads presents a frame. Linux booted the host's 7.3.8-1-cachyos kernel with a minimal read-only ext4 root. QEMU and each VM's four vCPUs shared logical CPUs 2, 4, 6 and 8, one vCPU per performance core. Each VM had 1 GiB of RAM and used Q35 and the host CPU model. The HTTP client ran on CPU 10.

Each of 11 workloads ran in six fresh boots per guest, rotating the order so each guest ran first, second and third twice. Each boot discarded one warmup batch and measured 21. Rates use the median of 126 batch times divided by the work per batch, then inverted. Latency percentiles below use individual operations, not batch averages. The machine was in active use. No slow boots were dropped. The comparison used temporary drivers, not the repository's verification cases or a permanent performance gate.

| Additional measurements | Previous ring0 | Updated ring0 | Linux |
| --- | ---: | ---: | ---: |
| Resize, images/s | 1,529 | 1,617 | 1,428 |
| One-way task handoff, ns | 204 | 193 | 830 |
| Packing after alternate frees | 48.4% | 48.4% | 44.4% |
| Static HTTP, median / p99 µs | 38.6 / 277.6 | 26.6 / 124.8 | 27.6 / 96.5 |
| Generated HTTP, requests/s | 9,611 | 33,272 | Not measured |
| Generated HTTP, median / p99 µs | 46.3 / 294.9 | 28.7 / 84.3 | Not measured |
| Random reads, median / p95 µs | 75.9 / 275.5 | 71.0 / 113.3 | 71.4 / 84.9 |
| Sequential reads, median / p95 µs | 73.6 / 483.3 | 55.2 / 260.9 | 69.0 / 236.2 |

### Work and output checks

- **Codecs.** Sixteen independent 64 KiB chunks of synthetic text per batch, with decoded bytes checked outside the timer. Level-3 Zstandard produced 311,815 bytes on both ring0 builds and 310,135 with libzstd. ring0 includes a content checksum; Linux used the default `ZSTD_compress` interface. LZ4 produced 499,952 versus 500,192 bytes. The pooled ring0 LZ4 rate fell 8.2%. The two v3 `lz4_encode` disassemblies differed only in addresses, and per-boot median rates varied from 203 to 609 MB/s on the updated guest. The cause of the drop is unresolved.
- **Images.** The same opaque 512 × 384 BGRA fixture was resized three times to 256 × 192, encoded four times as baseline 4:2:0 JPEG Q90 or once as level-6 PNG. Linux used libvips with four workers and no operation cache, libjpeg-turbo and libpng. Both ring0 builds matched on output hashes and decoded errors. Both stacks produced JPEGs with 32.14 dB RGB PSNR (24,817 bytes on ring0, 24,833 on Linux) and lossless PNGs (285,356 and 286,821 bytes). Squared RGB error against a rounded box average was 361,070 for ring0 resize and 361,147 for Linux. Despite better median throughput, ring0's PNG batch p95 was 22.3 ms versus 14.8 ms for Linux.
- **Memory and handoff.** Copy eight passes over 8 MiB and compare the buffers. Allocate, touch and check 65,536 blocks of 128 bytes, freeing alternate slots first. Packing divides surviving payload by spanned 4 KiB page capacity, not total guest memory. Two peers on one CPU exchanged 2,048 checked round trips per batch using ring0 waits and wakes or pthreads with private futexes. These rates measure the protocols, not bare switches.
- **HTTP.** One persistent connection through QEMU user networking, no pipelining. The client validated each status and all 1,024 bytes before sending the next request. Both guests served `/static/1024` from fixed content; the Linux server was nginx. Both ring0 builds also generated the same body at `/bytes/1024`, alternating endpoint order between boots. Each endpoint had 50 warmups and 6,300 measured requests across the six boots. In a diagnostic run, moving QEMU's main loop to a spare core removed most of its scheduling delay. The reported runs kept the shared four-core limit. The new idle policy lets later idle CPUs halt instead of competing with that thread. This is a latency test, not peak serving capacity.
- **Storage.** A single virtio-blk queue, depth one, `cache=none,aio=native` and the same read-only 64 MiB raw disk (SHA-256 `40861411030291c92621d7e023c5d82c530d981558d6905e5b2a6620c095bc87`). Each batch used 128 seeded 4 KiB offsets or 32 consecutive 128 KiB reads. Linux ran fio with direct synchronous reads. The test checked disk identity and Linux traces; ring0 checked the buffers. The 16,128 random and 4,032 sequential reads per guest measure neither the object store nor writes. The new short read poll trades CPU time for latency and falls back to blocking when work competes.

### Profiling and compiler tuning

Instruction-pointer samples taken through QMP during development attributed 749 of 986 active PNG samples to `longest_match` before the change and 244 of 488 afterwards. These are samples, not cycle counts. KVM's virtual PMU was disabled. For hardware counters, a **native** single-threaded harness linked the guest's generated LLVM IR with host allocation and sorting. It filtered 512 × 192 pixels once, ran 15 level-6 DEFLATE encodes using reusable storage and verified the result with zlib. Both variants emitted 142,660 bytes with hash `9a06a1d6c563f509`. Each row is the median of three whole-process `perf stat` runs pinned to CPU 2, user mode only. These numbers are not guest or full PNG timings.

| Native counter | Previous | Updated |
| --- | ---: | ---: |
| Cycles | 1,502,832,127 | 576,937,490 |
| Instructions | 2,174,104,944 | 923,800,976 |
| Branch misses | 8,119,957 | 6,138,040 |
| Cache misses | 26,705 | 24,570 |

Cache-miss counts varied substantially; the clearer signal is the instruction reduction. The JPEG transform used packed arithmetic without integer divide instructions in both CPU variants. The copy routine retained both streaming stores and `rep movsb` on v3. Separately, the four-thread schedule search on CPUs 2, 4, 6 and 8 checked five audio schedules and 180 GEMM schedules. The selected configurations measured 1,673 versus 1,922 ns and 308,037 versus 368,118 ns per call against the tuner defaults. They are host-specific results, not guest-wide speedups.

### Does GPU offload help?

Not for the measured column on this integrated GPU. In `./tools/verify.sh --jobs 1 gpu-venus`, the Intel Iris Xe Vulkan device executed the typed-column kernel. The forced GPU and CPU paths agreed with a brute-force reference on two columns and eight scan ranges. For 576,440 values, five-run median scan time was 6,538 µs on the GPU versus 1,673 µs on the CPU. Summation took 6,552 versus 1,348 µs. Automatic dispatch kept all 570 blocks on the CPU. These are end-to-end operations through Venus, not shader-only timings.

## Guest memory

Run `info` over the serial console just after boot. The [command implementation](../guest/apps/cmd_sys.mlir) reports free pages and the pages handed to the allocator, both truncated to whole MiB. `mem pools` gives finer page and pool counts.

| Production boot | Managed | Free | Configured RAM minus free |
| --- | ---: | ---: | ---: |
| Serial prompt, `./tools/run.sh` | 1,012 MiB | 1,008 MiB | ≈16 MiB |
| Greeter, 1280 × 800, CPU rendering, disk and network | 1,012 MiB | 956 MiB | ≈68 MiB |

For the second row, create a [blank disk](BUILD.md#fullscreen-desktop), then run this headless display configuration. Wait for `desktop: presented 1280x800` and enter `info` on serial. A host window that resizes the display will change the result.

```sh
./tools/run.sh -vga none \
  -device virtio-gpu-pci -device virtio-keyboard-pci -device virtio-tablet-pci \
  -drive "file=$disk,if=none,id=d0,format=raw" -device virtio-blk-pci,drive=d0 \
  -netdev user,id=n0 -device virtio-net-pci,netdev=n0
```

Each sample was taken about 0.6 seconds after the prompt or first desktop presentation, before opening applications. Subtracting free memory from **1,024 MiB** includes pages outside the managed pool. Subtracting it from **1,012 MiB** instead gives about 4 and 56 MiB in use within that pool. Neither figure measures QEMU's host RSS, peak memory, a minimum RAM requirement or the cost of the desktop alone. The second boot also attaches devices and mounts a store.

## CPU kernels

Run the following command three times, starting a fresh guest each time. This boots only the selected guest tests, without running the full `base` verification case. A successful guest writes `TESTS PASSED 3 skipped 0` and QEMU exits with status **1**: `isa-debug-exit` maps guest value zero to `(0 << 1) | 1`. Require **both** the verdict and that exit status. A QEMU startup failure can also return 1.

```sh
IMAGE=build/out/test/os.elf ./tools/run.sh \
  -append 'case=base only=test_canvas_blend_bench,test_lanczos_bench,test_lanczos_digest'
```

| Guest output | Boot 1 | Boot 2 | Boot 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Lanczos-3 cover, 4000 × 3000 → 1920 × 1080 (µs) | 20,317 | 21,890 | 19,417 | 20,317 |
| Lanczos-3 cover, 640 × 480 → 320 × 180 (µs) | 771 | 797 | 803 | 797 |
| `image_alpha`, dynamic reference (Mpixel/s) | 74.38 | 85.46 | 82.23 | 82.23 |
| `image_alpha`, specialized canvas (Mpixel/s) | 273.28 | 310.60 | 309.12 | 309.12 |

[The scaler test](../guest/test/media/lanczos_test.mlir) times the in-memory cover operation, not decoding, disk I/O or presentation. It reports the fastest of three large or 50 small resizes per boot. A separate digest test checks pixel output.

[The blend test](../guest/test/render/canvas_blend_test.mlir) compares the production CPU path with a general per-pixel reference in the same image. It checks pixels on opaque and translucent destinations, then times pairs of 256 × 256 draws on an opaque destination, alternating the order of the implementations. Each rate is the fastest of 15 rounds for that implementation. `image_alpha` uses a same-size image with varying alpha and global opacity 128. This is neither a GPU result nor a desktop frame rate. The reference is a test implementation, not a previous release.
