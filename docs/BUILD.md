# Build and run ring0

[Documentation](README.md) · [Desktop and shell](USAGE.md) · [Verification](VERIFY.md)

Run the host commands below from the repository root. The guest is an x86-64 PVH kernel, not an ISO or a Linux distribution. QEMU loads the ELF directly. No guest disk, firmware installation or root filesystem is needed for a serial session.

## Host requirements

- **Build:** Linux, Bash, Git, GNU coreutils and findutils, Python 3, CMake, Ninja, Clang/Clang++ and LLD. The toolchain build downloads LLVM sources and builds a local installation. Budget space for a source checkout, an LLVM build tree, the install and the guest build cache.
- **Boot:** an x86-64 host with access to `/dev/kvm` and `qemu-system-x86_64` with Q35, PVH and modern virtio PCI. The launcher exposes the host CPU. Even the baseline guest needs XSAVE and PAT. The [reference measurements](MEASUREMENTS.md) used QEMU 11.1.4.
- **Desktop:** a graphical host session and QEMU's GTK display backend. The command below uses a 2D virtio GPU; it needs no Vulkan driver. Networking uses QEMU user-mode networking.

## Build the image

```sh
./build/build.sh toolchain
./build/build.sh image
```

`toolchain` checks out `llvmorg-23.1.5`, applies [the project patches](../build/llvm-patches/) and builds the X86 backend, MLIR, LLD and BOLT. Run it once for a fresh checkout and revisit it when the toolchain changes. Use a fresh toolchain directory for a different patch set. `LLVM_REPO` can name a local clone with the same tag. The guest build expects the install at `toolchain/mlir/` and lit under `toolchain/build/`.

`image` builds the host tools, runs their lit tests and publishes `build/out/os.elf` only on success. Use `JOBS=4 ./build/build.sh image` to limit parallelism for the guest and compiler build. The separate toolchain script chooses its own parallelism.

| Other `./build/build.sh` targets | Result |
| --- | --- |
| `compiler` | `r0-opt`, `r0-gen` and `r0-lower` under `build/out/compiler/bin/` |
| `check` | Build and run the compiler's `check-ring0` target |
| `test` | Guest test runner in `build/out/test/os.elf` |
| `all` | Production and test images, sharing the lowering of common modules |
| `venv` | Host verification dependencies in `build/out/venv/` |
| `pgo` | Profile-guided builds and BOLT processing under `build/out/pgo/`; requires a working verification setup |

For a focused profile, run `PGO_CASES="storage codec-image http" PGO_VERIFY_JOBS=2 ./build/build.sh pgo`. The default training set is `base net storage splash audio`. Training requires working test devices and host peers. The profile-use test image repeats the selected cases for BOLT; production uses a separate desktop `monitor` run. The build also boots the rewritten production image. Run `./tools/verify.sh pgo` to check the profile evidence and exercise the rewritten test image.

The [build pipeline](DIALECTS.md#build-pipeline) covers generated assets, Transform schedules, per-module caches, ABI checks and LLVM lint. `R0_COMPILER_DIR` selects a prebuilt compiler directory and bypasses the normal compiler build and test gate for image builds. Leave it unset unless you have checked those tools separately.

## First boot

```sh
./tools/run.sh
```

Look for the CPU variant, the `cpus:` count and the `r0>` prompt. Type `info`, then `poweroff` to exit. This launcher adds a virtio entropy device and defaults to four vCPUs, 1 GiB of RAM, Q35/KVM, `-cpu host`, no display and a serial console on standard input and output. `CPUS`, `MEM`, `CPU`, `QEMU` and `IMAGE` override the corresponding defaults. Additional arguments go directly to QEMU.

## Fullscreen desktop

**Use a new, disposable disk.** ring0 formats a blank store on first boot. Never point the command at a host filesystem or attach the same writable disk to two guests. Keep the path printed by `echo` if you want to reuse the store. The file is in temporary storage, so move it somewhere permanent after shutdown if needed.

```sh
disk=$(mktemp)
truncate -s 1G "$disk"
echo "$disk"
```

In the same host shell:

```sh
./tools/run.sh -display gtk,full-screen=on -vga none \
  -device virtio-gpu-pci -device virtio-keyboard-pci -device virtio-tablet-pci \
  -drive "file=$disk,if=none,id=d0,format=raw" -device virtio-blk-pci,drive=d0 \
  -netdev user,id=n0 -device virtio-net-pci,netdev=n0
```

Press **Return** at the greeter when no password is set. **Super + Return** opens a shell. **Super + M** opens Monitor. Run `poweroff` before reusing the disk. On later boots, set `disk` to the existing path instead of repeating the creation step.

- **Windowed:** replace `-display gtk,full-screen=on` with `-display gtk`. Guest window fullscreen (**Super + F**) is independent of the host window.
- **Serial shell with graphics available:** add `-append 'desktop=off'`. This omits the desktop, not the compositor. To freeze the desktop clock for screenshots, use `-append 'desktop.time=1798761600'` instead. Put multiple boot arguments in one quoted `-append` string.
- **Audio:** attach `-audiodev pa,id=snd0 -device virtio-sound-pci,audiodev=snd0` on a host with the QEMU PulseAudio backend and a running compatible server. The boot chime mixes 1 kHz and 440 Hz through the guest audio graph.
- **Acceleration:** `render=venus` is a guest option, not a way to turn a 2D device into a Vulkan device. See the actual [virgl](../tools/cases/gpu-gl.sh) and [Venus](../tools/cases/gpu-venus.sh) device configurations and [renderer selection](SPEC.md#162-cpu-renderer-and-accelerated-renderer).

## Local web services

Shut down the desktop first. Reuse `$disk` in a serial session, forwarding ports only on the host's loopback interface:

```sh
./tools/run.sh \
  -netdev user,id=n0,hostfwd=tcp:127.0.0.1:8080-:80,hostfwd=tcp:127.0.0.1:8443-:443,hostfwd=udp:127.0.0.1:8443-:443 \
  -device virtio-net-pci,netdev=n0 \
  -drive "file=$disk,if=none,id=d0,format=raw" -device virtio-blk-pci,drive=d0
```

Run `net wait` and `net ip` in ring0. On the host, `curl http://127.0.0.1:8080/` fetches the status page. HTTPS on TCP 443 and HTTP/3 on UDP 443 need a server identity. To create it on a new disk, the guest needs the store, an address and a wall clock. A running monotonic timer is not a wall clock.

If `time` has no civil time, run the repository's loopback DNS/SNTP helper in another host terminal:

```sh
python3 tools/netpeer.py serve --dns 15353 --ntp 15123
```

At `r0>`, run `net ntp 10.0.2.2 15123`. This configures the server; it does **not** set the clock immediately. The [SNTP task](../guest/net/sntp.mlir) retries every 16 seconds when it has no server. Wait for `time` to show UTC rather than `ENODATA`, then check that `net cert` prints two PEM certificates. Allow another second for both listeners to start.

The guest stores self-signed ECDSA P-256 and ML-DSA-65 credentials on the disk. HTTPS can negotiate either; HTTP/3 uses ECDSA. The following host commands skip certificate validation **only** for this self-signed local guest. The last command requires an HTTP/3-enabled curl.

```sh
curl -k https://127.0.0.1:8443/
curl -k --http3-only https://127.0.0.1:8443/
```

Shut down with `poweroff` and stop the host helper with Ctrl+C. Port forwarding is optional; ordinary outbound guest networking does not need it.
