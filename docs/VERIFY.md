# Verify the guest

[Documentation](README.md) · [Build and run](BUILD.md) · [Measurement notes](MEASUREMENTS.md)

## A focused run

After building the [toolchain](BUILD.md#build-the-image), use these commands from the repository root:

```sh
./build/build.sh all
./build/build.sh venv
./tools/verify.sh --jobs 2 desktop monitor shell
```

`all` builds both images and runs the compiler tests. `venv` installs the [pinned Python packages](../tools/requirements.txt) for host peers. The driver checks for the test image, KVM and the venv even if a selected case uses the production image. It does not rebuild anything. Run `./build/build.sh check` to test the compiler alone.

The three cases use different evidence. `desktop` injects keyboard and pointer events and compares held frames with the guest's digests. `monitor` opens Monitor on the **production** desktop and checks its report and displayed size. `shell` drives the production shell over serial, checks the greeter pixels and boot audio, then asks the guest to shut down. A graphical case can run without a visible host window.

## Pick a workload

Each [case file](../tools/cases/) supplies the QEMU configuration, required guest tests and any host peers, log checks or extra boots. Use the filename without `.sh` after `./tools/verify.sh`. With no case names the driver selects **all** cases, including host-dependent configurations. This is not a quick smoke check.

| What to investigate | Representative cases | Evidence or prerequisites |
| --- | --- | --- |
| Core and CPU selection | `base`, `packed`, `cpu-variants`, `cpu-legacy`, `cpu-novex` | Generic tests, selected CPU features and queue formats; `base` also checks guest compression output with host `zstd`. |
| Clocks and scheduling | `hpet-clock`, `lapic-oneshot`, `numa`, `smt`, `nmiwd` | Alternative timers, topology, placement and watchdog behavior. |
| Diagnostics and lifecycle | `crash`, `serial-panic`, `slab-guard`, `hotplug`, `unplug`, `reboot` | Some intentionally panic or reset the guest. A normal clean exit would miss the behavior under test. |
| Block and storage | `storage`, `storage-mq`, `storage-zoned`, `scsi`, `store`, `store-pmem` | Queue behavior, device semantics, snapshots, transactions and persistence. |
| Recovery | `store-recovery`, `store-crash` | Reopen 10,000 objects, a shard snapshot and 100 object snapshots after reboot; separately kill writers and audit acknowledged updates on restart. |
| Shared files and DMA | `p9`, `fs`, `fs-dax`, `iommu`, `iommu-fs`, `viommu`, `iommu-tcp` | 9P and virtio-fs exports, translation and domain isolation. The virtio-fs cases need `virtiofsd`. |
| Network and mixed load | `net`, `net-user`, `net-mq`, `net-rss`, `net-tap`, `overlap` | Host responders, user networking, multiple queues and simultaneous disk traffic. TAP with vhost requires host device access. |
| TCP and IPv6 | `tcp-bulk`, `tcp-streams`, `tcp-bbr`, `tcp-oob`, `tcp-reorder`, `tcp-ecn`, `tcp6`, `quic6` | Bulk data, feedback, loss recovery and IPv6. Cases using a private network namespace need working `unshare` and TAP. |
| Web protocols | `http`, `https`, `ws`, `quic`, `h3-client`, `quic-retry`, `quic-0rtt`, `quic-0rtt-reject`, `quic-ecn`, `quic-migrate` | Host curl, OpenSSL and Python peers. Check for HTTP/3 in `curl -V`; early data and certificate algorithms also depend on the host build. |
| Message transport | `msg`, `msg-loss` | Host and guest exchange fragmented messages with and without controlled loss. |
| Graphics | `gpu`, `gpu-resize`, `splash`, `stack`, `text`, `gpu-gl`, `gpu-venus`, `gpu-wayland` | Pixel checks, resize, Unicode, GPU rendering and host integration. Accelerated cases have specific render-node, QEMU and backend requirements. |
| Media | `codec-image`, `codec-audio`, `video`, `audio`, `audio-net`, `snd`, `snd-ctls` | Independent image and audio decoding, frame capture, recorded sound and network jitter. Install Pillow for system Python, `flac` and FFmpeg for the encoder checks. |
| Peripheral protocols | `devices`, `rtc`, `scmi`, `gpio`, `spi`, `i2c`, `vcrypto`, `vcrypto-aead`, `vsock`, `balloon` | Some cases use [vhost-user backends](../tools/vhost/) to offer features not supplied by built-in QEMU devices. See [virtio coverage](VIRTIO_COVERAGE.md). |

## Interpret a result

1. [Host self-tests](../tools/selftest.py) and [case consistency checks](../tools/case_check.py) run before the boots. The driver reserves host resources, allocates ports and waits for helpers to signal readiness. `--jobs N` limits concurrent VMs subject to case requirements. `--jobs 1` disables sharding of `base`.
2. `r0-gen tests` builds the test registry from public `@test_*` functions under `guest/test/`. The [runner](../guest/test/runner.mlir) selects tests naming the case in `test.cases`. A `suite=full` case includes generic tests as well. A sharded boot takes a disjoint slice; exclusive tests run on shard zero. Pure tests can run concurrently inside the VM.
3. A normal test boot needs `TESTS PASSED`, the guest success value through `isa-debug-exit`, each required `TEST … ok` and passing host checks. A guest test that skips cannot satisfy a required test. A host case marked **SKIP** is not a pass. Production sessions, intentional failures and multi-boot scenarios define their own exit checks.
4. Inspect `build/out/verify/<case>.log`, `<case>.helper` and `<case>.d/` for serial output, peer diagnostics, disks and captures. Shards and multi-boot cases also have individual logs. The driver tears down tagged helpers and VMs and checks for surviving processes, including on timeout or interruption.

For an isolated log directory set `VERIFY_OUT`. `IMAGE` and `PROD_IMAGE` select the two images. `VERIFY_SECONDS` sets the default boot timeout; cases can override it. The in-guest watchdog normally allows 60 seconds per test, discounting the largest vCPU steal interval. `test.timeout_ms` sets a per-test budget and `VERIFY_TEST_TIMEOUT_MS` can raise the floor. `R0_ONLY` narrows guest selection for development; it does **not** waive the case's required-test checks.

## Repeated runs

`./tools/bench.sh --warmup 1 --runs 3 storage` runs the existing verification case four times, discards the warmup and reports each measured value plus the median, minimum and maximum. It records the actual guest configuration, host topology, QEMU thread run and wait time, context switches and, when permitted, VM exits. Results go to `build/out/bench/results.jsonl` and per-run directories below `build/out/bench/`.

Keep the host load, CPU selection, topology and disk backend comparable. A host's runnable-but-waiting time is not guest execution time. For short CPU kernels, see the [isolated benchmark procedure](MEASUREMENTS.md#cpu-kernels).
