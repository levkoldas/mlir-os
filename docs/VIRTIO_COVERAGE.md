# Virtio device coverage

The guest binds 22 device types over modern virtio PCI. The IDs below are
**virtio device IDs** from `guest/io/device.mlir`, not PCI product IDs or
specification section numbers. See [the system specification](SPEC.md),
§9.1, for the scope of the device set. `VERSION_1` selects the modern
interface; it does not imply every feature of a particular specification
revision. For example, the driver set includes the RTC protocol from
virtio 1.4 and uses the Linux `virtio_spi.h` layouts for SPI.

**Requested** means the bit is in the driver's feature mask. The transport
negotiates only offered bits and checks that the device accepts the result.
A required bit must be present. A bit the guest does not request remains off
regardless of what the device offers. The table omits shared transport bits;
“None” means no device-specific bits requested, not necessarily that none
exist. Names omit the device prefix.

| ID | Device | Requested device features | Representative verification cases |
|---:|---|---|---|
| 1 | Network | CSUM, GUEST_CSUM, MTU, MAC, GUEST_TSO4/6, HOST_TSO4/6, MRG_RXBUF, STATUS, CTRL_VQ, CTRL_RX, MQ, VQ_NOTF_COAL, NOTF_COAL, HASH_REPORT, RSS | `net`, `net-user`, `net-mq`, `net-rss`, `net-rss10` |
| 2 | Block | SIZE_MAX, SEG_MAX, GEOMETRY, RO, BLK_SIZE, FLUSH, TOPOLOGY, CONFIG_WCE, MQ, DISCARD, WRITE_ZEROES, LIFETIME, SECURE_ERASE, ZONED | `storage`, `storage-mq`, `storage-zoned` |
| 3 | Console | SIZE, MULTIPORT, EMERG_WRITE | `devices`, `cons-emerg` |
| 4 | Entropy | None | `base`, `packed`, `hotplug` |
| 5 | Balloon | STATS_VQ, DEFLATE_ON_OOM, FREE_PAGE_HINT, REPORTING (bit 5) | `balloon`, `balloon-off`, `devices` |
| 8 | SCSI | INOUT, HOTPLUG | `scsi` |
| 9 | 9P | MOUNT_TAG | `p9`, `hotplug` |
| 16 | GPU | VIRGL, EDID, RESOURCE_BLOB, CONTEXT_INIT | `gpu`, `gpu-resize`, `gpu-hostmem`, `gpu-gl`, `gpu-venus`, `gpu-wayland` |
| 17 | RTC | ALARM | `devices`, `rtc` |
| 18 | Input | None | `vinput`, `vinput-vhost`, `uart-input` |
| 19 | Vsock | STREAM, SEQPACKET | `vsock` |
| 20 | Crypto | None; service and algorithm masks are configuration fields | `vcrypto`, `vcrypto-aead` |
| 23 | IOMMU | INPUT_RANGE, DOMAIN_RANGE, MAP_UNMAP (required), PROBE, MMIO, BYPASS_CONFIG | `devices`, `viommu`, `viommu-rm` |
| 24 | Memory | ACPI_PXM, UNPLUGGED_INACCESSIBLE | `memio` |
| 25 | Sound | CTLS | `snd`, `audio`, `devices`, `snd-ctls` |
| 26 | Filesystem sharing | NOTIFICATION | `fs`, `fs-dax` |
| 27 | Persistent memory | None | `pmem`, `store-pmem` |
| 32 | SCMI | P2A_CHANNELS | `scmi` |
| 33 | Nitro Secure Module | None | `devices` |
| 34 | I2C | ZERO_LENGTH_REQUEST (required) | `i2c` |
| 41 | GPIO | IRQ | `gpio` |
| 45 | SPI | None | `spi` |

## Reading the evidence

Run named cases from the repository root, for example
`tools/verify.sh storage storage-mq storage-zoned`. The scripts in
`tools/cases/` define the devices, host helpers and checks. By default a
boot selects tests whose `test.cases` names that boot. `suite=full` cases
such as `base` also select generic tests, which can skip when a required
device is absent. A named case is a test configuration, not a recorded
pass. A host prerequisite skip is not a pass either.

Every family has a case that submits requests through a device queue.
Some use QEMU's device models, others a host kernel service, `virtiofsd`
or an emulated device in `tools/vhost/`. The Python models share
`tools/vhost/vhost_user.py` and run behind a device-specific QEMU front end
or `vhost-user-test-device-pci` with the indicated virtio ID. These tests
exercise the guest transport and the model's behavior, not physical
peripherals or every optional feature. Generic layout, policy and synthetic
event tests are separate evidence.

## Shared transport

`guest/io/virtio.mlir` resets a function before enabling bus mastering,
requires `VERSION_1` and accepts `INDIRECT_DESC`, `EVENT_IDX`,
`ACCESS_PLATFORM`, `RING_PACKED` and `RING_RESET` when offered. The guest
checks `FEATURES_OK`, creates queues, then sets `DRIVER_OK`.
`guest/io/vring.mlir` implements split and packed rings. The generic
`test_virtio_feature_mask`, `test_virtio_split_ring` and
`test_virtio_packed_ring` check the mask and ring operations; `packed`
attaches a packed-ring entropy device.

### Queues and interrupts

MSI-X entry 0 handles configuration changes. With enough entries, queue
*i* uses entry *i* + 1; otherwise queues share entries 1 through the last
round-robin. A single entry serves both configuration and queues. Without
MSI-X there is no INTx fallback: callers poll for completions and receive
no configuration interrupt. For example, `viommu_faults` reaps fault
reports on QEMU's vectorless virtio-iommu.

The interrupt handler suppresses further interrupts on the queues it can
reap, reaps once and wakes the entry's poll task when available. This
threaded NAPI-style poller yields between windows. The budget starts at
20 µs, stays within 1–200 µs, grows after work on an otherwise idle CPU and
shrinks after an empty window or under competing load. Two empty windows
or 200 µs end a round; rearming includes a check for racing completions.
With KVM poll control, `guest/io/haltpoll.mlir` disables host halt polling
per CPU and discounts recent device polling from the guest's idle poll
window. See `test_virtio_poll_budget`, `test_virtio_poll_yield`,
`test_haltpoll_window` and `test_haltpoll_msr`.

Block, SCSI, crypto and virtio-fs use `guest/io/vqset.mlir` for request or
data queues. They use at most the smaller of the advertised queue count
and CPU count, selecting `cpu mod n` within the set. A queue created with
owner −1 starts on its creator's CPU and requests vector affinity to the
first submitting CPU after `DRIVER_OK`. Network packet steering is separate.

### Timeout, cancellation and reset

A synchronous wait accounts for KVM steal time when available. A timed-out
`vq_call` normally resets just its queue with `RING_RESET`: freeze and
collect requests, write `queue_reset`, wait for reset and enable to clear,
empty the ring, then restore its size, addresses and vector. Other queues
keep running. Without the feature, on `DEVICE_NEEDS_RESET`, or if queue
recovery fails, the transport resets the whole device.

The states `RUNNING`, `QRESET`, `RESETTING` and `FAILED` serialize resets.
Successful recovery delivers collected requests with `-ETIMEDOUT` after
leaving the reset state, so callbacks can resubmit or reset again. Failed
recovery disables bus mastering, masks MSI-X, releases interrupt resources
and rings, and detaches DMA before reporting `-EIO`. Existing device and
queue handles remain failed. `test_virtio_qreset_timeout` uses entropy;
`test_virtio_qreset_mq` in `storage-mq` resets queue 1 five times while
queues 0 and 2 write. `test_virtio_reset_nested` covers callback reentry.

`vq_cancel` detaches the consumer, not the posted chain. A late completion
or reset invokes the release function exactly once instead of the original
callback or waiter. `vq_call_dma` with a release function can thus return
`-ECANCELED` while a premapped buffer is still in use. A second outstanding
cancellation or `DEVICE_NEEDS_RESET` triggers recovery. Compare the
simulated queue in `test_virtio_cancel` with `test_virtio_cancel_rng` on
virtio-rng.

### DMA and device lifetime

`guest/io/dma.mlir` handles `ACCESS_PLATFORM` after `FEATURES_OK`. It uses
VT-d if a unit covers the requester, otherwise virtio-iommu if it manages
the endpoint, otherwise direct addresses. Without the bit the device uses
physical addresses; when global virtio-iommu bypass is off, a bypass
domain lets its MSI writes through. Translation is per IOMMU group:
functions of a multifunction device can share a domain without adequate
PCIe Access Control Services.

Rings are coherent allocations with space for indirect tables. Ordinary
chains map device-readable buffers before device-writable ones through
`dma_map_sg`; completion releases the mappings. Premapped chains retain
the caller's mappings. Translated domains use three paths:

1. Cache whole buddy allocations mapped from their start, and explicitly
   marked DMA pools such as the NIC's 2 MiB packet blocks. Idle mappings
   can be evicted and must be revoked before memory reuse.
2. Copy other buffers up to 2 KiB through a per-domain bounce pool when a
   slot is available.
3. Use transient IOVAs otherwise, invalidating synchronously on unmap.
   Scatter lists and unmap gathers can batch IOMMU operations.

`guest/io/vtd_*.mlir` supports 4 KiB, 2 MiB and 1 GiB leaves and interrupt
remapping where available. Lazy invalidation holds freed blocks until the
IOTLB flush; `iommu.strict=1` requests synchronous invalidation. `iommu`
and `iommu-fs` use Intel VT-d (the latter is first-stage-only scalable
mode, not a filesystem case). `viommu` uses virtio-iommu. All three use
`device_list --iommu` in `tools/lib.sh`, including two block disks.
`test_dma_isolation`, `test_dma_cache_revoke`, `test_dma_bounce`,
`test_dma_sg` and `test_dma_detach` cover domain and mapping behavior;
`iommu` and `viommu` also select parallel attach, cache and scatter-list
batch tests. `test_vtd_domains`, `test_vtd_superpage`, `test_vtd_dma_irq`
and `test_vtd_fault` exercise VT-d. `iommu-tcp` puts the bulk TCP path
behind VT-d in strict mode.

`guest/io/device.mlir` probes IOMMUs before other devices. Single-instance
drivers probe in PCI order within each type. Block and input can probe
functions concurrently but publish them in PCI order. These two keep
closed entries in their tables; single-instance drivers have remove hooks
that unpublish the device and drain users before releasing driver state.
A `test_reprobe_*` or rebind test exercises this lifecycle on an attached
device, not physical slot removal.

`guest/io/pciehp.mlir` handles native slot interrupts via MSI or MSI-X.
A worker powers on the slot, waits for the link, assigns BARs and uses the
normal probe path. An attention-button request allows a five-second abort
interval before removal. In `hotplug`, `tools/hotplug_ctl.py` adds,
removes and re-adds entropy, block, network, console, SCSI, sound, 9P and
RTC devices behind VT-d. `test_pciehp_hot_add` exercises both bindings,
including DHCP, ICMP and UDP after NIC attachment. Detach drops the lease
and link-learned state, not static configuration. In `unplug`,
`test_unplug_reset_detach` ejects a translated disk with I/O outstanding
and checks failed reset and domain teardown.

## Network (1)

`guest/net/netdrv.mlir` creates up to `min(max_virtqueue_pairs, CPUs,
MAX_CPUS)` pairs with MQ or RSS, otherwise one. `MAX_CPUS` is 64 in
`guest/layout/limits.mlir`. Pair *k* has RX queue 2*k* and TX queue
2*k* + 1. RX uses the Microsoft Toeplitz key and a Maglev indirection
table with RSS, or `VQ_PAIRS_SET` for automatic steering. TX follows the
flow's owner, not the submitting CPU: an explicit pair hint, the RSS entry
for the reverse flow, or a Maglev lookup by flow hash. `CTRL_RX` allows
multicast MAC filtering and promiscuous-mode control.

- **Receive:** completion callbacks wake per-pair tasks. Recycled 2 KiB
  buffers reserve 176 bytes for metadata and 80 for headroom. With guest
  TSO, frames up to 65,550 bytes arrive as linked `MRG_RXBUF` fragments
  or in large buffers when merging is unavailable. The driver retains
  reported hashes and checksum status.
- **Transmit:** `guest/net/txsched.mlir` combines weighted deficit
  round-robin (DRR), per-class FQ-CoDel, token buckets and departure-time
  pacing. Negotiated offloads allow `NEEDS_CSUM` and TCPv4/v6 segmentation;
  `guest/net/tcp_out.mlir` retains per-segment accounting. Completion
  reclaims buffers and resumes dispatch.
- **Notification coalescing:** `guest/net/netcoal.mlir` starts TX at
  8 µs / 64 packets. Following Linux `net_dim`, RX compares bytes, frames
  and interrupts per millisecond over 64-interrupt windows, selecting
  1/8/64/128/256 µs profiles with a 64-packet threshold. `VQ_NOTF_COAL`
  permits per-queue `VQ_SET` and `VQ_GET`; with only `NOTF_COAL`, queue 0
  controls global `RX_SET` and the driver reports its last setting.
  `net coal` exposes the settings.

The cases distinguish the host data paths:

- `net` and `overlap` use a socket netdev with `rss=on` and
  `tools/slirp_responder.py` for DHCP, ARP, ICMP, DNS, SNTP and UDP echo.
  `net-user` offers MQ with just one pair. Its DNS, DNS-over-TLS and SNTP
  peers run locally in `tools/netpeer.py`; UDP echo uses host forwarding.
  `net-rps` tests software handoff on one pair, `mcast` the receive filter.
- `net-tap` uses TAP and kernel vhost-net in a private namespace. The
  exchange includes 1 GiB to Linux and 64 MiB back. The case can skip if
  `/dev/net/tun`, `/dev/vhost-net` or namespace permissions are unavailable.
- `net-mq` uses QEMU's virtio-net front end and `tools/vhost/net_backend.py`
  for four pairs, automatic steering, merged RX and checksum/TSO offloads.
  That configuration does not expose RSS or hash reports. In `net-rss`
  and `net-rss10` the same model owns the entire device, including the
  control queue, with four and ten pairs respectively, RSS, hash reports,
  notification coalescing and no merged RX.
- `test_netdrv_mq_steering` checks reflected packets against the reported
  TX pair and the expected steering. `test_netdrv_offload_tcp` exchanges
  and checks 8 MiB each way. On the RSS models `test_netcoal_device` reads
  back every pair's 1 s / 64-packet setting and requires at most two RX
  interrupts for a 64-frame burst. The unmoderated count is diagnostic,
  not a required improvement ratio.

## Block (2)

`guest/io/blk.mlir` supports up to eight disks. It reports geometry and
uses topology and alignment for splitting and read-ahead. With CONFIG_WCE
it can read and change the writeback field, flushing before leaving
writeback mode. Otherwise FLUSH negotiation determines the cache mode.
A writethrough flush completes locally; there is no per-request FUA bit.

`guest/io/blkfair.mlir` schedules reads, synchronous writes/flushes, bulk
I/O and read-ahead by DRR. `guest/io/blkqueue.mlir` tracks depth and age.
Each queue preallocates one command slot per ring entry, with up to
`min(seg_max, 32)` data segments. Dispatch splits requests at segment,
size and operation limits and back-merges adjacent compatible requests.
Only busy queues delay mergeable asynchronous requests, up to 50 µs, the
next completion, 32 queued requests or an earlier forced dispatch.
`guest/io/readahead.mlir` detects sequential streams. Four stream slots
per disk use windows of `max(128 KiB, 2 × opt_io)` capped at 1 MiB.
Read-ahead uses at most a quarter of queue depth. The block watchdog
resets the device on a command timeout (default 10 s).

- `storage` uses a single queue on an IOThread for `r0test`, with CHS
  geometry, 4 KiB physical blocks, 8 KiB minimum and 64 KiB optimal I/O.
  `test_blk_topology` and `test_blk_cache` check alignment and cache mode.
  `storage-mq` distributes four queues over two IOThreads; `test_blk_mq`
  submits 1,000 requests from tasks across CPUs. Both cases cover I/O,
  splitting, zeroes, discard, flush, merge, pool pressure (600 reads),
  read-ahead with concurrent readers and writers, timeout and `blk` shell
  operations.
- `storage-zoned` uses `tools/vhost/blk_backend.py`, a host-managed disk
  that processes batches last-first. `test_blkz_limits`, `test_blkz_split`,
  `test_blkz_scan_split`, `test_blkz_secure_erase`, `test_blkz_zone_ops`,
  `test_blkz_order` and `test_blkz_shell` cover zone reports, open, close,
  finish, reset, reset-all, append, status mapping, `GET_LIFETIME` and
  aligned secure erase. The host log checks split points and ordering of
  16 concurrent writes to one zone. Ordinary writes cannot cross zones;
  writes and individual management operations serialize per sequential
  zone. Append fits one command and returns the device-selected sector.
  Reset-all is not ordered against outstanding writes. Host-aware disks
  use the regular disk interface.

## Console (3)

`guest/io/cons.mlir` creates queues for up to eight ports before
`DRIVER_OK`. Without MULTIPORT only port 0 is open. With it, `DEVICE_READY`
starts discovery; `DEVICE_ADD` elicits `PORT_READY`, and `CONSOLE_PORT`,
`PORT_NAME` and `PORT_OPEN` identify consoles, names and host state. The
QEMU serial configuration exercises MULTIPORT and EMERG_WRITE, not SIZE:
the column/row and RESIZE paths are implemented but not covered here.

`devices` compares the host console file and echoed socket data from
`test_cons_console_port` and `test_cons_data_port`. `cons_emerg_write`
writes each byte to the 32-bit `emerg_wr` field at offset 8 without
allocation, locks or queues. `guest/io/serial.mlir` uses it in
`serial_panic_write`. `cons-emerg` checks a marker from
`test_cons_emerg_write` and the panic report from a separate
`cons-emerg-panic` boot running `test_cons_emerg_panic`.

## Entropy (4)

`guest/io/rng.mlir` supplies entropy to `guest/crypto/rng.mlir`. Eight
readers can claim separate 512-byte slots in one premapped 4 KiB buffer.
After a one-second timeout the reader can give up, but only completion or
recovery releases the slot. `base` exercises `test_rng_dev_read` and
`test_virtio_cancel_rng`; `hotplug` removes and rebinds the device.

## Balloon (5)

`guest/virtio/balloon.mlir` does not request MUST_TELL_HOST or PAGE_POISON.
It neither poisons deflated pages nor initializes free pages for reporting.
A configuration interrupt wakes the worker to follow `num_pages`; `actual`
tracks held pages. Inflate/deflate requests carry up to 256 page frame
numbers each. Inflation pauses under memory pressure; DEFLATE_ON_OOM
allows a shrinker to return up to 1,024 pages. The statistics queue reports
MEMFREE, MEMTOT and AVAIL, including reclaimable cache in AVAIL.

`guest/mm/phys.mlir` isolates free blocks of order 9 or higher. Reporting
batches up to 32 blocks after a two-second delay and marks returned blocks
reported. Hinting responds to a migration command ID, stops on STOP or
exhaustion of blocks or queue space, and holds blocks until DONE.

`devices` exercises statistics. `balloon` enables pressure deflation,
reporting and hinting with an IOThread. `tools/balloon_ctl.py` changes the
target over QMP, migrates to a file and resumes the VM. Guest checks include
`test_balloon_bind_cycle`, `test_balloon_host`, `test_balloon_free_pages`
and `test_cmd_mem_balloon`. In `balloon-off`, `balloon=off` leaves the
device bound and statistics active but starts no worker, shrinker or
reporter. `test_balloon_off` checks that a 768 MiB target leaves the 1 GiB
guest's balloon empty.

## SCSI (8)

`guest/virtio/scsi.mlir` requests INOUT and HOTPLUG, not CHANGE or T10_PI.
It uses a control queue, an event queue with eight buffers reposted even
after reset, and request queues. Probe attempts to enable the write cache
on target 0, LUN 0 with MODE SENSE/SELECT(10). The block API uses
READ/WRITE(16), READ CAPACITY(16) and SYNCHRONIZE CACHE(10).

`scsi` attaches four request queues, a disk on LUN 0 and a `null-co` disk
with four-second latency on LUN 1. `test_scsi_raw_commands`,
`test_scsi_block`, `test_scsi_mq`, `test_scsi_event_reset` and
`test_cmd_scsi` cover command, queue and shell paths. `test_scsi_tmf`
checks the device's responses to ABORT TASK, ABORT TASK SET, CLEAR ACA,
CLEAR TASK SET, I_T NEXUS RESET, LOGICAL UNIT RESET, QUERY TASK, QUERY TASK
SET and AN_QUERY/AN_SUBSCRIBE. A checked refusal is not a successful TMF.

Fixed and descriptor sense (SPC-5 §4.4) inform retries for unit attention,
aborted commands and becoming-ready devices; BUSY and TASK SET FULL can
also retry. `test_scsi_sense` checks policy and `test_scsi_sense_device`
checks device-supplied ILLEGAL REQUEST sense. After a two-second timeout,
recovery escalates from QUERY TASK through ABORT TASK, logical unit reset,
I_T nexus reset and device reset. `test_scsi_eh` recovers a slow READ by
abort and separately drives the ladder to nexus reset on an absent LUN.

## 9P (9)

`guest/virtio/p9.mlir` is a read-only 9P2000.L client. It reads the mount
tag when offered, proposes a 512 KiB `msize` with Tversion, adopts the
server's response and attaches the export root with Tattach. It supports
Twalk, Tlopen, Tgetattr, Tread and Tclunk, returning `-errno` for Rlerror.
Independent requests use distinct tags on one queue. Reads split to fit
`msize` including the 11-byte Rread header; data lands in caller buffers.

`p9` exports tag `r0`. `test_p9_read_host_file`, `test_p9_read_big` and
`test_p9_shell` exercise a 20,000-byte file and a 16 MiB + 1,234-byte
file. `hotplug` checks a fresh attachment after removal.

## GPU (16)

`guest/virtio/gpu.mlir` uses a control queue for display information,
optional EDID, 2D resource creation, scatter backing attachment, scanout,
transfer, flush, detach and unref. It checks response types and fence echoes
and maps device errors to errno. UPDATE_CURSOR and MOVE_CURSOR use a
separate queue. VIRGL enables capset discovery. Context creation, resource
attachment, 3D submissions, context-ring fences and blob creation, mapping,
unmapping and scanout depend on the negotiated features and available
capsets. RESOURCE_UUID is not requested.

- `gpu` checks the 640 × 480 `test_gpu_scanout` pattern with
  `tools/screendump_check.py`, `test_gpu_cursor`, `test_cmd_gpu` and the CPU
  renderer fallback on a 2D device. `gpu-hostmem` checks write-combining
  mappings for a 64 MiB host-visible region (`test_gpu_hostmem_wc`).
- `gpu-resize` sends RFB SetDesktopSize through `tools/vnc_resize.py`.
  The configuration callback acknowledges `VIRTIO_GPU_EVENT_DISPLAY` and
  wakes the display task to refresh modes and notify the compositor.
  `test_render_resize` and the VNC peer check the transition to 800 × 600;
  `test_reprobe_gpu` exercises teardown and rebinding.
- `gpu-gl` and `gpu-venus` use `virtio-gpu-gl-pci`, a host render node and
  256 MiB of host-visible memory. They compare virgl and Venus rendering
  against CPU output. `gpu-wayland` instead uses rutabaga's cross-domain
  capset, `guest/render/crossdomain.mlir` and `guest/render/wayland.mlir`.
  The CPU renders; `tools/wayland_peer.py` checks buffer ownership and
  committed scene and view frames, not a 2D scanout.

## RTC (17)

`guest/virtio/rtcio.mlir` uses CFG, CLOCK_CAP and READ. The first UTC-family
clock supplies wall time. Probe steps to the initial sample; a task samples
every 60 seconds thereafter and slews by at most 500 ppm (one nanosecond
per 2,000 elapsed). CROSS_CAP and READ_CROSS are not used. A short success
response is `-EIO`, not a zero clock: CFG, CLOCK_CAP and READ need 16 bytes,
READ_ALARM 24. `test_rtcio_resp` checks lengths; `test_rtcio_slew` checks
bounded, non-decreasing correction.

`test_rtcio_device` distinguishes QEMU's `virtio-rtc-pci` in `devices`
(no ALARM, alarm API returns `-EOPNOTSUPP`) from `vhost-user-rtc-pci` in
`rtc`. `tools/vhost/rtc_backend.py` offers ALARM and a UTC clock backed by
host `CLOCK_REALTIME`. The driver disables retained alarms on capable
clocks before posting four alarm buffers. SET_ALARM, SET_ALARM_ENABLED and
READ_ALARM control the alarm; NOTIF_ALARM invokes the registered callback
once from completion context. `test_rtc_alarm` checks a 200 ms deadline
within 5 ms at the callback, an already-due alarm and disable. The host
separately checks the first expiration's lateness and all three notifications,
including `test_cmd_rtc`'s alarm. `test_reprobe_rtc` covers removal.

## Input (18)

`guest/virtio/vinputio.mlir` supports up to four devices. It reads ID_NAME,
ID_SERIAL, ID_DEVIDS, PROP_BITS, EV_BITS for keys, relative and absolute
axes and LEDs, and ABS_INFO for X/Y. The event queue holds up to 64 buffers;
the status queue carries EV_LED and EV_SYN. `guest/io/uidev.mlir` applies
frames at SYN_REPORT and discards a dropped frame and releases held keys
on SYN_DROPPED. A sequence lock protects the pointer snapshot (axes, wheel
totals, buttons and frame count).

`vinput` drives keyboard, tablet and mouse with `tools/qmp_input.py` and
checks composition, repeat, focus, state, cursor commands and `input`
shell output. `vinput-vhost` disables the PS/2 mouse for
`test_vinputio_relptr` with `tools/qmp_rel.py`; `test_vinputio_vhost` uses
`tools/vhost/input_backend.py` for configuration reads, scripted frames
including SYN_DROPPED and logged LED reports. `uart-input` uses
`tools/input_feed.py` and `test_input_merge` to check the shared serial and
keyboard character queue in `guest/io/input.mlir`.

## Vsock (19)

`guest/io/vsock.mlir` requests both socket types. A device offering neither
bit is stream-only; stream operation alone is not evidence that STREAM was
negotiated. `vsock` sets `seqpacket=on` on `vhost-vsock-pci` and needs host
vhost-vsock support for SEQPACKET. The driver supports connection setup,
shutdown, reset, RW and credit requests/updates. It resets unknown or
wrong-type connections rather than replying to a reset with another reset.
The event queue handles TRANSPORT_RESET; this case does not induce it.

Per-connection `buf_alloc` and `fwd_cnt` limit outstanding bytes. A
SEQPACKET sender waits for whole-message credit, rejecting messages longer
than the peer's allocation with `-EMSGSIZE`. RW packets carry at most 4 KiB;
the last carries EOM and optionally EOR. The receive ring tracks up to
1,024 unread boundaries before resetting the connection. `vsock_recvmsg`
reports the full length, EOR and truncation, crediting discarded bytes.

With `tools/vsock_e2e.py`, `test_vsock_echo` checks a 1 MiB stream digest,
closed-port reset and host-initiated PING/PONG. `test_vsock_seqpacket`
checks seven messages from 1 to 30,000 bytes, including EOR and truncation.
`test_vsock_parallel` compares eight serial and eight concurrent connections;
`test_vsock_shell` and `test_vsock_rebind` cover shell and lifecycle paths.

## Crypto (20)

`guest/virtio/crypto.mlir` uses fixed-size, session-based requests, not
REVISION_1 or stateless modes. The device must report HW_READY. Service
bits, algorithm masks and key and size limits gate session creation. The
control queue at `max_dataqueues` creates and destroys device-wide sessions;
any active data queue can use them. The guest supports CIPHER, HASH, MAC,
AEAD and AKCIPHER operations, including sign and verify.

- `vcrypto` uses QEMU's built-in backend with one data queue. The case
  expects AES-CBC, no AEAD, an advertised SHA-1 HASH session refused by
  the device, no MAC algorithms and no AKCIPHER service. The last depends
  on the QEMU build's RSA support. `test_cmd_vcrypto_refused` and
  `test_vcrypto_rebind` cover the shell and rebinding.
- `vcrypto-aead` uses `tools/vhost/crypto_backend.py` with Python
  `cryptography` and four data queues. The model advertises AES-ECB/CBC/CTR,
  SHA-1/224/256/384/512 and HMAC, GCM, ChaCha20-Poly1305, RSA and ECDSA.
  `test_vcrypto_aes_cbc`, `test_vcrypto_aead`, `test_vcrypto_hash` and
  `test_vcrypto_mac` compare known answers and guest software (NIST
  SP 800-38A, FIPS 180-4, RFCs 8439, 4231 and 2202). `test_vcrypto_akcipher`
  checks RSA-2048 PKCS#1 v1.5 and ECDSA P-256 interoperability and rejection
  of invalid inputs. `test_vcrypto_mq` and `test_offload_device` cover queue
  use and offload selection. The host checks operations, refusals, use of
  multiple queues and cleanup of sessions.

## IOMMU (23)

`guest/virtio/iommu.mlir` provides ATTACH, DETACH, MAP, UNMAP and optional
PROBE on queue 0. Range features constrain IOVAs and domain IDs. MMIO
permits the MMIO map flag. With BYPASS_CONFIG, probe disables global
bypass. The DMA layer excludes reported reserved regions and maps the MSI
doorbell write-only unless PROBE identifies an MSI bypass region. Queue 1
receives fault reports.

`devices` attaches a virtio-iommu but does not request platform translation
on the other devices. `viommu` enables it. `test_viommu_dma`,
`test_viommu_requests` and `test_viommu_fault` select checks according to
the configuration. `viommu-rm` translates a single entropy device:
`test_viommu_rebind` checks `-EBUSY` while an endpoint is attached and
`test_viommu_fence` checks that forced closure fails dependent devices
before rebinding and reading entropy again.

## Memory (24)

`guest/virtio/mem.mlir` tracks plugged blocks in a bitmap. ACPI_PXM gives
the proximity domain. The driver maps blocks only after PLUG acknowledgment
and unmaps them after UNPLUG acknowledgment. It also issues STATE and
UNPLUG_ALL. `vmem_resize` groups contiguous blocks into requests toward
`requested_size`, onlining or offlining one block at a time and skipping
blocks it cannot empty when shrinking. BUSY is retried up to 16 attempts.

`memio` uses 128 blocks of 2 MiB. `tools/vmem_ctl.py` changes the target
through QMP. `test_vmem_plug_unplug`, `test_vmem_range`,
`test_vmem_hotplug_migrate` and `test_cmd_mem_vmem` cover data, range
operations, migration and shell control, including growth to 16 MiB and
shrinkage to 4 MiB. `test_vmem_rebind` checks refusal while plugged;
`test_vmem_readd` checks hot-add slot reuse. `test_vmem_fence` forces
closure: movable data migrates and a pinned page keeps its block reserved
until freed.

## Sound (25)

`guest/virtio/snd.mlir` caches PCM_INFO at probe, querying JACK_INFO and
CHMAP_INFO only for announced jacks and maps. PCM_SET_PARAMS, PREPARE,
START, STOP and RELEASE control streams. TX and RX carry periods with
status. `snd_play_free` supports paced writers; the driver tracks completed
periods, underruns and lateness and can reset a stalled playback device.
Eight posted event buffers receive jack, period, xrun and control events.
The generic `test_snd_events` uses synthetic events; it does not establish
that a QEMU model emits them.

- `snd` checks a 1 kHz sine and `audio` a 1 kHz + 440 Hz mix in captured
  WAV output with `tools/wav_check.py`. A WAV backend has no input;
  capture may time out and RELEASE returns queued periods. `devices` uses
  the null backend for capture. Tests include `test_snd_pcm_info`,
  `test_snd_playback`, `test_snd_capture`, `test_snd_play_depth`,
  `test_cmd_snd`, `test_audio_mix_play` and `test_audio_deadline_saturated`.
- The built-in sound model does not offer CTLS. `snd-ctls` uses
  `vhost-user-snd-pci,controls=on` with `tools/vhost/snd_backend.py` for
  two PCM streams and five controls. `test_snd_ctls` covers CTL_INFO,
  ENUM_ITEMS, READ/WRITE, TLV READ/WRITE/COMMAND, `snd ctl` and CTL_NOTIFY.
  An INFO notification invalidates cached metadata for the next query.
  The host checks re-query, refusal and notification logs and period I/O.

## Filesystem sharing (26)

`guest/virtio/fs.mlir` proposes FUSE 7.38 at INIT. It uses LOOKUP, GETATTR,
OPEN, READ, WRITE, RELEASE, OPENDIR, READDIR and RELEASEDIR. FORGET uses
high-priority queue 0 without a reply. Request queues start at 1, or at 2
when NOTIFICATION reserves queue 1. Reads and writes can have several
`max_write` chunks in flight. Attributes expire at `attr_valid` and are
dropped on local write. Dentries respect `entry_valid`; an idle node that
loses its dentry releases the accumulated lookup count with FORGET.

- `fs` uses external `virtiofsd` with shared RAM and one request queue,
  without notifications or a DAX window. `test_fs_mq` checks submissions
  from every CPU, not multiple active queues. `test_fs_parallel_rw` checks
  a 3 MiB transfer against serial reads and a host file check.
  `test_fs_import` exercises import to the native store.
- `fs-dax` uses `tools/vhost/fs_backend.py` with three queues total and a
  4 MiB write-back window (shared region 0, BAR 4). With FUSE_MAP_ALIGNMENT,
  SETUPMAPPING and REMOVEMAPPING manage two 2 MiB LRU slots pinned during
  copies. Whole pages below EOF use loads/stores; the tail and fallback
  path use READ/WRITE. `test_fs_dax` cycles the slots. `test_fs_notify`
  checks host append, unlink and replacement through INVAL_INODE,
  INVAL_ENTRY and DELETE. The model log checks mappings, eviction,
  avoidance of redundant I/O and notification delivery.
- Both cases select `test_fs_fuse_ops`, `test_fs_mq`, `test_fs_shell` and
  `test_reprobe_fs`. Removal drops mappings and session caches.

## Persistent memory (27)

`guest/virtio/pmem.mlir` maps a write-back DAX region. `pmem_get` returns
a bounds-checked pointer valid until `pmem_put`; removal waits for held
references. Writeback uses CLWB if available, with a parallel path for
large ranges when scheduling permits. SFENCE orders stores before FLUSH.
Only a completed device FLUSH establishes durability.

`pmem` uses a 2 MiB file-backed region. `test_pmem_region`,
`test_pmem_persist_par`, `test_pmem_remove_refs` and `test_reprobe_pmem`
exercise persistence and lifetime. `tools/pmem_verify.py` checks the file.
`store-pmem` uses the second MiB for store metadata and includes
`test_store_pmem` and `test_store_pmem_fence`.

## SCMI (32)

`guest/virtio/scmi.mlir` matches synchronous command replies by token.
Probe reads the Base protocol list; helpers reject unlisted protocols,
unlike raw `scmi_call`. With P2A_CHANNELS, eight posted buffers feed a
16-entry notification ring and wake `scmi_event_wait`. SHARED_MEMORY is
neither requested nor offered by `tools/vhost/scmi_backend.py`.

The model implements an Arm DEN0056E (SCMI 3.2) platform. The `scmi` case
covers these protocol subsets:

- Base 2.1 discovery, Power domain 3.1 state and notifications, Sensor 3.1
  descriptors, readings and trip points (`test_scmi_base`, `test_scmi_power`,
  `test_scmi_sensor`).
- Performance 4.0 levels and limits, Clock 3.0 rates, rounding and enable,
  Reset 3.1 autonomous and explicit reset, Voltage 2.1 levels and config,
  Power capping 2.0 caps, averaging intervals and measurements. The model
  couples caps, performance limits and `cpu_clk`; `test_scmi_perf`,
  `test_scmi_clock`, `test_scmi_reset`, `test_scmi_voltage` and
  `test_scmi_powercap` check commands and resulting behavior.
- `guest/virtio/scmi_ext.mlir` implements System power 2.1 and Pin control
  1.0. `test_scmi_system`, `test_scmi_sys_request`, `test_scmi_pinctrl` and
  `test_scmi_shell` cover power requests, extended pin names, paged
  associations and settings, transport-sized configuration writes,
  function selection and request/release (`IN_USE` maps to `-EBUSY`).

Host checks include discovery pages, notification contents and absence of
unexpected notifications, error statuses, no drops and sequential tokens
through wraparound. A separate production boot receives graceful reboot
and shutdown requests. The power task asks SCMI for forceful cold reset
or shutdown before falling back to ACPI. `test_reprobe_scmi` exercises
rebinding in the test image.

## Nitro Secure Module (33)

`guest/virtio/nsm.mlir` exchanges CBOR on a single request queue. It encodes
DescribeNSM, GetRandom, DescribePCR, LockPCR, LockPCRs, ExtendPCR and
Attestation. `base` checks encoding and parsing in `test_nsm_codec` and
`test_nsm_long_key`. In `devices`, `test_nsm_shell` and
`test_nsm_attest_extend` use QEMU's virtio-nsm: the latter checks the
COSE_Sign1 document shape (RFC 9052 §4.2), extends PCR 16 and reads back
the expected SHA-384 value. This is not attestation trust-chain validation.
`test_reprobe_nsm` checks rebinding.

## I2C (34)

`guest/virtio/i2c.mlir` requires ZERO_LENGTH_REQUEST. A bus mutex keeps
transfers from interleaving. Every message but the last has FAIL_NEXT;
even after failure the guest submits the rest so the device can fail them
without executing them. A data message uses three descriptors on the
four-entry `vhost-user-i2c-pci` ring, so requests go one at a time.

`i2c` uses `tools/vhost/i2c_backend.py` to emulate an AT24C02 EEPROM at
`0x50`. `test_i2c_at24` exercises address probes, NACK (`-EIO`), group
failure, page writes with acknowledge polling, rollover and random,
sequential and current-address reads. The host checks skips, NACKs at
`0x51`, 33 write cycles and the final EEPROM image. `test_i2c_shell` and
`test_reprobe_i2c` cover shell and lifecycle operations.

## GPIO (41)

`guest/virtio/gpio.mlir` reads line names and gets and sets direction and
value. IRQ adds trigger selection and a second queue. A VALID completion
masks the line; the callback immediately rearms edges, whereas the caller
must rearm levels after servicing the source. Disabling a trigger waits for
an outstanding buffer to return INVALID. Both queues can share one MSI-X
entry. A separate generic `test_gpio_debounce` checks software debouncing.

`gpio` uses `vhost-user-gpio-pci` and `tools/vhost/gpio_backend.py` to
model 32 lines, wiring outputs 0–7 to inputs 8–15. `test_gpio_device`
checks loopback, rising/falling/both edges, an edge latched while masked,
both level polarities, disable and device errors (`-EIO`). The host checks
VALID/INVALID returns and exactly eight pulses delivered on line 16.
`test_gpio_shell` and `test_reprobe_gpio` exercise control and rebinding.

## SPI (45)

`guest/virtio/spi.mlir` copies controller capabilities at probe.
`spi_head_check` checks modes, word sizes, frequency, delays and bus widths;
a zero delay maximum means unsupported. `spi_transfer` leaves validation
to the device, mapping PARAM_ERR to `-EINVAL` and TRANS_ERR to `-EIO`.

`spi` attaches `vhost-user-spi-pci` with `tools/vhost/spi_backend.py`.
`test_spi_device` exercises chip-select 0 loopback (8/16-bit words, LSB
first, full and half duplex) and LOOP mode. Chip-select 1 models a W25Q80DV
NOR flash: JEDEC identification, write enable/disable, sector erase, page
program and rollover, bitwise AND programming, status polling, ignored
instructions while busy and a read spanning two transfers with `cs_change`.
The host checks six refused heads, loopback bytes, instruction counts and
the flash image. `test_spi_shell` and `test_reprobe_spi` cover the shell
and rebinding.
