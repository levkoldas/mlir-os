# Desktop and shell

[Documentation](README.md) · [Start a guest](BUILD.md#fullscreen-desktop) · [Design system](DESIGN.md)

The graphical shell and serial console run the same commands. Each shell window has its own editing state, jobs and history. The window displays command lines, output and status as text blocks, not a VT terminal. The serial console remains active even at the greeter: the desktop lock is not a security boundary around the VM.

## At the keyboard

Press **Return** on a new installation, then **Super + Return** and **Super + M**. The window manager tiles the shell and Monitor. Open **Super + Space**, type `mon`, and press **Return** to select Monitor or **Escape** to cancel. The launcher searches applications, commands, recent lines and desktop actions.

| Hold Super and press | Action |
| --- | --- |
| Return / Space / M | New shell / launcher / Monitor |
| Arrows / Tab | Focus by direction / cycle focus |
| Shift + arrows / Ctrl + arrows | Move the window / adjust its size |
| 1–9 / Shift + 1–9 | Switch workspace / move the window there and follow it |
| T / F / V | Toggle split direction / fullscreen / floating |
| Left-drag / right-drag | Move / resize a floating window |
| D / L / Q | Toggle the dock / lock the desktop / close the focused window |

The [desktop screenshot](screenshots/desktop.png) uses an imported mountain-lake image. A fresh desktop generates *Still Water*, a ripple pattern. With a mounted store, `theme light`, `theme dark`, `motion reduce`, `motion full`, `tz utc` and `wallpaper default` save preferences across boots. `passwd` sets the greeter password; `passwd -d` removes it. `notify Build complete` posts a notification.

## First shell session

These are guest commands. Do not type the `r0>` prompt. Start with `help` for the registered synopses; `help | grep snapshot` narrows the output. An unknown command suggests a nearby spelling.

```text
info
ps
echo hello ring0 | wc
stats --history 5
cpu
mem pools
```

`wc` reports `1 2 12`: one line, two words and twelve bytes including the newline. The history fills at one sample per second. Use `cpu` to distinguish scheduler activity from time taken by the host. `trace on lat`, `trace lat` and `trace off` collect, inspect and stop latency tracing. `jobs -l` lists a shell's jobs and stages; `fg`, `bg` and `kill` take job references such as `%1`.

## Keep a version of an object

Attach a [store disk](BUILD.md#fullscreen-desktop). The store returns hexadecimal identifiers. Use the values **printed by your guest** for `<id>` and `<snapshot>` below, including the `0x` prefix; the angle brackets are not shell syntax.

```text
obj create hello
obj snapshot <id>
obj write <id> goodbye
obj read <id>
obj read <snapshot>
```

The live object now reads `goodbye`; the snapshot still reads `hello`. `obj ls` lists live objects, `obj stat` reports store statistics, and `obj snapshot rm <snapshot>` releases the snapshot. `obj clone`, `obj attr`, `obj find` and `obj get` operate on copies, attributes, attribute queries and JSON paths. `obj create --b64 AAEC/w==` stores four binary bytes.

For numeric data, run `obj col create i64 2 3 5 7`, then `obj col sum <id>` on its new ID. The sum is 17. Typed columns have their own encoding and scan paths; the [storage reference](SPEC.md#41-executing-over-stored-representations) explains when a scan can avoid expanding a whole column.

## Images, audio and video

`obj create --as image -` consumes pipeline input. For example, with QEMU user networking and an HTTP server on the host serving a PNG at `/lake.png` on port 8000, run `net http 10.0.2.2 /lake.png 8000 | obj create --as image -`. The file is supplied by the user. The guest can also import an object from a configured virtio-fs export with `fs import <path>`.

```text
media <id>
view <id>
resize <id> 1280 800
encode jpeg -q 90 <id>
wallpaper <id>
```

`media` inspects headers. `view` opens PNG, GIF, JPEG, BMP, QOI, WebP, PPM and TGA images. `resize` fits the image inside the requested dimensions and stores a new PNG; `encode` creates a separate object. In the [viewer](screenshots/viewer.png), **F** fits the image and **1** selects source pixels.

With virtio sound, `play <id>` plays WAV, AIFF or FLAC; `play --net <port>` receives RTP L16. `volume 50` sets output volume and `snd rec 5` records five seconds to the store when a capture stream is available. `video <id>` plays Motion JPEG in AVI, animated GIF, MPEG-1 or r0mv. `video remux <id>` writes a new r0mv object.

## Command directory

The [command registry](../guest/apps/commands.txt) is the input to both `help` and the compiler's generated command lookup. Device commands depend on the [attached hardware and negotiated features](VIRTIO_COVERAGE.md).

| Area | Commands |
| --- | --- |
| System and diagnostics | `help` `info` `time` `stats` `ps` `cpu` `trace` `rng` `mem` `poweroff` `reboot` |
| Pipelines and jobs | `echo` `grep` `head` `wc` `history` `jobs` `fg` `bg` `kill` `sleep` |
| Objects and files | `obj` `hash` `diff` `fs` `p9` |
| Networking | `net` `vsock` |
| Desktop | `notify` `theme` `wallpaper` `tz` `motion` `passwd` |
| Media | `media` `view` `resize` `encode` `play` `video` `volume` |
| Buses and drivers | `iommu` `rtc` `snd` `input` `gpu` `vcrypto` `scsi` `gpio` `i2c` `spi` `scmi` `nsm` `blk` `pci` `irq` `cons` |

`net` includes address and route inspection, DNS, SNTP, TCP, HTTP, HTTPS, HTTP/3, message transport and traffic controls. `net dns` can return `EACCES` for a name or parent in the [compiled blocklist](../guest/net/dns_blocklist.txt). This is a build-time snapshot, not a live subscription. See [local web services](BUILD.md#local-web-services) for clock and certificate setup.
