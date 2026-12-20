# Product

<!-- impeccable:product-schema 1 -->

## Users

ring0 is for the owner of a single guest image. The same person runs shell pipelines, inspects objects and devices, watches system load, checks the network and plays media. They can keep a command and its output beside live graphs or open an image from the store without leaving the desktop.

## Product Purpose

The desktop makes the running machine visible and controllable from its own display. A user can find a command in the launcher, run it in a shell window, see its result and investigate a change in Monitor. The serial console remains available for boot messages, commands and automated verification.

The performance goal is to keep interaction responsive while other work runs. Judge a visual feature by the CPU time, memory traffic and extra frames it costs, including on a machine without accelerated rendering.

## Positioning

The desktop is part of the operating system. The x86-64 guest is authored in MLIR and boots as one PVH ELF image. The shell, compositor, drivers, storage and network stack execute at CPL 0 in one address space. Guest code is trusted. The lock screen controls desktop input; it does not isolate applications or lock the serial console.

The shell window lays out plain text as commands, output and exit status. It does not emulate a terminal. Each window has its own session, editor, jobs and history. The launcher draws its commands from the same registry as the shell, `guest/apps/commands.txt`, alongside registered applications and desktop actions.

## Operating Context

- **Platform.** ring0 draws its own interface under QEMU/KVM on Q35. The host can display the VM in a window or fullscreen, but a browser or host widget toolkit does not draw the desktop. `tools/run.sh` starts a serial session by default. A graphical session needs a working virtio-gpu compositor; attach a virtio keyboard and tablet for interaction. The boot argument `desktop=off` omits the desktop even with a display.
- **First use.** The greeter appears on graphical desktop startup. Press Return to unlock when no password is set. **Super + Return** opens a shell, **Super + Space** searches commands, apps and actions, and **Super + M** opens or focuses Monitor. **Super + L** returns to the lock screen.
- **Workspaces.** **Super + 1** through **Super + 9** switch workspaces. Add Shift to move the focused window there and follow it. **Super + arrows** moves focus, **Super + V** toggles floating, **Super + F** toggles fullscreen and **Super + Q** closes the focused window. Click to focus; Super with a left or right drag moves or resizes a floating window respectively.
- **Storage and devices.** A mounted default object store supports saved settings, user wallpapers and media objects. `theme`, `wallpaper`, `motion`, `tz` and `passwd` change desktop settings. A change must be stored before it takes effect. Without a store the desktop uses defaults and launcher recents last only for the boot. Audio output requires an audio device and host backend.

## Capabilities and Constraints

**Display.** `guest/render/compositor.mlir` normally presents to virtio-gpu scanout 0. For a cross-domain-only rutabaga device with no 2D display, it can open a host Wayland window instead. A scanout size change triggers a display rebuild and layout update. Scale is an integer from 1 to 4, chosen from display information unless overridden by `display.scale=N`. Design for a 1920 × 1080 display at 1× as well as smaller windows and 2× displays.

**Rendering.** The compositor combines up to 64 surface or image layers in a retained scene. A window may use more than one layer, and the desktop controls share that budget. With 3D support the compositor normally uses virgl; `render=venus` requests the Vulkan backend, with virgl as the alternative if setup fails. The CPU path handles 2D devices and can draw a frame when GPU rendering fails. It distributes tiles across CPUs and skips drawing hidden by opaque coverage. The 60 Hz presentation grid limits frame cadence; it is not a guarantee that every workload sustains 60 frames per second.

**Input.** The desktop hub owns one of the four low-level UI targets, not one per window. It routes key and text events to the focused window or to a client holding input, such as the launcher. The lock screen takes precedence. The seat has one pointer with buttons and wheel, and a US keymap with Super and AltGr dead keys. See `guest/io/ui.mlir`, `guest/io/uikeymap.mlir` and `guest/desktop/desktop.mlir`.

**Accessibility.** Keep common work keyboard-accessible. Support both light and dark schemes, visible keyboard focus, scaled text and reduced motion. The `motion reduce` setting places layers at their destination immediately and shortens opacity transitions. Use status text or distinct shapes to reinforce colour.

## Brand Commitments

Write **ring0** in lowercase. The visual references are Hyprland for window management and macOS for the finish of the interface. The [design system](DESIGN.md) describes how those choices fit the guest renderer.

## Evidence on Hand

- [Shell and Monitor](screenshots/desktop.png), [launcher](screenshots/launcher.png) and [image viewer](screenshots/viewer.png) show the desktop at 1920 × 1200. The mountain lake is an imported image, not the built-in wallpaper.
- `guest/desktop/` contains the window manager, applications, controls, icons and generated wallpaper. `guest/render/` contains the compositor, text and graphics engines, and audio meter. See the [system specification](SPEC.md), especially §§16–17, for their implementation.
- `tools/cases/desktop.sh` and `tools/desktop_input.py` drive keyboard and pointer interactions and compare held guest frames with host screendumps. The case freezes desktop time with `desktop.time=`. Separately, `guest/test/desktop/wallpaper_test.mlir` checks the generated wallpaper against fixed pixel digests in both schemes.

## Product Principles

1. **Show the machine's state.** Put relevant changes beside the work that caused them. Keep routine success quiet.
2. **Make the keyboard sufficient for common tasks.** Keep shortcuts, launcher results and shell commands consistent. Preserve pointer access to the same work where practical.
3. **Spend work on visible changes.** Aim for smooth interaction on both renderers. Reuse surfaces during transitions and keep redraws local.
4. **Stay still when nothing changes.** An unchanged scene needs no new frame. A clock tick, live reading or media frame is content; decorative animation is not.
5. **Make visual results reproducible.** Control time, data and animation state when comparing frames. Distinguish a host-to-guest pixel comparison from a fixed reference image.
