---
name: ring0
description: A keyboard-first tiling desktop drawn by ring0's own compositor.
colors:
  graphite-ground: "#141416"
  graphite-window: "#1e1e20"
  graphite-raised: "#2a2a2d"
  graphite-control: "#3a3a3d"
  graphite-control-hover: "#4a4a4d"
  graphite-control-pressed: "#353538"
  graphite-hairline: "#ffffff1a"
  graphite-vibrancy-tint: "#1e1e20b8"
  ink-primary: "#f5f5f7"
  ink-secondary: "#a1a1a6"
  ink-tertiary: "#6e6e73"
  system-blue: "#0a84ff"
  system-blue-selection: "#0a84ff40"
  system-blue-fill: "#0064e0"
  system-blue-fill-hover: "#1470e2"
  system-blue-fill-pressed: "#005cce"
  state-critical: "#ff453a"
  state-warning: "#ff9f0a"
  state-ok: "#32d74b"
  shadow-floating: "#00000080"
  shadow-overlay: "#00000099"
  shadow-popover: "#00000066"
  paper-ground: "#e8e8ed"
  paper-window: "#ffffff"
  paper-raised: "#f5f5f7"
  paper-control: "#e5e5ea"
  paper-control-hover: "#e7e7ec"
  paper-control-pressed: "#d3d3d7"
  paper-hairline: "#0000001a"
  paper-vibrancy-tint: "#f5f5f7b3"
  ink-primary-light: "#1d1d1f"
  ink-secondary-light: "#6e6e73"
  ink-tertiary-light: "#aeaeb2"
  system-blue-light: "#007aff"
  system-blue-selection-light: "#007aff40"
  state-critical-light: "#ff3b30"
  state-warning-light: "#ff9500"
  state-ok-light: "#28cd41"
  shadow-floating-light: "#00000040"
  shadow-overlay-light: "#0000004d"
  shadow-popover-light: "#00000033"
typography:
  display:
    fontFamily: "Geist Mono"
    fontSize: "64px"
    fontWeight: 400
    lineHeight: "72px"
  headline:
    fontFamily: "Geist"
    fontSize: "20px"
    fontWeight: 600
    lineHeight: "26px"
  title:
    fontFamily: "Geist"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: "20px"
  body:
    fontFamily: "Geist"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: "18px"
  caption:
    fontFamily: "Geist"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: "16px"
  label:
    fontFamily: "Geist"
    fontSize: "12px"
    fontWeight: 600
    lineHeight: "16px"
  mono:
    fontFamily: "Geist Mono"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: "18px"
rounded:
  xs: "4px"
  control: "6px"
  window: "12px"
  dock: "16px"
spacing:
  hairline: "1px"
  xxs: "2px"
  xs: "4px"
  window-gap: "6px"
  sm: "8px"
  screen-margin: "12px"
  md: "16px"
  lg: "24px"
  xl: "32px"
components:
  top-bar:
    backgroundColor: "{colors.graphite-vibrancy-tint}"
    textColor: "{colors.ink-primary}"
    height: "28px"
    padding: "0 12px"
  window-frame:
    backgroundColor: "{colors.graphite-window}"
    rounded: "{rounded.window}"
  dock:
    backgroundColor: "{colors.graphite-vibrancy-tint}"
    rounded: "{rounded.dock}"
    height: "64px"
    padding: "8px"
  dock-tile:
    backgroundColor: "{colors.graphite-raised}"
    rounded: "{rounded.window}"
    size: "48px"
  dock-tooltip:
    backgroundColor: "{colors.graphite-raised}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.caption}"
    rounded: "{rounded.control}"
    height: "24px"
    padding: "0 8px"
  launcher:
    backgroundColor: "{colors.graphite-vibrancy-tint}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.title}"
    rounded: "{rounded.window}"
    width: "640px"
    padding: "8px"
  launcher-row-selected:
    backgroundColor: "{colors.system-blue-selection}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.body}"
    rounded: "{rounded.control}"
    height: "36px"
  notification:
    backgroundColor: "{colors.graphite-vibrancy-tint}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.body}"
    rounded: "{rounded.window}"
    width: "360px"
    padding: "12px"
  osd:
    backgroundColor: "{colors.graphite-vibrancy-tint}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.headline}"
    rounded: "{rounded.window}"
    size: "200px"
  audio-meter:
    backgroundColor: "{colors.graphite-vibrancy-tint}"
    rounded: "{rounded.window}"
    width: "272px"
    height: "112px"
  lock-field:
    backgroundColor: "{colors.graphite-control}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.body}"
    rounded: "{rounded.control}"
    width: "360px"
    height: "36px"
  shell-window:
    backgroundColor: "{colors.graphite-window}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.mono}"
    padding: "16px"
  monitor-card:
    backgroundColor: "{colors.graphite-raised}"
    rounded: "{rounded.control}"
    padding: "8px"
---

# Design System: ring0

## Overview

**Creative North Star: "Still Water"**

The desktop should be still enough that a change is easy to spot. When focus moves, the border changes colour without moving the text inside it. When a network rate changes, the next readout stays put. When nothing visible changes, the compositor presents no frame. The clock, a running job or a live graph can still change the screen without user input.

Hyprland supplies the structure: keyboard shortcuts, dwindle tiling, gaps and a clear focus border. The graphite and paper surfaces, blue accent and frosted overlays take their cues from macOS. The shell, images and graphs get most of the space. A single bar holds the focused title instead of repeating a title bar on each window.

**Key Characteristics:**

- Flat tiles, shadowed floating windows and overlays that sample the wallpaper.
- Fixed type sizes and stable columns for changing data.
- Short transitions that move existing pixels rather than laying out every intermediate size.

The frontmatter records the desktop tokens. Keep them aligned with `guest/layout/theme.mlir` and `guest/render/theme.mlir`. Component examples use the default dark scheme; for frosted surfaces the background colour is the **tint**, not the finished material. See the [product brief](PRODUCT.md) for operating constraints and the [desktop capture](screenshots/desktop.png) for the system in use.

## Colors

The theme has 22 roles per scheme. Dark uses `graphite-*`; light uses `paper-*` with the corresponding light ink, accent, state and shadow roles. The three blue **fill** values are shared. Tokens use sRGB `#RRGGBB` or `#RRGGBBAA` with straight alpha. The renderer's tables hold premultiplied `0xAARRGGBB`; `guest/render/canvas.mlir` blends in linear light.

### Primary

**The One Accent Rule.** System Blue marks focus, the caret, selection and the primary reading in a chart or level bar. Use the translucent selection role behind text and the active workspace number. Keep the text legible over it. The darker System Blue Fill is a separate role for solid controls with light lettering; the accent itself is too bright for small light text.

### Neutral

- **Ground** sits behind the wallpaper and supplies its base tone. **Window** backs the shell, Monitor and the image viewer. **Raised** separates monitor cards, dock tiles and tooltips from their surroundings.
- **Control** is the inactive border, password field and volume track. The theme provides explicit hover and pressed colours for Control and Blue Fill. Use those values rather than blending on every interaction.
- **Ink Primary** carries content, **Secondary** labels and metadata, and **Tertiary** lower-priority information such as unoccupied workspace numbers and the empty search hint. **Hairline** is translucent white in dark mode and translucent black in light mode.

### State

**The State Is Rare Rule.** Use colour for a condition the user can identify, not as a permanent health badge. Pair failures with text or a distinct mark. A failed shell command, for example, adds a red dot and an exit status; a successful command adds neither. The audio meter uses green, amber and red for a live level, not a system-wide status.

## Typography

The interface uses Geist Regular and SemiBold; the shell, clocks and data use Geist Mono Regular. The sizes below are logical pixels, given as size/line height.

| Role | Face | Size | Use |
| --- | --- | --- | --- |
| Display | Mono 400 | 64/72 | Greeter clock |
| Headline | Sans 600 | 20/26 | Notification title, volume overlay value |
| Title | Sans 600 | 15/20 | Focused title, launcher query, Monitor heading, greeter date |
| Body | Sans 400 | 13/18 | Notification body, result label, password dots |
| Caption | Sans 400 | 12/16 | Result detail, timestamps, hints, dock tooltip |
| Label | Sans 600 | 12/16 | Workspace numbers and monitor card names |
| Mono | Mono 400 | 12/18 | Shell, status values, graph labels, command synopses |

**The Fixed Advance Rule.** Give frequently changing numbers a fixed-width face and reserve room for the widest value. Right-align related readings. The bar can then edit a value without shifting its neighbours. The transient volume overlay uses a centred Headline rather than a column of figures.

**The 12 px Floor Rule.** Keep desktop text at least 12 px at 1×. Wrap or shorten copy instead of reducing the type size. Aim for at most 72 characters per line of prose; windows wrap to their available width.

The faces are unhinted, static subsets. `guest/render/font.mlir` searches the chosen Geist face, then Noto Sans, Hebrew, Arabic UI, Coptic, Math and CJK SC for a font that covers the cluster. The subsets do not cover every script or every Han character. `tools/font_subset.sh` defines coverage; `build/build.sh` embeds the fonts from `guest/render/fonts/`.

## Layout

Measurements are logical pixels unless marked physical. The compositor chooses an integer scale of 1–4 from the display information or `display.scale=N` at boot (`guest/render/displayscale.mlir`). Scale text and geometry together. Hairlines and the Monitor focus ring stay one physical pixel wide.

- **Tiling.** Each of nine workspaces has a binary split tree. A new tile splits its target equally, side by side if the box is at least as wide as it is tall, top to bottom otherwise. A manual split toggle pins that direction. See `guest/desktop/dwindle.mlir`.
- **Work area.** The full-width 28 px bar occupies the top edge. Leave 12 px around the tiled area and 6 px between neighbours. Floating windows sit above tiles. A fullscreen window covers the bar and loses its border and rounding. The dock reserves no space.
- **Spacing.** Start with a 4 px rhythm. Use 2 px for fine marks, 8 px between related items, 12–16 px for insets and 24–32 px for larger separations. Keep the 6 px tile gap distinct from control spacing.

## Elevation & Depth

**The Flat Tiles Rule.** Adjacent tiles need only a gap and a border. Shadows indicate overlap. The bar and the full-screen greeter have frost without a shadow.

**The Blur Once Rule.** Frost comes from the wallpaper, never from the windows behind a panel. `guest/render/frost.mlir` averages 4 × 4 blocks, extends the edges, applies three radius-10 box passes at quarter resolution, then upsamples and tints the result. Without a wallpaper it tints Ground. The compositor caches this opaque image until the wallpaper, display size or scheme changes. Each panel clips the image at its screen position and adds a one-physical-pixel Hairline along the top.

The default *Still Water* wallpaper is a static field of ripples and reflected light, generated for the current size and scheme in `guest/desktop/wallpaper.mlir`. A user image instead scales to cover the display. The mountain lake in the [launcher capture](screenshots/launcher.png) is a user image.

### Shadow Vocabulary

| Role | Surface | Offset at 1× | Box radius at 1× | Approximate σ at 1× |
| --- | --- | --- | --- | --- |
| Floating | Floating window | 0, 8 px | 3 | 24 px |
| Overlay | Launcher, notifications, dock, volume overlay, audio meter | 0, 12 px | 3 | 24 px |
| Popover | Dock tooltip | 0, 4 px | 1 | 10 px |

`guest/render/layer.mlir` scales the offset and chooses the radius from 1 to 10 that best matches the scaled variance. The quarter-resolution pass in `guest/render/frame.mlir` gives σ ≈ 4√(3r(r + 1)) physical pixels. Unlike the cached wallpaper blur, shadows can require work when their bounds intersect a damaged region.

## Shapes

- **16 px:** dock exterior. **12 px:** windows, dock tiles, launcher, notifications, volume overlay and meter.
- **6 px:** password field, launcher selection, Monitor cards and tooltip. **4 px:** active workspace mark and volume bar. Keep the top bar square and flush with the edge.
- Use the Lucide stroke icons in `guest/desktop/icon.mlir`: a 24-unit grid with round caps and joins. `tools/icons.py` generates their SVG path data. Licences are in `guest/desktop/LICENSE-Lucide`.

**The Constant Border Rule.** Draw the 2 px window border inside the rounded clip. Focus changes its colour from Control to System Blue, never its width or radius. The compositor can recolour the strips and corner pieces without asking the application to lay out its content again.

## Components

### Top bar

The nine workspace numbers are clickable. The current one uses the accent over the selection mark; occupied and empty workspaces use Secondary and Tertiary respectively. Centre the focused title, allowing 16 px clearance from each side group. Shift it into the available span if necessary. Ellipsize to the smaller of that span and 40% of the bar width; omit the title if fewer than three code points would precede the ellipsis.

The right side shows CPU, network rates, mounted store usage, volume and local time when available. The bar uses 16 px icons and Mono values. CPU turns amber after five consecutive samples at or above 90%; store usage turns amber at 90% and red at 98%. A lost link gets a red disconnected icon, distinct from one that has never been up. The bar has a bottom hairline as well as the frost highlight. See `guest/desktop/bar.mlir` and `guest/layout/bar.mlir`.

### Dock

The dock sits 12 px above the bottom edge. Auto-hide is on by default: moving to the bottom edge reveals it; **Super + D** toggles it. Each 48 px tile contains a 28 px icon. A 4 px dot marks a running app, blue for the focused one. Hover lifts the tile by 4 px and shows its name after 400 ms. A click focuses the app's last focused window or invokes its launch action. The viewer needs an open image to focus; open an image with `view <id>`.

### Launcher

**Super + Space** opens a 640 px panel centred horizontally, its top 22% down the display. A 2 px caret and the empty hint “Search” share the query row. A hairline separates it from up to nine 36 px results. Emphasise matched runs in SemiBold, put the description below and align the Mono synopsis at the right. An empty query shows up to five recent uses, including apps and actions.

Arrows, Tab or hover select a row. Return or a click runs it. For a command with required arguments, the launcher first inserts the command name for editing. A launch error replaces the row detail in Critical and leaves the panel open. Escape or a click outside closes it. See `guest/desktop/launcherui.mlir`.

### Notifications and audio

- **Notification.** Show up to four of the newest cards below the bar at the right, with 12 px margins and 8 px gaps. Each has a source icon, title, timestamp when available and wrapped body. Click to dismiss. Ordinary notices expire after five seconds by default; critical ones have a 4 px red leading strip and no automatic timeout. `guest/desktop/notify.mlir` groups related events; the visible stack is only part of its 16-entry store.
- **Volume OSD.** Centre the 200 px square horizontally, three quarters down the display. Show the level icon, percentage or “Muted”, and blue fill on a Control track. Hold for 1.5 seconds after the last change, then fade.
- **Audio meter.** During playback, `guest/render/meter.mlir` places a separate panel 16 px from the left and bottom edges. The spectrum is blue. The peak bar is green below −6 dBFS, amber from −6 dBFS and red from −1 dBFS. It hides when playback stops.

### Lock screen / greeter

The boot greeter and **Super + L** use the same full-display frost, minute clock, date, hint and 360 × 36 px field. Without a password the hint asks for Return. With one set, show one dot per code point up to 32, dim the dots during checking and clear the field on failure. A wrong password gets a text explanation and a brief shake. Without wall time the clock shows `--:--` and the date is empty.

### Shell window

**Super + Return** opens a native text surface. The `r0>` prompt sits in a gutter; each command, its output and any nonzero `exit N` form one block. A steady blue caret marks the focused editor. Tab completes, dragging selects, and **Ctrl + Shift + C** and **Ctrl + Shift + V** copy and paste. Keep long output readable by wrapping and laying out only visible lines (`guest/desktop/shellwin.mlir`).

### System monitor

**Super + M** opens or focuses Monitor. Its header pairs “System” with uptime. CPU, Memory, Network and Store show up to five minutes of one-second samples. Two columns need room for two 320 px cards and an 8 px gap inside the padding. As height shrinks, omit cards from the end to keep each main graph at least 64 px tall. Only the header remains if none fit.

Arrows and Tab move the focus ring. Graphs use 2 px stroked paths, translucent fill under the primary series, neutral comparisons and one-physical-pixel rules. A threshold crossing changes the primary series and adds an onset marker. The window subscribes to live samples only while visible. See `guest/desktop/monitor.mlir` and `guest/desktop/graph.mlir`.

### Image viewer

The [viewer](screenshots/viewer.png) opens floating. It centres the image and fits it without enlargement. **F** fits, **1** shows source pixels one to one, and arrows pan at actual size. The wheel switches between those two views about the pointer. The image is a separate content layer that moves with the frame (`guest/desktop/viewerwin.mlir`).

## Motion

Animate cached layer placement and opacity. `guest/render/anim.mlir` computes each sample from the starting tick, endpoints, duration, curve and current tick on the 60 Hz presentation grid. Retarget from the current position. Use ease-out-quint `cubic-bezier(0.22, 1, 0.36, 1)` except for the workspace slide, which uses ease-in-out-cubic `cubic-bezier(0.65, 0, 0.35, 1)`.

| Transition | Duration | Behaviour |
| --- | --- | --- |
| Window open / close | 180 / 150 ms | Fade in from 92% size; fade out to 96% |
| Tiling reflow | 200 ms | Move and scale existing surfaces; request the new content size when the motion ends |
| Workspace switch | 220 ms | Slide outgoing and incoming windows horizontally by one display width |
| Dock | 180 ms | Move up from below the display or back down |
| Launcher | 150 ms | Fade and scale between 96% and full size |
| Notification | 200 ms | Slide 24 px from the right while fading in; reverse on exit and reposition neighbours |
| Volume OSD | 120 ms | Fade in or out |

Drags and display changes place windows immediately. With `motion reduce`, the compositor applies target geometry immediately and interpolates opacity over 120 ms. A move with unchanged opacity does not acquire a fade.

## Do's and Don'ts

### Do:

- **Do** keep keyboard focus visible and use text or an icon alongside status colour.
- **Do** check both schemes, 1× and 2×, and narrow tiles. Hide lower-priority detail before shrinking type.
- **Do** edit only changed commands. The bar samples statistics once a second while unlocked but unchanged readings need no new frame.

### Don't:

- **Don't** add ambient motion, blinking carets, pulsing badges or seconds to the desktop clocks.
- **Don't** sample live windows for frost, shadow tiled windows or animate border widths, radii or blur.
- **Don't** use gradients for controls, borders or text. Let the wallpaper and the user's media supply the colour.
- **Don't** turn shell output into a terminal grid or interpret escape sequences as styling.
