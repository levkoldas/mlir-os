// Design tokens of the desktop (docs/DESIGN.md, the normative source): colour
// roles (an index into render/theme.mlir's per-scheme tables), sizes in
// logical pixels (multiplied by the display's integer scale,
// compositor_scale), type sizes and line heights, motion durations and
// curves, shadow and material parameters.  Values here and in docs/DESIGN.md's
// frontmatter must agree; docs/DESIGN.md explains where each applies.
module {
  // Colour roles (theme_color(role) -> premultiplied sRGB 0xAARRGGBB of the
  // current scheme).
  layout.const @TH_GROUND = 0
  layout.const @TH_WINDOW = 1
  layout.const @TH_RAISED = 2
  layout.const @TH_CONTROL = 3
  layout.const @TH_HAIRLINE = 4
  layout.const @TH_VIBRANCY = 5
  layout.const @TH_INK1 = 6
  layout.const @TH_INK2 = 7
  layout.const @TH_INK3 = 8
  layout.const @TH_ACCENT = 9
  layout.const @TH_SELECTION = 10
  layout.const @TH_ACCENT_FILL = 11
  layout.const @TH_CRITICAL = 12
  layout.const @TH_WARNING = 13
  layout.const @TH_OK = 14
  layout.const @TH_SHADOW_FLOATING = 15
  layout.const @TH_SHADOW_OVERLAY = 16
  layout.const @TH_SHADOW_POPOVER = 17
  layout.const @TH_CONTROL_HOVER = 18
  layout.const @TH_CONTROL_PRESSED = 19
  layout.const @TH_FILL_HOVER = 20
  layout.const @TH_FILL_PRESSED = 21
  layout.const @TH_ROLES = 22

  // Schemes (theme_scheme / theme_set_scheme).
  layout.const @SCHEME_LIGHT = 0
  layout.const @SCHEME_DARK = 1
  // Listeners theme_listen keeps (scheme changes).
  layout.const @THEME_LISTENERS = 8

  // Spacing (4 px rhythm), gaps, chrome geometry.
  layout.const @TH_SP_XXS = 2
  layout.const @TH_SP_XS = 4
  layout.const @TH_SP_SM = 8
  layout.const @TH_SP_MD = 16
  layout.const @TH_SP_LG = 24
  layout.const @TH_SP_XL = 32
  layout.const @TH_GAP_IN = 6
  layout.const @TH_GAP_OUT = 12
  layout.const @TH_BORDER = 2
  layout.const @TH_BAR_H = 28
  layout.const @TH_BAR_PAD = 12
  layout.const @TH_DOCK_H = 64
  layout.const @TH_DOCK_ICON = 48
  layout.const @TH_DOCK_PAD = 8
  layout.const @TH_DOCK_LIFT = 4
  layout.const @TH_LAUNCHER_W = 640
  layout.const @TH_LAUNCHER_ROW = 36
  layout.const @TH_LAUNCHER_ROWS = 9
  // Launcher top at 22 % of the display height (per mille).
  layout.const @TH_LAUNCHER_TOP_PM = 220
  layout.const @TH_NOTIF_W = 360
  layout.const @TH_NOTIF_PAD = 12
  layout.const @TH_NOTIF_GAP = 8
  layout.const @TH_OSD = 200
  // OSD centre at 75 % of the display height (per mille).
  layout.const @TH_OSD_Y_PM = 750
  layout.const @TH_BUTTON_H = 24
  layout.const @TH_BUTTON_PAD = 12
  layout.const @TH_FOCUS_RING = 2

  // Corner radii.
  layout.const @TH_R_XS = 4
  layout.const @TH_R_CONTROL = 6
  layout.const @TH_R_WINDOW = 12
  layout.const @TH_R_DOCK = 16

  // Type: pixel sizes and line heights (logical px); faces are
  // FACE_SANS (Geist 400), FACE_SANS_SEMIBOLD (Geist 600) and FACE_MONO
  // (Geist Mono 400).
  layout.const @TH_PX_DISPLAY = 64
  layout.const @TH_LH_DISPLAY = 72
  layout.const @TH_PX_HEADLINE = 20
  layout.const @TH_LH_HEADLINE = 26
  layout.const @TH_PX_TITLE = 15
  layout.const @TH_LH_TITLE = 20
  layout.const @TH_PX_BODY = 13
  layout.const @TH_LH_BODY = 18
  layout.const @TH_PX_CAPTION = 12
  layout.const @TH_LH_CAPTION = 16
  layout.const @TH_PX_LABEL = 12
  layout.const @TH_LH_LABEL = 16
  layout.const @TH_PX_MONO = 12
  layout.const @TH_LH_MONO = 18
  // Prose measure (characters).
  layout.const @TH_MEASURE = 72

  // Motion: durations (ms) and curves (anim_curve ids).
  layout.const @CURVE_LINEAR = 0
  layout.const @CURVE_EASE_OUT_QUINT = 1
  layout.const @CURVE_EASE_IN_OUT_CUBIC = 2
  layout.const @TH_MS_WINDOW_OPEN = 180
  layout.const @TH_MS_WINDOW_CLOSE = 150
  layout.const @TH_MS_REFLOW = 200
  layout.const @TH_MS_WORKSPACE = 220
  layout.const @TH_MS_DOCK = 180
  layout.const @TH_MS_LAUNCHER = 150
  layout.const @TH_MS_NOTIFY = 200
  layout.const @TH_MS_MICRO = 120
  layout.const @TH_MS_OSD_HOLD = 1500
  layout.const @TH_MS_NOTIFY_TIMEOUT = 5000
  layout.const @TH_MS_TOOLTIP = 400
  // Window open / close and launcher scales (per mille).
  layout.const @TH_PM_OPEN_SCALE = 920
  layout.const @TH_PM_CLOSE_SCALE = 960
  layout.const @TH_PM_LAUNCHER_SCALE = 960
  layout.const @TH_NOTIFY_SLIDE = 24

  // Shadows (render/scene.mlir scene_add_shadow radius r: sigma =
  // 4 sqrt(3 r (r + 1)) px) and offsets; colours are the TH_SHADOW_* roles.
  layout.const @SHADOW_NONE = 0
  layout.const @SHADOW_FLOATING = 1
  layout.const @SHADOW_OVERLAY = 2
  layout.const @SHADOW_POPOVER = 3
  layout.const @TH_SHADOW_FLOATING_DY = 8
  layout.const @TH_SHADOW_FLOATING_R = 3
  layout.const @TH_SHADOW_OVERLAY_DY = 12
  layout.const @TH_SHADOW_OVERLAY_R = 3
  layout.const @TH_SHADOW_POPOVER_DY = 4
  layout.const @TH_SHADOW_POPOVER_R = 1

  // Materials: MATERIAL_FROST draws the blurred wallpaper (blurred once
  // per wallpaper, display size or scheme at quarter resolution with box
  // radius TH_FROST_R) tinted with TH_VIBRANCY under the layer, clipped to
  // its rounded rect, with a 1 px TH_HAIRLINE top highlight.
  layout.const @MATERIAL_NONE = 0
  layout.const @MATERIAL_FROST = 1
  layout.const @TH_FROST_R = 10
}
