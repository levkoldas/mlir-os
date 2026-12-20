// The desktop hub and window manager (guest/desktop/desktop.mlir,
// guest/desktop/wm.mlir): one @desktop record, allocated by desktop_boot,
// guarded by its @lock (a spin lock: no blocking and no client callback
// under it).
module {
  // Limits: windows (every workspace together; dwindle's 64 per tree),
  // workspaces, registered apps, key bindings, chrome regions, listeners.
  layout.const @DESK_WINDOWS = 64
  layout.const @DESK_WORKSPACES = 9
  layout.const @DESK_APPS = 32
  layout.const @DESK_BINDS = 64
  layout.const @DESK_REGIONS = 16
  layout.const @DESK_LISTENERS = 16
  // String fields (bytes, NUL included for the C strings).
  layout.const @DESK_APP_ID = 32
  layout.const @DESK_APP_NAME = 64
  layout.const @DESK_TITLE = 128

  // desk_window_open flags: floating; the window opens only once its
  // content layer is attached (desk_window_content).
  layout.const @DESK_WIN_FLOAT = 1
  layout.const @DESK_WIN_CONTENT = 2
  // desk_bind: or'ed into mods, the binding also fires during a grab and
  // while the desktop is locked (volume keys).
  layout.const @DESK_BIND_ALWAYS = 65536
  // desk_listen bits.
  layout.const @DESK_EV_WORKSPACE = 1
  layout.const @DESK_EV_FOCUS = 2       // focus or the focused title
  layout.const @DESK_EV_WINDOWS = 4     // a window opened or closed
  layout.const @DESK_EV_DISPLAY = 8
  layout.const @DESK_EV_SCHEME = 16
  layout.const @DESK_EV_LOCK = 32
  layout.const @DESK_EV_APPS = 64       // an app registered
  // Pointer events the hub makes for a client's pointer callback (in
  // @ui_event::@type, next to UI_EV_MOTION / _BUTTON / _WHEEL).
  layout.const @DESK_PTR_ENTER = 16
  layout.const @DESK_PTR_LEAVE = 17

  // Layer z bands (compositor_layer_show z; larger nearer): tiled
  // windows, floating windows (DESK_Z_FLOAT + raise rank < DESK_WINDOWS),
  // the bar, a fullscreen window (covers the bar), overlays (dock,
  // launcher, notifications, OSD), the lock screen.
  layout.const @DESK_Z_TILED = 100
  layout.const @DESK_Z_FLOAT = 200
  layout.const @DESK_Z_BAR = 300
  layout.const @DESK_Z_FULLSCREEN = 400
  layout.const @DESK_Z_OVERLAY = 500
  layout.const @DESK_Z_LOCK = 600

  // A window's state: free slot; opened, the client's size not called
  // yet; open; closing (the close motion runs); dead (close to call).
  layout.const @DESK_W_FREE = 0
  layout.const @DESK_W_PENDING = 1
  layout.const @DESK_W_OPEN = 2
  layout.const @DESK_W_CLOSING = 3
  layout.const @DESK_W_DEAD = 4
  // Window flags.
  layout.const @DESK_WF_FLOAT = 1
  layout.const @DESK_WF_FULL = 2
  layout.const @DESK_WF_URGENT = 4
  layout.const @DESK_WF_LOGGED = 8      // a failed size was logged
  layout.const @DESK_WF_WAIT = 16       // opening waits for its content
  // Work for the desktop task (@desk_win::@need): call size at the
  // target size, call scheme.
  layout.const @DESK_N_SIZE = 1
  layout.const @DESK_N_SCHEME = 2
  // The motion a window's layer runs (@desk_win::@anim), whose
  // completion the hub acts on.
  layout.const @DESK_A_NONE = 0
  layout.const @DESK_A_OPEN = 1
  layout.const @DESK_A_REFLOW = 2
  layout.const @DESK_A_CLOSE = 3
  layout.const @DESK_A_SLIDE = 4
  // Pointer targets (hover, implicit grab): none, a window, a region.
  layout.const @DESK_T_NONE = 0
  layout.const @DESK_T_WINDOW = 1
  layout.const @DESK_T_REGION = 2
  // Super + drag: move, resize.
  layout.const @DESK_DRAG_NONE = 0
  layout.const @DESK_DRAG_MOVE = 1
  layout.const @DESK_DRAG_RESIZE = 2
  layout.const @DESK_DRAG_HOLD = 3      // a Super press swallowed (tiled)
  // Smallest floating window side a resize leaves (logical px).
  layout.const @DESK_FLOAT_MIN = 96
  // Keys whose press a binding consumed (their release is dropped too):
  // one bit per evdev code below KEY_CNT.
  layout.const @DESK_EATEN_WORDS = 12

  // A client's operations (desk_window_open, desk_grab, desk_region_add);
  // every pointer but @size may be null.
  //   size(ctx, w, h, scale) -> surf | null
  //   key(ctx, ev) -> 1 handled | 0
  //   text(ctx, utf8, n)
  //   pointer(ctx, ev, x, y)
  //   focus(ctx, on)
  //   scheme(ctx, scheme)
  //   close(ctx)
  layout.struct @desk_client expect_size 56 {
    layout.field @size : !llvm.ptr
    layout.field @key : !llvm.ptr
    layout.field @text : !llvm.ptr
    layout.field @pointer : !llvm.ptr
    layout.field @focus : !llvm.ptr
    layout.field @scheme : !llvm.ptr
    layout.field @close : !llvm.ptr
  }

  // A window.  @id is its handle (slot + DESK_WINDOWS * generation);
  // @x..@h the rect the layout gives it (device pixels: the layer, border
  // inside), @fx..@fh its floating rect, @sw / @sh / @ss the size and scale
  // its surface was made for; @rank its floating raise rank, @fseq the
  // focus order (larger: focused later), @aseq numbers its animations
  // (the completion context carries it); @content its content layer
  // (desk_window_content; null: none) of aspect @cw : @ch.
  layout.struct @desk_win {
    layout.field @client : !llvm.ptr
    layout.field @ctx : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @id : i64
    layout.field @state : i64
    layout.field @flags : i64
    layout.field @need : i64
    layout.field @anim : i64
    layout.field @aseq : i64
    layout.field @ws : i64
    layout.field @rank : i64
    layout.field @fseq : i64
    layout.field @x : i64
    layout.field @y : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @fx : i64
    layout.field @fy : i64
    layout.field @fw : i64
    layout.field @fh : i64
    layout.field @sw : i64
    layout.field @sh : i64
    layout.field @ss : i64
    layout.field @alen : i64
    layout.field @tlen : i64
    layout.field @content : !llvm.ptr
    layout.field @cw : i64
    layout.field @ch : i64
    layout.field @app : i8 count @DESK_APP_ID
    layout.field @title : i8 count @DESK_TITLE
  }

  // A workspace: its dwindle tree (window ids are slots), its focused
  // window and its fullscreen window (slots, -1: none).
  layout.struct @desk_ws {
    layout.field @tree : @dwindle
    layout.field @focus : i64
    layout.field @full : i64
  }

  // A registered app (desk_app_register); desk_apps copies these with
  // @running (its open windows) and @focused (1: the focused window is
  // one of them) filled in.
  layout.struct @desk_app {
    layout.field @id : i8 count @DESK_APP_ID
    layout.field @name : i8 count @DESK_APP_NAME
    layout.field @icon : !llvm.ptr
    layout.field @launch : !llvm.ptr
    layout.field @ctx : !llvm.ptr
    layout.field @running : i64
    layout.field @focused : i64
  }

  // A key binding: normalised modifiers, evdev code, DESK_BIND_ALWAYS.
  layout.struct @desk_bind expect_size 40 {
    layout.field @mods : i64
    layout.field @code : i64
    layout.field @flags : i64
    layout.field @fn : !llvm.ptr
    layout.field @ctx : !llvm.ptr
  }

  // A chrome region; @id its handle (slot + DESK_REGIONS * generation, 0:
  // free).
  layout.struct @desk_region {
    layout.field @client : !llvm.ptr
    layout.field @ctx : !llvm.ptr
    layout.field @id : i64
    layout.field @x : i64
    layout.field @y : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @z : i64
  }

  layout.struct @desk_listener expect_size 16 {
    layout.field @fn : !llvm.ptr
    layout.field @ctx : !llvm.ptr
  }

  // The hub.  @target is its UI target, @posted a wake event is queued
  // (cleared when the task takes work), @dw / @dh / @scale the display,
  // @cur the current workspace, @gen / @rgen the window and region
  // handle generations, @seq the focus and raise counter, @told the
  // window whose client was last told it has the focus (handle, -1),
  // @notify the DESK_EV_* bits not yet sent, @scheme_req regions and the
  // grabber are to be told the scheme, @time the frozen desk_time_s (-1:
  // the clock), @drop_text the next text event belongs to a consumed key.
  // Pointer: @buttons held (bit k: BTN_MOUSE + k), @hover / @cap the
  // target under the pointer and the one holding the implicit grab while
  // a button is down (kind DESK_T_*, handle).  Drag: mode, window handle,
  // start pointer position and start rect.
  layout.struct @desktop {
    layout.field @lock : i64
    layout.field @task : !llvm.ptr
    layout.field @target : i64
    layout.field @posted : i64
    layout.field @dw : i64
    layout.field @dh : i64
    layout.field @scale : i64
    layout.field @cur : i64
    layout.field @gen : i64
    layout.field @rgen : i64
    layout.field @seq : i64
    layout.field @told : i64
    layout.field @notify : i64
    layout.field @scheme_req : i64
    layout.field @locked : i64          // 1: locked; the grab is the locker's
    layout.field @grab_on : i64
    layout.field @grab_client : !llvm.ptr
    layout.field @grab_ctx : !llvm.ptr
    layout.field @lost_client : !llvm.ptr  // grab taken by desk_lock,
    layout.field @lost_ctx : !llvm.ptr     // its focus(ctx, 0) not yet sent
    layout.field @time : i64
    layout.field @drop_text : i64
    layout.field @buttons : i64
    layout.field @hover_kind : i64
    layout.field @hover_id : i64
    layout.field @cap_kind : i64
    layout.field @cap_id : i64
    layout.field @drag : i64
    layout.field @drag_win : i64
    layout.field @drag_px : i64
    layout.field @drag_py : i64
    layout.field @drag_x : i64
    layout.field @drag_y : i64
    layout.field @drag_w : i64
    layout.field @drag_h : i64
    layout.field @napps : i64
    layout.field @nbinds : i64
    layout.field @nlisten : i64
    layout.field @eaten : i64 count @DESK_EATEN_WORDS
    layout.field @rects : @dw_rect count @DESK_WINDOWS
    layout.field @wins : @desk_win count @DESK_WINDOWS
    layout.field @ws : @desk_ws count @DESK_WORKSPACES
    layout.field @apps : @desk_app count @DESK_APPS
    layout.field @binds : @desk_bind count @DESK_BINDS
    layout.field @regions : @desk_region count @DESK_REGIONS
    layout.field @listeners : @desk_listener count @DESK_LISTENERS
  }
}
