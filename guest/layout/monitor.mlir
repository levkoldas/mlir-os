// System monitor window of guest/desktop/monitor.mlir: its data source,
// its kept samples, one built view (scene, surface, graphs, command ids)
// and the window's state (one heap record, allocated by monitor_start).
module {
  layout.const @MON_WINDOW = 300         // samples across a graph (5 min at 1 Hz)
  layout.const @MON_CPUS = 16            // per-CPU graphs at most
  layout.const @MON_CARDS = 4            // CPU, memory, network, store
  layout.const @MON_CARD_CPU = 0
  layout.const @MON_CARD_MEM = 1
  layout.const @MON_CARD_NET = 2
  layout.const @MON_CARD_STORE = 3
  // History row columns (cpu permille, memory used, rx, tx bytes/s) and
  // live row columns (those, store used, then one per CPU).
  layout.const @MON_HCOLS = 4
  layout.const @MON_LCOLS = 21
  layout.const @MON_LBASE = 5            // first per-CPU column of a live row
  // Scene commands besides the graphs' (header, cards, network tx).
  layout.const @MON_CMDS_BASE = 40
  layout.const @MON_TEXT_CAP = 32        // bytes of a header / value text
  // Requests to the monitor task (@monitor::@req bits).
  layout.const @MON_R_SAMPLE = 1
  layout.const @MON_R_VIEW = 2
  layout.const @MON_R_FOCUS = 4
  layout.const @MON_R_SCHEME = 8
  layout.const @MON_R_VIS = 16
  layout.const @MON_R_CLOSE = 32
  // monitor_stat keys.
  layout.const @MON_ST_WIN = 0           // window handle, -1: closed
  layout.const @MON_ST_VISIBLE = 1
  layout.const @MON_ST_SUBSCRIBED = 2
  layout.const @MON_ST_SIZES = 3         // views built by size
  layout.const @MON_ST_FOCUS = 4         // focused card
  layout.const @MON_ST_SAMPLES = 5       // live samples kept since the last load
  layout.const @MON_ST_COMMITS = 6       // commits by the monitor task

  // The data source (monitor_source; the default is desktop/sysstat.mlir):
  //   history(out, max) -> n | -errno   rows as sysstat_history
  //   snapshot(out) -> 0 | -errno       a @sysstat_snap
  //   subscribe(fn, ctx) -> handle | -errno, unsubscribe(handle) -> 0 | -errno
  layout.struct @mon_src expect_size 32 {
    layout.field @history : !llvm.ptr
    layout.field @snapshot : !llvm.ptr
    layout.field @subscribe : !llvm.ptr
    layout.field @unsubscribe : !llvm.ptr
  }

  // Geometry of a view (monitor_layout; device px): @ncards cards shown
  // (the first of CPU, memory, network, store; the rest all zero).
  layout.struct @mon_geom expect_size 512 {
    layout.field @ncards : i64
    layout.field @cols : i64
    layout.field @pad : i64
    layout.field @head_y : i64
    layout.field @card : i64 count 16      // MON_CARDS x {x, y, w, h}
    layout.field @graph : i64 count 16     // MON_CARDS x {x, y, w, h}
    layout.field @title_x : i64 count @MON_CARDS
    layout.field @title_y : i64 count @MON_CARDS
    layout.field @nthin : i64
    layout.field @thin_x : i64 count @MON_CPUS
    layout.field @thin_y : i64
    layout.field @thin_w : i64
    layout.field @thin_h : i64
  }

  // A built view: the scene and surface of one window size.
  layout.struct @mon_view {
    layout.field @scene : !llvm.ptr
    layout.field @surf : !llvm.ptr
    layout.field @w : i64
    layout.field @h : i64
    layout.field @scale : i64
    layout.field @scheme : i64
    layout.field @epoch : i64            // data epoch its graphs hold
    layout.field @seen : i64             // live rows its graphs hold
    layout.field @mem_total : i64        // axis tops its styles use
    layout.field @store_total : i64
    layout.field @geom : @mon_geom
    layout.field @g : !llvm.ptr count @MON_CARDS
    layout.field @thin : !llvm.ptr count @MON_CPUS
    layout.field @id_ring : i64 count @MON_CARDS
    layout.field @id_card : i64 count @MON_CARDS
    layout.field @id_title : i64 count @MON_CARDS
    layout.field @id_icon : i64 count @MON_CARDS
    layout.field @id_head : i64
    layout.field @id_up : i64
    layout.field @id_tx : i64
    layout.field @up_len : i64
    layout.field @up_buf : i8 count @MON_TEXT_CAP
    layout.field @tx_len : i64
    layout.field @tx_buf : i8 count @MON_TEXT_CAP
  }

  layout.struct @monitor {
    layout.field @dlock : i64            // data, mailbox and window state
    layout.field @task : !llvm.ptr
    layout.field @wake : @wait
    layout.field @req : i64
    layout.field @win : i64              // window handle, -1: none
    layout.field @opening : i64
    layout.field @visible : i64
    layout.field @winfocus : i64         // the window has the keyboard
    layout.field @focus : i64            // focused card
    layout.field @cols : i64             // card columns of the newest view
    layout.field @ncards : i64           // cards the newest view shows
    layout.field @sub : i64              // subscription handle, -1: none
    layout.field @stale : i64            // data to load again before showing
    layout.field @report : i64           // report the next built view
    layout.field @view : !llvm.ptr       // the monitor task's view
    layout.field @next : !llvm.ptr       // built by size, not adopted yet
    layout.field @src : @mon_src
    layout.field @client : @desk_client
    layout.field @k_left : i64
    layout.field @k_right : i64
    layout.field @k_up : i64
    layout.field @k_down : i64
    layout.field @k_tab : i64
    // Data: epoch (a load), history rows, live rows (a ring), the newest
    // snapshot's totals and uptime.
    layout.field @epoch : i64
    layout.field @nhist : i64
    layout.field @hist : !llvm.ptr       // MON_WINDOW x MON_HCOLS
    layout.field @live : !llvm.ptr       // MON_WINDOW x MON_LCOLS
    layout.field @nlive : i64            // live rows since the load
    layout.field @ncpu : i64
    layout.field @mem_total : i64
    layout.field @store_total : i64
    layout.field @t_ns : i64             // the newest snapshot's time
    layout.field @sizes : i64
    layout.field @commits : i64
  }
}
