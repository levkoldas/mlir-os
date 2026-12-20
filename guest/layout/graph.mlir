// Time-series graph of guest/desktop/graph.mlir: its style (caller-filled)
// and its state (one heap record per graph, plus its sample, pick and
// window-maximum rings).
module {
  layout.const @GRAPH_SERIES_MAX = 3     // series per graph (primary + 2)
  layout.const @GRAPH_TICKS_MAX = 6      // value-axis labels, zero included
  layout.const @GRAPH_GRID = 5           // grid lines / labels above zero
  layout.const @GRAPH_WINDOW_MAX = 3600  // samples across the width
  layout.const @GRAPH_LABEL_CAP = 24     // bytes of a label (value or tick)
  // Commands a graph adds to its scene (clip push and pop, baseline,
  // threshold, 5 grid lines, 5 tick labels, area, 3 series lines, onset
  // line and dot, current value).
  layout.const @GRAPH_CMDS = 21

  // Units of a graph's values (and how labels show them).
  layout.const @GRAPH_UNIT_COUNT = 0     // plain integers ("12")
  layout.const @GRAPH_UNIT_PERMILLE = 1  // 0.1 % steps ("42.5%")
  layout.const @GRAPH_UNIT_BYTES = 2     // bytes, IEC binary ("1.50 GiB")
  layout.const @GRAPH_UNIT_BYTES_S = 3   // bytes per second, SI ("12.3 MB/s")

  // Style flags.
  layout.const @GRAPH_F_AREA = 1         // translucent fill under the primary
  layout.const @GRAPH_F_TICKS = 2        // grid lines and value-axis labels
  layout.const @GRAPH_F_VALUE = 4        // current value, top right
  // Alpha of the area fill over the series colour: the alpha of the
  // system-blue-selection token (docs/DESIGN.md colors, 25 %).
  layout.const @GRAPH_AREA_ALPHA = 64
  layout.const @GRAPH_NO_THRESHOLD = -1

  layout.struct @graph_style expect_size 96 {
    layout.field @scale : i64            // device pixels per logical pixel
    layout.field @unit : i64             // GRAPH_UNIT_*
    layout.field @window : i64           // samples across the width, 2..GRAPH_WINDOW_MAX
    layout.field @nseries : i64          // 1..GRAPH_SERIES_MAX
    layout.field @role : i64 count @GRAPH_SERIES_MAX // theme role per series
    layout.field @state_role : i64       // theme role past the threshold
    layout.field @threshold : i64        // value units, GRAPH_NO_THRESHOLD: none
    layout.field @ymax : i64             // fixed axis top (value units), 0: auto
    layout.field @floor : i64            // smallest automatic axis top, > 0
    layout.field @flags : i64            // GRAPH_F_*
  }

  layout.struct @graph expect_size 728 {
    layout.field @scene : !llvm.ptr
    layout.field @x : i64
    layout.field @y : i64
    layout.field @w : i64
    layout.field @h : i64
    layout.field @style : @graph_style
    // Command ids in the scene.
    layout.field @id_clip : i64
    layout.field @id_pop : i64
    layout.field @id_base : i64
    layout.field @id_thr : i64
    layout.field @id_area : i64
    layout.field @id_mline : i64
    layout.field @id_mdot : i64
    layout.field @id_value : i64
    layout.field @id_grid : i64 count @GRAPH_GRID
    layout.field @id_tick : i64 count @GRAPH_GRID
    layout.field @id_line : i64 count @GRAPH_SERIES_MAX
    // Samples: series s, absolute index i at vals[s * cap + i mod cap].
    layout.field @vals : !llvm.ptr
    layout.field @cap : i64
    // LTTB picks: bucket b of series s at sel[s * selcap + b mod selcap].
    layout.field @sel : !llvm.ptr
    layout.field @selcap : i64
    layout.field @bucket : i64           // samples per bucket (1: no downsampling)
    layout.field @frozen : i64           // buckets 1..frozen have fixed picks
    layout.field @sel_lo : i64           // first bucket whose pick is kept
    layout.field @total : i64            // samples pushed
    // Sliding window maximum: {index, row maximum} pairs, a ring of
    // window + 1, values decreasing from the head.
    layout.field @dq : !llvm.ptr
    layout.field @dq_head : i64
    layout.field @dq_len : i64
    // Value axis: top (value units), step (display units), labels, the
    // display divisor and decimals, the data maximum it was chosen for.
    layout.field @top : f64
    layout.field @step : f64
    layout.field @k : i64
    layout.field @div : i64
    layout.field @dec : i64
    layout.field @dmax : i64
    // Onset of the current threshold crossing (absolute index, -1: none),
    // and whether the newest primary sample is past the threshold.
    layout.field @onset : i64
    layout.field @over : i64
    layout.field @line_color : i64 count @GRAPH_SERIES_MAX
    layout.field @area_color : i64
    layout.field @value_x : i64
    layout.field @value_len : i64
    layout.field @value_buf : i8 count @GRAPH_LABEL_CAP
    layout.field @tick_len : i64 count @GRAPH_GRID
    layout.field @tick_buf : i8 count 120 // GRAPH_GRID * GRAPH_LABEL_CAP
    layout.field @pbuf : !llvm.ptr       // point indices, window + 8
    layout.field @pts : i64              // target points across the width
    layout.field @m : i64                // target axis labels
    layout.field @py0 : i64              // top grid line row
    layout.field @py1 : i64              // baseline row
  }
}
