// Calendar and local-time records of guest/lib/time (civil.mlir, tz.mlir,
// timefmt.mlir): a parsed POSIX TZ rule and a broken-down local time.
module {
  layout.const @TZ_NAME_MAX = 15        // bytes of a zone abbreviation
  layout.const @TZ_HOUR_MAX = 24        // offset hours (POSIX.1-2024)
  layout.const @TZ_RULE_HOUR_MAX = 167  // |transition time hours| (POSIX.1-2024, RFC 9636 §3.3.1)

  // Transition date forms.
  layout.const @TZ_RULE_JULIAN1 = 1     // Jn: day 1..365, February 29 never counted
  layout.const @TZ_RULE_JULIAN0 = 2     // n: day 0..365, leap days counted
  layout.const @TZ_RULE_MONTH = 3       // Mm.w.d: weekday d of week w (5: last) of month m

  layout.struct @tz_rule expect_size 20 {
    layout.field @kind : i32            // TZ_RULE_*
    layout.field @day : i32             // n of Jn / n; d (0 Sunday .. 6) of Mm.w.d
    layout.field @week : i32            // w (1..5)
    layout.field @month : i32           // m (1..12)
    layout.field @time : i32            // local time of day of the change (s)
  }

  // A time zone: UTC offsets in seconds east of Greenwich (POSIX offsets
  // count west, so these are their negations), the DST rule, the
  // NUL-terminated abbreviations.
  layout.struct @tz expect_size 84 {
    layout.field @std_off : i32
    layout.field @dst_off : i32
    layout.field @has_dst : i32
    layout.field @start : @tz_rule      // standard -> DST, in standard time
    layout.field @end : @tz_rule        // DST -> standard, in DST
    layout.field @std_name : i8 count 16
    layout.field @dst_name : i8 count 16
  }

  // Broken-down local time (tz_local).
  layout.struct @tm_local expect_size 64 {
    layout.field @year : i64            // proleptic Gregorian, astronomical (0 = 1 BC)
    layout.field @month : i32           // 1..12
    layout.field @day : i32             // 1..31
    layout.field @hour : i32            // 0..23
    layout.field @minute : i32          // 0..59
    layout.field @second : i32          // 0..59
    layout.field @wday : i32            // 0 Sunday .. 6 Saturday
    layout.field @yday : i32            // 0..365
    layout.field @utc_off : i32         // seconds east of UTC in effect
    layout.field @is_dst : i32          // 1 when the DST rule applies
    layout.field @abbr : i8 count 16    // NUL-terminated abbreviation
  }
}
