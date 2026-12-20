// Fuzzy matcher limits, fzf v2 scores and the prepared pattern record of
// guest/lib/text/fuzzy.mlir (fzf src/algo/algo.go, default scheme).
module {
  layout.const @FZ_MAX_PATTERN = 64     // code points of a pattern
  layout.const @FZ_MAX_TEXT = 256       // code points the optimal path decodes
  layout.const @FZ_MAX_CELLS = 1024     // pattern x window cells of its matrix

  // Scores (fzf: scoreMatch, scoreGapStart, scoreGapExtension,
  // bonusBoundary, bonusConsecutive, bonusFirstCharMultiplier).
  layout.const @FZ_SCORE_MATCH = 16
  layout.const @FZ_GAP_START = -3
  layout.const @FZ_GAP_EXT = -1
  layout.const @FZ_BONUS_BOUNDARY = 8
  layout.const @FZ_BONUS_CONSECUTIVE = 4
  layout.const @FZ_FIRST_MULT = 2

  // Character classes (fzf charClass order): the bonus table is indexed
  // prev * FZ_CLASSES + class.
  layout.const @FZ_WHITE = 0
  layout.const @FZ_NONWORD = 1
  layout.const @FZ_DELIM = 2
  layout.const @FZ_LOWER = 3
  layout.const @FZ_UPPER = 4
  layout.const @FZ_LETTER = 5
  layout.const @FZ_NUMBER = 6
  layout.const @FZ_CLASSES = 7

  // A pattern decoded once: code points (simple case folded unless
  // case-sensitive), whether it is case-sensitive (smart case) and whether
  // every code point is ASCII (the byte prefilter applies).
  layout.struct @fz_pat {
    layout.field @n : i64
    layout.field @cs : i64
    layout.field @ascii : i64
    layout.field @cp : i32 count @FZ_MAX_PATTERN
  }
}
