// Regular expressions and Aho-Corasick automata (guest/lib/text/regex.mlir,
// guest/lib/text/ahocorasick.mlir).
module {
  // Program instruction: op RE_OP_*, operands x, y (class index or pcs).
  layout.struct @re_inst expect_size 12 {
    layout.field @op : i32
    layout.field @x : i32
    layout.field @y : i32
  }
  layout.const @RE_OP_CLASS = 1         // byte in class x, then pc + 1
  layout.const @RE_OP_SPLIT = 2         // continue at x (preferred) and y
  layout.const @RE_OP_JMP = 3           // continue at x
  layout.const @RE_OP_MATCH = 4
  layout.const @RE_OP_BOL = 5           // at the start of the text
  layout.const @RE_OP_EOL = 6           // at the end of the text
  // Syntax tree node: kind RE_N_*, operands a, b, c.
  layout.struct @re_node expect_size 16 {
    layout.field @kind : i32
    layout.field @a : i32
    layout.field @b : i32
    layout.field @c : i32
  }
  layout.const @RE_N_CLASS = 1          // a = class index
  layout.const @RE_N_EMPTY = 2
  layout.const @RE_N_CAT = 3            // a b
  layout.const @RE_N_ALT = 4            // a | b
  layout.const @RE_N_REP = 5            // a{b,c} greedy (c = -1: no maximum)
  layout.const @RE_N_LAZY = 6           // a{b,c}? (fewest first)
  layout.const @RE_N_BOL = 7
  layout.const @RE_N_EOL = 8
  layout.const @RE_REP_MAX = 1000       // largest repetition count (RE2's)
  layout.const @RE_DEPTH_MAX = 64       // deepest group nesting
  layout.const @RE_PROG_MAX = 16384     // largest program, instructions
  // Parser and compiler state (on the compiling task's stack).
  layout.struct @re_parser expect_size 96 {
    layout.field @pat : !llvm.ptr
    layout.field @len : i64
    layout.field @pos : i64
    layout.field @nodes : !llvm.ptr     // @re_node array
    layout.field @nnodes : i64
    layout.field @cls : !llvm.ptr       // 32-byte byte-set bitmaps
    layout.field @ncls : i64
    layout.field @err : i64             // 0 or a negative errno
    layout.field @depth : i64
    layout.field @prog : !llvm.ptr      // @re_inst array, RE_PROG_MAX
    layout.field @nprog : i64
    layout.field @pad : i64
  }
  // Lazy-DFA state: its sorted NFA pc list pool[off .. off + len).
  layout.struct @re_dstate expect_size 16 {
    layout.field @off : i32
    layout.field @len : i32
    layout.field @flags : i32           // RE_DS_*
    layout.field @next : i32            // hash chain, -1 ends
  }
  layout.const @RE_DS_MATCH = 1         // a MATCH is in the set
  layout.const @RE_DS_ENDMATCH = 2      // matches when the text ends here
  layout.const @RE_DS_START = 4         // the start state (text position 0)
  layout.const @RE_DS_DEAD = 8          // empty set: no match can follow
  // Compiled regular expression; all arrays live in the same block.
  layout.struct @regex expect_size 192 {
    layout.field @prog : !llvm.ptr      // @re_inst[nprog]
    layout.field @nprog : i64
    layout.field @cls : !llvm.ptr       // class bitmaps, 32 bytes each
    layout.field @bytemap : !llvm.ptr   // byte -> equivalence class, 256 B
    layout.field @rep : !llvm.ptr       // class -> a member byte, 256 B
    layout.field @nclass : i64
    layout.field @mark : !llvm.ptr      // i64[nprog] visit generations
    layout.field @gen : i64
    layout.field @stack : !llvm.ptr     // i32[3 nprog + 4] closure stack
    layout.field @memb : !llvm.ptr      // i32[nprog + 1] scratch list
    layout.field @memb2 : !llvm.ptr     // i32[nprog + 1] scratch list
    layout.field @states : !llvm.ptr    // @re_dstate[scap]
    layout.field @nstates : i64
    layout.field @scap : i64
    layout.field @pool : !llvm.ptr      // i32[pcap] state pc lists
    layout.field @pused : i64
    layout.field @pcap : i64
    layout.field @trans : !llvm.ptr     // i32[scap * nclass], -1 unknown
    layout.field @buckets : !llvm.ptr   // i32[nbuckets] hash heads
    layout.field @nbuckets : i64
    layout.field @start : i64           // start state, -1 before the first search
    layout.field @flushes : i64         // cache exhaustions (NFA fallbacks)
    layout.field @size : i64            // bytes of the block (re_match's clones)
    layout.field @pad1 : i64
  }
  layout.const @RE_DFA_TRANS_BYTES = 262144   // transition table budget
  layout.const @RE_DFA_STATES_MAX = 4096
  layout.const @RE_DFA_POOL = 65536           // pc list entries
  // Aho-Corasick automaton (lib/text/ahocorasick.mlir); arrays follow it.
  layout.struct @ac expect_size 64 {
    layout.field @nnodes : i64
    layout.field @nclass : i64
    layout.field @bytemap : !llvm.ptr   // byte -> class, 256 B (0: in no pattern)
    layout.field @delta : !llvm.ptr     // i32[nnodes * nclass] DFA moves
    layout.field @out : !llvm.ptr       // i32[nnodes] pattern ending here, -1
    layout.field @dict : !llvm.ptr      // i32[nnodes] dictionary suffix link, -1
    layout.field @maxlen : i64          // longest pattern (trie depth)
    layout.field @pad1 : i64
  }
  layout.const @AC_TABLE_MAX = 16777216       // delta table bytes
}
