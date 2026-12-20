// Shell records, owned by guest/apps/shell.mlir (sessions, stage contexts,
// record sinks, fused transforms), guest/apps/shjob.mlir (jobs),
// guest/apps/shhist.mlir (the history objects) and guest/apps/
// shcomplete.mlir (completion).  Commands (apps/cmd_*.mlir) reach them
// only through the sh_* API.
module {
  // Jobs (guest/apps/shjob.mlir).
  layout.const @SH_JOBS_MAX = 16
  layout.const @SP_STAGES = 8           // stages of a line (`|`-separated)
  layout.const @SP_WORDS = 16           // words of a stage
  layout.const @SH_JOB_RUNNING = 0
  layout.const @SH_JOB_STOPPED = 1
  layout.const @SH_JOB_DONE = 2

  // Session kinds (sh_session_new).
  layout.const @SH_SESSION_CONSOLE = 0  // the serial console: console sink, keys from the input task
  layout.const @SH_SESSION_WINDOW = 1   // an on-screen shell: byte pipe sink, keys from sh_session_input
  layout.const @SH_SESSION_SCRIPT = 2   // programmatic lines: no editor, history or keys
  layout.const @SH_INPUT_CAP = 4096     // session input queue (bytes)

  // Session (apps/shell.mlir): everything one shell conversation owns.
  // Heap-allocated zeroed by sh_session_new.  @lock (a spinlock, never
  // held across a block or an output) guards the job table, the
  // foreground job, the line-start state, the pending echo and the input
  // queue; @out_lock (a mutex) serialises writers of the pipe sink.
  layout.struct @sh_session expect_size 4480 {
    layout.field @kind : i64            // SH_SESSION_*
    layout.field @out : !llvm.ptr       // byte pipe sink (its write end), null: console
    layout.field @le : !llvm.ptr        // line editor (apps/lineedit.mlir), null: script
    layout.field @lock : i64
    layout.field @running : i64         // 1 while sh_session_run runs a line (atomic)
    layout.field @closing : i64         // sh_session_free began: input readers fail (atomic)
    layout.field @fg : !llvm.ptr        // foreground @sh_job, null
    layout.field @starting : i64        // between sh_line_begin and sh_line_end
    layout.field @pending : i64         // Ctrl-C / Ctrl-Z typed while starting
    layout.field @ended : i64           // sh_session_end: no line starts any more
    layout.field @echo : i64            // "^C" / "^Z" to echo once the foreground wait ends
    layout.field @seq : i64             // job creation counter
    layout.field @last_job : !llvm.ptr  // scheduler job of the last line (sched/job.mlir)
    layout.field @written : i64         // bytes delivered to the pipe sink (atomic)
    layout.field @in_head : i64         // input queue: bytes taken
    layout.field @in_tail : i64         // input queue: bytes added
    layout.field @cr : i64              // a secret read ended at CR: drop one LF next
    layout.field @jobs : !llvm.ptr count @SH_JOBS_MAX  // job number = slot + 1
    layout.field @out_lock : @mutex
    layout.field @in_wait : i64 count 4   // wait object: input, cancel, stop, closing
    layout.field @room_wait : i64 count 4 // wait object: input queue space
    layout.field @in_buf : i8 count @SH_INPUT_CAP
  }

  // Stage context: the argument of every command function
  // `fn(ctx) -> status`.  Heap-allocated zeroed, one per pipeline stage.
  layout.struct @shell_ctx expect_size 1248 {
    layout.field @argc : i64
    layout.field @argv : !llvm.ptr      // pointer array
    layout.field @lens : !llvm.ptr      // i64 array
    layout.field @in : !llvm.ptr        // input record pipe, null: none
    layout.field @out : !llvm.ptr       // output record pipe, null: the session's text sink
    layout.field @session : !llvm.ptr   // @sh_session the stage belongs to
    layout.field @fill : i64            // output buffer fill
    layout.field @fn : !llvm.ptr        // command function
    layout.field @status : i64
    layout.field @buf : i8 count 1024   // output buffer: the current line
    layout.field @broken : i64          // the consumer is gone (-EPIPE)
    layout.field @own : i64             // bit 0 input, bit 1 output: closed at stage end
    layout.field @job : !llvm.ptr       // @sh_job, null outside a job
    layout.field @next : !llvm.ptr      // fused successor (its step gets our records)
    layout.field @xf_step : !llvm.ptr   // transform: step(ctx, type, data, n) -> 0 | 1 stop | -err
    layout.field @xf_end : !llvm.ptr    // transform: end(ctx) -> status
    layout.field @xf_state : !llvm.ptr  // transform state (freed by end)
    layout.field @setup : i64           // 1: the command only sets up its transform
    layout.field @ready : i64           // the transform is set up
    layout.field @done : i64            // the transform takes no more records
    layout.field @rbuf : !llvm.ptr      // input record payload (@REC_MAX bytes)
    layout.field @lbuf : !llvm.ptr      // text line being assembled from records
    layout.field @llen : i64
    layout.field @lcap : i64
    layout.field @bol : i64             // text sink: at the start of a line
    layout.field @kick : i64 count 4    // wait object: sleep wake-up, stop, cancel
  }

  // Job (guest/apps/shjob.mlir): one command line's stages, in its
  // session's table.
  layout.struct @sh_job expect_size 424 {
    layout.field @num : i64             // job number in its session, 1..SH_JOBS_MAX
    layout.field @seq : i64             // creation order (the current job is the newest)
    layout.field @state : i64           // SH_JOB_* (atomic)
    layout.field @bg : i64              // runs in the background (atomic)
    layout.field @cancelled : i64       // atomic
    layout.field @nstages : i64
    layout.field @ntasks : i64
    layout.field @remaining : i64       // tasks still running (atomic)
    layout.field @status : i64          // the last stage's status
    layout.field @noticed : i64         // its end was announced (written before DONE)
    layout.field @ctxs : !llvm.ptr count @SP_STAGES
    layout.field @tasks : !llvm.ptr count @SP_STAGES
    layout.field @pipes : !llvm.ptr count @SP_STAGES   // between stages s and s + 1 (null when fused)
    layout.field @pl : !llvm.ptr        // parsed pipeline (the words)
    layout.field @session : !llvm.ptr   // owning @sh_session
    layout.field @event : i64 count 4   // wait object: done or stopped
    layout.field @gate : i64 count 4    // wait object: continued
    layout.field @text_len : i64
    layout.field @text : i8 count 64    // the command line, for `jobs`
  }

  // One job as sh_session_jobs reports it.
  layout.struct @sh_job_info expect_size 104 {
    layout.field @num : i64             // job number
    layout.field @state : i64           // SH_JOB_*
    layout.field @bg : i64              // 1: background
    layout.field @status : i64          // exit status once SH_JOB_DONE (130 cancelled)
    layout.field @text_len : i64
    layout.field @text : i8 count 64    // the command line (without `&`)
  }

  // Parsed command line (apps/shellpipe.mlir).
  layout.struct @sp_stage expect_size 264 {
    layout.field @argc : i64
    layout.field @argv : !llvm.ptr count @SP_WORDS   // NUL-terminated words
    layout.field @lens : i64 count @SP_WORDS
  }
  layout.struct @sp_pipeline expect_size 2136 {
    layout.field @nstages : i64
    layout.field @stages : @sp_stage count @SP_STAGES
    layout.field @words : !llvm.ptr     // word buffer (heap, per line)
    layout.field @bg : i64              // the line ended with `&`
  }
  // sp_parse's state (on its stack).
  layout.struct @sp_parse expect_size 64 {
    layout.field @pos : i64             // next byte of the line
    layout.field @stage : i64           // current stage
    layout.field @argc : i64            // its words so far
    layout.field @fill : i64            // word buffer fill
    layout.field @inword : i64          // a word is open
    layout.field @quote : i64           // 0 none, 1 '...', 2 "..."
    layout.field @err : i64             // first error (negative errno), 0
    layout.field @wstart : i64          // the open word's start in the buffer
  }

  // A completion query's request (apps/shcomplete.mlir, heap, freed by
  // the query task).
  layout.struct @sh_complete_req expect_size 40 {
    layout.field @kind : i64            // SH_COMPLETE_*
    layout.field @word : !llvm.ptr      // heap copy of the word
    layout.field @len : i64
    layout.field @out : !llvm.ptr       // candidate pipe (write end)
    layout.field @jobs : i64            // bit k - 1: job number k exists
  }

  // A completion query (apps/shcomplete.mlir sh_session_complete): its
  // candidates stream as REC_LINE records on @pipe; sh_completion_end
  // closes the read end and joins @task.
  layout.struct @sh_completion expect_size 32 {
    layout.field @pipe : !llvm.ptr
    layout.field @task : !llvm.ptr
    layout.field @start : i64           // the completed word is line[start, cursor)
    layout.field @kind : i64            // SH_COMPLETE_*
  }
  layout.const @SH_COMPLETE_COMMAND = 0 // command names (command position)
  layout.const @SH_COMPLETE_OBJECT = 1  // object ids "0x<hex>"
  layout.const @SH_COMPLETE_JOB = 2     // the session's jobs "%<n>" (a word starting with %)

  // History objects (guest/apps/shhist.mlir): collection SHHIST_COLL of
  // shard 0; key SH_SESSION_CONSOLE or SH_SESSION_WINDOW names the append
  // object of that session kind, entries {u16 length, bytes}.
  layout.const @SHHIST_COLL = 91569915515732   // "SHHIST" in ASCII
  layout.const @SHHIST_MAX = 32768      // object bound: compacted to half beyond
}
