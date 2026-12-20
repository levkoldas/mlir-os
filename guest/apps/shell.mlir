// Interactive shell (spec §17.1-17.2): sessions that run command lines
// parsed into pipelines (apps/shellpipe.mlir), commands found through the
// minimal perfect hash generated from guest/apps/commands.txt (PtrHash,
// r0-gen mph tables; sh_cmd_lookup below: about 16 ns per known command,
// 12 ns per unknown word, against 19 and 14 ns for the hash-and-displace
// table it replaced).
//
// Sessions.  A session (layout.struct @sh_session, guest/layout/shell.mlir)
// is one shell conversation and owns everything that conversation has:
// its line editor and history (apps/lineedit.mlir, apps/shhist.mlir), its
// job table, job numbers and foreground job (apps/shjob.mlir), its input
// queue, and its output sink, which receives ALL of its text: command
// output, errors (sh_fail), usage lines, unknown-command and parse errors,
// job notices and the "^C" / "^Z" echo.  Sessions run concurrently and
// share nothing but the store, as separate shell processes on separate
// terminals do (tmux sessions, or a terminal emulator's tabs, each with
// its own shell); the line-running code is one path for every kind:
//   SH_SESSION_CONSOLE  the serial console: console sink, keys from the
//                       input task, prompt and echo by shell_run below
//   SH_SESSION_WINDOW   an on-screen shell: a byte pipe sink of plain text
//                       (no escape sequences: the window lays it out
//                       natively), keys from sh_session_input, its editor
//                       driven by the window through le_action
//   SH_SESSION_SCRIPT   lines run by code (tests, power requests): console
//                       or pipe sink, no editor, history or keys
//
// Tasks.  The task that calls sh_session_run edits nothing and starts
// jobs: every command line runs as a job, each stage (or group of fused
// stages, below) its own interactive-class task, so a long command never
// runs in the caller's task and the scheduler preempts it like any other
// task.  sh_session_run waits for a foreground job (until it ends or
// stops) and returns at once after a background one (`&`).  Only the
// job-control commands `fg` and `bg` run in the caller's task, as they
// make it wait for, or release, another job.  Unknown commands stop the
// line before anything runs; the message names the closest command
// (Levenshtein distance at most max(2, len / 3), below len) when there is
// one:
//   <word>: command not found (did you mean <name>?)
//
// Input queue.  A session with keys has a bounded byte queue (@in_buf,
// SH_INPUT_CAP, under the session lock, signalled through @in_wait); the
// console's input task and a window (sh_session_input) add bytes, and the
// one reader at a time takes them: the console's line editor between
// lines, or the foreground job's stage reading a secret (sh_read_secret,
// modelled on OpenBSD readpassphrase(3): prompt, no echo, the line;
// https://man.openbsd.org/readpassphrase.3).  Keys typed while a job runs
// and nothing reads wait as typeahead.  Ctrl-C and Ctrl-Z never enter the
// queue while a job is in the foreground (sh_session_interrupt,
// sh_session_stop).
//
// Typed records (spec §17.2).  Stages exchange records (sync/pipe.mlir
// pipe_put/pipe_get, types @REC_* in guest/layout/pipe.mlir): text lines
// (REC_LINE, with REC_TEXT for pieces of a line over the 1024-byte output
// buffer or REC_MAX), integers (REC_INT), store object references
// (REC_OBJ) and object byte spans (REC_SPAN {id, offset, length}).  Text is
// formatted only at a text sink: the last stage's session sink, or a
// consumer that asks for lines (sh_lines).  There an integer prints in
// decimal, an object as "0x<id> <size> bytes" (its size looked up then)
// and a span as the object's bytes (read from the store then, a newline
// added if missing), each followed by a newline.
//
// Fused transforms.  grep, head and wc are synchronous record transforms
// (sh_xf: a step function per record and an end function).  Adjacent
// transforms of a pipeline run in one task as a direct loop: a record the
// first emits is passed by a call to the next one's step, with no pipe and
// no copy.  A step that wants no more input returns 1 (`head` at its
// limit): its producer then sees -EPIPE as from a closed pipe, and every
// stage of the group still gets its end call in order.  Stages that are
// not both transforms are joined by a bounded record pipe (4 KiB), since
// they run concurrently; a stage that returns closes its output (the
// reader's end of stream) and its input (the writer then sees -EPIPE).
//
// Session text is buffered per stage and written line by line (one sink
// write per line, at most 1024 bytes; a pipe sink's writers are
// serialised by the session's @out_lock), so lines of concurrent stages do
// not interleave; a line of a background job starts with "[n] " (its job
// number).  On the console, the shell claims the console from the first
// key of a line until the next prompt is out (io/serial.mlir Console
// claim): the prompt, the echo, the foreground job's lines and the
// notices of jobs that ended (written before the prompt, apps/shjob.mlir)
// are session output (serial_out), while kernel log lines and a
// background job's lines are log records (serial_log), held during the
// claim and written after the next prompt, so they never split the echoed
// line or the foreground command's output.  A pipe sink counts the bytes it
// delivered (@written, atomic), so its reader knows how many it can take
// without blocking.
//
// Command API (for apps/cmd_*.mlir; layout.struct @shell_ctx):
//   sh_argc(ctx), sh_arg(ctx, i) -> NUL-terminated word, sh_arglen(ctx, i)
//       (word 0 is the command; past argc "" and 0)
//   sh_arg_is(ctx, i, cstr) -> i1
//   sh_arg_u64(ctx, i) -> (value, 0) | (0, -EINVAL)   word i as
//       sh_parse_u64 reads it (a func.func with two results)
//   sh_arg_i64(ctx, i) -> (value, 0) | (0, -EINVAL)   an optional '-'
//       and such a number, within [-2^63, 2^63 - 1]
//   sh_arg_word(ctx, i, list) -> k | -1   word i's index in a list of
//       NUL-separated words ended by an empty word
//   sh_word_nth(list, k) -> word k of such a list
//   sh_arg_join(ctx, from, nl) -> (buf, len) | (null, -ENOMEM)   words
//       from.. joined by blanks (a newline added when nl) in a heap
//       buffer of their size (caller frees)
//   sh_arg_join_into(ctx, from, buf, cap) -> len   the same into buf,
//       truncated at cap bytes
//   sh_arg_shape(ctx, k, tbl) -> i1   argc within [tbl[2k], tbl[2k + 1]]
//       for subcommand k (false for k < 0)
//   sh_write(ctx, p, n) -> 0 | -EPIPE | -ECANCELED   text, emitted per line
//   sh_flush(ctx) -> 0 | -EPIPE | -ECANCELED         a pending partial line
//   sh_emit(ctx, type, data, n) -> 0 | err           one typed record
//   sh_emit_int(ctx, v), sh_emit_obj(ctx, id), sh_emit_span(ctx, id, off,
//   len) -> 0 | err
//   sh_putc(ctx, c), sh_puts(ctx, cstr), sh_putu(ctx, v), sh_puti(ctx, v),
//   sh_puthex(ctx, v), sh_putpad(ctx, v, width, pad char) (right-aligned),
//   sh_puts_pad(ctx, cstr, width) (left-aligned), sh_puthexpad(ctx, v,
//   width) (lower-case hex, zero-padded), sh_putfrac(ctx, v, unit,
//   digits) (v / unit with `digits` decimals, unit = 10^digits); padding
//   is written in runs, not byte by byte
//   sh_xf(ctx, step, end, state) -> status   run as a record transform:
//       step(ctx, type, data, n) -> 0 | 1 (no more input) | -err,
//       end(ctx) -> status; state for the command (sh_xf_state(ctx))
//   sh_lines(ctx, type, data, n, fn, arg) -> 0 | fn's non-zero result:
//       the record as text lines, fn(arg, ctx, line, len, kind) per
//       complete line (kind 0 a text line, 1 the text of one INT or OBJ
//       record, 2 a final line without newline from sh_lines_end);
//       REC_TEXT pieces are joined to their line
//   sh_lines_end(ctx, fn, arg)               the pending partial line
//   sh_sleep(ctx, ns) -> 0 | -ECANCELED      (apps/shjob.mlir)
//   sh_parse_u64(p, n, out) -> 0 | -EINVAL     decimal or 0x hex
//   sh_fail(ctx, cstr, err) -> 1    "<cstr>: <errno name>" in the session
//   sh_usage(ctx, cstr) -> 2        the usage line cstr in the session
//   sh_errname(err) -> cstr | null   the Linux name of errno -err (1..133),
//       O(1); sh_fail prints "error -<n>" for an unnamed one
//   sh_obj_load(ctx, i, *buf, *len) -> 0 | status: object named by word i
//       read whole from the default store (heap buffer, caller frees)
//   sh_read_secret(ctx, prompt, buf, cap) -> n | -ECANCELED | -EMSGSIZE |
//       -EPIPE: prints the NUL-terminated prompt in the session (no
//       newline), reads keys from the session's input until CR or LF
//       without echo (Backspace removes the last UTF-8 character, escape
//       sequences and other control bytes are dropped) into buf (not
//       NUL-terminated), then prints a newline.  Ctrl-C cancels the job
//       (-ECANCELED; a Ctrl-C already queued as typeahead too), Ctrl-Z
//       stops it while it reads; -EMSGSIZE: more than cap bytes were typed
//       (the line is still read to its end); -EPIPE: the stage cannot
//       read keys (a background job, a session without keys, a session
//       being freed)
//   sh_last_job(ctx) -> the session's previous line's scheduler job
//
// Session API (errors negative errno; statuses as below):
//   sh_session_new(kind, out_pipe) -> session | null
//       kind SH_SESSION_*; out_pipe: a byte pipe whose write end the
//       session takes (sh_session_free closes it: its reader's end of
//       stream), required for WINDOW, null for CONSOLE, either for
//       SCRIPT (null: the console).  CONSOLE and WINDOW sessions get a
//       line editor (the console's echoes to the console, the window's
//       none) loaded with their kind's history.  Null for a bad kind or
//       pipe (the pipe stays the caller's) or without memory.  O(history)
//   sh_session_free(session) -> 0 | -EBUSY
//       -EBUSY while a line runs; else cancels every job, waits for them,
//       frees them, closes the pipe sink's write end and frees the
//       session (its output reader must keep reading until end of stream
//       or close its read end, or the jobs' last lines block)
//   sh_session_run(session, line, len) -> status | -EBUSY | -ECANCELED
//       runs one command line; blocks until a foreground job ends or
//       stops, returns at once after starting a background one.  First
//       frees the session's finished background jobs; the editor (if
//       any) is reset and the line recorded in its history (line may
//       point into the editor's text: it is copied first).  Status: the
//       last stage's (130 cancelled, 148 stopped, 0 once a background
//       line started), 127 unknown command, 2 parse error, 0 empty line,
//       1 out of memory or no free job slot; -EBUSY when a line of the
//       session is already running; -ECANCELED after sh_session_end
//       (apps/shjob.mlir: the line does not start).  One line at a time
//       per session
//   sh_session_interrupt(session) -> i1, sh_session_stop(session) -> i1
//       Ctrl-C / Ctrl-Z (apps/shjob.mlir); never block
//   sh_session_input(session, p, n) -> bytes queued (0..n) | -EPIPE
//       keys for the session's input queue (-EPIPE: a SCRIPT session);
//       never blocks; what does not fit is not taken
//   sh_session_complete(...), sh_completion_end(c)  (apps/shcomplete.mlir)
//   sh_session_jobs(session, out, max) -> n           (apps/shjob.mlir)
//   sh_session_editor(session) -> line editor | null (SCRIPT)
//   sh_session_say(session, p, n) -> 0 | -EPIPE  whole lines of session
//       text (session output on the console)
//   sh_session_fail(session, cstr, err)  "<cstr>: <errno name>" as sh_fail
//       words it, in the session's text
// The serial console: shell_run(arg) is its session's task: the prompt
// `r0> `, the editor fed byte by byte from the input queue (VT input and
// echo, lineedit.mlir), Tab completion listed on the console, and
// sh_session_run for every line.
// Costs: a record costs O(its bytes) per hop (O(1) calls between fused
// stages); formatting a span reads it once; a sink write O(line); input
// O(1) per byte.
module {
  llvm.func @mem_find_byte(!llvm.ptr, i64, i64, i8) -> i64
  llvm.func @sched_job_new() -> !llvm.ptr
  llvm.func @sched_job_switch(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_job_put(!llvm.ptr)
  llvm.mlir.global internal constant @prompt("r0> ")
  llvm.mlir.global internal constant @m_parse("sh: bad command line\00")
  llvm.mlir.global internal constant @m_notfound(": command not found\00")
  llvm.mlir.global internal constant @m_didyou(" (did you mean \00")
  llvm.mlir.global internal constant @m_objarg("object\00")
  llvm.mlir.global internal constant @m_bytes(" bytes\00")
  llvm.mlir.global internal constant @m_nl("\0A")
  llvm.mlir.global internal constant @m_sep("  ")
  llvm.mlir.global internal constant @m_more("...")
  llvm.mlir.global internal constant @m_nomem("sh: out of memory\0A\00")
  llvm.mlir.global internal constant @m_nojob("sh: no free job slot\0A\00")
  llvm.mlir.global internal constant @m_error("error \00")
  // Linux errno names (asm-generic/errno-base.h, errno.h) by number, one
  // 16-byte NUL-padded slot per errno 0..133 (slot 0 and the
  // aliases 41 and 58 empty).
  llvm.mlir.global internal constant @errnames("\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00EPERM\00\00\00\00\00\00\00\00\00\00\00ENOENT\00\00\00\00\00\00\00\00\00\00ESRCH\00\00\00\00\00\00\00\00\00\00\00EINTR\00\00\00\00\00\00\00\00\00\00\00EIO\00\00\00\00\00\00\00\00\00\00\00\00\00ENXIO\00\00\00\00\00\00\00\00\00\00\00E2BIG\00\00\00\00\00\00\00\00\00\00\00ENOEXEC\00\00\00\00\00\00\00\00\00EBADF\00\00\00\00\00\00\00\00\00\00\00ECHILD\00\00\00\00\00\00\00\00\00\00EAGAIN\00\00\00\00\00\00\00\00\00\00ENOMEM\00\00\00\00\00\00\00\00\00\00EACCES\00\00\00\00\00\00\00\00\00\00EFAULT\00\00\00\00\00\00\00\00\00\00ENOTBLK\00\00\00\00\00\00\00\00\00EBUSY\00\00\00\00\00\00\00\00\00\00\00EEXIST\00\00\00\00\00\00\00\00\00\00EXDEV\00\00\00\00\00\00\00\00\00\00\00ENODEV\00\00\00\00\00\00\00\00\00\00ENOTDIR\00\00\00\00\00\00\00\00\00EISDIR\00\00\00\00\00\00\00\00\00\00EINVAL\00\00\00\00\00\00\00\00\00\00ENFILE\00\00\00\00\00\00\00\00\00\00EMFILE\00\00\00\00\00\00\00\00\00\00ENOTTY\00\00\00\00\00\00\00\00\00\00ETXTBSY\00\00\00\00\00\00\00\00\00EFBIG\00\00\00\00\00\00\00\00\00\00\00ENOSPC\00\00\00\00\00\00\00\00\00\00ESPIPE\00\00\00\00\00\00\00\00\00\00EROFS\00\00\00\00\00\00\00\00\00\00\00EMLINK\00\00\00\00\00\00\00\00\00\00EPIPE\00\00\00\00\00\00\00\00\00\00\00EDOM\00\00\00\00\00\00\00\00\00\00\00\00ERANGE\00\00\00\00\00\00\00\00\00\00EDEADLK\00\00\00\00\00\00\00\00\00ENAMETOOLONG\00\00\00\00ENOLCK\00\00\00\00\00\00\00\00\00\00ENOSYS\00\00\00\00\00\00\00\00\00\00ENOTEMPTY\00\00\00\00\00\00\00ELOOP\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00ENOMSG\00\00\00\00\00\00\00\00\00\00EIDRM\00\00\00\00\00\00\00\00\00\00\00ECHRNG\00\00\00\00\00\00\00\00\00\00EL2NSYNC\00\00\00\00\00\00\00\00EL3HLT\00\00\00\00\00\00\00\00\00\00EL3RST\00\00\00\00\00\00\00\00\00\00ELNRNG\00\00\00\00\00\00\00\00\00\00EUNATCH\00\00\00\00\00\00\00\00\00ENOCSI\00\00\00\00\00\00\00\00\00\00EL2HLT\00\00\00\00\00\00\00\00\00\00EBADE\00\00\00\00\00\00\00\00\00\00\00EBADR\00\00\00\00\00\00\00\00\00\00\00EXFULL\00\00\00\00\00\00\00\00\00\00ENOANO\00\00\00\00\00\00\00\00\00\00EBADRQC\00\00\00\00\00\00\00\00\00EBADSLT\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00EBFONT\00\00\00\00\00\00\00\00\00\00ENOSTR\00\00\00\00\00\00\00\00\00\00ENODATA\00\00\00\00\00\00\00\00\00ETIME\00\00\00\00\00\00\00\00\00\00\00ENOSR\00\00\00\00\00\00\00\00\00\00\00ENONET\00\00\00\00\00\00\00\00\00\00ENOPKG\00\00\00\00\00\00\00\00\00\00EREMOTE\00\00\00\00\00\00\00\00\00ENOLINK\00\00\00\00\00\00\00\00\00EADV\00\00\00\00\00\00\00\00\00\00\00\00ESRMNT\00\00\00\00\00\00\00\00\00\00ECOMM\00\00\00\00\00\00\00\00\00\00\00EPROTO\00\00\00\00\00\00\00\00\00\00EMULTIHOP\00\00\00\00\00\00\00EDOTDOT\00\00\00\00\00\00\00\00\00EBADMSG\00\00\00\00\00\00\00\00\00EOVERFLOW\00\00\00\00\00\00\00ENOTUNIQ\00\00\00\00\00\00\00\00EBADFD\00\00\00\00\00\00\00\00\00\00EREMCHG\00\00\00\00\00\00\00\00\00ELIBACC\00\00\00\00\00\00\00\00\00ELIBBAD\00\00\00\00\00\00\00\00\00ELIBSCN\00\00\00\00\00\00\00\00\00ELIBMAX\00\00\00\00\00\00\00\00\00ELIBEXEC\00\00\00\00\00\00\00\00EILSEQ\00\00\00\00\00\00\00\00\00\00ERESTART\00\00\00\00\00\00\00\00ESTRPIPE\00\00\00\00\00\00\00\00EUSERS\00\00\00\00\00\00\00\00\00\00ENOTSOCK\00\00\00\00\00\00\00\00EDESTADDRREQ\00\00\00\00EMSGSIZE\00\00\00\00\00\00\00\00EPROTOTYPE\00\00\00\00\00\00ENOPROTOOPT\00\00\00\00\00EPROTONOSUPPORT\00ESOCKTNOSUPPORT\00EOPNOTSUPP\00\00\00\00\00\00EPFNOSUPPORT\00\00\00\00EAFNOSUPPORT\00\00\00\00EADDRINUSE\00\00\00\00\00\00EADDRNOTAVAIL\00\00\00ENETDOWN\00\00\00\00\00\00\00\00ENETUNREACH\00\00\00\00\00ENETRESET\00\00\00\00\00\00\00ECONNABORTED\00\00\00\00ECONNRESET\00\00\00\00\00\00ENOBUFS\00\00\00\00\00\00\00\00\00EISCONN\00\00\00\00\00\00\00\00\00ENOTCONN\00\00\00\00\00\00\00\00ESHUTDOWN\00\00\00\00\00\00\00ETOOMANYREFS\00\00\00\00ETIMEDOUT\00\00\00\00\00\00\00ECONNREFUSED\00\00\00\00EHOSTDOWN\00\00\00\00\00\00\00EHOSTUNREACH\00\00\00\00EALREADY\00\00\00\00\00\00\00\00EINPROGRESS\00\00\00\00\00ESTALE\00\00\00\00\00\00\00\00\00\00EUCLEAN\00\00\00\00\00\00\00\00\00ENOTNAM\00\00\00\00\00\00\00\00\00ENAVAIL\00\00\00\00\00\00\00\00\00EISNAM\00\00\00\00\00\00\00\00\00\00EREMOTEIO\00\00\00\00\00\00\00EDQUOT\00\00\00\00\00\00\00\00\00\00ENOMEDIUM\00\00\00\00\00\00\00EMEDIUMTYPE\00\00\00\00\00ECANCELED\00\00\00\00\00\00\00ENOKEY\00\00\00\00\00\00\00\00\00\00EKEYEXPIRED\00\00\00\00\00EKEYREVOKED\00\00\00\00\00EKEYREJECTED\00\00\00\00EOWNERDEAD\00\00\00\00\00\00ENOTRECOVERABLE\00ERFKILL\00\00\00\00\00\00\00\00\00EHWPOISON\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @m_empty("\00")

  llvm.mlir.global external constant @sh_cmd_table() : !llvm.array<0 x struct<(ptr, i64, ptr, ptr)>>
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sp_free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @serial_log(!llvm.ptr, i64)
  llvm.func @serial_claim()
  llvm.func @serial_release()
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @input_read_char(i64) -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @pipe_retain(!llvm.ptr)
  llvm.func @pipe_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pipe_get(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sp_new() -> !llvm.ptr
  llvm.func @sp_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sp_argc(!llvm.ptr, i64) -> i64
  llvm.func @sp_argv(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sp_lens(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sp_background(!llvm.ptr) -> i1
  llvm.mlir.global external constant @sh_mph_seed() : i64
  llvm.mlir.global external constant @sh_mph_split() : i64
  llvm.mlir.global external constant @sh_mph_mul_lo() : i64
  llvm.mlir.global external constant @sh_mph_mul_hi() : i64
  llvm.mlir.global external constant @sh_mph_buckets_lo() : i64
  llvm.mlir.global external constant @sh_mph_slots() : i64
  llvm.mlir.global external constant @sh_cmd_count() : i64
  llvm.mlir.global external constant @sh_mph_pilots() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_mph_remap() : !llvm.array<0 x i8>
  llvm.mlir.global external constant @sh_cmd_order() : !llvm.array<0 x i8>
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @mix64(i64) -> i64
  llvm.func @le_create(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @le_feed(!llvm.ptr, i64) -> i64
  llvm.func @le_line(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @le_reset(!llvm.ptr)
  llvm.func @fmt_i64(!llvm.ptr, i64, i64) -> i64
  llvm.func @levenshtein(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @le_destroy(!llvm.ptr)
  llvm.func @le_len(!llvm.ptr) -> i64
  llvm.func @le_cursor(!llvm.ptr) -> i64
  llvm.func @le_insert(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @le_redraw(!llvm.ptr)
  llvm.func @shh_open(!llvm.ptr)
  llvm.func @shh_add(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sh_session_complete(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @sh_completion_end(!llvm.ptr)
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @sh_job_new(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> !llvm.ptr
  llvm.func @sh_job_stage_done(!llvm.ptr)
  llvm.func @sh_job_fg(!llvm.ptr)
  llvm.func @sh_job_wait_fg(!llvm.ptr) -> i64
  llvm.func @sh_job_gate(!llvm.ptr) -> i64
  llvm.func @sh_job_reap(!llvm.ptr)
  llvm.func @sh_job_started(!llvm.ptr)
  llvm.func @sh_jobs_reap(!llvm.ptr)
  llvm.func @sh_jobs_end(!llvm.ptr)
  llvm.func @sh_session_interrupt(!llvm.ptr) -> i1
  llvm.func @sh_session_stop(!llvm.ptr) -> i1
  llvm.func @sh_line_begin(!llvm.ptr) -> i1
  llvm.func @sh_line_end(!llvm.ptr)
  llvm.func @sh_cmd_fg(!llvm.ptr) -> i64
  llvm.func @sh_cmd_bg(!llvm.ptr) -> i64
  llvm.func @sh_cmd_grep(!llvm.ptr) -> i64
  llvm.func @sh_cmd_head(!llvm.ptr) -> i64
  llvm.func @sh_cmd_wc(!llvm.ptr) -> i64

  // Command index of `name` (len bytes), or -1.  Minimal perfect hash
  // (PtrHash, Groot Koerkamp, SEA 2025; tables and parameters from r0-gen
  // mph, which documents the construction): one hash, two multiply-highs,
  // a pilot byte (and, for the rare slot >= N, a remap byte), O(len) for
  // the hash and the compare.
  //   x = mix64(fnv1a64(name) ^ seed)
  //   b = x < split ? mulhi(x, mul_lo) : buckets_lo + mulhi(x - split, mul_hi)
  //   s = mulhi((x << 32) ^ (pilots[b] * 0x517CC1B727220A95), slots)
  //   index = s < N ? s : remap[s - N]
  // with mulhi(a, m) = (a * m) >> 64.  A perfect hash maps every name, known
  // or not, to some index, so the index is the command only when the
  // table's name there equals the input.
  func.func @sh_cmd_lookup(%name: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %w64 = arith.constant 64 : i128
    %pmul = arith.constant 5871781006564002453 : i64
    %seedg = llvm.mlir.addressof @sh_mph_seed : !llvm.ptr
    %seed = llvm.load %seedg : !llvm.ptr -> i64
    %h = llvm.call @fnv1a64(%name, %len) : (!llvm.ptr, i64) -> i64
    %hs = arith.xori %h, %seed : i64
    %x = llvm.call @mix64(%hs) : (i64) -> i64
    // Bucket: skewed split, then a multiply-high into its range.
    %splitg = llvm.mlir.addressof @sh_mph_split : !llvm.ptr
    %split = llvm.load %splitg : !llvm.ptr -> i64
    %mlog = llvm.mlir.addressof @sh_mph_mul_lo : !llvm.ptr
    %mlo = llvm.load %mlog : !llvm.ptr -> i64
    %mhig = llvm.mlir.addressof @sh_mph_mul_hi : !llvm.ptr
    %mhi = llvm.load %mhig : !llvm.ptr -> i64
    %blog = llvm.mlir.addressof @sh_mph_buckets_lo : !llvm.ptr
    %blo = llvm.load %blog : !llvm.ptr -> i64
    %low = arith.cmpi ult, %x, %split : i64
    %off = arith.select %low, %c0, %split : i64
    %mul = arith.select %low, %mlo, %mhi : i64
    %base = arith.select %low, %c0, %blo : i64
    %xr = arith.subi %x, %off : i64
    %xw = arith.extui %xr : i64 to i128
    %mw = arith.extui %mul : i64 to i128
    %bw = arith.muli %xw, %mw : i128
    %bh = arith.shrui %bw, %w64 : i128
    %bo = arith.trunci %bh : i128 to i64
    %b = arith.addi %base, %bo : i64
    // Slot: the low half of x against the pilot's hash.
    %pg = llvm.mlir.addressof @sh_mph_pilots : !llvm.ptr
    %pp = llvm.getelementptr %pg[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %p8 = llvm.load %pp : !llvm.ptr -> i8
    %p = arith.extui %p8 : i8 to i64
    %hp = arith.muli %p, %pmul : i64
    %xl = arith.shli %x, %c32 : i64
    %v = arith.xori %xl, %hp : i64
    %slotsg = llvm.mlir.addressof @sh_mph_slots : !llvm.ptr
    %slots = llvm.load %slotsg : !llvm.ptr -> i64
    %vw = arith.extui %v : i64 to i128
    %sw = arith.extui %slots : i64 to i128
    %smw = arith.muli %vw, %sw : i128
    %sh = arith.shrui %smw, %w64 : i128
    %s = arith.trunci %sh : i128 to i64
    %nkg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
    %nk = llvm.load %nkg : !llvm.ptr -> i64
    %spill = arith.cmpi uge, %s, %nk : i64
    %idx = scf.if %spill -> (i64) {
      %rg = llvm.mlir.addressof @sh_mph_remap : !llvm.ptr
      %ri = arith.subi %s, %nk : i64
      %rp = llvm.getelementptr %rg[%ri] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r8 = llvm.load %rp : !llvm.ptr -> i8
      %ru = arith.extui %r8 : i8 to i64
      scf.yield %ru : i64
    } else {
      scf.yield %s : i64
    }
    %tg = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    %lp = llvm.getelementptr %tg[%idx, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
    %clen = llvm.load %lp : !llvm.ptr -> i64
    %same = arith.cmpi eq, %clen, %len : i64
    %r = scf.if %same -> (i64) {
      %np = llvm.getelementptr %tg[%idx, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %cname = llvm.load %np : !llvm.ptr -> !llvm.ptr
      %cmp = llvm.call @memcmp(%cname, %name, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %cmp, %z32 : i32
      %v2 = arith.select %eq, %idx, %cm1 : i64
      scf.yield %v2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  //===-- arguments ---------------------------------------------------------===//

  func.func @sh_argc(%ctx: !llvm.ptr) -> i64 {
    %v = layout.load %ctx, @shell_ctx::@argc : !llvm.ptr -> i64
    return %v : i64
  }
  // Word i, or "" when i >= argc (the stage's word arrays hold argc
  // entries; reading past them would be another stage's data).
  func.func @sh_arg(%ctx: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %argc = layout.load %ctx, @shell_ctx::@argc : !llvm.ptr -> i64
    %in = arith.cmpi ult, %i, %argc : i64
    %r = scf.if %in -> (!llvm.ptr) {
      %argv = layout.load %ctx, @shell_ctx::@argv : !llvm.ptr -> !llvm.ptr
      %p = llvm.getelementptr %argv[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %v = llvm.load %p : !llvm.ptr -> !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      %e = llvm.mlir.addressof @m_empty : !llvm.ptr
      scf.yield %e : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Length of word i, 0 when i >= argc.
  func.func @sh_arglen(%ctx: !llvm.ptr, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %argc = layout.load %ctx, @shell_ctx::@argc : !llvm.ptr -> i64
    %in = arith.cmpi ult, %i, %argc : i64
    %r = scf.if %in -> (i64) {
      %lens = layout.load %ctx, @shell_ctx::@lens : !llvm.ptr -> !llvm.ptr
      %p = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Word i equals the NUL-terminated s (false when i >= argc, unless s
  // is "").
  func.func @sh_arg_is(%ctx: !llvm.ptr, %i: i64, %s: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %argc = func.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %in = arith.cmpi ult, %i, %argc : i64
    %r = scf.if %in -> (i1) {
      %n = func.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
      %m = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
      %same = arith.cmpi eq, %n, %m : i64
      %r2 = scf.if %same -> (i1) {
        %a = func.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %c = llvm.call @memcmp(%a, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %eq = arith.cmpi eq, %c, %z32 : i32
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.yield %r2 : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Word i as an unsigned number (sh_parse_u64): (value, 0), or (0,
  // -EINVAL) when it is malformed, over 64 bits or missing (i >= argc).
  func.func @sh_arg_u64(%ctx: !llvm.ptr, %i: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %out : i64, !llvm.ptr
    %a = func.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %al = func.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %e = func.call @sh_parse_u64(%a, %al, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v = llvm.load %out : !llvm.ptr -> i64
    return %v, %e : i64, i64
  }

  // Word i as a signed number: an optional '-' and a number sh_parse_u64
  // reads, within [-2^63, 2^63 - 1]: (value, 0) or (0, -EINVAL).
  func.func @sh_arg_i64(%ctx: !llvm.ptr, %i: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %imax = arith.constant 9223372036854775807 : i64
    %imin = arith.constant -9223372036854775808 : i64
    %minus = arith.constant 45 : i8
    %a = func.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = func.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %b = llvm.load %a : !llvm.ptr -> i8
    %some = arith.cmpi ugt, %n, %c1 : i64
    %ism = arith.cmpi eq, %b, %minus : i8
    %neg = arith.andi %some, %ism : i1
    %skip = arith.extui %neg : i1 to i64
    %p = llvm.getelementptr %a[%skip] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pn = arith.subi %n, %skip : i64
    %out = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %out : i64, !llvm.ptr
    %e = func.call @sh_parse_u64(%p, %pn, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v = llvm.load %out : !llvm.ptr -> i64
    %lim = arith.select %neg, %imin, %imax : i64
    %over = arith.cmpi ugt, %v, %lim : i64
    %e1 = arith.select %over, %einval, %c0 : i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %err = arith.select %bad, %e, %e1 : i64
    %nv = arith.subi %c0, %v : i64
    %sv = arith.select %neg, %nv, %v : i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %r = arith.select %ok, %sv, %c0 : i64
    return %r, %err : i64, i64
  }

  // Index of word i in a NUL-separated list of words ended by an empty
  // word, or -1 (also when i >= argc).  O(list).
  func.func @sh_arg_word(%ctx: !llvm.ptr, %i: i64, %list: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %argc = func.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %in = arith.cmpi ult, %i, %argc : i64
    %r = scf.if %in -> (i64) {
      %a = func.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %l = func.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
      %w:3 = scf.while (%p = %list, %k = %c0, %f = %cm1) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
        %m = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
        %more = arith.cmpi ne, %m, %c0 : i64
        %none = arith.cmpi slt, %f, %c0 : i64
        %go = arith.andi %more, %none : i1
        scf.condition(%go) %p, %k, %f : !llvm.ptr, i64, i64
      } do {
      ^bb0(%p2: !llvm.ptr, %k2: i64, %f2: i64):
        %m = llvm.call @strlen(%p2) : (!llvm.ptr) -> i64
        %samelen = arith.cmpi eq, %m, %l : i64
        %same = scf.if %samelen -> (i1) {
          %d = llvm.call @memcmp(%p2, %a, %l) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %eq = arith.cmpi eq, %d, %z32 : i32
          scf.yield %eq : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %f3 = arith.select %same, %k2, %f2 : i64
        %m1 = arith.addi %m, %c1 : i64
        %next = llvm.getelementptr %p2[%m1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %k3 = arith.addi %k2, %c1 : i64
        scf.yield %next, %k3, %f3 : !llvm.ptr, i64, i64
      }
      scf.yield %w#2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // Word k of a NUL-separated list (k below its length).  O(list).
  func.func @sh_word_nth(%list: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = scf.for %i = %c0 to %k step %c1 iter_args(%q = %list) -> (!llvm.ptr) : i64 {
      %m = llvm.call @strlen(%q) : (!llvm.ptr) -> i64
      %m1 = arith.addi %m, %c1 : i64
      %n = llvm.getelementptr %q[%m1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      scf.yield %n : !llvm.ptr
    }
    return %p : !llvm.ptr
  }

  // Words from..argc-1 joined by single blanks (and a newline when nl)
  // into a new heap buffer sized for them: (buffer, length), the caller
  // frees it; (null, -ENOMEM) without memory.  O(bytes).
  func.func @sh_arg_join(%ctx: !llvm.ptr, %from: i64, %nl: i1) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %sp = arith.constant 32 : i8
    %lf = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = func.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    // Every word and a separator after it (the last one's room holds the
    // newline), at least one byte.
    %total = scf.for %i = %from to %argc step %c1 iter_args(%t = %c1) -> (i64) : i64 {
      %l = func.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
      %t1 = arith.addi %t, %l : i64
      %t2 = arith.addi %t1, %c1 : i64
      scf.yield %t2 : i64
    }
    %buf = llvm.call @alloc(%total) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r:2 = scf.if %oom -> (!llvm.ptr, i64) {
      scf.yield %null, %enomem : !llvm.ptr, i64
    } else {
      %n = scf.for %i = %from to %argc step %c1 iter_args(%at = %c0) -> (i64) : i64 {
        %later = arith.cmpi ugt, %i, %from : i64
        %at1 = scf.if %later -> (i64) {
          %spp = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %sp, %spp : i8, !llvm.ptr
          %x = arith.addi %at, %c1 : i64
          scf.yield %x : i64
        } else {
          scf.yield %at : i64
        }
        %a = func.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %l = func.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
        %dst = llvm.getelementptr %buf[%at1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        "llvm.intr.memcpy"(%dst, %a, %l) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %at2 = arith.addi %at1, %l : i64
        scf.yield %at2 : i64
      }
      %len = scf.if %nl -> (i64) {
        %p = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %lf, %p : i8, !llvm.ptr
        %x = arith.addi %n, %c1 : i64
        scf.yield %x : i64
      } else {
        scf.yield %n : i64
      }
      scf.yield %buf, %len : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  // Words from..argc-1 joined by single blanks into buf (cap bytes);
  // bytes past cap are dropped.  The length (<= cap).  O(bytes).
  func.func @sh_arg_join_into(%ctx: !llvm.ptr, %from: i64, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %sp = arith.constant 32 : i8
    %argc = func.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %used = scf.for %i = %from to %argc step %c1 iter_args(%at = %c0) -> (i64) : i64 {
      %later = arith.cmpi ugt, %i, %from : i64
      %room0 = arith.cmpi ult, %at, %cap : i64
      %gap = arith.andi %later, %room0 : i1
      %at1 = scf.if %gap -> (i64) {
        %p = llvm.getelementptr %buf[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %sp, %p : i8, !llvm.ptr
        %a1 = arith.addi %at, %c1 : i64
        scf.yield %a1 : i64
      } else {
        scf.yield %at : i64
      }
      %a = func.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %al = func.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
      %room = arith.subi %cap, %at1 : i64
      %k = arith.minui %al, %room : i64
      %dst = llvm.getelementptr %buf[%at1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      "llvm.intr.memcpy"(%dst, %a, %k) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %at2 = arith.addi %at1, %k : i64
      scf.yield %at2 : i64
    }
    return %used : i64
  }

  // Subcommand k (an sh_arg_word index) is given with an argc in
  // [tbl[2k], tbl[2k + 1]] (an i64 table); false for k < 0.
  func.func @sh_arg_shape(%ctx: !llvm.ptr, %k: i64, %tbl: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %known = arith.cmpi sge, %k, %c0 : i64
    %r = scf.if %known -> (i1) {
      %argc = func.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
      %i = arith.muli %k, %c2 : i64
      %lp = llvm.getelementptr %tbl[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %hp = llvm.getelementptr %lp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %lo = llvm.load %lp : !llvm.ptr -> i64
      %hi = llvm.load %hp : !llvm.ptr -> i64
      %a = arith.cmpi uge, %argc, %lo : i64
      %b = arith.cmpi ule, %argc, %hi : i64
      %ok = arith.andi %a, %b : i1
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Unsigned decimal, or hex after 0x/0X; at most 64 bits.
  func.func @sh_parse_u64(%p: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.constant 0 : i64
    %d0 = arith.constant 48 : i64
    %d9 = arith.constant 57 : i64
    %la = arith.constant 97 : i64
    %lf = arith.constant 102 : i64
    %ua = arith.constant 65 : i64
    %uf = arith.constant 70 : i64
    %lx = arith.constant 120 : i64
    %ux = arith.constant 88 : i64
    %long = arith.cmpi ugt, %n, %c2 : i64
    %hex = scf.if %long -> (i1) {
      %b0p = llvm.getelementptr %p[0] : (!llvm.ptr) -> !llvm.ptr, i8
      %b1p = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i8
      %b0 = llvm.load %b0p : !llvm.ptr -> i8
      %b1 = llvm.load %b1p : !llvm.ptr -> i8
      %b0w = arith.extui %b0 : i8 to i64
      %b1w = arith.extui %b1 : i8 to i64
      %z = arith.cmpi eq, %b0w, %d0 : i64
      %x1 = arith.cmpi eq, %b1w, %lx : i64
      %x2 = arith.cmpi eq, %b1w, %ux : i64
      %x = arith.ori %x1, %x2 : i1
      %h = arith.andi %z, %x : i1
      scf.yield %h : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %start = arith.select %hex, %c2, %c0 : i64
    %base = arith.select %hex, %c16, %c10 : i64
    %empty = arith.cmpi uge, %start, %n : i64
    // (value, error)
    %res:2 = scf.for %i = %start to %n step %c1 iter_args(%v = %c0, %e = %ok) -> (i64, i64) : i64 {
      %bp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %bp : !llvm.ptr -> i8
      %bw = arith.extui %b : i8 to i64
      %isd0 = arith.cmpi uge, %bw, %d0 : i64
      %isd1 = arith.cmpi ule, %bw, %d9 : i64
      %isd = arith.andi %isd0, %isd1 : i1
      %isl0 = arith.cmpi uge, %bw, %la : i64
      %isl1 = arith.cmpi ule, %bw, %lf : i64
      %isl = arith.andi %isl0, %isl1 : i1
      %isu0 = arith.cmpi uge, %bw, %ua : i64
      %isu1 = arith.cmpi ule, %bw, %uf : i64
      %isu = arith.andi %isu0, %isu1 : i1
      %dd = arith.subi %bw, %d0 : i64
      %ld = arith.subi %bw, %la : i64
      %ld10 = arith.addi %ld, %c10 : i64
      %ud = arith.subi %bw, %ua : i64
      %ud10 = arith.addi %ud, %c10 : i64
      %letter = arith.ori %isl, %isu : i1
      %hexletter = arith.andi %letter, %hex : i1
      %valid = arith.ori %isd, %hexletter : i1
      %dl = arith.select %isl, %ld10, %ud10 : i64
      %digit = arith.select %isd, %dd, %dl : i64
      // Overflow: v * base + digit must fit in 64 bits (v * base itself
      // fits when v < 2^60 for hex or v <= floor((2^64 - 1) / 10)).
      %maxdiv = arith.constant 1844674407370955161 : i64
      %c60 = arith.constant 60 : i64
      %dec_over = arith.cmpi ugt, %v, %maxdiv : i64
      %top = arith.shrui %v, %c60 : i64
      %hex_over = arith.cmpi ne, %top, %c0 : i64
      %vb = arith.muli %v, %base : i64
      %nv = arith.addi %vb, %digit : i64
      %wrap = arith.cmpi ult, %nv, %vb : i64
      %ov0 = arith.select %hex, %hex_over, %dec_over : i1
      %ov = arith.ori %ov0, %wrap : i1
      %true = arith.constant true
      %notvalid = arith.xori %valid, %true : i1
      %fail = arith.ori %notvalid, %ov : i1
      %e2 = arith.select %fail, %einval, %e : i64
      scf.yield %nv, %e2 : i64, i64
    }
    %err = arith.select %empty, %einval, %res#1 : i64
    %good = arith.cmpi eq, %err, %c0 : i64
    scf.if %good {
      llvm.store %res#0, %out : i64, !llvm.ptr
    }
    return %err : i64
  }

  //===-- output -------------------------------------------------------------===//

  // Index of the first '\n' in p[from, to), or to. (vectorised, lib/text/swarscan.mlir)
  func.func private @find_nl(%p: !llvm.ptr, %from: i64, %to: i64) -> i64 {
    %nl = arith.constant 10 : i8
    %r = llvm.call @mem_find_byte(%p, %from, %to, %nl) : (!llvm.ptr, i64, i64, i8) -> i64
    return %r : i64
  }


  // Job number whose lines carry "[n] " (a background job), or 0.
  func.func private @prefix_num(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %job = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %job, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %bg = layout.load %job, @sh_job::@bg atomic acquire : !llvm.ptr -> i64
      %num = layout.load %job, @sh_job::@num : !llvm.ptr -> i64
      %isbg = arith.cmpi ne, %bg, %c0 : i64
      %v = arith.select %isbg, %num, %c0 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Session text: one sink record per piece (a line, at most 1024 bytes),
  // so lines of concurrent writers never interleave; while *bolp (at the
  // start of a line) and num != 0 a piece starts with "[num] ".  The
  // console takes log records (log) or session output; a pipe sink takes
  // the pieces under the session's @out_lock and counts them in @written.
  // 0, or the pipe's error (-EPIPE: its reader is gone).
  func.func private @sink_write(%s: !llvm.ptr, %num: i64, %log: i1, %bolp: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %c1024 = arith.constant 1024 : i64
    %c1056 = arith.constant 1056 : i64
    %lb = arith.constant 91 : i8
    %rb = arith.constant 93 : i8
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %hasnum = arith.cmpi ne, %num, %c0 : i64
    %out = layout.load %s, @sh_session::@out : !llvm.ptr -> !llvm.ptr
    %topipe = llvm.icmp "ne" %out, %null : !llvm.ptr
    %ol = layout.addr %s, @sh_session::@out_lock : !llvm.ptr
    scf.if %topipe {
      llvm.call @mutex_lock(%ol) : (!llvm.ptr) -> ()
    }
    %b = llvm.alloca %c1056 x i8 : (i64) -> !llvm.ptr
    %res:2 = scf.while (%pos = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %pos, %n : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %pos, %err : i64, i64
    } do {
    ^bb0(%pos2: i64, %e2: i64):
      %lim0 = arith.addi %pos2, %c1024 : i64
      %lim = arith.minui %lim0, %n : i64
      %i = func.call @find_nl(%p, %pos2, %lim) : (!llvm.ptr, i64, i64) -> i64
      %found = arith.cmpi ult, %i, %lim : i64
      %i1 = arith.addi %i, %c1 : i64
      %stop = arith.select %found, %i1, %lim : i64
      %len = arith.subi %stop, %pos2 : i64
      %bol = llvm.load %bolp : !llvm.ptr -> i64
      %atbol = arith.cmpi ne, %bol, %c0 : i64
      %pre = arith.andi %atbol, %hasnum : i1
      %at = scf.if %pre -> (i64) {
        llvm.store %lb, %b : i8, !llvm.ptr
        %d = llvm.getelementptr %b[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %k = llvm.call @fmt_u64(%d, %c24, %num, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
        %a1 = arith.addi %k, %c1 : i64
        %rp = llvm.getelementptr %b[%a1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %rb, %rp : i8, !llvm.ptr
        %spp = llvm.getelementptr %rp[1] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %sp, %spp : i8, !llvm.ptr
        %a2 = arith.addi %a1, %c2 : i64
        scf.yield %a2 : i64
      } else {
        scf.yield %c0 : i64
      }
      %dst = llvm.getelementptr %b[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src = llvm.getelementptr %p[%pos2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @memcpy(%dst, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %tot = arith.addi %at, %len : i64
      %e = scf.if %topipe -> (i64) {
        %w = llvm.call @pipe_write(%out, %b, %tot) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %bad = arith.cmpi slt, %w, %c0 : i64
        scf.if %bad {
        } else {
          %wp = layout.addr %s, @sh_session::@written : !llvm.ptr
          %old = llvm.atomicrmw add %wp, %tot release : !llvm.ptr, i64
        }
        %ev = arith.select %bad, %w, %c0 : i64
        scf.yield %ev : i64
      } else {
        scf.if %log {
          llvm.call @serial_log(%b, %tot) : (!llvm.ptr, i64) -> ()
        } else {
          llvm.call @serial_out(%b, %tot) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %c0 : i64
      }
      %li = arith.subi %stop, %c1 : i64
      %lp = llvm.getelementptr %p[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %last = llvm.load %lp : !llvm.ptr -> i8
      %isnl = arith.cmpi eq, %last, %nl : i8
      %nb = arith.extui %isnl : i1 to i64
      llvm.store %nb, %bolp : i64, !llvm.ptr
      scf.yield %stop, %e : i64, i64
    }
    scf.if %topipe {
      llvm.call @mutex_unlock(%ol) : (!llvm.ptr) -> ()
    }
    return %res#1 : i64
  }

  func.func @sh_session_say(%s: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %bolp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c1, %bolp : i64, !llvm.ptr
    %r = func.call @sink_write(%s, %c0, %f, %bolp, %p, %n) : (!llvm.ptr, i64, i1, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // A NUL-terminated message in the session's text.
  func.func private @say(%s: !llvm.ptr, %m: !llvm.ptr) {
    %n = llvm.call @strlen(%m) : (!llvm.ptr) -> i64
    %w = func.call @sh_session_say(%s, %m, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  // A stage's text in its session: a background job's lines carry "[n] "
  // and are log records on the console.
  func.func private @ctx_say(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    %num = func.call @prefix_num(%ctx) : (!llvm.ptr) -> i64
    %log = arith.cmpi ne, %num, %c0 : i64
    %bolp = layout.addr %ctx, @shell_ctx::@bol : !llvm.ptr
    %r = func.call @sink_write(%s, %num, %log, %bolp, %p, %n) : (!llvm.ptr, i64, i1, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Formatted text to the stage's text sink (its session); a gone reader
  // breaks the stage's output.
  func.func private @text_out(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %w = func.call @ctx_say(%ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %fail = arith.cmpi slt, %w, %c0 : i64
    scf.if %fail {
      layout.store %c1, %ctx, @shell_ctx::@broken : i64, !llvm.ptr
    }
    return %w : i64
  }


  // Text of an INT ("<decimal>\n") or OBJ ("0x<id> <size> bytes\n", or
  // "0x<id>\n" when the object is gone) record into out (at least 96
  // bytes); returns its length.
  func.func private @fmt_small(%type: i64, %data: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %nl = arith.constant 10 : i8
    %sp = arith.constant 32 : i8
    %zero = arith.constant 48 : i8
    %x = arith.constant 120 : i8
    %tint = layout.constant @REC_INT
    %v = llvm.load %data : !llvm.ptr -> i64
    %isint = arith.cmpi eq, %type, %tint : i64
    %k = scf.if %isint -> (i64) {
      %n = llvm.call @fmt_i64(%out, %c24, %v) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %n : i64
    } else {
      llvm.store %zero, %out : i8, !llvm.ptr
      %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %x, %o1 : i8, !llvm.ptr
      %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i8
      %h = llvm.call @fmt_u64(%o2, %c24, %v, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
      %at = arith.addi %h, %c2 : i64
      %st = llvm.call @store_default() : () -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %have = llvm.icmp "ne" %st, %null : !llvm.ptr
      %size = scf.if %have -> (i64) {
        %s = llvm.call @obj_size(%st, %v) : (!llvm.ptr, i64) -> i64
        scf.yield %s : i64
      } else {
        %cm1 = arith.constant -1 : i64
        scf.yield %cm1 : i64
      }
      %known = arith.cmpi sge, %size, %c0 : i64
      %at3 = scf.if %known -> (i64) {
        %sp1 = llvm.getelementptr %out[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %sp, %sp1 : i8, !llvm.ptr
        %at1 = arith.addi %at, %c1 : i64
        %dp = llvm.getelementptr %out[%at1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.call @fmt_u64(%dp, %c24, %size, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
        %at2 = arith.addi %at1, %d : i64
        %mb = llvm.mlir.addressof @m_bytes : !llvm.ptr
        %ml = llvm.call @strlen(%mb) : (!llvm.ptr) -> i64
        %bp = llvm.getelementptr %out[%at2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %y = llvm.call @memcpy(%bp, %mb, %ml) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %at4 = arith.addi %at2, %ml : i64
        scf.yield %at4 : i64
      } else {
        scf.yield %at : i64
      }
      scf.yield %at3 : i64
    }
    %np = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %np : i8, !llvm.ptr
    %r = arith.addi %k, %c1 : i64
    return %r : i64
  }

  // A text line and its newline to the text sink (one write up to 1023
  // bytes).
  func.func private @put_line(%ctx: !llvm.ptr, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1024 = arith.constant 1024 : i64
    %nl = arith.constant 10 : i8
    %short = arith.cmpi ult, %n, %c1024 : i64
    %r = scf.if %short -> (i64) {
      %b = llvm.alloca %c1024 x i8 : (i64) -> !llvm.ptr
      %x = llvm.call @memcpy(%b, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %e = llvm.getelementptr %b[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %nl, %e : i8, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      %w = func.call @text_out(%ctx, %b, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %w : i64
    } else {
      %w = func.call @text_out(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %w, %c0 : i64
      %w2 = scf.if %ok -> (i64) {
        %m = llvm.mlir.addressof @m_nl : !llvm.ptr
        %v = func.call @text_out(%ctx, %m, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %w : i64
      }
      scf.yield %w2 : i64
    }
    return %r : i64
  }

  // The bytes of span {id, off, len} to the text sink (store reads of 4 KiB),
  // then a newline when they do not end with one.
  func.func private @span_out(%ctx: !llvm.ptr, %data: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %nl = arith.constant 10 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %id = llvm.load %data : !llvm.ptr -> i64
    %op = llvm.getelementptr %data[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %off = llvm.load %op : !llvm.ptr -> i64
    %lp = llvm.getelementptr %data[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %len = llvm.load %lp : !llvm.ptr -> i64
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^ret(%enodev : i64), ^buf
  ^buf:
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nobuf, ^ret(%enomem : i64), ^copy
  ^copy:
    // (bytes done, error, last byte written, running)
    %res:4 = scf.while (%done = %c0, %err = %c0, %last = %nl, %go = %c1) : (i64, i64, i8, i64) -> (i64, i64, i8, i64) {
      %left = arith.subi %len, %done : i64
      %more = arith.cmpi ugt, %left, %c0 : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %running = arith.cmpi ne, %go, %c0 : i64
      %c = arith.andi %more, %ok : i1
      %c2 = arith.andi %c, %running : i1
      scf.condition(%c2) %done, %err, %last, %go : i64, i64, i8, i64
    } do {
    ^bb0(%d: i64, %e: i64, %l: i8, %g: i64):
      %left = arith.subi %len, %d : i64
      %k = arith.minui %left, %c4096 : i64
      %at = arith.addi %off, %d : i64
      %got = llvm.call @obj_read(%st, %id, %at, %buf, %k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %some = arith.cmpi sgt, %got, %c0 : i64
      %o:4 = scf.if %some -> (i64, i64, i8, i64) {
        %w = func.call @text_out(%ctx, %buf, %got) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %gm1 = arith.subi %got, %c1 : i64
        %bp = llvm.getelementptr %buf[%gm1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %d2 = arith.addi %d, %got : i64
        scf.yield %d2, %w, %b, %c1 : i64, i64, i8, i64
      } else {
        %neg = arith.cmpi slt, %got, %c0 : i64
        %e2 = arith.select %neg, %got, %c0 : i64
        scf.yield %d, %e2, %l, %c0 : i64, i64, i8, i64
      }
      scf.yield %o#0, %o#1, %o#2, %o#3 : i64, i64, i8, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %good = arith.cmpi eq, %res#1, %c0 : i64
    %open = arith.cmpi ne, %res#2, %nl : i8
    %addnl = arith.andi %good, %open : i1
    %r = scf.if %addnl -> (i64) {
      %m = llvm.mlir.addressof @m_nl : !llvm.ptr
      %v = func.call @text_out(%ctx, %m, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %res#1 : i64
    }
    cf.br ^ret(%r : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

  // A record as text at the stage's text sink.
  func.func private @format(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c96 = arith.constant 96 : i64
    %einval = arith.constant -22 : i64
    %tline = layout.constant @REC_LINE
    %ttext = layout.constant @REC_TEXT
    %tint = layout.constant @REC_INT
    %tobj = layout.constant @REC_OBJ
    %tspan = layout.constant @REC_SPAN
    %isline = arith.cmpi eq, %type, %tline : i64
    cf.cond_br %isline, ^line, ^t1
  ^line:
    %a = func.call @put_line(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%a : i64)
  ^t1:
    %istext = arith.cmpi eq, %type, %ttext : i64
    cf.cond_br %istext, ^text, ^t2
  ^text:
    %b = func.call @text_out(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%b : i64)
  ^t2:
    %isint = arith.cmpi eq, %type, %tint : i64
    %isobj = arith.cmpi eq, %type, %tobj : i64
    %small = arith.ori %isint, %isobj : i1
    cf.cond_br %small, ^small, ^t3
  ^small:
    %tmp = llvm.alloca %c96 x i8 : (i64) -> !llvm.ptr
    %k = func.call @fmt_small(%type, %data, %tmp) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %c = func.call @text_out(%ctx, %tmp, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%c : i64)
  ^t3:
    %isspan = arith.cmpi eq, %type, %tspan : i64
    cf.cond_br %isspan, ^span, ^ret(%einval : i64)
  ^span:
    %d = func.call @span_out(%ctx, %data) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%d : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // One record into a record pipe; a text payload over REC_MAX goes as
  // REC_TEXT pieces ahead of its last piece.
  func.func private @put_rec(%out: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %max = layout.constant @REC_MAX
    %tline = layout.constant @REC_LINE
    %ttext = layout.constant @REC_TEXT
    %isline = arith.cmpi eq, %type, %tline : i64
    %istext = arith.cmpi eq, %type, %ttext : i64
    %text = arith.ori %isline, %istext : i1
    // (offset, error)
    %res:2 = scf.while (%o = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
      %left = arith.subi %n, %o : i64
      %big = arith.cmpi ugt, %left, %max : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go0 = arith.andi %big, %ok : i1
      %go = arith.andi %go0, %text : i1
      scf.condition(%go) %o, %e : i64, i64
    } do {
    ^bb0(%o2: i64, %e2: i64):
      %p = llvm.getelementptr %data[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w = llvm.call @pipe_put(%out, %ttext, %p, %max) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %o3 = arith.addi %o2, %max : i64
      scf.yield %o3, %w : i64, i64
    }
    %ok = arith.cmpi eq, %res#1, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %p = llvm.getelementptr %data[%res#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left = arith.subi %n, %res#0 : i64
      %w = llvm.call @pipe_put(%out, %type, %p, %left) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %w : i64
    } else {
      scf.yield %res#1 : i64
    }
    return %r : i64
  }

  // A record to a fused successor's step; true when it takes no more.
  func.func private @deliver(%next: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    %done = layout.load %next, @shell_ctx::@done : !llvm.ptr -> i64
    %isdone = arith.cmpi ne, %done, %c0 : i64
    %r = scf.if %isdone -> (i1) {
      scf.yield %t : i1
    } else {
      %step = layout.load %next, @shell_ctx::@xf_step : !llvm.ptr -> !llvm.ptr
      %s = llvm.call %step(%next, %type, %data, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %stop = arith.cmpi ne, %s, %c0 : i64
      scf.if %stop {
        layout.store %c1, %next, @shell_ctx::@done : i64, !llvm.ptr
      }
      scf.yield %stop : i1
    }
    return %r : i1
  }

  // One record to wherever the stage's output goes: the fused successor, a
  // record pipe, or a text sink (formatted there).
  func.func private @emit(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %epipe = arith.constant -32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %brk = layout.load %ctx, @shell_ctx::@broken : !llvm.ptr -> i64
    %broken = arith.cmpi ne, %brk, %c0 : i64
    cf.cond_br %broken, ^ret(%epipe : i64), ^gate
  ^gate:
    %g = llvm.call @sh_job_gate(%ctx) : (!llvm.ptr) -> i64
    %gbad = arith.cmpi ne, %g, %c0 : i64
    cf.cond_br %gbad, ^fail(%g : i64), ^route
  ^route:
    %next = layout.load %ctx, @shell_ctx::@next : !llvm.ptr -> !llvm.ptr
    %fused = llvm.icmp "ne" %next, %null : !llvm.ptr
    cf.cond_br %fused, ^call, ^sink
  ^call:
    %stop = func.call @deliver(%next, %type, %data, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %stop, ^fail(%epipe : i64), ^ret(%c0 : i64)
  ^sink:
    %out = layout.load %ctx, @shell_ctx::@out : !llvm.ptr -> !llvm.ptr
    %rec = llvm.icmp "ne" %out, %null : !llvm.ptr
    cf.cond_br %rec, ^pipe, ^text
  ^pipe:
    %w = func.call @put_rec(%out, %type, %data, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %wbad = arith.cmpi slt, %w, %c0 : i64
    cf.cond_br %wbad, ^fail(%w : i64), ^ret(%c0 : i64)
  ^text:
    %f = func.call @format(%ctx, %type, %data, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^fail(%e: i64):
    layout.store %c1, %ctx, @shell_ctx::@broken : i64, !llvm.ptr
    cf.br ^ret(%e : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Emits the pending partial line (REC_TEXT); 0, or the error of a gone
  // or cancelled consumer.
  func.func @sh_flush(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %epipe = arith.constant -32 : i64
    %ttext = layout.constant @REC_TEXT
    %n = layout.load %ctx, @shell_ctx::@fill : !llvm.ptr -> i64
    layout.store %c0, %ctx, @shell_ctx::@fill : i64, !llvm.ptr
    %some = arith.cmpi ne, %n, %c0 : i64
    %r = scf.if %some -> (i64) {
      %buf = layout.addr %ctx, @shell_ctx::@buf : !llvm.ptr
      %e = func.call @emit(%ctx, %ttext, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      %brk = layout.load %ctx, @shell_ctx::@broken : !llvm.ptr -> i64
      %broken = arith.cmpi ne, %brk, %c0 : i64
      %v = arith.select %broken, %epipe, %c0 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Text into the line buffer; each complete line is emitted as REC_LINE,
  // a full buffer without a newline as REC_TEXT.
  func.func @sh_write(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c1024 = arith.constant 1024 : i64
    %epipe = arith.constant -32 : i64
    %tline = layout.constant @REC_LINE
    %ttext = layout.constant @REC_TEXT
    %buf = layout.addr %ctx, @shell_ctx::@buf : !llvm.ptr
    %res:2 = scf.while (%pos = %c0, %err = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %pos, %n : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %pos, %err : i64, i64
    } do {
    ^bb0(%pos2: i64, %e2: i64):
      %fill = layout.load %ctx, @shell_ctx::@fill : !llvm.ptr -> i64
      %room = arith.subi %c1024, %fill : i64
      %lim0 = arith.addi %pos2, %room : i64
      %lim = arith.minui %lim0, %n : i64
      %i = func.call @find_nl(%p, %pos2, %lim) : (!llvm.ptr, i64, i64) -> i64
      %found = arith.cmpi ult, %i, %lim : i64
      %seg = arith.subi %i, %pos2 : i64
      %dst = llvm.getelementptr %buf[%fill] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src = llvm.getelementptr %p[%pos2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x = llvm.call @memcpy(%dst, %src, %seg) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %fill2 = arith.addi %fill, %seg : i64
      %o:2 = scf.if %found -> (i64, i64) {
        layout.store %c0, %ctx, @shell_ctx::@fill : i64, !llvm.ptr
        %e = func.call @emit(%ctx, %tline, %buf, %fill2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1, %e : i64, i64
      } else {
        %full = arith.cmpi eq, %fill2, %c1024 : i64
        %e = scf.if %full -> (i64) {
          layout.store %c0, %ctx, @shell_ctx::@fill : i64, !llvm.ptr
          %v = func.call @emit(%ctx, %ttext, %buf, %fill2) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %v : i64
        } else {
          layout.store %fill2, %ctx, @shell_ctx::@fill : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %lim, %e : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    %brk = layout.load %ctx, @shell_ctx::@broken : !llvm.ptr -> i64
    %broken = arith.cmpi ne, %brk, %c0 : i64
    %ok = arith.cmpi eq, %res#1, %c0 : i64
    %gone = arith.andi %broken, %ok : i1
    %v = arith.select %gone, %epipe, %res#1 : i64
    return %v : i64
  }

  // A typed record, after the pending text (so the order is kept).
  func.func @sh_emit(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %f = func.call @sh_flush(%ctx) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %f, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %e = func.call @emit(%ctx, %type, %data, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %f : i64
    }
    return %r : i64
  }

  func.func @sh_emit_int(%ctx: !llvm.ptr, %v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %t = layout.constant @REC_INT
    %p = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %v, %p : i64, !llvm.ptr
    %r = func.call @sh_emit(%ctx, %t, %p, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @sh_emit_obj(%ctx: !llvm.ptr, %id: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %t = layout.constant @REC_OBJ
    %p = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %id, %p : i64, !llvm.ptr
    %r = func.call @sh_emit(%ctx, %t, %p, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @sh_emit_span(%ctx: !llvm.ptr, %id: i64, %off: i64, %len: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %c24 = arith.constant 24 : i64
    %t = layout.constant @REC_SPAN
    %p = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %id, %p : i64, !llvm.ptr
    %p1 = llvm.getelementptr %p[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %off, %p1 : i64, !llvm.ptr
    %p2 = llvm.getelementptr %p[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %len, %p2 : i64, !llvm.ptr
    %r = func.call @sh_emit(%ctx, %t, %p, %c24) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @sh_putc(%ctx: !llvm.ptr, %c: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    llvm.store %c, %b : i8, !llvm.ptr
    %r = func.call @sh_write(%ctx, %b, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @sh_puts(%ctx: !llvm.ptr, %s: !llvm.ptr) -> i64 {
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = func.call @sh_write(%ctx, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // `count` (<= 0: none) pad bytes, written 64 at a time.
  func.func private @put_pad(%ctx: !llvm.ptr, %pad: i8, %count: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %some = arith.cmpi sgt, %count, %c0 : i64
    %first = arith.minsi %count, %c64 : i64
    %fill = arith.select %some, %first, %c0 : i64
    "llvm.intr.memset"(%buf, %pad, %fill) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %r:2 = scf.while (%left = %count, %e = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi sgt, %left, %c0 : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %left, %e : i64, i64
    } do {
    ^bb0(%l: i64, %e2: i64):
      %k = arith.minsi %l, %c64 : i64
      %w = func.call @sh_write(%ctx, %buf, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %l2 = arith.subi %l, %k : i64
      scf.yield %l2, %w : i64, i64
    }
    return %r#1 : i64
  }

  // v in `base`, right-aligned to `width` with `pad` bytes.
  func.func private @put_num(%ctx: !llvm.ptr, %v: i64, %base: i64, %width: i64, %pad: i8) -> i64 {
    %c24 = arith.constant 24 : i64
    %buf = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @fmt_u64(%buf, %c24, %v, %base) : (!llvm.ptr, i64, i64, i64) -> i64
    %fill = arith.subi %width, %n : i64
    %x = func.call @put_pad(%ctx, %pad, %fill) : (!llvm.ptr, i8, i64) -> i64
    %r = func.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @sh_putu(%ctx: !llvm.ptr, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %sp = arith.constant 32 : i8
    %r = func.call @put_num(%ctx, %v, %c10, %c0, %sp) : (!llvm.ptr, i64, i64, i64, i8) -> i64
    return %r : i64
  }

  func.func @sh_puti(%ctx: !llvm.ptr, %v: i64) -> i64 {
    %c24 = arith.constant 24 : i64
    %buf = llvm.alloca %c24 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @fmt_i64(%buf, %c24, %v) : (!llvm.ptr, i64, i64) -> i64
    %r = func.call @sh_write(%ctx, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @sh_puthex(%ctx: !llvm.ptr, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %sp = arith.constant 32 : i8
    %r = func.call @put_num(%ctx, %v, %c16, %c0, %sp) : (!llvm.ptr, i64, i64, i64, i8) -> i64
    return %r : i64
  }

  func.func @sh_putpad(%ctx: !llvm.ptr, %v: i64, %width: i64, %pad: i8) -> i64 {
    %c10 = arith.constant 10 : i64
    %r = func.call @put_num(%ctx, %v, %c10, %width, %pad) : (!llvm.ptr, i64, i64, i64, i8) -> i64
    return %r : i64
  }

  func.func @sh_puts_pad(%ctx: !llvm.ptr, %s: !llvm.ptr, %width: i64) -> i64 {
    %sp = arith.constant 32 : i8
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = func.call @sh_write(%ctx, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %fill = arith.subi %width, %n : i64
    %x = func.call @put_pad(%ctx, %sp, %fill) : (!llvm.ptr, i8, i64) -> i64
    return %r : i64
  }

  // v in lower-case hex, zero-padded to at least `width` digits.
  func.func @sh_puthexpad(%ctx: !llvm.ptr, %v: i64, %width: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %zero = arith.constant 48 : i8
    %r = func.call @put_num(%ctx, %v, %c16, %width, %zero) : (!llvm.ptr, i64, i64, i64, i8) -> i64
    return %r : i64
  }

  // v / unit "." (v mod unit) zero-padded to `digits` (unit = 10^digits).
  func.func @sh_putfrac(%ctx: !llvm.ptr, %v: i64, %unit: i64, %digits: i64) -> i64 {
    %dot = arith.constant 46 : i8
    %zero = arith.constant 48 : i8
    %q = arith.divui %v, %unit : i64
    %m = arith.remui %v, %unit : i64
    %a = func.call @sh_putu(%ctx, %q) : (!llvm.ptr, i64) -> i64
    %b = func.call @sh_putc(%ctx, %dot) : (!llvm.ptr, i8) -> i64
    %r = func.call @sh_putpad(%ctx, %m, %digits, %zero) : (!llvm.ptr, i64, i64, i8) -> i64
    return %r : i64
  }

  //===-- input ---------------------------------------------------------------===//

  // The next input record into the context's record buffer: its type (*n
  // its length), 0 at the end of input (or without input), or an error.
  func.func private @next_rec(%ctx: !llvm.ptr, %np: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %max = layout.constant @REC_MAX
    %null = llvm.mlir.zero : !llvm.ptr
    %in = layout.load %ctx, @shell_ctx::@in : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %in, %null : !llvm.ptr
    cf.cond_br %none, ^ret(%c0 : i64), ^gate
  ^gate:
    %g = llvm.call @sh_job_gate(%ctx) : (!llvm.ptr) -> i64
    %gbad = arith.cmpi ne, %g, %c0 : i64
    cf.cond_br %gbad, ^ret(%g : i64), ^buf
  ^buf:
    %rb0 = layout.load %ctx, @shell_ctx::@rbuf : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %rb0, %null : !llvm.ptr
    cf.cond_br %have, ^get(%rb0 : !llvm.ptr), ^alloc
  ^alloc:
    %rb1 = llvm.call @alloc(%max) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %rb1, %null : !llvm.ptr
    layout.store %rb1, %ctx, @shell_ctx::@rbuf : !llvm.ptr, !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^get(%rb1 : !llvm.ptr)
  ^get(%rb: !llvm.ptr):
    %t = llvm.call @pipe_get(%in, %rb, %max, %np) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^ret(%t : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Appends p[0, n) to the line being assembled (buffer doubles from 256).
  func.func private @lappend(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %len = layout.load %ctx, @shell_ctx::@llen : !llvm.ptr -> i64
    %cap = layout.load %ctx, @shell_ctx::@lcap : !llvm.ptr -> i64
    %need = arith.addi %len, %n : i64
    %grow = arith.cmpi ugt, %need, %cap : i64
    cf.cond_br %grow, ^grow, ^copy
  ^grow:
    %c0cap = arith.maxui %cap, %c256 : i64
    %ncap = scf.while (%c = %c0cap) : (i64) -> i64 {
      %small = arith.cmpi ult, %c, %need : i64
      scf.condition(%small) %c : i64
    } do {
    ^bb0(%c2: i64):
      %d = arith.shli %c2, %c1 : i64
      scf.yield %d : i64
    }
    %nb = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %nb, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%enomem : i64), ^move
  ^move:
    %ob = layout.load %ctx, @shell_ctx::@lbuf : !llvm.ptr -> !llvm.ptr
    %x = llvm.call @memcpy(%nb, %ob, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%ob) : (!llvm.ptr) -> ()
    layout.store %nb, %ctx, @shell_ctx::@lbuf : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %ctx, @shell_ctx::@lcap : i64, !llvm.ptr
    cf.br ^copy
  ^copy:
    %b = layout.load %ctx, @shell_ctx::@lbuf : !llvm.ptr -> !llvm.ptr
    %d = llvm.getelementptr %b[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %y = llvm.call @memcpy(%d, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %need, %ctx, @shell_ctx::@llen : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Completes a line from p[0, n): the assembled line when one is pending,
  // else p itself; calls fn(arg, ctx, line, len, kind).
  func.func private @line_done(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64, %fn: !llvm.ptr, %arg: !llvm.ptr, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %len = layout.load %ctx, @shell_ctx::@llen : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %len, %c0 : i64
    cf.cond_br %empty, ^direct, ^join
  ^direct:
    %r1 = llvm.call %fn(%arg, %ctx, %p, %n, %kind) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%r1 : i64)
  ^join:
    %e = func.call @lappend(%ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    cf.cond_br %bad, ^ret(%e : i64), ^call
  ^call:
    %b = layout.load %ctx, @shell_ctx::@lbuf : !llvm.ptr -> !llvm.ptr
    %l = layout.load %ctx, @shell_ctx::@llen : !llvm.ptr -> i64
    layout.store %c0, %ctx, @shell_ctx::@llen : i64, !llvm.ptr
    %r2 = llvm.call %fn(%arg, %ctx, %b, %l, %kind) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%r2 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The lines of span {id, off, len} (store reads of 4 KiB); its last line
  // ends the span even without a newline.
  func.func private @span_lines(%ctx: !llvm.ptr, %data: !llvm.ptr, %fn: !llvm.ptr, %arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %id = llvm.load %data : !llvm.ptr -> i64
    %op = llvm.getelementptr %data[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %off = llvm.load %op : !llvm.ptr -> i64
    %lp = llvm.getelementptr %data[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %len = llvm.load %lp : !llvm.ptr -> i64
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^ret(%enodev : i64), ^buf
  ^buf:
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nobuf, ^ret(%enomem : i64), ^read(%c0, %c0 : i64, i64)
  ^read(%done: i64, %err: i64):
    %left = arith.subi %len, %done : i64
    %more = arith.cmpi ugt, %left, %c0 : i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %go = arith.andi %more, %ok : i1
    cf.cond_br %go, ^chunk, ^tail(%err : i64)
  ^chunk:
    %k = arith.minui %left, %c4096 : i64
    %at = arith.addi %off, %done : i64
    %got = llvm.call @obj_read(%st, %id, %at, %buf, %k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %some = arith.cmpi sgt, %got, %c0 : i64
    cf.cond_br %some, ^split(%c0 : i64), ^short
  ^short:
    %neg = arith.cmpi slt, %got, %c0 : i64
    %e2 = arith.select %neg, %got, %c0 : i64
    cf.br ^tail(%e2 : i64)
  ^split(%s: i64):
    %inchunk = arith.cmpi ult, %s, %got : i64
    %d2 = arith.addi %done, %got : i64
    cf.cond_br %inchunk, ^piece, ^read(%d2, %c0 : i64, i64)
  ^piece:
    %i = func.call @find_nl(%buf, %s, %got) : (!llvm.ptr, i64, i64) -> i64
    %found = arith.cmpi ult, %i, %got : i64
    %sp = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %pl = arith.subi %i, %s : i64
    cf.cond_br %found, ^line, ^rest
  ^line:
    %r = func.call @line_done(%ctx, %sp, %pl, %fn, %arg, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %rok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %rok, ^split(%i1 : i64), ^tail(%r : i64)
  ^rest:
    %e = func.call @lappend(%ctx, %sp, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %eok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %eok, ^read(%d2, %c0 : i64, i64), ^tail(%e : i64)
  ^tail(%te: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %tok = arith.cmpi eq, %te, %c0 : i64
    %pending = layout.load %ctx, @shell_ctx::@llen : !llvm.ptr -> i64
    %has = arith.cmpi ne, %pending, %c0 : i64
    %last = arith.andi %tok, %has : i1
    cf.cond_br %last, ^lastline, ^ret(%te : i64)
  ^lastline:
    %b = layout.load %ctx, @shell_ctx::@lbuf : !llvm.ptr -> !llvm.ptr
    layout.store %c0, %ctx, @shell_ctx::@llen : i64, !llvm.ptr
    %r3 = llvm.call %fn(%arg, %ctx, %b, %pending, %c0) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%r3 : i64)
  ^ret(%rv: i64):
    return %rv : i64
  }

  func.func @sh_lines(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64, %fn: !llvm.ptr, %arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c96 = arith.constant 96 : i64
    %einval = arith.constant -22 : i64
    %tline = layout.constant @REC_LINE
    %ttext = layout.constant @REC_TEXT
    %tint = layout.constant @REC_INT
    %tobj = layout.constant @REC_OBJ
    %tspan = layout.constant @REC_SPAN
    %isline = arith.cmpi eq, %type, %tline : i64
    cf.cond_br %isline, ^line, ^t1
  ^line:
    %a = func.call @line_done(%ctx, %data, %n, %fn, %arg, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%a : i64)
  ^t1:
    %istext = arith.cmpi eq, %type, %ttext : i64
    cf.cond_br %istext, ^text, ^t2
  ^text:
    %b = func.call @lappend(%ctx, %data, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%b : i64)
  ^t2:
    %isint = arith.cmpi eq, %type, %tint : i64
    %isobj = arith.cmpi eq, %type, %tobj : i64
    %small = arith.ori %isint, %isobj : i1
    cf.cond_br %small, ^small, ^t3
  ^small:
    %tmp = llvm.alloca %c96 x i8 : (i64) -> !llvm.ptr
    %k = func.call @fmt_small(%type, %data, %tmp) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %k1 = arith.subi %k, %c1 : i64
    %c = func.call @line_done(%ctx, %tmp, %k1, %fn, %arg, %c1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%c : i64)
  ^t3:
    %isspan = arith.cmpi eq, %type, %tspan : i64
    cf.cond_br %isspan, ^span, ^ret(%einval : i64)
  ^span:
    %d = func.call @span_lines(%ctx, %data, %fn, %arg) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    cf.br ^ret(%d : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @sh_lines_end(%ctx: !llvm.ptr, %fn: !llvm.ptr, %arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %len = layout.load %ctx, @shell_ctx::@llen : !llvm.ptr -> i64
    %has = arith.cmpi ne, %len, %c0 : i64
    %r = scf.if %has -> (i64) {
      %b = layout.load %ctx, @shell_ctx::@lbuf : !llvm.ptr -> !llvm.ptr
      layout.store %c0, %ctx, @shell_ctx::@llen : i64, !llvm.ptr
      %v = llvm.call %fn(%arg, %ctx, %b, %len, %c2) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  //===-- transforms ------------------------------------------------------------===//

  // The record loop of a stage that is a transform on its own.
  func.func private @xf_loop(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %step = layout.load %ctx, @shell_ctx::@xf_step : !llvm.ptr -> !llvm.ptr
    scf.while : () -> () {
      %t = func.call @next_rec(%ctx, %np) : (!llvm.ptr, !llvm.ptr) -> i64
      %got = arith.cmpi sgt, %t, %c0 : i64
      %go = scf.if %got -> (i1) {
        %n = llvm.load %np : !llvm.ptr -> i64
        %rb = layout.load %ctx, @shell_ctx::@rbuf : !llvm.ptr -> !llvm.ptr
        %r = llvm.call %step(%ctx, %t, %rb, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %more = arith.cmpi eq, %r, %c0 : i64
        scf.yield %more : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go)
    } do {
      scf.yield
    }
    return
  }

  func.func @sh_xf(%ctx: !llvm.ptr, %step: !llvm.ptr, %end: !llvm.ptr, %state: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %step, %ctx, @shell_ctx::@xf_step : !llvm.ptr, !llvm.ptr
    layout.store %end, %ctx, @shell_ctx::@xf_end : !llvm.ptr, !llvm.ptr
    layout.store %state, %ctx, @shell_ctx::@xf_state : !llvm.ptr, !llvm.ptr
    %setup = layout.load %ctx, @shell_ctx::@setup : !llvm.ptr -> i64
    %only = arith.cmpi ne, %setup, %c0 : i64
    %r = scf.if %only -> (i64) {
      layout.store %c1, %ctx, @shell_ctx::@ready : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      func.call @xf_loop(%ctx) : (!llvm.ptr) -> ()
      %st = llvm.call %end(%ctx) : !llvm.ptr, (!llvm.ptr) -> i64
      scf.yield %st : i64
    }
    return %r : i64
  }

  func.func @sh_xf_state(%ctx: !llvm.ptr) -> !llvm.ptr {
    %s = layout.load %ctx, @shell_ctx::@xf_state : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }

  //===-- errors --------------------------------------------------------------===//

  // Name of a negative errno (-1 .. -133, the Linux numbering every guest
  // module returns), or null.  O(1): one slot of @errnames.
  func.func @sh_errname(%err: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c133 = arith.constant 133 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %pos = arith.subi %c0, %err : i64
    // Unsigned: err >= 0 wraps to a large pos.
    %inr = arith.cmpi ule, %pos, %c133 : i64
    %r = scf.if %inr -> (!llvm.ptr) {
      %names = llvm.mlir.addressof @errnames : !llvm.ptr
      %o = arith.muli %pos, %c16 : i64
      %np = llvm.getelementptr %names[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %np : !llvm.ptr -> i8
      %named = arith.cmpi ne, %b, %z8 : i8
      %v = arith.select %named, %np, %null : !llvm.ptr
      scf.yield %v : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // "<msg>: <name>\n" (or "error -<n>"), msg cut to 80 bytes, into line
  // (at least 128 bytes); returns the length.
  func.func private @fail_line(%line: !llvm.ptr, %msg: !llvm.ptr, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c24 = arith.constant 24 : i64
    %c80 = arith.constant 80 : i64
    %ml0 = llvm.call @strlen(%msg) : (!llvm.ptr) -> i64
    %ml = arith.minui %ml0, %c80 : i64
    %a = llvm.call @memcpy(%line, %msg, %ml) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %colon = arith.constant 58 : i8
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %p0 = llvm.getelementptr %line[%ml] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %colon, %p0 : i8, !llvm.ptr
    %p1 = llvm.getelementptr %p0[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %sp, %p1 : i8, !llvm.ptr
    %at = arith.addi %ml, %c2 : i64
    %name = func.call @sh_errname(%err) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %unknown = llvm.icmp "eq" %name, %null : !llvm.ptr
    %end = scf.if %unknown -> (i64) {
      %e = llvm.mlir.addressof @m_error : !llvm.ptr
      %el = llvm.call @strlen(%e) : (!llvm.ptr) -> i64
      %dst = llvm.getelementptr %line[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.call @memcpy(%dst, %e, %el) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %at2 = arith.addi %at, %el : i64
      %neg = arith.cmpi slt, %err, %c0 : i64
      %minus = arith.constant 45 : i8
      %mp = llvm.getelementptr %line[%at2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %minus, %mp : i8, !llvm.ptr
      %one = arith.select %neg, %c1, %c0 : i64
      %at4 = arith.addi %at2, %one : i64
      %mag0 = arith.subi %c0, %err : i64
      %mag = arith.select %neg, %mag0, %err : i64
      %np = llvm.getelementptr %line[%at4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.call @fmt_u64(%np, %c24, %mag, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
      %at5 = arith.addi %at4, %d : i64
      scf.yield %at5 : i64
    } else {
      %nl0 = llvm.call @strlen(%name) : (!llvm.ptr) -> i64
      %dst = llvm.getelementptr %line[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.call @memcpy(%dst, %name, %nl0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %at2 = arith.addi %at, %nl0 : i64
      scf.yield %at2 : i64
    }
    %ep = llvm.getelementptr %line[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %ep : i8, !llvm.ptr
    %total = arith.addi %end, %c1 : i64
    return %total : i64
  }

  // "<msg>: <name>" in the stage's session after its pending output (also
  // when the stage's output is a pipe: errors are the session's text);
  // returns status 1.
  func.func @sh_fail(%ctx: !llvm.ptr, %msg: !llvm.ptr, %err: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c128 = arith.constant 128 : i64
    %x = func.call @sh_flush(%ctx) : (!llvm.ptr) -> i64
    %line = llvm.alloca %c128 x i8 : (i64) -> !llvm.ptr
    %n = func.call @fail_line(%line, %msg, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %w = func.call @ctx_say(%ctx, %line, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %c1 : i64
  }

  // The usage line msg in the stage's session; returns status 2.
  func.func @sh_usage(%ctx: !llvm.ptr, %msg: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %x = func.call @sh_flush(%ctx) : (!llvm.ptr) -> i64
    %n = llvm.call @strlen(%msg) : (!llvm.ptr) -> i64
    %a = func.call @ctx_say(%ctx, %msg, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    %b = func.call @ctx_say(%ctx, %nl, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %c2 : i64
  }

  // Whole contents of the object named by word i (0x hex or decimal id) in
  // the default store: 0 with *buf (heap, caller frees) and *len set, or a
  // reported failure (status 1, or 2 for a bad id).  O(size).
  func.func @sh_obj_load(%ctx: !llvm.ptr, %i: i64, %buf_out: !llvm.ptr, %len_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %eio = arith.constant -5 : i64
    %what = llvm.mlir.addressof @m_objarg : !llvm.ptr
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %a = func.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %al = func.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %pe = func.call @sh_parse_u64(%a, %al, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %pe, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = func.call @sh_fail(%ctx, %what, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %c2 : i64
    } else {
      %id = llvm.load %idp : !llvm.ptr -> i64
      %st = llvm.call @store_default() : () -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
      %r2 = scf.if %nost -> (i64) {
        %f = func.call @sh_fail(%ctx, %what, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %size = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
        %missing = arith.cmpi slt, %size, %c0 : i64
        %r3 = scf.if %missing -> (i64) {
          %f = func.call @sh_fail(%ctx, %what, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        } else {
          %cap = arith.maxui %size, %c1 : i64
          %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
          %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
          %r4 = scf.if %oom -> (i64) {
            %f = func.call @sh_fail(%ctx, %what, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %f : i64
          } else {
            %got = llvm.call @obj_read(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            %short = arith.cmpi ne, %got, %size : i64
            %r5 = scf.if %short -> (i64) {
              llvm.call @free(%buf) : (!llvm.ptr) -> ()
              %neg = arith.cmpi slt, %got, %c0 : i64
              %err = arith.select %neg, %got, %eio : i64
              %f = func.call @sh_fail(%ctx, %what, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
              scf.yield %f : i64
            } else {
              llvm.store %buf, %buf_out : !llvm.ptr, !llvm.ptr
              llvm.store %size, %len_out : i64, !llvm.ptr
              scf.yield %c0 : i64
            }
            scf.yield %r5 : i64
          }
          scf.yield %r4 : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  //===-- running command lines --------------------------------------------------===//

  func.func @sh_ctx_free(%ctx: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %ctx, %null : !llvm.ptr
    scf.if %has {
      %rb = layout.load %ctx, @shell_ctx::@rbuf : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%rb) : (!llvm.ptr) -> ()
      %lb = layout.load %ctx, @shell_ctx::@lbuf : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%lb) : (!llvm.ptr) -> ()
      llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    }
    return
  }

  // Closes the pipe ends this stage owns.
  func.func private @close_ends(%ctx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %own = layout.load %ctx, @shell_ctx::@own : !llvm.ptr -> i64
    %oin = arith.andi %own, %c1 : i64
    %oout = arith.andi %own, %c2 : i64
    %ownin = arith.cmpi ne, %oin, %c0 : i64
    %ownout = arith.cmpi ne, %oout, %c0 : i64
    scf.if %ownout {
      %out = layout.load %ctx, @shell_ctx::@out : !llvm.ptr -> !llvm.ptr
      llvm.call @pipe_close_write(%out) : (!llvm.ptr) -> ()
    }
    scf.if %ownin {
      %in = layout.load %ctx, @shell_ctx::@in : !llvm.ptr -> !llvm.ptr
      llvm.call @pipe_close_read(%in) : (!llvm.ptr) -> ()
    }
    return
  }

  // True when the stage must not start: its job was cancelled (also after
  // waiting at the gate of a job stopped before the stage started).
  func.func private @cancelled_before(%ctx: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %g = llvm.call @sh_job_gate(%ctx) : (!llvm.ptr) -> i64
    %r = arith.cmpi ne, %g, %c0 : i64
    return %r : i1
  }

  // A stage on its own: run the command, deliver its output, close the
  // pipe ends it owns.
  func.func private @stage_main(%ctx: !llvm.ptr) -> i64 {
    %c130 = arith.constant 130 : i64
    %skip = func.call @cancelled_before(%ctx) : (!llvm.ptr) -> i1
    %st = scf.if %skip -> (i64) {
      scf.yield %c130 : i64
    } else {
      %fn = layout.load %ctx, @shell_ctx::@fn : !llvm.ptr -> !llvm.ptr
      %s = llvm.call %fn(%ctx) : !llvm.ptr, (!llvm.ptr) -> i64
      %f = func.call @sh_flush(%ctx) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    layout.store %st, %ctx, @shell_ctx::@status : i64, !llvm.ptr
    func.call @close_ends(%ctx) : (!llvm.ptr) -> ()
    return %st : i64
  }

  // Fused transforms head -> next -> ...: every command sets up its
  // transform (a usage error ends that stage at once), the head's input
  // records drive the chain by direct calls, then each stage's end runs
  // in order (what an end emits still reaches the stages after it).
  func.func private @group_main(%head: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c130 = arith.constant 130 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %skip = func.call @cancelled_before(%head) : (!llvm.ptr) -> i1
    cf.cond_br %skip, ^cancel(%head : !llvm.ptr), ^setup(%head : !llvm.ptr)
  ^cancel(%cc: !llvm.ptr):
    layout.store %c130, %cc, @shell_ctx::@status : i64, !llvm.ptr
    func.call @close_ends(%cc) : (!llvm.ptr) -> ()
    %cn = layout.load %cc, @shell_ctx::@next : !llvm.ptr -> !llvm.ptr
    %cmore = llvm.icmp "ne" %cn, %null : !llvm.ptr
    cf.cond_br %cmore, ^cancel(%cn : !llvm.ptr), ^ret(%c130 : i64)
  ^setup(%c: !llvm.ptr):
    layout.store %c1, %c, @shell_ctx::@setup : i64, !llvm.ptr
    %fn = layout.load %c, @shell_ctx::@fn : !llvm.ptr -> !llvm.ptr
    %s = llvm.call %fn(%c) : !llvm.ptr, (!llvm.ptr) -> i64
    layout.store %c0, %c, @shell_ctx::@setup : i64, !llvm.ptr
    %ready = layout.load %c, @shell_ctx::@ready : !llvm.ptr -> i64
    %notready = arith.cmpi eq, %ready, %c0 : i64
    scf.if %notready {
      layout.store %s, %c, @shell_ctx::@status : i64, !llvm.ptr
      layout.store %c1, %c, @shell_ctx::@done : i64, !llvm.ptr
    }
    %n = layout.load %c, @shell_ctx::@next : !llvm.ptr -> !llvm.ptr
    %more = llvm.icmp "ne" %n, %null : !llvm.ptr
    cf.cond_br %more, ^setup(%n : !llvm.ptr), ^run
  ^run:
    %hr = layout.load %head, @shell_ctx::@ready : !llvm.ptr -> i64
    %hready = arith.cmpi ne, %hr, %c0 : i64
    scf.if %hready {
      func.call @xf_loop(%head) : (!llvm.ptr) -> ()
    }
    cf.br ^end(%head : !llvm.ptr)
  ^end(%e: !llvm.ptr):
    %er = layout.load %e, @shell_ctx::@ready : !llvm.ptr -> i64
    %eready = arith.cmpi ne, %er, %c0 : i64
    scf.if %eready {
      %endfn = layout.load %e, @shell_ctx::@xf_end : !llvm.ptr -> !llvm.ptr
      %st = llvm.call %endfn(%e) : !llvm.ptr, (!llvm.ptr) -> i64
      %f = func.call @sh_flush(%e) : (!llvm.ptr) -> i64
      layout.store %st, %e, @shell_ctx::@status : i64, !llvm.ptr
      layout.store %c1, %e, @shell_ctx::@done : i64, !llvm.ptr
    }
    func.call @close_ends(%e) : (!llvm.ptr) -> ()
    %en = layout.load %e, @shell_ctx::@next : !llvm.ptr -> !llvm.ptr
    %emore = llvm.icmp "ne" %en, %null : !llvm.ptr
    cf.cond_br %emore, ^end(%en : !llvm.ptr), ^last(%e : !llvm.ptr)
  ^last(%tail: !llvm.ptr):
    %ts = layout.load %tail, @shell_ctx::@status : !llvm.ptr -> i64
    cf.br ^ret(%ts : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Task body of a stage or fused group.
  func.func private @stage_task(%ctx: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %next = layout.load %ctx, @shell_ctx::@next : !llvm.ptr -> !llvm.ptr
    %fused = llvm.icmp "ne" %next, %null : !llvm.ptr
    %st = scf.if %fused -> (i64) {
      %r = func.call @group_main(%ctx) : (!llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      %r = func.call @stage_main(%ctx) : (!llvm.ptr) -> i64
      scf.yield %r : i64
    }
    %job = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
    llvm.call @sh_job_stage_done(%job) : (!llvm.ptr) -> ()
    return %st : i64
  }

  // A stage (group) whose task could not be spawned: status 1, its pipe
  // ends closed, counted as finished.
  func.func private @stage_abort(%ctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %m = llvm.mlir.addressof @m_nomem : !llvm.ptr
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    %last = scf.while (%c = %ctx) : (!llvm.ptr) -> !llvm.ptr {
      layout.store %c1, %c, @shell_ctx::@status : i64, !llvm.ptr
      func.call @close_ends(%c) : (!llvm.ptr) -> ()
      %n = layout.load %c, @shell_ctx::@next : !llvm.ptr -> !llvm.ptr
      %more = llvm.icmp "ne" %n, %null : !llvm.ptr
      scf.condition(%more) %n : !llvm.ptr
    } do {
    ^bb0(%n2: !llvm.ptr):
      scf.yield %n2 : !llvm.ptr
    }
    %job = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
    llvm.call @sh_job_stage_done(%job) : (!llvm.ptr) -> ()
    return
  }

  // grep, head and wc are synchronous record transforms (sh_xf).
  func.func private @is_xf(%fn: !llvm.ptr) -> i1 {
    %g = llvm.mlir.addressof @sh_cmd_grep : !llvm.ptr
    %h = llvm.mlir.addressof @sh_cmd_head : !llvm.ptr
    %w = llvm.mlir.addressof @sh_cmd_wc : !llvm.ptr
    %a = llvm.icmp "eq" %fn, %g : !llvm.ptr
    %b = llvm.icmp "eq" %fn, %h : !llvm.ptr
    %c = llvm.icmp "eq" %fn, %w : !llvm.ptr
    %ab = arith.ori %a, %b : i1
    %r = arith.ori %ab, %c : i1
    return %r : i1
  }

  // A zeroed context for stage s of pl (command index k) in session sess,
  // or null.
  func.func private @new_ctx(%pl: !llvm.ptr, %s: i64, %k: i64, %job: !llvm.ptr, %sess: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %size = layout.size @shell_ctx
    %ctx = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %ctx, %null : !llvm.ptr
    scf.if %ok {
      %argc = llvm.call @sp_argc(%pl, %s) : (!llvm.ptr, i64) -> i64
      %argv = llvm.call @sp_argv(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %lens = llvm.call @sp_lens(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %argc, %ctx, @shell_ctx::@argc : i64, !llvm.ptr
      layout.store %argv, %ctx, @shell_ctx::@argv : !llvm.ptr, !llvm.ptr
      layout.store %lens, %ctx, @shell_ctx::@lens : !llvm.ptr, !llvm.ptr
      %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
      %fp = llvm.getelementptr %tbl[%k, 2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %fn = llvm.load %fp : !llvm.ptr -> !llvm.ptr
      layout.store %fn, %ctx, @shell_ctx::@fn : !llvm.ptr, !llvm.ptr
      layout.store %job, %ctx, @shell_ctx::@job : !llvm.ptr, !llvm.ptr
      layout.store %sess, %ctx, @shell_ctx::@session : !llvm.ptr, !llvm.ptr
      layout.store %c1, %ctx, @shell_ctx::@bol : i64, !llvm.ptr
    }
    return %ctx : !llvm.ptr
  }

  // Contexts and pipes of every stage of the job; adjacent transforms are
  // fused (next), other neighbours joined by a record pipe the job also
  // holds (for cancellation).  0 or -ENOMEM (the job then holds what was
  // made, for sh_job_reap).  The last stage's output is the session's
  // text sink.
  func.func private @build(%job: !llvm.ptr, %pl: !llvm.ptr, %n: i64, %idx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %n, %job, @sh_job::@nstages : i64, !llvm.ptr
    %err = scf.for %s = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %e, %c0 : i64
      %e2 = scf.if %ok -> (i64) {
        %kp = llvm.getelementptr %idx[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %kp : !llvm.ptr -> i64
        %sess = layout.load %job, @sh_job::@session : !llvm.ptr -> !llvm.ptr
        %ctx = func.call @new_ctx(%pl, %s, %k, %job, %sess) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        layout.store %ctx, %job, @sh_job::@ctxs[%s] : !llvm.ptr, !llvm.ptr
        %got = llvm.icmp "ne" %ctx, %null : !llvm.ptr
        %first = arith.cmpi eq, %s, %c0 : i64
        %e3 = scf.if %got -> (i64) {
          %e4 = scf.if %first -> (i64) {
            scf.yield %c0 : i64
          } else {
            %sm1 = arith.subi %s, %c1 : i64
            %prev = layout.load %job, @sh_job::@ctxs[%sm1] : !llvm.ptr -> !llvm.ptr
            %pfn = layout.load %prev, @shell_ctx::@fn : !llvm.ptr -> !llvm.ptr
            %fn = layout.load %ctx, @shell_ctx::@fn : !llvm.ptr -> !llvm.ptr
            %px = func.call @is_xf(%pfn) : (!llvm.ptr) -> i1
            %cx = func.call @is_xf(%fn) : (!llvm.ptr) -> i1
            %fuse = arith.andi %px, %cx : i1
            %e5 = scf.if %fuse -> (i64) {
              layout.store %ctx, %prev, @shell_ctx::@next : !llvm.ptr, !llvm.ptr
              scf.yield %c0 : i64
            } else {
              %pipe = llvm.call @pipe_create(%c4096) : (i64) -> !llvm.ptr
              %pok = llvm.icmp "ne" %pipe, %null : !llvm.ptr
              %e6 = scf.if %pok -> (i64) {
                llvm.call @pipe_retain(%pipe) : (!llvm.ptr) -> ()
                layout.store %pipe, %job, @sh_job::@pipes[%sm1] : !llvm.ptr, !llvm.ptr
                layout.store %pipe, %prev, @shell_ctx::@out : !llvm.ptr, !llvm.ptr
                %po = layout.load %prev, @shell_ctx::@own : !llvm.ptr -> i64
                %po2 = arith.ori %po, %c2 : i64
                layout.store %po2, %prev, @shell_ctx::@own : i64, !llvm.ptr
                layout.store %pipe, %ctx, @shell_ctx::@in : !llvm.ptr, !llvm.ptr
                layout.store %c1, %ctx, @shell_ctx::@own : i64, !llvm.ptr
                scf.yield %c0 : i64
              } else {
                scf.yield %enomem : i64
              }
              scf.yield %e6 : i64
            }
            scf.yield %e5 : i64
          }
          scf.yield %e4 : i64
        } else {
          scf.yield %enomem : i64
        }
        scf.yield %e3 : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e2 : i64
    }
    return %err : i64
  }

  // Spawns one task per stage group (a stage not fused into the previous
  // one starts a group).
  func.func private @spawn(%job: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %heads = scf.for %s = %c0 to %n step %c1 iter_args(%h = %c0) -> (i64) : i64 {
      %ctx = layout.load %job, @sh_job::@ctxs[%s] : !llvm.ptr -> !llvm.ptr
      %first = arith.cmpi eq, %s, %c0 : i64
      %sm1 = arith.subi %s, %c1 : i64
      %pi = arith.select %first, %c0, %sm1 : i64
      %prev = layout.load %job, @sh_job::@ctxs[%pi] : !llvm.ptr -> !llvm.ptr
      %pn = layout.load %prev, @shell_ctx::@next : !llvm.ptr -> !llvm.ptr
      %fused = llvm.icmp "eq" %pn, %ctx : !llvm.ptr
      %t = arith.constant true
      %head0 = arith.xori %fused, %t : i1
      %head = arith.ori %head0, %first : i1
      %inc = arith.extui %head : i1 to i64
      %h2 = arith.addi %h, %inc : i64
      scf.yield %h2 : i64
    }
    layout.store %heads, %job, @sh_job::@ntasks : i64, !llvm.ptr
    layout.store %heads, %job, @sh_job::@remaining atomic release : i64, !llvm.ptr
    %k = scf.for %s = %c0 to %n step %c1 iter_args(%i = %c0) -> (i64) : i64 {
      %ctx = layout.load %job, @sh_job::@ctxs[%s] : !llvm.ptr -> !llvm.ptr
      %first = arith.cmpi eq, %s, %c0 : i64
      %sm1 = arith.subi %s, %c1 : i64
      %pi = arith.select %first, %c0, %sm1 : i64
      %prev = layout.load %job, @sh_job::@ctxs[%pi] : !llvm.ptr -> !llvm.ptr
      %pn = layout.load %prev, @shell_ctx::@next : !llvm.ptr -> !llvm.ptr
      %fused = llvm.icmp "eq" %pn, %ctx : !llvm.ptr
      %t = arith.constant true
      %head0 = arith.xori %fused, %t : i1
      %head = arith.ori %head0, %first : i1
      %i2 = scf.if %head -> (i64) {
        %task = work.spawn @stage_task(%ctx) interactive
        layout.store %task, %job, @sh_job::@tasks[%i] : !llvm.ptr, !llvm.ptr
        %failed = llvm.icmp "eq" %task, %null : !llvm.ptr
        scf.if %failed {
          func.call @stage_abort(%ctx) : (!llvm.ptr) -> ()
        }
        %i3 = arith.addi %i, %c1 : i64
        scf.yield %i3 : i64
      } else {
        scf.yield %i : i64
      }
      scf.yield %i2 : i64
    }
    return
  }

  // The scheduler job of the session's previous command line
  // (sched/job.mlir; one reference), for `cpu`: its CPU time and progress,
  // descendants and deferred completion work included.
  func.func @sh_last_job(%ctx: !llvm.ptr) -> !llvm.ptr {
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    %j = layout.load %s, @sh_session::@last_job : !llvm.ptr -> !llvm.ptr
    return %j : !llvm.ptr
  }

  // One command line of session s (see sh_session_run for the statuses).
  func.func private @run_line(%s: !llvm.ptr, %line: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c127 = arith.constant 127 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pl = llvm.call @sp_new() : () -> !llvm.ptr
    %nopl = llvm.icmp "eq" %pl, %null : !llvm.ptr
    cf.cond_br %nopl, ^nomem, ^parse
  ^nomem:
    %mn = llvm.mlir.addressof @m_nomem : !llvm.ptr
    func.call @say(%s, %mn) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret(%c1 : i64)
  ^parse:
    %n = llvm.call @sp_parse(%line, %len, %pl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %perr = arith.cmpi slt, %n, %c0 : i64
    %empty = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %perr, ^badparse, ^p2
  ^badparse:
    %mp = llvm.mlir.addressof @m_parse : !llvm.ptr
    func.call @sh_session_fail(%s, %mp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    cf.br ^ret(%c2 : i64)
  ^p2:
    cf.cond_br %empty, ^blank, ^resolve
  ^blank:
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^resolve:
    %nst = layout.constant @SP_STAGES
    %idx = llvm.alloca %nst x i64 : (i64) -> !llvm.ptr
    %bad = func.call @resolve(%pl, %n, %idx) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %unknown = arith.cmpi slt, %bad, %c0 : i64
    cf.cond_br %unknown, ^notfound, ^kind
  ^notfound:
    func.call @report_unknown(%s, %pl, %bad) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    cf.br ^ret(%c127 : i64)
  ^kind:
    %bg = llvm.call @sp_background(%pl) : (!llvm.ptr) -> i1
    %k0 = llvm.load %idx : !llvm.ptr -> i64
    %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    %fp = llvm.getelementptr %tbl[%k0, 2] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
    %fn0 = llvm.load %fp : !llvm.ptr -> !llvm.ptr
    %fgp = llvm.mlir.addressof @sh_cmd_fg : !llvm.ptr
    %bgp = llvm.mlir.addressof @sh_cmd_bg : !llvm.ptr
    %isfg = llvm.icmp "eq" %fn0, %fgp : !llvm.ptr
    %isbg = llvm.icmp "eq" %fn0, %bgp : !llvm.ptr
    %jc = arith.ori %isfg, %isbg : i1
    %single = arith.cmpi eq, %n, %c1 : i64
    %t = arith.constant true
    %fgline = arith.xori %bg, %t : i1
    %inl0 = arith.andi %jc, %single : i1
    %inline = arith.andi %inl0, %fgline : i1
    cf.cond_br %inline, ^inline, ^job
  ^inline:
    // fg / bg in the session's task, outside any job.
    %ictx = func.call @new_ctx(%pl, %c0, %k0, %null, %s) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %noctx = llvm.icmp "eq" %ictx, %null : !llvm.ptr
    cf.cond_br %noctx, ^nomem_pl, ^runinline
  ^nomem_pl:
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    cf.br ^nomem
  ^runinline:
    %ist = func.call @stage_main(%ictx) : (!llvm.ptr) -> i64
    func.call @sh_ctx_free(%ictx) : (!llvm.ptr) -> ()
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    cf.br ^ret(%ist : i64)
  ^job:
    %job = llvm.call @sh_job_new(%s, %pl, %line, %len, %bg) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i1) -> !llvm.ptr
    %nojob = llvm.icmp "eq" %job, %null : !llvm.ptr
    cf.cond_br %nojob, ^full, ^build
  ^full:
    %mj = llvm.mlir.addressof @m_nojob : !llvm.ptr
    func.call @say(%s, %mj) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    cf.br ^ret(%c1 : i64)
  ^build:
    %b = func.call @build(%job, %pl, %n, %idx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %bfail = arith.cmpi ne, %b, %c0 : i64
    cf.cond_br %bfail, ^unbuild, ^start
  ^unbuild:
    llvm.call @sh_job_reap(%job) : (!llvm.ptr) -> ()
    cf.br ^nomem
  ^start:
    // A background job is announced before its stages can print or end; a
    // foreground job is in front before its stages run (their first key
    // read already sees it there).
    cf.cond_br %bg, ^background, ^foreground
  ^background:
    llvm.call @sh_job_started(%job) : (!llvm.ptr) -> ()
    func.call @spawn(%job, %n) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%c0 : i64)
  ^foreground:
    llvm.call @sh_job_fg(%job) : (!llvm.ptr) -> ()
    func.call @spawn(%job, %n) : (!llvm.ptr, i64) -> ()
    %st = llvm.call @sh_job_wait_fg(%job) : (!llvm.ptr) -> i64
    cf.br ^ret(%st : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @sh_session_fail(%s: !llvm.ptr, %msg: !llvm.ptr, %err: i64) {
    %c128 = arith.constant 128 : i64
    %line = llvm.alloca %c128 x i8 : (i64) -> !llvm.ptr
    %n = func.call @fail_line(%line, %msg, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %w = func.call @sh_session_say(%s, %line, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  // Command index of every stage, or the first unknown stage as -(s + 1).
  func.func private @resolve(%pl: !llvm.ptr, %n: i64, %idx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ok = arith.constant 0 : i64
    %r = scf.for %s = %c0 to %n step %c1 iter_args(%bad = %ok) -> (i64) : i64 {
      %argv = llvm.call @sp_argv(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %lens = llvm.call @sp_lens(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = llvm.load %argv : !llvm.ptr -> !llvm.ptr
      %wl = llvm.load %lens : !llvm.ptr -> i64
      %k = func.call @sh_cmd_lookup(%w, %wl) : (!llvm.ptr, i64) -> i64
      %kp = llvm.getelementptr %idx[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %k, %kp : i64, !llvm.ptr
      %unknown = arith.cmpi slt, %k, %c0 : i64
      %first = arith.cmpi eq, %bad, %c0 : i64
      %take = arith.andi %unknown, %first : i1
      %s1 = arith.addi %s, %c1 : i64
      %neg = arith.subi %c0, %s1 : i64
      %b2 = arith.select %take, %neg, %bad : i64
      scf.yield %b2 : i64
    }
    return %r : i64
  }

  // Closest command name to the unknown word w (Levenshtein distance,
  // lib/text/levenshtein.mlir, over every command: O(commands * |w|)),
  // the first in commands.txt order (@sh_cmd_order) among equally close
  // ones, or null when none is within max(2, |w| / 3) edits and fewer
  // than |w|.
  func.func private @sh_suggest(%w: !llvm.ptr, %wl: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %big = arith.constant 1000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nkg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
    %nk = llvm.load %nkg : !llvm.ptr -> i64
    %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    %ord = llvm.mlir.addressof @sh_cmd_order : !llvm.ptr
    %best:2 = scf.for %j = %c0 to %nk step %c1 iter_args(%bd = %big, %bn = %null) -> (i64, !llvm.ptr) : i64 {
      %op = llvm.getelementptr %ord[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %o8 = llvm.load %op : !llvm.ptr -> i8
      %i = arith.extui %o8 : i8 to i64
      %np = llvm.getelementptr %tbl[%i, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %lp = llvm.getelementptr %tbl[%i, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %name = llvm.load %np : !llvm.ptr -> !llvm.ptr
      %len = llvm.load %lp : !llvm.ptr -> i64
      %d = llvm.call @levenshtein(%w, %wl, %name, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %valid = arith.cmpi sge, %d, %c0 : i64
      %closer = arith.cmpi slt, %d, %bd : i64
      %take = arith.andi %valid, %closer : i1
      %nd = arith.select %take, %d, %bd : i64
      %nn = arith.select %take, %name, %bn : !llvm.ptr
      scf.yield %nd, %nn : i64, !llvm.ptr
    }
    // A transposition costs 2 edits: allow max(2, |w| / 3), but fewer
    // edits than |w| (so "x" suggests nothing).
    %c2s = arith.constant 2 : i64
    %third = arith.divui %wl, %c3 : i64
    %limit = arith.maxui %third, %c2s : i64
    %near0 = arith.cmpi ule, %best#0, %limit : i64
    %shorter = arith.cmpi ult, %best#0, %wl : i64
    %near = arith.andi %near0, %shorter : i1
    %r = arith.select %near, %best#1, %null : !llvm.ptr
    return %r : !llvm.ptr
  }

  // "<word>: command not found (did you mean <name>?)" for the first
  // unknown stage, bad = -(stage + 1).
  func.func private @report_unknown(%sess: !llvm.ptr, %pl: !llvm.ptr, %bad: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s0 = arith.subi %c0, %bad : i64
    %s = arith.subi %s0, %c1 : i64
    %argv = llvm.call @sp_argv(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %lens = llvm.call @sp_lens(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = llvm.load %argv : !llvm.ptr -> !llvm.ptr
    %wl = llvm.load %lens : !llvm.ptr -> i64
    %c160 = arith.constant 160 : i64
    %c64 = arith.constant 64 : i64
    %wl2 = arith.minui %wl, %c64 : i64
    %msg = llvm.alloca %c160 x i8 : (i64) -> !llvm.ptr
    %a = llvm.call @memcpy(%msg, %w, %wl2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %nf = llvm.mlir.addressof @m_notfound : !llvm.ptr
    %nfl = llvm.call @strlen(%nf) : (!llvm.ptr) -> i64
    %dst = llvm.getelementptr %msg[%wl2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.call @memcpy(%dst, %nf, %nfl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %at = arith.addi %wl2, %nfl : i64
    %best = func.call @sh_suggest(%w, %wl) : (!llvm.ptr, i64) -> !llvm.ptr
    %some = llvm.icmp "ne" %best, %null : !llvm.ptr
    %end = scf.if %some -> (i64) {
      %dm = llvm.mlir.addressof @m_didyou : !llvm.ptr
      %dml = llvm.call @strlen(%dm) : (!llvm.ptr) -> i64
      %d0 = llvm.getelementptr %msg[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x0 = llvm.call @memcpy(%d0, %dm, %dml) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %at1 = arith.addi %at, %dml : i64
      %bl = llvm.call @strlen(%best) : (!llvm.ptr) -> i64
      %d1 = llvm.getelementptr %msg[%at1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %x1 = llvm.call @memcpy(%d1, %best, %bl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %at2 = arith.addi %at1, %bl : i64
      %q = arith.constant 63 : i8
      %rp = arith.constant 41 : i8
      %d2 = llvm.getelementptr %msg[%at2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %q, %d2 : i8, !llvm.ptr
      %d3 = llvm.getelementptr %d2[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %rp, %d3 : i8, !llvm.ptr
      %c2b = arith.constant 2 : i64
      %at3 = arith.addi %at2, %c2b : i64
      scf.yield %at3 : i64
    } else {
      scf.yield %at : i64
    }
    %nl = arith.constant 10 : i8
    %ep = llvm.getelementptr %msg[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %ep : i8, !llvm.ptr
    %total = arith.addi %end, %c1 : i64
    %ws = func.call @sh_session_say(%sess, %msg, %total) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return
  }

  //===-- sessions ------------------------------------------------------------===//

  func.func private @slock(%s: !llvm.ptr) {
    %l = layout.addr %s, @sh_session::@lock : !llvm.ptr
    llvm.call @spin_lock(%l) : (!llvm.ptr) -> ()
    return
  }
  func.func private @sunlock(%s: !llvm.ptr) {
    %l = layout.addr %s, @sh_session::@lock : !llvm.ptr
    llvm.call @spin_unlock(%l) : (!llvm.ptr) -> ()
    return
  }

  // The console editor's echo.
  func.func private @console_sink(%ctx: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    llvm.call @serial_out(%p, %n) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @sh_session_new(%kind: i64, %out: !llvm.ptr) -> !llvm.ptr {
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %kc = layout.constant @SH_SESSION_CONSOLE
    %kw = layout.constant @SH_SESSION_WINDOW
    %ks = layout.constant @SH_SESSION_SCRIPT
    %hasout = llvm.icmp "ne" %out, %null : !llvm.ptr
    %noout = arith.xori %hasout, %t : i1
    %isc = arith.cmpi eq, %kind, %kc : i64
    %isw = arith.cmpi eq, %kind, %kw : i64
    %iss = arith.cmpi eq, %kind, %ks : i64
    %okc = arith.andi %isc, %noout : i1
    %okw = arith.andi %isw, %hasout : i1
    %ok0 = arith.ori %okc, %okw : i1
    %ok = arith.ori %ok0, %iss : i1
    cf.cond_br %ok, ^make, ^ret(%null : !llvm.ptr)
  ^make:
    %size = layout.size @sh_session
    %s = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %nos = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %nos, ^ret(%null : !llvm.ptr), ^fill
  ^fill:
    layout.store %kind, %s, @sh_session::@kind : i64, !llvm.ptr
    layout.store %out, %s, @sh_session::@out : !llvm.ptr, !llvm.ptr
    %iw = layout.addr %s, @sh_session::@in_wait : !llvm.ptr
    llvm.call @wait_init(%iw) : (!llvm.ptr) -> ()
    %rw = layout.addr %s, @sh_session::@room_wait : !llvm.ptr
    llvm.call @wait_init(%rw) : (!llvm.ptr) -> ()
    cf.cond_br %iss, ^ret(%s : !llvm.ptr), ^editor
  ^editor:
    %sfp = work.fn_addr @console_sink
    %sink = arith.select %isc, %sfp, %null : !llvm.ptr
    %le = llvm.call @le_create(%sink, %null) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %nole = llvm.icmp "eq" %le, %null : !llvm.ptr
    cf.cond_br %nole, ^nole, ^hist
  ^nole:
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^hist:
    layout.store %le, %s, @sh_session::@le : !llvm.ptr, !llvm.ptr
    llvm.call @shh_open(%s) : (!llvm.ptr) -> ()
    cf.br ^ret(%s : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @sh_session_free(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rp = layout.addr %s, @sh_session::@running : !llvm.ptr
    %x = llvm.cmpxchg %rp, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^free, ^ret(%ebusy : i64)
  ^free:
    // Readers of the input queue leave with -EPIPE.
    layout.store %c1, %s, @sh_session::@closing atomic release : i64, !llvm.ptr
    %iw = layout.addr %s, @sh_session::@in_wait : !llvm.ptr
    work.wake %iw, %c1
    llvm.call @sh_jobs_end(%s) : (!llvm.ptr) -> ()
    %out = layout.load %s, @sh_session::@out : !llvm.ptr -> !llvm.ptr
    %hasout = llvm.icmp "ne" %out, %null : !llvm.ptr
    scf.if %hasout {
      llvm.call @pipe_close_write(%out) : (!llvm.ptr) -> ()
    }
    %le = layout.load %s, @sh_session::@le : !llvm.ptr -> !llvm.ptr
    %hasle = llvm.icmp "ne" %le, %null : !llvm.ptr
    scf.if %hasle {
      llvm.call @le_destroy(%le) : (!llvm.ptr) -> ()
    }
    %lj = layout.load %s, @sh_session::@last_job : !llvm.ptr -> !llvm.ptr
    llvm.call @sched_job_put(%lj) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @sh_session_run(%s: !llvm.ptr, %line: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rp = layout.addr %s, @sh_session::@running : !llvm.ptr
    %x = llvm.cmpxchg %rp, %c0, %c1 acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    cf.cond_br %won, ^reap, ^ret(%ebusy : i64)
  ^reap:
    // Refused once the session ended (sh_session_end): -ECANCELED.
    %begun = llvm.call @sh_line_begin(%s) : (!llvm.ptr) -> i1
    %ecanceled = arith.constant -125 : i64
    cf.cond_br %begun, ^start, ^done(%ecanceled : i64)
  ^start:
    llvm.call @sh_jobs_reap(%s) : (!llvm.ptr) -> ()
    %cap = arith.maxui %len, %c1 : i64
    %copy = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %nocopy = llvm.icmp "eq" %copy, %null : !llvm.ptr
    cf.cond_br %nocopy, ^nomem, ^run
  ^nomem:
    %mn = llvm.mlir.addressof @m_nomem : !llvm.ptr
    func.call @say(%s, %mn) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @sh_line_end(%s) : (!llvm.ptr) -> ()
    cf.br ^done(%c1 : i64)
  ^run:
    %y = llvm.call @memcpy(%copy, %line, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // The editor's line is taken (or replaced): reset before the history
    // ring may drop the entry a recalled line still refers to.
    %le = layout.load %s, @sh_session::@le : !llvm.ptr -> !llvm.ptr
    %hasle = llvm.icmp "ne" %le, %null : !llvm.ptr
    scf.if %hasle {
      llvm.call @le_reset(%le) : (!llvm.ptr) -> ()
    }
    llvm.call @shh_add(%s, %copy, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %job = llvm.call @sched_job_new() : () -> !llvm.ptr
    %prevjob = llvm.call @sched_job_switch(%job) : (!llvm.ptr) -> !llvm.ptr
    %st = func.call @run_line(%s, %copy, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %back = llvm.call @sched_job_switch(%prevjob) : (!llvm.ptr) -> !llvm.ptr
    %old = layout.load %s, @sh_session::@last_job : !llvm.ptr -> !llvm.ptr
    layout.store %job, %s, @sh_session::@last_job : !llvm.ptr, !llvm.ptr
    llvm.call @sched_job_put(%old) : (!llvm.ptr) -> ()
    llvm.call @sh_line_end(%s) : (!llvm.ptr) -> ()
    llvm.call @free(%copy) : (!llvm.ptr) -> ()
    cf.br ^done(%st : i64)
  ^done(%r0: i64):
    layout.store %c0, %s, @sh_session::@running atomic release : i64, !llvm.ptr
    cf.br ^ret(%r0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @sh_session_editor(%s: !llvm.ptr) -> !llvm.ptr {
    %le = layout.load %s, @sh_session::@le : !llvm.ptr -> !llvm.ptr
    return %le : !llvm.ptr
  }

  //===-- input queue -----------------------------------------------------------===//

  func.func @sh_session_input(%s: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %epipe = arith.constant -32 : i64
    %ks = layout.constant @SH_SESSION_SCRIPT
    %cap = layout.constant @SH_INPUT_CAP
    %kind = layout.load %s, @sh_session::@kind : !llvm.ptr -> i64
    %script = arith.cmpi eq, %kind, %ks : i64
    cf.cond_br %script, ^ret(%epipe : i64), ^put
  ^put:
    %mask = arith.subi %cap, %c1 : i64
    func.call @slock(%s) : (!llvm.ptr) -> ()
    %head = layout.load %s, @sh_session::@in_head : !llvm.ptr -> i64
    %tail = layout.load %s, @sh_session::@in_tail : !llvm.ptr -> i64
    %used = arith.subi %tail, %head : i64
    %room = arith.subi %cap, %used : i64
    %k = arith.minui %n, %room : i64
    scf.for %i = %c0 to %k step %c1 : i64 {
      %src = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %src : !llvm.ptr -> i8
      %at = arith.addi %tail, %i : i64
      %slot = arith.andi %at, %mask : i64
      %dst = layout.addr %s, @sh_session::@in_buf[%slot] : !llvm.ptr
      llvm.store %b, %dst : i8, !llvm.ptr
    }
    %nt = arith.addi %tail, %k : i64
    layout.store %nt, %s, @sh_session::@in_tail : i64, !llvm.ptr
    func.call @sunlock(%s) : (!llvm.ptr) -> ()
    %some = arith.cmpi ugt, %k, %c0 : i64
    scf.if %some {
      %iw = layout.addr %s, @sh_session::@in_wait : !llvm.ptr
      work.wake %iw, %c1
    }
    cf.br ^ret(%k : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // The oldest queued byte, or -1 when the queue is empty.  Lock held.
  func.func private @in_pop_locked(%s: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %cap = layout.constant @SH_INPUT_CAP
    %head = layout.load %s, @sh_session::@in_head : !llvm.ptr -> i64
    %tail = layout.load %s, @sh_session::@in_tail : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %head, %tail : i64
    %r = scf.if %empty -> (i64) {
      scf.yield %cm1 : i64
    } else {
      %mask = arith.subi %cap, %c1 : i64
      %slot = arith.andi %head, %mask : i64
      %bp = layout.addr %s, @sh_session::@in_buf[%slot] : !llvm.ptr
      %b = llvm.load %bp : !llvm.ptr -> i8
      %h1 = arith.addi %head, %c1 : i64
      layout.store %h1, %s, @sh_session::@in_head : i64, !llvm.ptr
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // One queued byte for the session's editor (job null) or for job, which
  // must be the foreground job: the byte, -EAGAIN (empty) or -EPIPE (the
  // session is closing, or job is not in front).  An LF right after a
  // secret read's CR is dropped.
  func.func private @in_take(%s: !llvm.ptr, %job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %cm1 = arith.constant -1 : i64
    %eagain = arith.constant -11 : i64
    %epipe = arith.constant -32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @slock(%s) : (!llvm.ptr) -> ()
    %cl = layout.load %s, @sh_session::@closing atomic acquire : !llvm.ptr -> i64
    %closing = arith.cmpi ne, %cl, %c0 : i64
    %fg = layout.load %s, @sh_session::@fg : !llvm.ptr -> !llvm.ptr
    %forjob = llvm.icmp "ne" %job, %null : !llvm.ptr
    %behind = llvm.icmp "ne" %fg, %job : !llvm.ptr
    %notfront = arith.andi %forjob, %behind : i1
    %refuse = arith.ori %closing, %notfront : i1
    %res:2 = scf.if %refuse -> (i64, i1) {
      %f = arith.constant false
      scf.yield %epipe, %f : i64, i1
    } else {
      %b = func.call @in_pop_locked(%s) : (!llvm.ptr) -> i64
      %got = arith.cmpi sge, %b, %c0 : i64
      %cr = layout.load %s, @sh_session::@cr : !llvm.ptr -> i64
      %aftercr = arith.cmpi ne, %cr, %c0 : i64
      %check = arith.andi %got, %aftercr : i1
      scf.if %check {
        layout.store %c0, %s, @sh_session::@cr : i64, !llvm.ptr
      }
      %islf = arith.cmpi eq, %b, %c10 : i64
      %drop = arith.andi %check, %islf : i1
      %b2 = scf.if %drop -> (i64) {
        %n = func.call @in_pop_locked(%s) : (!llvm.ptr) -> i64
        scf.yield %n : i64
      } else {
        scf.yield %b : i64
      }
      %none = arith.cmpi eq, %b2, %cm1 : i64
      %v = arith.select %none, %eagain, %b2 : i64
      scf.yield %v, %got : i64, i1
    }
    func.call @sunlock(%s) : (!llvm.ptr) -> ()
    // A taken byte frees room for a writer waiting for it.
    scf.if %res#1 {
      %rw = layout.addr %s, @sh_session::@room_wait : !llvm.ptr
      work.wake %rw, %c1
    }
    return %res#0 : i64
  }

  // The next key of the session, waiting for one: for its editor (ctx
  // null) or for the stage ctx of its foreground job (which passes the
  // job's gate: blocks while the job is stopped, -ECANCELED once it is
  // cancelled).  The byte, or -EPIPE (closing, or the job not in front).
  func.func private @in_getc(%s: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %eagain = arith.constant -11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %stage = llvm.icmp "ne" %ctx, %null : !llvm.ptr
    %job = scf.if %stage -> (!llvm.ptr) {
      %j = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
      scf.yield %j : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %iw = layout.addr %s, @sh_session::@in_wait : !llvm.ptr
    cf.br ^loop
  ^loop:
    // Re-armed before every look: input, a stop, a cancel or closing
    // after it signals the object.
    llvm.call @wait_reset(%iw) : (!llvm.ptr) -> ()
    %g = scf.if %stage -> (i64) {
      %v = llvm.call @sh_job_gate(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %gbad = arith.cmpi ne, %g, %c0 : i64
    cf.cond_br %gbad, ^ret(%g : i64), ^take
  ^take:
    %r = func.call @in_take(%s, %job) : (!llvm.ptr, !llvm.ptr) -> i64
    %empty = arith.cmpi eq, %r, %eagain : i64
    cf.cond_br %empty, ^block, ^ret(%r : i64)
  ^block:
    %w = work.wait %iw
    cf.br ^loop
  ^ret(%rv: i64):
    return %rv : i64
  }

  // n after removing the last UTF-8 character of buf[0, n).
  func.func private @utf8_back(%buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %top = arith.constant -64 : i8
    %cont = arith.constant -128 : i8
    %r = scf.while (%k = %n) : (i64) -> i64 {
      %some = arith.cmpi ugt, %k, %c0 : i64
      %go = scf.if %some -> (i1) {
        %km1 = arith.subi %k, %c1 : i64
        %bp = llvm.getelementptr %buf[%km1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %bp : !llvm.ptr -> i8
        %hi = arith.andi %b, %top : i8
        %iscont = arith.cmpi eq, %hi, %cont : i8
        scf.yield %iscont : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %k : i64
    } do {
    ^bb0(%k2: i64):
      %k3 = arith.subi %k2, %c1 : i64
      scf.yield %k3 : i64
    }
    %some = arith.cmpi ugt, %r, %c0 : i64
    %rm1 = arith.subi %r, %c1 : i64
    %v = arith.select %some, %rm1, %c0 : i64
    return %v : i64
  }

  func.func @sh_read_secret(%ctx: !llvm.ptr, %prompt: !llvm.ptr, %buf: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c27 = arith.constant 27 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c79 = arith.constant 79 : i64
    %c91 = arith.constant 91 : i64
    %c126 = arith.constant 126 : i64
    %c127 = arith.constant 127 : i64
    %epipe = arith.constant -32 : i64
    %ecanceled = arith.constant -125 : i64
    %emsgsize = arith.constant -90 : i64
    %f = arith.constant false
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ks = layout.constant @SH_SESSION_SCRIPT
    %s = layout.load %ctx, @shell_ctx::@session : !llvm.ptr -> !llvm.ptr
    %job = layout.load %ctx, @shell_ctx::@job : !llvm.ptr -> !llvm.ptr
    %kind = layout.load %s, @sh_session::@kind : !llvm.ptr -> i64
    %nojob = llvm.icmp "eq" %job, %null : !llvm.ptr
    %script = arith.cmpi eq, %kind, %ks : i64
    %cannot = arith.ori %nojob, %script : i1
    cf.cond_br %cannot, ^ret(%epipe : i64), ^prompt
  ^prompt:
    %fl = func.call @sh_flush(%ctx) : (!llvm.ptr) -> i64
    %pl = llvm.call @strlen(%prompt) : (!llvm.ptr) -> i64
    %w = func.call @sh_session_say(%s, %prompt, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^loop(%c0, %f, %c0 : i64, i1, i64)
  ^loop(%n: i64, %over: i1, %esc: i64):
    // esc: 0 text, 1 after ESC, 2 inside a CSI / SS3 sequence.
    %c = func.call @in_getc(%s, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %c, %c0 : i64
    cf.cond_br %bad, ^ret(%c : i64), ^seq
  ^seq:
    %e1 = arith.cmpi eq, %esc, %c1 : i64
    cf.cond_br %e1, ^intro, ^seq2
  ^intro:
    %lb = arith.cmpi eq, %c, %c91 : i64
    %ss3 = arith.cmpi eq, %c, %c79 : i64
    %csi = arith.ori %lb, %ss3 : i1
    %ne = arith.select %csi, %c2, %c0 : i64
    cf.br ^loop(%n, %over, %ne : i64, i1, i64)
  ^seq2:
    %e2 = arith.cmpi eq, %esc, %c2 : i64
    cf.cond_br %e2, ^param, ^plain
  ^param:
    %ge = arith.cmpi uge, %c, %c64 : i64
    %le = arith.cmpi ule, %c, %c126 : i64
    %final = arith.andi %ge, %le : i1
    %ne2 = arith.select %final, %c0, %c2 : i64
    cf.br ^loop(%n, %over, %ne2 : i64, i1, i64)
  ^plain:
    %isesc = arith.cmpi eq, %c, %c27 : i64
    cf.cond_br %isesc, ^loop(%n, %over, %c1 : i64, i1, i64), ^eol
  ^eol:
    %iscr = arith.cmpi eq, %c, %c13 : i64
    %islf = arith.cmpi eq, %c, %c10 : i64
    %end = arith.ori %iscr, %islf : i1
    cf.cond_br %end, ^enter(%n, %over, %iscr : i64, i1, i1), ^ctl
  ^ctl:
    %isc = arith.cmpi eq, %c, %c3 : i64
    cf.cond_br %isc, ^ret(%ecanceled : i64), ^bs
  ^bs:
    %isbs = arith.cmpi eq, %c, %c8 : i64
    %isdel = arith.cmpi eq, %c, %c127 : i64
    %back = arith.ori %isbs, %isdel : i1
    cf.cond_br %back, ^erase, ^text
  ^erase:
    %nb = func.call @utf8_back(%buf, %n) : (!llvm.ptr, i64) -> i64
    cf.br ^loop(%nb, %over, %c0 : i64, i1, i64)
  ^text:
    %control = arith.cmpi ult, %c, %c32 : i64
    cf.cond_br %control, ^loop(%n, %over, %c0 : i64, i1, i64), ^store
  ^store:
    %room = arith.cmpi ult, %n, %cap : i64
    cf.cond_br %room, ^put, ^loop(%n, %t, %c0 : i64, i1, i64)
  ^put:
    %b = arith.trunci %c : i64 to i8
    %bp = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %b, %bp : i8, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    cf.br ^loop(%n1, %over, %c0 : i64, i1, i64)
  ^enter(%nn: i64, %ov: i1, %cr: i1):
    scf.if %cr {
      func.call @slock(%s) : (!llvm.ptr) -> ()
      layout.store %c1, %s, @sh_session::@cr : i64, !llvm.ptr
      func.call @sunlock(%s) : (!llvm.ptr) -> ()
    }
    %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
    %w2 = func.call @sh_session_say(%s, %nl, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %rv = arith.select %ov, %emsgsize, %nn : i64
    cf.br ^ret(%rv : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  //===-- the serial console -----------------------------------------------------===//

  // The console's input task: every key, in order, into the console
  // session's input queue (waiting for room), except Ctrl-C / Ctrl-Z
  // taken for a foreground job (apps/shjob.mlir).  Waits while another
  // reader holds the input queue.
  func.func private @input_main(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c26 = arith.constant 26 : i64
    %forever = arith.constant -1 : i64
    %ms10 = arith.constant 10000000 : i64
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %rw = layout.addr %s, @sh_session::@room_wait : !llvm.ptr
    scf.while : () -> () {
      %r = llvm.call @input_read_char(%forever) : (i64) -> i64
      %bad = arith.cmpi slt, %r, %c0 : i64
      scf.if %bad {
        %sl = llvm.call @sleep_ns(%ms10) : (i64) -> i1
      } else {
        %isc = arith.cmpi eq, %r, %c3 : i64
        %isz = arith.cmpi eq, %r, %c26 : i64
        %taken = scf.if %isc -> (i1) {
          %v = llvm.call @sh_session_interrupt(%s) : (!llvm.ptr) -> i1
          scf.yield %v : i1
        } else {
          %v = scf.if %isz -> (i1) {
            %z = llvm.call @sh_session_stop(%s) : (!llvm.ptr) -> i1
            scf.yield %z : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          scf.yield %v : i1
        }
        scf.if %taken {
        } else {
          %c = arith.trunci %r : i64 to i8
          llvm.store %c, %b : i8, !llvm.ptr
          scf.while : () -> () {
            llvm.call @wait_reset(%rw) : (!llvm.ptr) -> ()
            %k = func.call @sh_session_input(%s, %b, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %full = arith.cmpi eq, %k, %c0 : i64
            scf.if %full {
              %w = work.wait %rw
            }
            scf.condition(%full)
          } do {
            scf.yield
          }
        }
      }
      %t = arith.constant true
      scf.condition(%t)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  // Longest common prefix of a[0, n) and b[0, m).
  func.func private @common(%a: !llvm.ptr, %n: i64, %b: !llvm.ptr, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lim = arith.minui %n, %m : i64
    %r = scf.while (%j = %c0) : (i64) -> i64 {
      %in = arith.cmpi ult, %j, %lim : i64
      %eq = scf.if %in -> (i1) {
        %pa = llvm.getelementptr %a[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.getelementptr %b[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.load %pa : !llvm.ptr -> i8
        %y = llvm.load %pb : !llvm.ptr -> i8
        %e = arith.cmpi eq, %x, %y : i8
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%eq) %j : i64
    } do {
    ^bb0(%j2: i64):
      %j3 = arith.addi %j2, %c1 : i64
      scf.yield %j3 : i64
    }
    return %r : i64
  }

  func.func private @bell() {
    %c1 = arith.constant 1 : i64
    %b = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %v = arith.constant 7 : i8
    llvm.store %v, %b : i8, !llvm.ptr
    llvm.call @serial_out(%b, %c1) : (!llvm.ptr, i64) -> ()
    return
  }

  // Tab on the console: completes the word before the cursor through
  // sh_session_complete (apps/shcomplete.mlir).  One candidate is inserted
  // with a blank after it; several are listed as they arrive (at most
  // 100, then the query is stopped: "..."), and their longest common
  // prefix is inserted; none rings the bell.
  func.func private @complete(%s: !llvm.ptr, %le: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %cur = llvm.call @le_cursor(%le) : (!llvm.ptr) -> i64
    %cap = arith.maxui %n, %c1 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
    cf.cond_br %nobuf, ^nothing, ^word
  ^word:
    %k = llvm.call @le_line(%le, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %csz = layout.size @sh_completion
    %c = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %q = llvm.call @sh_session_complete(%s, %buf, %n, %cur, %c) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %noq = arith.cmpi ne, %q, %c0 : i64
    cf.cond_br %noq, ^done(%c0 : i64), ^stream
  ^stream:
    %p = layout.load %c, @sh_completion::@pipe : !llvm.ptr -> !llvm.ptr
    %start = layout.load %c, @sh_completion::@start : !llvm.ptr -> i64
    %wl = arith.subi %cur, %start : i64
    %cand = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %first = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %sep = llvm.mlir.addressof @m_sep : !llvm.ptr
    // (candidates, first's length, common prefix length)
    %res:3 = scf.while (%count = %c0, %fl = %c0, %lcp = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %room = arith.cmpi ult, %count, %c100 : i64
      %t = scf.if %room -> (i64) {
        %v = llvm.call @pipe_get(%p, %cand, %c256, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %got = arith.cmpi sgt, %t, %c0 : i64
      scf.condition(%got) %count, %fl, %lcp : i64, i64, i64
    } do {
    ^bb0(%cnt: i64, %fl2: i64, %lcp2: i64):
      %cl = llvm.load %lp : !llvm.ptr -> i64
      %isfirst = arith.cmpi eq, %cnt, %c0 : i64
      %o:2 = scf.if %isfirst -> (i64, i64) {
        %x = llvm.call @memcpy(%first, %cand, %cl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %cl, %cl : i64, i64
      } else {
        %l2 = func.call @common(%first, %lcp2, %cand, %cl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %second = arith.cmpi eq, %cnt, %c1 : i64
        scf.if %second {
          %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
          llvm.call @serial_out(%nl, %c1) : (!llvm.ptr, i64) -> ()
          llvm.call @serial_out(%first, %fl2) : (!llvm.ptr, i64) -> ()
          llvm.call @serial_out(%sep, %c2) : (!llvm.ptr, i64) -> ()
        }
        llvm.call @serial_out(%cand, %cl) : (!llvm.ptr, i64) -> ()
        llvm.call @serial_out(%sep, %c2) : (!llvm.ptr, i64) -> ()
        scf.yield %fl2, %l2 : i64, i64
      }
      %cnt2 = arith.addi %cnt, %c1 : i64
      scf.yield %cnt2, %o#0, %o#1 : i64, i64, i64
    }
    llvm.call @sh_completion_end(%c) : (!llvm.ptr) -> ()
    %many = arith.cmpi uge, %res#0, %c2 : i64
    scf.if %many {
      %full = arith.cmpi uge, %res#0, %c100 : i64
      scf.if %full {
        %md = llvm.mlir.addressof @m_more : !llvm.ptr
        llvm.call @serial_out(%md, %c3) : (!llvm.ptr, i64) -> ()
      }
      %nl = llvm.mlir.addressof @m_nl : !llvm.ptr
      llvm.call @serial_out(%nl, %c1) : (!llvm.ptr, i64) -> ()
      %pr = llvm.mlir.addressof @prompt : !llvm.ptr
      llvm.call @serial_out(%pr, %c4) : (!llvm.ptr, i64) -> ()
      llvm.call @le_redraw(%le) : (!llvm.ptr) -> ()
    }
    // What to insert: the rest of the one candidate (and a blank), or of
    // the common prefix.
    %one = arith.cmpi eq, %res#0, %c1 : i64
    %upto = arith.select %one, %res#1, %res#2 : i64
    %add = arith.subi %upto, %wl : i64
    %fp = llvm.getelementptr %first[%wl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %some = arith.cmpi sgt, %add, %c0 : i64
    scf.if %some {
      %r = llvm.call @le_insert(%le, %fp, %add) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    scf.if %one {
      %blank = llvm.mlir.addressof @m_sep : !llvm.ptr
      %r = llvm.call @le_insert(%le, %blank, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    }
    cf.br ^done(%res#0 : i64)
  ^done(%cn: i64):
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %none = arith.cmpi eq, %cn, %c0 : i64
    scf.if %none {
      func.call @bell() : () -> ()
    }
    cf.br ^ret
  ^nothing:
    func.call @bell() : () -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // The line just completed on the console: taken out of the editor and
  // run in the console session.
  func.func private @run_edited(%s: !llvm.ptr, %le: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @le_len(%le) : (!llvm.ptr) -> i64
    %cap = arith.maxui %n, %c1 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %buf, %null : !llvm.ptr
    scf.if %ok {
      %k = llvm.call @le_line(%le, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %st = func.call @sh_session_run(%s, %buf, %k) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
    } else {
      llvm.call @le_reset(%le) : (!llvm.ptr) -> ()
      %m = llvm.mlir.addressof @m_nomem : !llvm.ptr
      func.call @say(%s, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  // The serial console's session task (kmain): prompt, keys from the
  // input queue into the console editor, a line run per Enter.
  func.func @shell_run(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kc = layout.constant @SH_SESSION_CONSOLE
    %mn = llvm.mlir.addressof @m_nomem : !llvm.ptr
    %s = func.call @sh_session_new(%kc, %null) : (i64, !llvm.ptr) -> !llvm.ptr
    %nos = llvm.icmp "eq" %s, %null : !llvm.ptr
    cf.cond_br %nos, ^nosession, ^start
  ^nosession:
    %ml = llvm.call @strlen(%mn) : (!llvm.ptr) -> i64
    llvm.call @serial_out(%mn, %ml) : (!llvm.ptr, i64) -> ()
    cf.br ^ret
  ^start:
    %reader = work.spawn @input_main(%s) interactive
    %noreader = llvm.icmp "eq" %reader, %null : !llvm.ptr
    cf.cond_br %noreader, ^noreader, ^loop
  ^noreader:
    func.call @say(%s, %mn) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret
  ^loop:
    %le = layout.load %s, @sh_session::@le : !llvm.ptr -> !llvm.ptr
    %pr = llvm.mlir.addressof @prompt : !llvm.ptr
    scf.while : () -> () {
      // Jobs that ended meanwhile are announced before the prompt.
      llvm.call @sh_jobs_reap(%s) : (!llvm.ptr) -> ()
      llvm.call @serial_out(%pr, %c4) : (!llvm.ptr, i64) -> ()
      // Log lines held while the last line ran go out after its prompt.
      llvm.call @serial_release() : () -> ()
      // Keys until the line is complete (1) or cancelled (2), or the
      // input queue fails (-1).
      %done = scf.while (%r = %c0) : (i64) -> i64 {
        %editing = arith.cmpi eq, %r, %c0 : i64
        scf.condition(%editing) %r : i64
      } do {
      ^bb0(%r0: i64):
        %ch = func.call @in_getc(%s, %null) : (!llvm.ptr, !llvm.ptr) -> i64
        %bad = arith.cmpi slt, %ch, %c0 : i64
        %r2 = scf.if %bad -> (i64) {
          scf.yield %cm1 : i64
        } else {
          // From the first key to the next prompt the transcript is the
          // shell's (io/serial.mlir Console claim).
          llvm.call @serial_claim() : () -> ()
          %r1 = llvm.call @le_feed(%le, %ch) : (!llvm.ptr, i64) -> i64
          %tab = arith.cmpi eq, %r1, %c3 : i64
          scf.if %tab {
            func.call @complete(%s, %le) : (!llvm.ptr, !llvm.ptr) -> ()
          }
          %v = arith.select %tab, %c0, %r1 : i64
          scf.yield %v : i64
        }
        scf.yield %r2 : i64
      }
      %line = arith.cmpi eq, %done, %c1 : i64
      scf.if %line {
        func.call @run_edited(%s, %le) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %live = arith.cmpi sge, %done, %c0 : i64
      scf.condition(%live)
    } do {
      scf.yield
    }
    cf.br ^ret
  ^ret:
    return %c0 : i64
  }
}
