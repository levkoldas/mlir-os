// Receive steering (spec §10.2, §26.5, §39.9): flow groups, their owners,
// load accounting, the rebalancing controller and the ordered handoff
// between receive tasks.
//
// Flow groups.  A received packet belongs to group e of a table of n <=
// STEER_ENTRIES = 128 groups.  With RSS (several queue pairs, an accepted
// indirection table and HASH_REPORT) a group is an indirection-table entry,
// e = reported Toeplitz hash & (n - 1), and its owner is the pair the
// table names.  Without RSS or MQ on a multi-CPU machine (one queue pair,
// e.g. QEMU's user network) the single receive task steers in software
// (RPS): e = net_flow_hash(frame) & 127 and the owner is a CPU whose
// receive task gets the packet through its handoff ring (an MPSC ring of
// packet pointers, core/queue.mlir, 1024 slots; a full ring drops and
// counts).  The initial software owner map is jump consistent hashing of
// the group (lib/hash/jumphash.mlir; Lamping & Veach 2014), so growing the
// CPU set moves few groups.  Other configurations (one CPU, MQ without
// RSS, RSS without hash reports) process every packet where it arrives.
//
// Accounting.  The task that processes a packet adds it to its group's
// packet and byte counters and folds the packet's queueing delay (now -
// @pkt::@tstamp, the receive interrupt time) into its own EWMA (1/8).
//
// Controller (steer_ctl_tick, every STEER_TICK = 100 ms in the steering
// task).  Each group's load is an EWMA (1/4) of its bytes per tick; an
// owner's load is the sum of its groups'.  The table is skewed when the
// hottest owner carries more than 5/4 of the mean load, at least
// STEER_MIN_LOAD = 64 KiB per tick, and its queue delay is not below the
// coolest owner's.  After STEER_STREAK = 5 consecutive skewed ticks
// (persistence; hysteresis through the 5/4 margin) one group moves from
// the hottest to the coolest owner: among the hottest owner's groups that
// are not moving, have stayed STEER_RESIDENCE = 2 s (cache warmup) and
// carry at most half the load gap (so the move cannot invert the
// imbalance) and at least an eighth of it (no churn of tiny groups: a
// single dominant flow cannot be split, so it stays), the heaviest, which removes the most skew per move (bytes
// moved per unit of imbalance removed is constant, so the largest
// admissible group minimises moves).  Placement cost terms: queue delay
// (gate), transfer volume (one bounded group per tick), cache warmup
// (residence).  Decisions are local to one controller and one tick; no
// global scheduling round.
//
// Software steering is used only when it pays: it turns on when the
// receive task's queue delay EWMA stays above net.rps_us (boot argument,
// default 100 us) for STEER_STREAK ticks and off again after 50 ticks
// below half of it (a move of every group to or from task 0);
// net.rps_us=0 keeps it on.  While on, the controller rebalances CPUs as
// above.
//
// Ordered handoff (§39.9).  steer_ctl_move(e, b) records drain[e] = old
// owner a + 1, then the new owner (release stores, in that order; readers
// load the owner first, then drain, with acquire, so a reader that sees
// the new owner also sees the drain mark).  While drain[e] is set, every
// task other than a forwards group e's packets to a's handoff ring
// instead of processing them; a keeps processing its own.  With RSS the
// controller then programs the new indirection table (net_rss_config,
// synchronous on the control queue: packets the device received before
// the command are in a's ring when it returns) and marks the drain ready.
// Once its drain is ready, a reaps its receive queue (net_rx_reap; its
// interrupt vector follows a's CPU, so no other reaper is active when the
// call returns), finds both queue and handoff ring empty and clears
// drain[e] under the steering lock; a forwarder re-checks the mark under
// the same lock before pushing.  So every packet of e that arrived before
// the switch, and every one forwarded during it, is processed by a before
// b processes any packet of e: per-group FIFO order survives the move.
// Transport state is mutated only under its connection lock (TCP
// tcp_conn lock, UDP / QUIC socket state), so even without the drain two
// owners never update one connection concurrently; the drain adds the
// ordering, and the forwarding path disappears once the old owner is
// drained (it is not a permanent extra lookup).  Software moves need no
// device step: the dispatcher (task 0) pushes in order, so the drain is
// ready at once.
//
// API:
//   steer_ctl_create(n, owners) -> ctl|null   n a power of two <= 128,
//       owners 1..64; group e starts at jump_hash(mix64(e), owners);
//       freed with free()
//   steer_ctl_assign(ctl, e, owner)     set an owner without a drain
//   steer_ctl_account(ctl, e, bytes)    one packet of group e
//   steer_ctl_qdelay(ctl, owner, ns)    fold a queueing delay sample
//   steer_ctl_tick(ctl, now, to_out) -> group to move (destination in
//       *to_out) or -1
//   steer_ctl_move(ctl, e, to, now)     start moving e (drain not ready)
//   steer_ctl_owner(ctl, e) -> owner
//   steer_init(pairs, cpus) -> mode     net_attach (net/stack.mlir), for
//       every attached NIC: 0 none, 1 RSS, 2 RPS.  The first NIC that wants
//       steering builds the table and spawns the software receive tasks
//       (preferring their CPUs, work.spawn near) and the steering task; a later one (hot-plug) re-seeds that table (owners
//       from its indirection table or task 0 / jump hash, drains cleared)
//       when it needs the same mode, groups and owners, else steering stays
//       off (mode 0, every packet processed where it arrives) while it is
//       attached.  O(n + owners)
//   steer_rx(t, pkt)                    receive task t got pkt: process,
//       or hand it to its group's owner / draining owner
//   steer_run(t) -> packets             task t processes its handoff ring
//   steer_draining(t) -> i1             a ready drain waits for task t
//   steer_drain_done(t)                 clears task t's ready drains when
//       its ring is empty (the caller checked its device queue)
//   steer_wait(t) -> wait object woken when task t gets a handoff
//   steer_stat(k): 0 handoffs, 1 packets processed from handoff rings, 2
//       group moves, 3 handoff ring drops, 4 mode, 5 software steering on
//
// Complexity: steer_rx O(1) (plus net_flow_hash for RPS); steer_ctl_tick
// O(n + owners); steer_drain_done O(n); a move O(n) plus the control
// command.  Space: one @steer_ctl (8 KiB) and a 1024-slot ring per task.
module {
  llvm.mlir.global internal @st_ctl(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @st_mode(0 : i64) {alignment = 8 : i64} : i64
  // Mode the table in @st_ctl was built for (its tasks run for it).
  llvm.mlir.global internal @st_kind(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @st_pairs(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @st_rps_ns(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @st_rps_on(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @st_rps_streak(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @st_lock(0 : i32) {alignment = 8 : i64} : i32
  // Per-CPU counter block (core/pcpuctr.mlir), created on first use.
  llvm.mlir.global internal @st_stats() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  func.func private @pcpu_ctr_once(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @pcpu_ctr_add(!llvm.ptr, i64, i64)
  func.func private @pcpu_ctr_sum(!llvm.ptr, i64) -> i64
  func.func private @pcpu_ctr_bytes(i64) -> i64
  func.func private @pcpu_ctr_fold(!llvm.ptr, i64, !llvm.ptr)
  func.func private @st_stats_ctr() -> !llvm.ptr {
    %s = llvm.mlir.addressof @st_stats : !llvm.ptr
    %n = arith.constant 4 : i64
    %c = func.call @pcpu_ctr_once(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %c : !llvm.ptr
  }
  // @steer_tasks (guest/layout/steer.mlir).
  llvm.mlir.global internal @st_tasks(dense<0> : tensor<512xi64>) {alignment = 64 : i64} : !llvm.array<512 x i64>
  llvm.mlir.global internal constant @k_rps("net.rps_us")
  llvm.mlir.global external constant @net_rss_default_key() : !llvm.array<40 x i8>

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @pkt_frame(!llvm.ptr) -> !llvm.ptr
  llvm.func @pkt_len(!llvm.ptr) -> i64
  llvm.func @net_input(!llvm.ptr)
  llvm.func @net_flow_hash(!llvm.ptr, i64) -> i64
  llvm.func @net_features() -> i64
  llvm.func @net_rss_entries() -> i64
  llvm.func @net_rss_entry(i64) -> i64
  llvm.func @net_rss_config(i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @net_rx_wait(i64) -> !llvm.ptr
  llvm.func @mpsc_create(i64, i64) -> !llvm.ptr
  llvm.func @mpsc_push(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @mpsc_pop(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @boot_arg_num(!llvm.ptr, i64, i64) -> i64
  func.func private @mix64(i64) -> i64
  func.func private @jump_hash(i64, i64) -> i64

  func.func private @stat_add(%k: i64, %n: i64) {
    %g = func.call @st_stats_ctr() : () -> !llvm.ptr
    func.call @pcpu_ctr_add(%g, %k, %n) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @gload(%g: !llvm.ptr) -> i64 {
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @ctl() -> !llvm.ptr {
    %g = llvm.mlir.addressof @st_ctl : !llvm.ptr
    %v = func.call @gload(%g) : (!llvm.ptr) -> i64
    %p = llvm.inttoptr %v : i64 to !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @task(%t: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @st_tasks : !llvm.ptr
    %p = layout.addr %g, @steer_tasks::@task[%t] : !llvm.ptr
    return %p : !llvm.ptr
  }

  //===-- flow-group table and controller ---------------------------------===//

  func.func @steer_ctl_create(%n: i64, %owners: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ne = layout.constant @STEER_ENTRIES
    %nt = layout.constant @STEER_TASKS
    %nm1 = arith.subi %n, %c1 : i64
    %a = arith.andi %n, %nm1 : i64
    %p2 = arith.cmpi eq, %a, %c0 : i64
    %pos = arith.cmpi sgt, %n, %c0 : i64
    %small = arith.cmpi ule, %n, %ne : i64
    %opos = arith.cmpi sgt, %owners, %c0 : i64
    %osmall = arith.cmpi ule, %owners, %nt : i64
    %v0 = arith.andi %p2, %pos : i1
    %v1 = arith.andi %v0, %small : i1
    %v2 = arith.andi %opos, %osmall : i1
    %ok = arith.andi %v1, %v2 : i1
    %r = scf.if %ok -> (!llvm.ptr) {
      %sz = layout.size @steer_ctl
      %cb = func.call @pcpu_ctr_bytes(%ne) : (i64) -> i64
      %all = arith.addi %sz, %cb : i64
      %c = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
      %got = llvm.icmp "ne" %c, %null : !llvm.ptr
      scf.if %got {
        layout.store %n, %c, @steer_ctl::@n : i64, !llvm.ptr
        layout.store %owners, %c, @steer_ctl::@owners : i64, !llvm.ptr
        scf.for %e = %c0 to %n step %c1 : i64 {
          %h = func.call @mix64(%e) : (i64) -> i64
          %o = func.call @jump_hash(%h, %owners) : (i64, i64) -> i64
          layout.store %o, %c, @steer_ctl::@owner[%e] : i64, !llvm.ptr
        }
      }
      scf.yield %c : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @steer_ctl_assign(%c: !llvm.ptr, %e: i64, %o: i64) {
    %p = layout.addr %c, @steer_ctl::@owner[%e] : !llvm.ptr
    llvm.store %o, %p atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @steer_ctl_owner(%c: !llvm.ptr, %e: i64) -> i64 {
    %p = layout.addr %c, @steer_ctl::@owner[%e] : !llvm.ptr
    %o = func.call @gload(%p) : (!llvm.ptr) -> i64
    return %o : i64
  }

  // The groups' per-CPU byte counters, after the record.
  func.func private @ctl_bytes(%c: !llvm.ptr) -> !llvm.ptr {
    %sz = layout.size @steer_ctl
    %p = llvm.getelementptr %c[%sz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Counted on the CPU of the processing task (core/pcpuctr.mlir): groups
  // owned by different receive tasks never share a written cache line.
  func.func @steer_ctl_account(%c: !llvm.ptr, %e: i64, %bytes: i64) {
    %b = func.call @ctl_bytes(%c) : (!llvm.ptr) -> !llvm.ptr
    func.call @pcpu_ctr_add(%b, %e, %bytes) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // Task o's queue-delay word (its own cache line).
  func.func private @qd(%c: !llvm.ptr, %o: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %i = arith.shli %o, %c3 : i64
    %p = layout.addr %c, @steer_ctl::@qdelay[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // EWMA with gain 1/8 (single writer: the owner's task, or the test).
  func.func @steer_ctl_qdelay(%c: !llvm.ptr, %o: i64, %ns: i64) {
    %c3 = arith.constant 3 : i64
    %p = func.call @qd(%c, %o) : (!llvm.ptr, i64) -> !llvm.ptr
    %q = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %d = arith.subi %ns, %q : i64
    %s = arith.shrsi %d, %c3 : i64
    %n = arith.addi %q, %s : i64
    llvm.store %n, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @steer_ctl_tick(%c: !llvm.ptr, %now: i64, %to_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %minload = arith.constant 65536 : i64
    %streakmin = arith.constant 5 : i64
    %residence = arith.constant 2000000000 : i64
    %n = layout.load %c, @steer_ctl::@n : !llvm.ptr -> i64
    %no = layout.load %c, @steer_ctl::@owners : !llvm.ptr -> i64
    scf.for %o = %c0 to %no step %c1 : i64 {
      layout.store %c0, %c, @steer_ctl::@oload[%o] : i64, !llvm.ptr
    }
    // Group loads (EWMA 1/4 of bytes per tick) and owner sums; the byte
    // counts of all groups folded over the CPUs in one pass.
    %ctrs = func.call @ctl_bytes(%c) : (!llvm.ptr) -> !llvm.ptr
    %nent = layout.constant @STEER_ENTRIES
    %gbytes = llvm.alloca %nent x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @pcpu_ctr_fold(%ctrs, %n, %gbytes) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    scf.for %e = %c0 to %n step %c1 : i64 {
      %bp = llvm.getelementptr %gbytes[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %b = llvm.load %bp {alignment = 8 : i64} : !llvm.ptr -> i64
      %s = layout.load %c, @steer_ctl::@seen[%e] : !llvm.ptr -> i64
      layout.store %b, %c, @steer_ctl::@seen[%e] : i64, !llvm.ptr
      %d = arith.subi %b, %s : i64
      %l = layout.load %c, @steer_ctl::@load[%e] : !llvm.ptr -> i64
      %l3 = arith.muli %l, %c3 : i64
      %sum = arith.addi %l3, %d : i64
      %nl = arith.divui %sum, %c4 : i64
      layout.store %nl, %c, @steer_ctl::@load[%e] : i64, !llvm.ptr
      %o = func.call @steer_ctl_owner(%c, %e) : (!llvm.ptr, i64) -> i64
      %ol = layout.load %c, @steer_ctl::@oload[%o] : !llvm.ptr -> i64
      %ol1 = arith.addi %ol, %nl : i64
      layout.store %ol1, %c, @steer_ctl::@oload[%o] : i64, !llvm.ptr
    }
    // Hottest and coolest owner.
    %ol0 = layout.load %c, @steer_ctl::@oload[%c0] : !llvm.ptr -> i64
    %ext:5 = scf.for %o = %c1 to %no step %c1 iter_args(%hot = %c0, %hl = %ol0, %cool = %c0, %cl = %ol0, %tot = %ol0) -> (i64, i64, i64, i64, i64) : i64 {
      %l = layout.load %c, @steer_ctl::@oload[%o] : !llvm.ptr -> i64
      %h = arith.cmpi sgt, %l, %hl : i64
      %k = arith.cmpi slt, %l, %cl : i64
      %nh = arith.select %h, %o, %hot : i64
      %nhl = arith.select %h, %l, %hl : i64
      %nc = arith.select %k, %o, %cool : i64
      %ncl = arith.select %k, %l, %cl : i64
      %t = arith.addi %tot, %l : i64
      scf.yield %nh, %nhl, %nc, %ncl, %t : i64, i64, i64, i64, i64
    }
    %h4 = arith.muli %ext#1, %c4 : i64
    %tot5 = arith.muli %ext#4, %c5 : i64
    // hot > 5/4 mean  <=>  4 * hot * owners > 5 * total
    %h4n = arith.muli %h4, %no : i64
    %skew0 = arith.cmpi sgt, %h4n, %tot5 : i64
    %heavy = arith.cmpi sge, %ext#1, %minload : i64
    %qhp = func.call @qd(%c, %ext#0) : (!llvm.ptr, i64) -> !llvm.ptr
    %qcp = func.call @qd(%c, %ext#2) : (!llvm.ptr, i64) -> !llvm.ptr
    %qh = llvm.load %qhp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %qc = llvm.load %qcp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %qok = arith.cmpi sge, %qh, %qc : i64
    %two = arith.cmpi sgt, %no, %c1 : i64
    %s1 = arith.andi %skew0, %heavy : i1
    %s2 = arith.andi %s1, %qok : i1
    %skew = arith.andi %s2, %two : i1
    %st = layout.load %c, @steer_ctl::@streak : !llvm.ptr -> i64
    %st1 = arith.addi %st, %c1 : i64
    %streak = arith.select %skew, %st1, %c0 : i64
    layout.store %streak, %c, @steer_ctl::@streak : i64, !llvm.ptr
    %ready = arith.cmpi sge, %streak, %streakmin : i64
    %r = scf.if %ready -> (i64) {
      %gap = arith.subi %ext#1, %ext#3 : i64
      %half = arith.shrui %gap, %c1 : i64
      %best:2 = scf.for %e = %c0 to %n step %c1 iter_args(%be = %m1, %bl = %c0) -> (i64, i64) : i64 {
        %o = func.call @steer_ctl_owner(%c, %e) : (!llvm.ptr, i64) -> i64
        %onhot = arith.cmpi eq, %o, %ext#0 : i64
        %dp = layout.addr %c, @steer_ctl::@drain[%e] : !llvm.ptr
        %dr = func.call @gload(%dp) : (!llvm.ptr) -> i64
        %still = arith.cmpi eq, %dr, %c0 : i64
        %ma = layout.load %c, @steer_ctl::@moved_at[%e] : !llvm.ptr -> i64
        %age = arith.subi %now, %ma : i64
        %never = arith.cmpi eq, %ma, %c0 : i64
        %old = arith.cmpi sge, %age, %residence : i64
        %settled = arith.ori %never, %old : i1
        %l = layout.load %c, @steer_ctl::@load[%e] : !llvm.ptr -> i64
        %fits = arith.cmpi sle, %l, %half : i64
        // Material: at least 1/8 of the gap (no churn of tiny groups).
        %l8 = arith.muli %l, %c8 : i64
        %some = arith.cmpi sge, %l8, %gap : i64
        %more = arith.cmpi sgt, %l, %bl : i64
        %a0 = arith.andi %onhot, %still : i1
        %a1 = arith.andi %a0, %settled : i1
        %a2 = arith.andi %fits, %some : i1
        %a3 = arith.andi %a1, %a2 : i1
        %take = arith.andi %a3, %more : i1
        %ne = arith.select %take, %e, %be : i64
        %nl = arith.select %take, %l, %bl : i64
        scf.yield %ne, %nl : i64, i64
      }
      %found = arith.cmpi sge, %best#0, %c0 : i64
      scf.if %found {
        llvm.store %ext#2, %to_out : i64, !llvm.ptr
        layout.store %c0, %c, @steer_ctl::@streak : i64, !llvm.ptr
      }
      scf.yield %best#0 : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }

  func.func @steer_ctl_move(%c: !llvm.ptr, %e: i64, %to: i64, %now: i64) {
    %c1 = arith.constant 1 : i64
    %a = func.call @steer_ctl_owner(%c, %e) : (!llvm.ptr, i64) -> i64
    %a1 = arith.addi %a, %c1 : i64
    %dp = layout.addr %c, @steer_ctl::@drain[%e] : !llvm.ptr
    llvm.store %a1, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    func.call @steer_ctl_assign(%c, %e, %to) : (!llvm.ptr, i64, i64) -> ()
    layout.store %now, %c, @steer_ctl::@moved_at[%e] : i64, !llvm.ptr
    %m = layout.load %c, @steer_ctl::@moves : !llvm.ptr -> i64
    %m1 = arith.addi %m, %c1 : i64
    layout.store %m1, %c, @steer_ctl::@moves : i64, !llvm.ptr
    return
  }

  //===-- receive path ----------------------------------------------------===//

  func.func @steer_wait(%t: i64) -> !llvm.ptr {
    %tk = func.call @task(%t) : (i64) -> !llvm.ptr
    %w = layout.load %tk, @steer_task::@waitp : !llvm.ptr -> !llvm.ptr
    return %w : !llvm.ptr
  }

  // Group of pkt, or -1 when it has none (RSS without a hash report).
  func.func private @group_of(%c: !llvm.ptr, %pkt: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.load %c, @steer_ctl::@n : !llvm.ptr -> i64
    %mask = arith.subi %n, %c1 : i64
    %gm = llvm.mlir.addressof @st_mode : !llvm.ptr
    %mode = func.call @gload(%gm) : (!llvm.ptr) -> i64
    %rps = arith.cmpi eq, %mode, %c2 : i64
    %r = scf.if %rps -> (i64) {
      %f = llvm.call @pkt_frame(%pkt) : (!llvm.ptr) -> !llvm.ptr
      %l = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
      %h = llvm.call @net_flow_hash(%f, %l) : (!llvm.ptr, i64) -> i64
      %e = arith.andi %h, %mask : i64
      scf.yield %e : i64
    } else {
      %w = layout.load %pkt, @pkt::@rx_hash : !llvm.ptr -> i64
      %rep0 = arith.shrui %w, %c32 : i64
      %m16 = arith.constant 65535 : i64
      %rep = arith.andi %rep0, %m16 : i64
      %has = arith.cmpi ne, %rep, %c0 : i64
      %e = arith.andi %w, %mask : i64
      %v = arith.select %has, %e, %m1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Task t processes pkt of group e (-1: unaccounted).
  func.func private @process(%c: !llvm.ptr, %t: i64, %e: i64, %pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %has = arith.cmpi sge, %e, %c0 : i64
    scf.if %has {
      %l = llvm.call @pkt_len(%pkt) : (!llvm.ptr) -> i64
      func.call @steer_ctl_account(%c, %e, %l) : (!llvm.ptr, i64, i64) -> ()
    }
    %now = llvm.call @monotonic_ns() : () -> i64
    %at = layout.load %pkt, @pkt::@tstamp : !llvm.ptr -> i64
    %d0 = arith.subi %now, %at : i64
    %d = arith.maxsi %d0, %c0 : i64
    func.call @steer_ctl_qdelay(%c, %t, %d) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @net_input(%pkt) : (!llvm.ptr) -> ()
    return
  }

  // Hands pkt to task o's ring (dropped when full) and wakes it.
  func.func private @handoff(%o: i64, %pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %tk = func.call @task(%o) : (i64) -> !llvm.ptr
    %ring = layout.load %tk, @steer_task::@ring : !llvm.ptr -> !llvm.ptr
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %pkt, %slot : !llvm.ptr, !llvm.ptr
    %x = llvm.call @mpsc_push(%ring, %slot) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %x, %c0 : i64
    scf.if %ok {
      func.call @stat_add(%c0, %c1) : (i64, i64) -> ()
      %w = layout.load %tk, @steer_task::@waitp : !llvm.ptr -> !llvm.ptr
      work.wake %w, %c1
    } else {
      llvm.call @pkt_free(%pkt) : (!llvm.ptr) -> ()
      func.call @stat_add(%c3, %c1) : (i64, i64) -> ()
    }
    return
  }

  func.func @steer_rx(%t: i64, %pkt: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %low = arith.constant 4294967295 : i64
    %gm = llvm.mlir.addressof @st_mode : !llvm.ptr
    %mode = func.call @gload(%gm) : (!llvm.ptr) -> i64
    %none = arith.cmpi eq, %mode, %c0 : i64
    scf.if %none {
      llvm.call @net_input(%pkt) : (!llvm.ptr) -> ()
    } else {
      %c = func.call @ctl() : () -> !llvm.ptr
      %e = func.call @group_of(%c, %pkt) : (!llvm.ptr, !llvm.ptr) -> i64
      %grouped = arith.cmpi sge, %e, %c0 : i64
      // done: handed to another task.
      %done = scf.if %grouped -> (i1) {
        %o = func.call @steer_ctl_owner(%c, %e) : (!llvm.ptr, i64) -> i64
        %dp = layout.addr %c, @steer_ctl::@drain[%e] : !llvm.ptr
        %d = func.call @gload(%dp) : (!llvm.ptr) -> i64
        %da = arith.andi %d, %low : i64
        %old = arith.subi %da, %c1 : i64
        %draining = arith.cmpi ne, %d, %c0 : i64
        %other = arith.cmpi ne, %old, %t : i64
        %fwd = arith.andi %draining, %other : i1
        %sent = scf.if %fwd -> (i1) {
          %lk = llvm.mlir.addressof @st_lock : !llvm.ptr
          %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
          %d2 = func.call @gload(%dp) : (!llvm.ptr) -> i64
          %still = arith.cmpi ne, %d2, %c0 : i64
          scf.if %still {
            func.call @handoff(%old, %pkt) : (i64, !llvm.ptr) -> ()
          }
          llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
          scf.yield %still : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %rps = arith.cmpi eq, %mode, %c2 : i64
        %elsewhere = arith.cmpi ne, %o, %t : i64
        %disp0 = arith.andi %rps, %elsewhere : i1
        %t1 = arith.constant true
        %nsent = arith.xori %sent, %t1 : i1
        %disp = arith.andi %disp0, %nsent : i1
        scf.if %disp {
          func.call @handoff(%o, %pkt) : (i64, !llvm.ptr) -> ()
        }
        %any = arith.ori %sent, %disp : i1
        scf.yield %any : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %t2 = arith.constant true
      %local = arith.xori %done, %t2 : i1
      scf.if %local {
        func.call @process(%c, %t, %e, %pkt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      }
    }
    return
  }

  func.func @steer_run(%t: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %gm = llvm.mlir.addressof @st_mode : !llvm.ptr
    %mode = func.call @gload(%gm) : (!llvm.ptr) -> i64
    %none = arith.cmpi eq, %mode, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %c = func.call @ctl() : () -> !llvm.ptr
      %tk = func.call @task(%t) : (i64) -> !llvm.ptr
      %ring = layout.load %tk, @steer_task::@ring : !llvm.ptr -> !llvm.ptr
      %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %n = scf.while (%k = %c0) : (i64) -> i64 {
        %x = llvm.call @mpsc_pop(%ring, %slot) : (!llvm.ptr, !llvm.ptr) -> i64
        %got = arith.cmpi eq, %x, %c0 : i64
        %k1 = scf.if %got -> (i64) {
          %pkt = llvm.load %slot : !llvm.ptr -> !llvm.ptr
          %e = func.call @group_of(%c, %pkt) : (!llvm.ptr, !llvm.ptr) -> i64
          func.call @process(%c, %t, %e, %pkt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
          %kk = arith.addi %k, %c1 : i64
          scf.yield %kk : i64
        } else {
          scf.yield %k : i64
        }
        scf.condition(%got) %k1 : i64
      } do {
      ^bb0(%k: i64):
        scf.yield %k : i64
      }
      func.call @stat_add(%c1, %n) : (i64, i64) -> ()
      scf.yield %n : i64
    }
    return %r : i64
  }

  func.func @steer_draining(%t: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %ready = arith.constant 4294967296 : i64
    %gm = llvm.mlir.addressof @st_mode : !llvm.ptr
    %mode = func.call @gload(%gm) : (!llvm.ptr) -> i64
    %none = arith.cmpi eq, %mode, %c0 : i64
    %r = scf.if %none -> (i1) {
      scf.yield %false : i1
    } else {
      %c = func.call @ctl() : () -> !llvm.ptr
      %n = layout.load %c, @steer_ctl::@n : !llvm.ptr -> i64
      %t1 = arith.addi %t, %c1 : i64
      %want = arith.ori %t1, %ready : i64
      %any = scf.for %e = %c0 to %n step %c1 iter_args(%a = %false) -> (i1) : i64 {
        %dp = layout.addr %c, @steer_ctl::@drain[%e] : !llvm.ptr
        %d = func.call @gload(%dp) : (!llvm.ptr) -> i64
        %mine = arith.cmpi eq, %d, %want : i64
        %a1 = arith.ori %a, %mine : i1
        scf.yield %a1 : i1
      }
      scf.yield %any : i1
    }
    return %r : i1
  }

  func.func @steer_drain_done(%t: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ready = arith.constant 4294967296 : i64
    %c = func.call @ctl() : () -> !llvm.ptr
    %n = layout.load %c, @steer_ctl::@n : !llvm.ptr -> i64
    %t1 = arith.addi %t, %c1 : i64
    %want = arith.ori %t1, %ready : i64
    %tk = func.call @task(%t) : (i64) -> !llvm.ptr
    %ring = layout.load %tk, @steer_task::@ring : !llvm.ptr -> !llvm.ptr
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @st_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    // Forwarders push only under this lock, so an empty ring here stays
    // empty of drained groups.
    %x = llvm.call @mpsc_pop(%ring, %slot) : (!llvm.ptr, !llvm.ptr) -> i64
    %empty = arith.cmpi ne, %x, %c0 : i64
    scf.if %empty {
      scf.for %e = %c0 to %n step %c1 : i64 {
        %dp = layout.addr %c, @steer_ctl::@drain[%e] : !llvm.ptr
        %d = func.call @gload(%dp) : (!llvm.ptr) -> i64
        %mine = arith.cmpi eq, %d, %want : i64
        scf.if %mine {
          llvm.store %c0, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        }
      }
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    // A packet popped above was queued before the check: process it now
    // (the drains stay until the next empty check).
    %t2 = arith.constant true
    %got = arith.xori %empty, %t2 : i1
    scf.if %got {
      %pkt = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %e = func.call @group_of(%c, %pkt) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @process(%c, %t, %e, %pkt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> ()
      func.call @stat_add(%c1, %c1) : (i64, i64) -> ()
    }
    return
  }

  //===-- moves -----------------------------------------------------------===//

  // Marks the drain of group e ready and wakes its old owner.
  func.func private @drain_ready(%c: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ready = arith.constant 4294967296 : i64
    %low = arith.constant 4294967295 : i64
    %dp = layout.addr %c, @steer_ctl::@drain[%e] : !llvm.ptr
    %d = func.call @gload(%dp) : (!llvm.ptr) -> i64
    %set = arith.cmpi ne, %d, %c0 : i64
    scf.if %set {
      %r = arith.ori %d, %ready : i64
      llvm.store %r, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %da = arith.andi %d, %low : i64
      %old = arith.subi %da, %c1 : i64
      %w = func.call @steer_wait(%old) : (i64) -> !llvm.ptr
      work.wake %w, %c1
    }
    return
  }

  // Programs the device's indirection table from the owners.
  func.func private @rss_apply(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %c128 = arith.constant 128 : i64
    %types = arith.constant 63 : i64
    %n = layout.load %c, @steer_ctl::@n : !llvm.ptr -> i64
    %table = llvm.alloca %c128 x i16 : (i64) -> !llvm.ptr
    scf.for %e = %c0 to %n step %c1 : i64 {
      %o = func.call @steer_ctl_owner(%c, %e) : (!llvm.ptr, i64) -> i64
      %o16 = arith.trunci %o : i64 to i16
      %p = llvm.getelementptr %table[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %o16, %p : i16, !llvm.ptr
    }
    %gp = llvm.mlir.addressof @st_pairs : !llvm.ptr
    %np = func.call @gload(%gp) : (!llvm.ptr) -> i64
    %key = llvm.mlir.addressof @net_rss_default_key : !llvm.ptr
    %x = llvm.call @net_rss_config(%types, %table, %n, %c0, %np, %key, %c40) : (i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %x : i64
  }

  // RSS: one rebalancing step.
  func.func private @tick_rss(%c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %to = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %e = func.call @steer_ctl_tick(%c, %now, %to) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %go = arith.cmpi sge, %e, %c0 : i64
    scf.if %go {
      %dst = llvm.load %to : !llvm.ptr -> i64
      %a = func.call @steer_ctl_owner(%c, %e) : (!llvm.ptr, i64) -> i64
      func.call @steer_ctl_move(%c, %e, %dst, %now) : (!llvm.ptr, i64, i64, i64) -> ()
      %x = func.call @rss_apply(%c) : (!llvm.ptr) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        func.call @stat_add(%c2, %c1) : (i64, i64) -> ()
        func.call @drain_ready(%c, %e) : (!llvm.ptr, i64) -> ()
      } else {
        // The device kept the old table: the group stays with a.
        func.call @steer_ctl_assign(%c, %e, %a) : (!llvm.ptr, i64, i64) -> ()
        %dp = layout.addr %c, @steer_ctl::@drain[%e] : !llvm.ptr
        llvm.store %c0, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      }
    }
    return
  }

  // RPS: moves every group to its jump-hash CPU (on) or to task 0 (off).
  func.func private @rps_switch(%c: !llvm.ptr, %on: i1, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = layout.load %c, @steer_ctl::@n : !llvm.ptr -> i64
    %no = layout.load %c, @steer_ctl::@owners : !llvm.ptr -> i64
    scf.for %e = %c0 to %n step %c1 : i64 {
      %h = func.call @mix64(%e) : (i64) -> i64
      %j = func.call @jump_hash(%h, %no) : (i64, i64) -> i64
      %to = arith.select %on, %j, %c0 : i64
      %o = func.call @steer_ctl_owner(%c, %e) : (!llvm.ptr, i64) -> i64
      %dp = layout.addr %c, @steer_ctl::@drain[%e] : !llvm.ptr
      %d = func.call @gload(%dp) : (!llvm.ptr) -> i64
      %idle = arith.cmpi eq, %d, %c0 : i64
      %diff = arith.cmpi ne, %o, %to : i64
      %mv = arith.andi %idle, %diff : i1
      scf.if %mv {
        func.call @steer_ctl_move(%c, %e, %to, %now) : (!llvm.ptr, i64, i64, i64) -> ()
        func.call @drain_ready(%c, %e) : (!llvm.ptr, i64) -> ()
        func.call @stat_add(%c2, %c1) : (i64, i64) -> ()
      }
    }
    %g = llvm.mlir.addressof @st_rps_on : !llvm.ptr
    %v = arith.extui %on : i1 to i64
    llvm.store %v, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  // RPS: switch on / off by the receive task's queue delay, rebalance
  // while on.
  func.func private @tick_rps(%c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c50 = arith.constant 50 : i64
    %gt = llvm.mlir.addressof @st_rps_ns : !llvm.ptr
    %thr = func.call @gload(%gt) : (!llvm.ptr) -> i64
    %go = llvm.mlir.addressof @st_rps_on : !llvm.ptr
    %on = func.call @gload(%go) : (!llvm.ptr) -> i64
    %ison = arith.cmpi ne, %on, %c0 : i64
    %q0p = func.call @qd(%c, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %q0 = llvm.load %q0p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %half = arith.shrui %thr, %c1 : i64
    %busy = arith.cmpi sgt, %q0, %thr : i64
    %calm = arith.cmpi slt, %q0, %half : i64
    %always = arith.cmpi eq, %thr, %c0 : i64
    %t = arith.constant true
    %off = arith.xori %ison, %t : i1
    // Streak towards switching: busy while off, calm while on.
    %w0 = arith.andi %off, %busy : i1
    %w1 = arith.andi %ison, %calm : i1
    %toward = arith.ori %w0, %w1 : i1
    %gs = llvm.mlir.addressof @st_rps_streak : !llvm.ptr
    %s = func.call @gload(%gs) : (!llvm.ptr) -> i64
    %s1 = arith.addi %s, %c1 : i64
    %ns = arith.select %toward, %s1, %c0 : i64
    llvm.store %ns, %gs atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    %need = arith.select %ison, %c50, %c5 : i64
    %flip0 = arith.cmpi sge, %ns, %need : i64
    %nalw = arith.xori %always, %t : i1
    %flip = arith.andi %flip0, %nalw : i1
    scf.if %flip {
      llvm.store %c0, %gs atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      func.call @rps_switch(%c, %off, %now) : (!llvm.ptr, i1, i64) -> ()
    } else {
      scf.if %ison {
        %to = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %e = func.call @steer_ctl_tick(%c, %now, %to) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %mv = arith.cmpi sge, %e, %c0 : i64
        scf.if %mv {
          %dst = llvm.load %to : !llvm.ptr -> i64
          func.call @steer_ctl_move(%c, %e, %dst, %now) : (!llvm.ptr, i64, i64, i64) -> ()
          func.call @drain_ready(%c, %e) : (!llvm.ptr, i64) -> ()
          func.call @stat_add(%c2, %c1) : (i64, i64) -> ()
        }
      }
    }
    return
  }

  // The steering task: one controller tick every 100 ms.
  func.func private @steer_task(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %period = arith.constant 100000000 : i64
    %true = arith.constant true
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      %s = llvm.call @sleep_ns(%period) : (i64) -> i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %c = func.call @ctl() : () -> !llvm.ptr
      %gm = llvm.mlir.addressof @st_mode : !llvm.ptr
      %mode = func.call @gload(%gm) : (!llvm.ptr) -> i64
      // Mode 0: steering is off for the current device (steer_init).
      %rss = arith.cmpi eq, %mode, %c1 : i64
      %c2 = arith.constant 2 : i64
      %rps = arith.cmpi eq, %mode, %c2 : i64
      scf.if %rss {
        func.call @tick_rss(%c, %now) : (!llvm.ptr, i64) -> ()
      }
      scf.if %rps {
        func.call @tick_rps(%c, %now) : (!llvm.ptr, i64) -> ()
      }
      scf.yield
    }
    return %c0 : i64
  }

  // A software receive task (CPU t >= 1): its handoff ring and drains.
  func.func private @rps_task(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = llvm.ptrtoint %arg : !llvm.ptr to i64
    %w = func.call @steer_wait(%t) : (i64) -> !llvm.ptr
    %true = arith.constant true
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %n = func.call @steer_run(%t) : (i64) -> i64
      %idle = arith.cmpi eq, %n, %c0 : i64
      scf.if %idle {
        %dr = func.call @steer_draining(%t) : (i64) -> i1
        scf.if %dr {
          func.call @steer_drain_done(%t) : (i64) -> ()
        } else {
          %v = work.wait %w
        }
      }
      scf.yield
    }
    return %c0 : i64
  }

  // Seeds the table of ctl for a device's configuration (mode 1 RSS, 2
  // RPS): task rings (made once) and wait objects, initial owners, no
  // drains, software steering off unless net.rps_us=0.
  func.func private @seed(%ctl: !llvm.ptr, %mode: i64, %pairs: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %ring = arith.constant 1024 : i64
    %k1000 = arith.constant 1000 : i64
    %dflt = arith.constant 100 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %ctl, @steer_ctl::@n : !llvm.ptr -> i64
    %owners = layout.load %ctl, @steer_ctl::@owners : !llvm.ptr -> i64
    // Rings and wait objects: pair tasks use their queue's wait object.
    scf.for %t = %c0 to %owners step %c1 : i64 {
      %tk = func.call @task(%t) : (i64) -> !llvm.ptr
      %old = layout.load %tk, @steer_task::@ring : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %old, %null : !llvm.ptr
      scf.if %none {
        %q = llvm.call @mpsc_create(%ring, %c8) : (i64, i64) -> !llvm.ptr
        layout.store %q, %tk, @steer_task::@ring : !llvm.ptr, !llvm.ptr
      }
      %pairtask = arith.cmpi ult, %t, %pairs : i64
      %w = scf.if %pairtask -> (!llvm.ptr) {
        %rw = llvm.call @net_rx_wait(%t) : (i64) -> !llvm.ptr
        scf.yield %rw : !llvm.ptr
      } else {
        %own = layout.addr %tk, @steer_task::@wait : !llvm.ptr
        scf.if %none {
          llvm.call @wait_init(%own) : (!llvm.ptr) -> ()
        }
        scf.yield %own : !llvm.ptr
      }
      layout.store %w, %tk, @steer_task::@waitp : !llvm.ptr, !llvm.ptr
    }
    scf.for %e = %c0 to %n step %c1 : i64 {
      %dp = layout.addr %ctl, @steer_ctl::@drain[%e] : !llvm.ptr
      llvm.store %c0, %dp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    }
    %isrss = arith.cmpi eq, %mode, %c1 : i64
    scf.if %isrss {
      scf.for %e = %c0 to %n step %c1 : i64 {
        %o = llvm.call @net_rss_entry(%e) : (i64) -> i64
        func.call @steer_ctl_assign(%ctl, %e, %o) : (!llvm.ptr, i64, i64) -> ()
      }
    } else {
      // Software steering starts off (every group on task 0) unless
      // net.rps_us=0 says it always pays (groups at their jump-hash CPU).
      %kr = llvm.mlir.addressof @k_rps : !llvm.ptr
      %us = llvm.call @boot_arg_num(%kr, %c10, %dflt) : (!llvm.ptr, i64, i64) -> i64
      %ns = arith.muli %us, %k1000 : i64
      %gt = llvm.mlir.addressof @st_rps_ns : !llvm.ptr
      llvm.store %ns, %gt atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %always = arith.cmpi eq, %ns, %c0 : i64
      %go = llvm.mlir.addressof @st_rps_on : !llvm.ptr
      %oni = arith.extui %always : i1 to i64
      llvm.store %oni, %go atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %gs = llvm.mlir.addressof @st_rps_streak : !llvm.ptr
      llvm.store %c0, %gs atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.for %e = %c0 to %n step %c1 : i64 {
        %h = func.call @mix64(%e) : (i64) -> i64
        %j = func.call @jump_hash(%h, %owners) : (i64, i64) -> i64
        %o = arith.select %always, %j, %c0 : i64
        func.call @steer_ctl_assign(%ctl, %e, %o) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    %gp = llvm.mlir.addressof @st_pairs : !llvm.ptr
    llvm.store %pairs, %gp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @steer_init(%pairs: i64, %cpus: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nt = layout.constant @STEER_TASKS
    %ne = layout.constant @STEER_ENTRIES
    %feat = llvm.call @net_features() : () -> i64
    %fhash = arith.constant 144115188075855872 : i64
    %hb = arith.andi %feat, %fhash : i64
    %hashrep = arith.cmpi ne, %hb, %c0 : i64
    %rssn = llvm.call @net_rss_entries() : () -> i64
    %multi = arith.cmpi sgt, %cpus, %c1 : i64
    %mq = arith.cmpi sgt, %pairs, %c1 : i64
    %hastab = arith.cmpi sgt, %rssn, %c0 : i64
    %r0 = arith.andi %mq, %hastab : i1
    %rss = arith.andi %r0, %hashrep : i1
    %single = arith.cmpi eq, %pairs, %c1 : i64
    %rps = arith.andi %single, %multi : i1
    %m1 = arith.select %rss, %c1, %c0 : i64
    %mode0 = arith.select %rps, %c2, %m1 : i64
    %ncpu = arith.minui %cpus, %nt : i64
    %owners = arith.select %rss, %pairs, %ncpu : i64
    %n = arith.select %rss, %rssn, %ne : i64
    %want = arith.cmpi ne, %mode0, %c0 : i64
    %gm = llvm.mlir.addressof @st_mode : !llvm.ptr
    %gk = llvm.mlir.addressof @st_kind : !llvm.ptr
    %gc = llvm.mlir.addressof @st_ctl : !llvm.ptr
    %old = func.call @ctl() : () -> !llvm.ptr
    %fresh = llvm.icmp "eq" %old, %null : !llvm.ptr
    %mode = scf.if %fresh -> (i64) {
      // The first configuration that wants steering builds the table and
      // starts the steering task (and the software receive tasks).
      %ctl = scf.if %want -> (!llvm.ptr) {
        %x = func.call @steer_ctl_create(%n, %owners) : (i64, i64) -> !llvm.ptr
        scf.yield %x : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      %have = llvm.icmp "ne" %ctl, %null : !llvm.ptr
      %md = arith.select %have, %mode0, %c0 : i64
      scf.if %have {
        func.call @seed(%ctl, %md, %pairs) : (!llvm.ptr, i64, i64) -> ()
        %isrps = arith.cmpi eq, %md, %c2 : i64
        scf.if %isrps {
          scf.for %t2 = %c1 to %owners step %c1 : i64 {
            %a = llvm.inttoptr %t2 : i64 to !llvm.ptr
            %tid = work.spawn @rps_task(%a) io near %t2
          }
        }
        llvm.store %md, %gk atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %ci = llvm.ptrtoint %ctl : !llvm.ptr to i64
        llvm.store %ci, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        llvm.store %md, %gm atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %z = llvm.mlir.zero : !llvm.ptr
        %st = work.spawn @steer_task(%z) io on %c0
      }
      scf.yield %md : i64
    } else {
      // A later device (hot-plug): the table, its tasks and the steering
      // task stay; packets are processed where they arrive while it is
      // re-seeded for the device, and for good when the device needs
      // another kind or shape of table.
      llvm.store %c0, %gm atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      %kind = llvm.load %gk atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %on = layout.load %old, @steer_ctl::@n : !llvm.ptr -> i64
      %oo = layout.load %old, @steer_ctl::@owners : !llvm.ptr -> i64
      %s0 = arith.cmpi eq, %kind, %mode0 : i64
      %s1 = arith.cmpi eq, %on, %n : i64
      %s2 = arith.cmpi eq, %oo, %owners : i64
      %s01 = arith.andi %s0, %s1 : i1
      %s012 = arith.andi %s01, %s2 : i1
      %same = arith.andi %s012, %want : i1
      %md = arith.select %same, %mode0, %c0 : i64
      scf.if %same {
        func.call @seed(%old, %md, %pairs) : (!llvm.ptr, i64, i64) -> ()
      }
      llvm.store %md, %gm atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %md : i64
    }
    return %mode : i64
  }

  func.func @steer_stat(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %lt4 = arith.cmpi ult, %k, %c4 : i64
    %r = scf.if %lt4 -> (i64) {
      %g = func.call @st_stats_ctr() : () -> !llvm.ptr
      %v = func.call @pcpu_ctr_sum(%g, %k) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      %is4 = arith.cmpi eq, %k, %c4 : i64
      %is5 = arith.cmpi eq, %k, %c5 : i64
      %gm = llvm.mlir.addressof @st_mode : !llvm.ptr
      %mode = func.call @gload(%gm) : (!llvm.ptr) -> i64
      %go = llvm.mlir.addressof @st_rps_on : !llvm.ptr
      %on = func.call @gload(%go) : (!llvm.ptr) -> i64
      %a = arith.select %is5, %on, %m1 : i64
      %b = arith.select %is4, %mode, %a : i64
      scf.yield %b : i64
    }
    return %r : i64
  }
}
