// Durable frontier (spec §34.4: "A separate durable frontier identifies
// which completed groups have actually reached persistent storage"; §13.3:
// RAM publication and durable completion are separate choices).
//
// Every shard's updates become visible in RAM when they are installed and
// durable with the shard's next commit.  The commit that captures the
// shard (store/store_log.mlir st_commit_owned, under the shard lock)
// writes its record with sequence q and advances the working state's
// record sequence to q + 1, so an update installed while the working
// sequence is g is durable once a commit with sequence >= g is durable:
// g is the update's group, and the shard's durable frontier is the
// sequence after its last durable commit record (@shard::@durable, set
// with release order after the record is durable; a cross-shard
// transaction's PREPARED record counts only once the coordinator's
// DECISION is durable, store/store_log.mlir st_decided, since recovery
// drops an undecided one).  The volume's frontier
// object is the vector of its shards' frontiers.  A caller that wants
// durability for what it installed takes a ticket (the shard's current
// group) and waits for it: if the frontier has not passed the ticket, a
// commit of the shard is requested (core/delegate.mlir flat combining, so
// concurrent waiters share one commit); that commit captures the shard
// after the request, so it covers every install before the ticket (and
// captures nothing when nothing was pending).
// Nothing else waits: reads and installs never consult the frontier.
//
//   store_ticket(st, shard) -> group | -EINVAL
//   store_frontier(st, out, max) -> shards: out[i] = shard i's durable
//       frontier (groups below it are durable), i < max
//   store_wait_durable(st, shard, ticket) -> 0 | err   returns once the
//       shard's frontier passed ticket
// Complexity: ticket O(1) under the shard lock; frontier O(shards);
// wait O(1) plus at most one commit.
module {
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @st_commit(!llvm.ptr, i64) -> i64

  func.func private @shard_of(%s: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %i, %n : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      scf.yield %sh : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @store_ticket(%s: !llvm.ptr, %i: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = func.call @shard_of(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %sh, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
      %g = layout.load %ws, @shard_state::@rec_seq : !llvm.ptr -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      scf.yield %g : i64
    }
    return %r : i64
  }

  func.func @store_frontier(%s: !llvm.ptr, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %m = arith.minui %n, %max : i64
    scf.for %i = %c0 to %m step %c1 : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %d = layout.load %sh, @shard::@durable atomic acquire : !llvm.ptr -> i64
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d, %p : i64, !llvm.ptr
    }
    return %n : i64
  }

  func.func @store_wait_durable(%s: !llvm.ptr, %i: i64, %ticket: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sh = func.call @shard_of(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %sh, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      // A commit requested after the install covers it: the flat-
      // combining owner captures the shard after the request was queued
      // (an empty capture means nothing was pending).
      %d = layout.load %sh, @shard::@durable atomic acquire : !llvm.ptr -> i64
      %passed = arith.cmpi ugt, %d, %ticket : i64
      %w = scf.if %passed -> (i64) {
        scf.yield %c0 : i64
      } else {
        %c = llvm.call @st_commit(%s, %i) : (!llvm.ptr, i64) -> i64
        %cbad = arith.cmpi slt, %c, %c0 : i64
        %e = arith.select %cbad, %c, %c0 : i64
        scf.yield %e : i64
      }
      scf.yield %w : i64
    }
    return %r : i64
  }
}
