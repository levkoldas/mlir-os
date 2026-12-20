// QUIC connection IDs, paths, migration and stateless reset
// (net/quic/conn_paths.mlir).
//
// Connection IDs (§5.1): ours are 8 random bytes whose stateless reset
// token is derived from the endpoint's reset key (§10.3.2); besides the
// handshake one (and the preferred_address one) we issue up to
// min(peer limit, 4) - 1 more with NEW_CONNECTION_ID and replace any the
// peer retires.  Up to 4 of the peer's IDs are kept with their reset
// tokens; retire_prior_to retires older ones (RETIRE_CONNECTION_ID) and
// moves us to a newer one.  Once its shard links the connection
// (qc_cids_link) each active ID of ours is a key of the shard's map
// (@quic_conn::@cid_map, lib/container/hashmap: the ID's 8 bytes as a u64
// -> the connection), kept in step as IDs are issued and retired
// (qc_cids_unlink when the shard drops it), so a datagram finds its
// connection in O(1) expected time; an ID already held by another
// connection of the shard is never issued.  A datagram that cannot be processed and ends
// in one of the peer's tokens is a stateless reset (§10.3.1): the
// connection drains at once, reported as -ECONNRESET.
//
// Paths and migration (§8.2, §9).  The current path is (socket slot, peer
// address, port); one alternative path is tracked: a candidate the client
// probes (quic_conn_migrate on a new socket, or the server's
// preferred_address, §9.6) or, at a server, the previous path kept as a
// fallback after the peer moved.  PATH_CHALLENGE carries 8 random bytes,
// is resent with exponential backoff from the PTO and abandoned after 3 x max(PTO, initial PTO)
// (§8.2.4); PATH_RESPONSE is sent on the path the challenge arrived on and
// datagrams carrying either are padded to 1200 bytes (§8.2.1-8.2.2, within
// the anti-amplification limit).  A challenge that the limit kept below
// 1200 bytes validates the address but not the path MTU: a second,
// expanded one follows before the path counts as validated (§8.2.3).  A
// server that receives a non-probing packet with the highest packet number
// from another address moves to it at once (§9.3), limits itself to 3x
// until the new path is validated, changes to an unused connection ID of
// the peer when the peer changed its own (§9.5, NAT rebindings keep the
// ID), resets congestion control and RTT unless only the port changed
// (§9.4), and falls back to the old path when validation fails (§9.3.2).  Packets from unknown addresses before the
// handshake is confirmed are dropped.
//
// Path MTU (DPLPMTUD, RFC 9000 §14.3, RFC 8899): a path starts at 1200
// bytes (BASE_PLPMTU).  Once the handshake is confirmed the sender probes
// with 1-RTT packets of PING and PADDING (net/quic/send.mlir
// pmtu_datagram, one in flight at a time, within the congestion window,
// never a congestion signal when lost): first the ceiling (the peer's
// max_udp_payload_size, our 2048-byte buffers and the IP layer's MTU
// towards the peer less the IP and UDP headers), then a binary search
// between the largest acknowledged size and the smallest failed one
// (MAX_PROBES = 3 losses of a size fail it) until they are less than 16
// bytes apart; an acknowledged probe raises the connection's datagram
// size at once.  The search restarts after PMTU_RAISE_TIMER = 600 s.
// Black holes (RFC 8899 §4.3): three ack-eliciting packets above 1200
// bytes lost with none acknowledged between them drop the size back to
// 1200 and search again below the size that failed.  A new path
// (qr_reset_path) starts over at 1200 bytes.  A client switches to a validated
// candidate with the new connection ID, retires the old one and resets
// congestion control and RTT.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @monotonic_ns() -> i64
  func.func private @qr_pto_ns(!llvm.ptr) -> i64
  func.func private @qr_reset_path(!llvm.ptr)
  func.func private @quic_ep_reset_token(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  func.func private @quic_ep_conn_cid(!llvm.ptr, !llvm.ptr)
  func.func private @quic_ep_count(!llvm.ptr, i64)
  func.func private @quic_ep_token_store(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @quic_reset_match(!llvm.ptr, i64, !llvm.ptr) -> i1
  func.func private @qc_free_if(!llvm.ptr)
  func.func private @qc_same(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @qc_closing(!llvm.ptr) -> i1
  func.func private @qc_close_enter(!llvm.ptr, i64, i64, i64)
  func.func private @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @hm_put(!llvm.ptr, i64, i64) -> i64
  func.func private @hm_del(!llvm.ptr, i64) -> i64
  func.func private @pmtu_get(!llvm.ptr) -> i64

  //===-- connection IDs ---------------------------------------------------===//

  // Key of one of our 8-byte IDs in the shard's map.
  func.func private @cid_key(%id: !llvm.ptr) -> i64 {
    %k = llvm.load %id {alignment = 1 : i64} : !llvm.ptr -> i64
    return %k : i64
  }

  // Enters our ID id for c in map unless a connection already holds it:
  // false on such a collision (2^-48 per pair: 6 random bytes) or out of
  // memory.
  func.func private @cid_put(%map: !llvm.ptr, %c: !llvm.ptr, %id: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %k = func.call @cid_key(%id) : (!llvm.ptr) -> i64
    %held = func.call @hm_get(%map, %k, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %free = arith.cmpi eq, %held, %c0 : i64
    %r = scf.if %free -> (i1) {
      %v = llvm.ptrtoint %c : !llvm.ptr to i64
      %p = func.call @hm_put(%map, %k, %v) : (!llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi sge, %p, %c0 : i64
      scf.yield %ok : i1
    } else {
      scf.yield %f : i1
    }
    return %r : i1
  }

  // The shard links c: its active IDs enter the shard's map.  -12 when one
  // cannot (the ones entered are removed again; c stays unmapped).
  func.func @qc_cids_link(%c: !llvm.ptr, %map: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %t = arith.constant true
    %enomem = arith.constant -12 : i64
    %ok = scf.for %i = %c0 to %c4 step %c1 iter_args(%all = %t) -> (i1) : i64 {
      %sl = func.call @qc_our_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
      %used = arith.cmpi sge, %seq, %c0 : i64
      %go = arith.andi %used, %all : i1
      %r = scf.if %go -> (i1) {
        %id = layout.addr %sl, @quic_our_cid::@id : !llvm.ptr
        %e = func.call @cid_put(%map, %c, %id) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
        scf.yield %e : i1
      } else {
        scf.yield %all : i1
      }
      scf.yield %r : i1
    }
    %res = scf.if %ok -> (i64) {
      layout.store %map, %c, @quic_conn::@cid_map : !llvm.ptr, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      %me = llvm.ptrtoint %c : !llvm.ptr to i64
      %vp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c4 step %c1 : i64 {
        %sl = func.call @qc_our_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %seq = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
        %used = arith.cmpi sge, %seq, %c0 : i64
        scf.if %used {
          %id = layout.addr %sl, @quic_our_cid::@id : !llvm.ptr
          %k = func.call @cid_key(%id) : (!llvm.ptr) -> i64
          %h = func.call @hm_get(%map, %k, %vp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %v = llvm.load %vp : !llvm.ptr -> i64
          %held = arith.cmpi ne, %h, %c0 : i64
          %mine = arith.cmpi eq, %v, %me : i64
          %del = arith.andi %held, %mine : i1
          scf.if %del {
            %d = func.call @hm_del(%map, %k) : (!llvm.ptr, i64) -> i64
          }
        }
      }
      scf.yield %enomem : i64
    }
    return %res : i64
  }

  // The shard drops c: its IDs leave the shard's map.
  func.func @qc_cids_unlink(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %map = layout.load %c, @quic_conn::@cid_map : !llvm.ptr -> !llvm.ptr
    %linked = llvm.icmp "ne" %map, %null : !llvm.ptr
    scf.if %linked {
      scf.for %i = %c0 to %c4 step %c1 : i64 {
        %sl = func.call @qc_our_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %seq = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
        %used = arith.cmpi sge, %seq, %c0 : i64
        scf.if %used {
          %id = layout.addr %sl, @quic_our_cid::@id : !llvm.ptr
          %k = func.call @cid_key(%id) : (!llvm.ptr) -> i64
          %d = func.call @hm_del(%map, %k) : (!llvm.ptr, i64) -> i64
        }
      }
      layout.store %null, %c, @quic_conn::@cid_map : !llvm.ptr, !llvm.ptr
    }
    return
  }

  func.func @qc_our_slot(%c: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %c, @quic_conn::@our_cids[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func @qc_peer_slot(%c: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %c, @quic_conn::@peer_cids[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Fills free slots of ours up to min(peer limit, 4) active IDs; new ones
  // are announced with NEW_CONNECTION_ID.
  func.func @qc_issue_cids(%c: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %lim0 = layout.load %c, @quic_conn::@peer_cid_limit : !llvm.ptr -> i64
    %lim = arith.minsi %lim0, %c4 : i64
    %active = scf.for %i = %c0 to %c4 step %c1 iter_args(%n = %c0) -> (i64) : i64 {
      %sl = func.call @qc_our_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
      %used = arith.cmpi sge, %seq, %c0 : i64
      %inc = arith.extui %used : i1 to i64
      %n2 = arith.addi %n, %inc : i64
      scf.yield %n2 : i64
    }
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%n = %active) -> (i64) : i64 {
      %sl = func.call @qc_our_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
      %free = arith.cmpi slt, %seq, %c0 : i64
      %room = arith.cmpi slt, %n, %lim : i64
      %go = arith.andi %free, %room : i1
      %n2 = scf.if %go -> (i64) {
        %id = layout.addr %sl, @quic_our_cid::@id : !llvm.ptr
        func.call @quic_ep_conn_cid(%c, %id) : (!llvm.ptr, !llvm.ptr) -> ()
        // A linked connection's new ID enters the shard's map first; one
        // that cannot stays unissued (a later call tries a fresh one).
        %map = layout.load %c, @quic_conn::@cid_map : !llvm.ptr -> !llvm.ptr
        %unlinked = llvm.icmp "eq" %map, %null : !llvm.ptr
        %reg = scf.if %unlinked -> (i1) {
          scf.yield %unlinked : i1
        } else {
          %e = func.call @cid_put(%map, %c, %id) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
          scf.yield %e : i1
        }
        %nr = scf.if %reg -> (i64) {
        %next = layout.load %c, @quic_conn::@next_seq : !llvm.ptr -> i64
        layout.store %next, %sl, @quic_our_cid::@seq : i64, !llvm.ptr
        %nx = arith.addi %next, %c1 : i64
        layout.store %nx, %c, @quic_conn::@next_seq : i64, !llvm.ptr
        %tk = layout.addr %sl, @quic_our_cid::@reset_token : !llvm.ptr
        %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
        func.call @quic_ep_reset_token(%ep, %id, %c8, %tk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
        %bits = layout.load %c, @quic_conn::@ncid_pending : !llvm.ptr -> i64
        %b = arith.shli %c1, %i : i64
        %nb = arith.ori %bits, %b : i64
        layout.store %nb, %c, @quic_conn::@ncid_pending : i64, !llvm.ptr
        %n3 = arith.addi %n, %c1 : i64
        scf.yield %n3 : i64
        } else {
          scf.yield %n : i64
        }
        scf.yield %nr : i64
      } else {
        scf.yield %n : i64
      }
      scf.yield %n2 : i64
    }
    return
  }

  // cid is the original Destination Connection ID the client chose for c
  // (our own IDs are found through the shard's map).
  func.func @qc_match_odcid(%c: !llvm.ptr, %cid: !llvm.ptr, %len: i64) -> i1 {
    %f = arith.constant false
    %odl = layout.load %c, @quic_conn::@odcid_len : !llvm.ptr -> i64
    %ol = arith.cmpi eq, %odl, %len : i64
    %orig = scf.if %ol -> (i1) {
      %od = layout.addr %c, @quic_conn::@odcid : !llvm.ptr
      %e = func.call @qc_same(%od, %cid, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %e : i1
    } else {
      scf.yield %f : i1
    }
    return %orig : i1
  }

  func.func @qc_peer_cid(%c: !llvm.ptr, %lenp: !llvm.ptr) -> !llvm.ptr {
    %cur = layout.load %c, @quic_conn::@peer_slot : !llvm.ptr -> i64
    %sl = func.call @qc_peer_slot(%c, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
    %len = layout.load %sl, @quic_peer_cid::@len : !llvm.ptr -> i64
    llvm.store %len, %lenp : i64, !llvm.ptr
    %id = layout.addr %sl, @quic_peer_cid::@id : !llvm.ptr
    return %id : !llvm.ptr
  }

  // The client adopts the server's chosen ID from its first Initial (§7.2).
  func.func @qc_set_peer_cid0(%c: !llvm.ptr, %cid: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %sl = func.call @qc_peer_slot(%c, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %len, %sl, @quic_peer_cid::@len : i64, !llvm.ptr
    %id = layout.addr %sl, @quic_peer_cid::@id : !llvm.ptr
    %m = llvm.call @memcpy(%id, %cid, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %len, %c, @quic_conn::@peer_iscid_len : i64, !llvm.ptr
    %ps = layout.addr %c, @quic_conn::@peer_iscid : !llvm.ptr
    %m2 = llvm.call @memcpy(%ps, %cid, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // Queues RETIRE_CONNECTION_ID for seq; false when 8 are already queued
  // (RFC 9000 §5.1.2: at least twice our active_connection_id_limit of 4
  // retirements may be outstanding).
  func.func @qc_queue_retire(%c: !llvm.ptr, %seq: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %n = layout.load %c, @quic_conn::@retire_count : !llvm.ptr -> i64
    %room = arith.cmpi slt, %n, %c8 : i64
    scf.if %room {
      layout.store %seq, %c, @quic_conn::@retire_seqs[%n] : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %c, @quic_conn::@retire_count : i64, !llvm.ptr
    }
    return %room : i1
  }

  // NEW_CONNECTION_ID (§19.15); returns 0 or a transport error code.
  func.func @qc_new_cid(%c: !llvm.ptr, %seq: i64, %rpt: i64, %cid: !llvm.ptr, %len: i64, %token: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %m1 = arith.constant -1 : i64
    %false0 = arith.constant false
    %true1 = arith.constant true
    %c8r = arith.constant 8 : i64
    %short = arith.cmpi slt, %len, %c1 : i64
    %long = arith.cmpi sgt, %len, %c20 : i64
    %rbad = arith.cmpi sgt, %rpt, %seq : i64
    %b1 = arith.ori %short, %long : i1
    %bad = arith.ori %b1, %rbad : i1
    cf.cond_br %bad, ^enc, ^go
  ^enc:
    return %c7 : i64
  ^go:
    %cur_rpt = layout.load %c, @quic_conn::@retire_prior_to : !llvm.ptr -> i64
    %dup = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %false0) -> (i1) : i64 {
      %sl = func.call @qc_peer_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %sl, @quic_peer_cid::@seq : !llvm.ptr -> i64
      %e = arith.cmpi eq, %s, %seq : i64
      %d2 = arith.ori %d, %e : i1
      scf.yield %d2 : i1
    }
    cf.cond_br %dup, ^ok, ^fresh
  ^fresh:
    // An ID we retired ourselves (migration, next_peer_cid) arriving again
    // is a retransmitted frame: ignored, never used again (§19.15).
    %again = scf.for %i = %c0 to %c8r step %c1 iter_args(%d = %false0) -> (i1) : i64 {
      %s = layout.load %c, @quic_conn::@peer_retired[%i] : !llvm.ptr -> i64
      %e = arith.cmpi eq, %s, %seq : i64
      %d2 = arith.ori %d, %e : i1
      scf.yield %d2 : i1
    }
    cf.cond_br %again, ^ok, ^newseq
  ^newseq:
    %stale = arith.cmpi slt, %seq, %cur_rpt : i64
    cf.cond_br %stale, ^retire_now, ^retire_old
  ^retire_now:
    %q = func.call @qc_queue_retire(%c, %seq) : (!llvm.ptr, i64) -> i1
    %rr = arith.select %q, %c0, %c9 : i64
    return %rr : i64
  ^retire_old:
    %raise = arith.cmpi sgt, %rpt, %cur_rpt : i64
    %qok = scf.if %raise -> (i1) {
      layout.store %rpt, %c, @quic_conn::@retire_prior_to : i64, !llvm.ptr
      %all = scf.for %i = %c0 to %c4 step %c1 iter_args(%g = %true1) -> (i1) : i64 {
        %sl = func.call @qc_peer_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %s = layout.load %sl, @quic_peer_cid::@seq : !llvm.ptr -> i64
        %used = arith.cmpi sge, %s, %c0 : i64
        %old = arith.cmpi slt, %s, %rpt : i64
        %ret = arith.andi %used, %old : i1
        %g2 = scf.if %ret -> (i1) {
          layout.store %m1, %sl, @quic_peer_cid::@seq : i64, !llvm.ptr
          %qq = func.call @qc_queue_retire(%c, %s) : (!llvm.ptr, i64) -> i1
          scf.yield %qq : i1
        } else {
          scf.yield %g : i1
        }
        %g3 = arith.andi %g, %g2 : i1
        scf.yield %g3 : i1
      }
      scf.yield %all : i1
    } else {
      scf.yield %true1 : i1
    }
    cf.cond_br %qok, ^store, ^limit
  ^store:
    %slot = scf.for %i = %c0 to %c4 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %sl = func.call @qc_peer_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %sl, @quic_peer_cid::@seq : !llvm.ptr -> i64
      %free = arith.cmpi slt, %s, %c0 : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %take = arith.andi %free, %none : i1
      %f2 = arith.select %take, %i, %f : i64
      scf.yield %f2 : i64
    }
    %full = arith.cmpi slt, %slot, %c0 : i64
    cf.cond_br %full, ^limit, ^put
  ^put:
    %sl = func.call @qc_peer_slot(%c, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %seq, %sl, @quic_peer_cid::@seq : i64, !llvm.ptr
    layout.store %len, %sl, @quic_peer_cid::@len : i64, !llvm.ptr
    %id = layout.addr %sl, @quic_peer_cid::@id : !llvm.ptr
    %m = llvm.call @memcpy(%id, %cid, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tk = layout.addr %sl, @quic_peer_cid::@reset_token : !llvm.ptr
    %m2 = llvm.call @memcpy(%tk, %token, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %c1, %sl, @quic_peer_cid::@token_known : i64, !llvm.ptr
    // Move off a retired current ID.
    %cur = layout.load %c, @quic_conn::@peer_slot : !llvm.ptr -> i64
    %csl = func.call @qc_peer_slot(%c, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
    %cs = layout.load %csl, @quic_peer_cid::@seq : !llvm.ptr -> i64
    %gone = arith.cmpi slt, %cs, %c0 : i64
    scf.if %gone {
      layout.store %slot, %c, @quic_conn::@peer_slot : i64, !llvm.ptr
    }
    cf.br ^ok
  ^ok:
    return %c0 : i64
  ^limit:
    return %c9 : i64
  }

  // RETIRE_CONNECTION_ID (§19.16); returns 0 or PROTOCOL_VIOLATION.
  func.func @qc_retire_cid(%c: !llvm.ptr, %seq: i64) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c10 = arith.constant 10 : i64
    %m1 = arith.constant -1 : i64
    %next = layout.load %c, @quic_conn::@next_seq : !llvm.ptr -> i64
    %bad = arith.cmpi sge, %seq, %next : i64
    cf.cond_br %bad, ^viol, ^go
  ^viol:
    return %c10 : i64
  ^go:
    scf.for %i = %c0 to %c4 step %c1 : i64 {
      %sl = func.call @qc_our_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %s = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
      %hit = arith.cmpi eq, %s, %seq : i64
      scf.if %hit {
        %map = layout.load %c, @quic_conn::@cid_map : !llvm.ptr -> !llvm.ptr
        %linked = llvm.icmp "ne" %map, %null : !llvm.ptr
        scf.if %linked {
          %id = layout.addr %sl, @quic_our_cid::@id : !llvm.ptr
          %k = func.call @cid_key(%id) : (!llvm.ptr) -> i64
          %d = func.call @hm_del(%map, %k) : (!llvm.ptr, i64) -> i64
        }
        layout.store %m1, %sl, @quic_our_cid::@seq : i64, !llvm.ptr
        %bits = layout.load %c, @quic_conn::@ncid_pending : !llvm.ptr -> i64
        %b = arith.shli %c1, %i : i64
        %nb0 = arith.xori %b, %m1 : i64
        %nb = arith.andi %bits, %nb0 : i64
        layout.store %nb, %c, @quic_conn::@ncid_pending : i64, !llvm.ptr
      }
    }
    func.call @qc_issue_cids(%c) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  //===-- paths, migration and stateless reset ------------------------------===//

  func.func private @addr_eq(%a: !llvm.ptr, %b: !llvm.ptr) -> i1 {
    %c16 = arith.constant 16 : i64
    %r = func.call @qc_same(%a, %b, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    return %r : i1
  }
  // Path (sock, address at addr, port) equal to the datagram's path rxi.
  func.func private @path_eq(%sock: i64, %addr: !llvm.ptr, %port: i64, %rxi: !llvm.ptr) -> i1 {
    %s = layout.load %rxi, @quic_rxi::@slot : !llvm.ptr -> i64
    %p = layout.load %rxi, @quic_rxi::@port : !llvm.ptr -> i64
    %a = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
    %e1 = arith.cmpi eq, %s, %sock : i64
    %e2 = arith.cmpi eq, %p, %port : i64
    %e3 = func.call @addr_eq(%a, %addr) : (!llvm.ptr, !llvm.ptr) -> i1
    %x = arith.andi %e1, %e2 : i1
    %r = arith.andi %x, %e3 : i1
    return %r : i1
  }
  func.func private @cur_path_is(%c: !llvm.ptr, %rxi: !llvm.ptr) -> i1 {
    %s = layout.load %c, @quic_conn::@sock_slot : !llvm.ptr -> i64
    %p = layout.load %c, @quic_conn::@peer_port : !llvm.ptr -> i64
    %a = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %r = func.call @path_eq(%s, %a, %p, %rxi) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i1
    return %r : i1
  }
  func.func private @alt_path_is(%c: !llvm.ptr, %rxi: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %st = layout.load %c, @quic_conn::@alt : !llvm.ptr -> i64
    %on = arith.cmpi ne, %st, %c0 : i64
    %r = scf.if %on -> (i1) {
      %s = layout.load %c, @quic_conn::@alt_slot : !llvm.ptr -> i64
      %p = layout.load %c, @quic_conn::@alt_port : !llvm.ptr -> i64
      %a = layout.addr %c, @quic_conn::@alt_addr : !llvm.ptr
      %e = func.call @path_eq(%s, %a, %p, %rxi) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i1
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // Per-path byte accounting (anti-amplification, §8) and the path class
  // of the datagram whose packets follow.
  func.func @qc_on_datagram(%c: !llvm.ptr, %rxi: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = layout.load %rxi, @quic_rxi::@len : !llvm.ptr -> i64
    %cur = func.call @cur_path_is(%c, %rxi) : (!llvm.ptr, !llvm.ptr) -> i1
    %alt = func.call @alt_path_is(%c, %rxi) : (!llvm.ptr, !llvm.ptr) -> i1
    scf.if %cur {
      %ly39 = layout.load %c, @quic_conn::@bytes_rcvd : !llvm.ptr -> i64
      %ly40 = arith.addi %ly39, %n : i64
      layout.store %ly40, %c, @quic_conn::@bytes_rcvd : i64, !llvm.ptr
    } else {
      scf.if %alt {
        %ly41 = layout.load %c, @quic_conn::@alt_rcvd : !llvm.ptr -> i64
        %ly42 = arith.addi %ly41, %n : i64
        layout.store %ly42, %c, @quic_conn::@alt_rcvd : i64, !llvm.ptr
      }
    }
    %k1 = arith.select %alt, %c1, %c2 : i64
    %k = arith.select %cur, %c0, %k1 : i64
    layout.store %k, %c, @quic_conn::@rx_path : i64, !llvm.ptr
    layout.store %rxi, %c, @quic_conn::@rxi : !llvm.ptr, !llvm.ptr
    return
  }

  func.func @qc_rx_path(%c: !llvm.ptr) -> i64 {
    %v = layout.load %c, @quic_conn::@rx_path : !llvm.ptr -> i64
    return %v : i64
  }

  // Stateless reset (§10.3.1): the datagram ends in a reset token of one
  // of the peer's connection IDs.  The connection drains at once.
  func.func @qc_reset_check(%c: !llvm.ptr, %data: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %f = arith.constant false
    %hit = scf.for %i = %c0 to %c4 step %c1 iter_args(%h = %f) -> (i1) : i64 {
      %sl = func.call @qc_peer_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_peer_cid::@seq : !llvm.ptr -> i64
      %used = arith.cmpi sge, %seq, %c0 : i64
      %kn = layout.load %sl, @quic_peer_cid::@token_known : !llvm.ptr -> i64
      %known = arith.cmpi ne, %kn, %c0 : i64
      %chk = arith.andi %used, %known : i1
      %m = scf.if %chk -> (i1) {
        %tk = layout.addr %sl, @quic_peer_cid::@reset_token : !llvm.ptr
        %x = func.call @quic_reset_match(%data, %n, %tk) : (!llvm.ptr, i64, !llvm.ptr) -> i1
        scf.yield %x : i1
      } else {
        scf.yield %f : i1
      }
      %h2 = arith.ori %h, %m : i1
      scf.yield %h2 : i1
    }
    %st = layout.load %c, @quic_conn::@state : !llvm.ptr -> i64
    %open = arith.cmpi slt, %st, %c3 : i64
    %act = arith.andi %hit, %open : i1
    scf.if %act {
      layout.store %c1, %c, @quic_conn::@reset_rcvd : i64, !llvm.ptr
      %econnreset = arith.constant -104 : i64
      %c4s = arith.constant 4 : i64
      func.call @qc_close_enter(%c, %c4s, %econnreset, %c0) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return %hit : i1
  }

  // Challenge payloads (§8.2): the last 8 PATH_CHALLENGE payloads of the
  // current validation stay in @chal_hist, the newest at (chal_n - 1) mod
  // 8.  A PATH_RESPONSE echoing any of them validates the path (§8.2.3:
  // data "sent in a previous PATH_CHALLENGE frame"), so a resend never
  // invalidates a challenge still on its way over a path slower than the
  // resend interval (ngtcp2 keeps its pv entries the same way).

  // Draws the payload the next PATH_CHALLENGE carries; returns it.
  func.func @qc_chal_new(%c: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %n = layout.load %c, @quic_conn::@chal_n : !llvm.ptr -> i64
    %i = arith.andi %n, %c7 : i64
    %o = arith.muli %i, %c8 : i64
    %h = layout.addr %c, @quic_conn::@chal_hist : !llvm.ptr
    %p = llvm.getelementptr %h[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.call @rng_bytes(%p, %c8) : (!llvm.ptr, i64) -> ()
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %c, @quic_conn::@chal_n : i64, !llvm.ptr
    return %p : !llvm.ptr
  }

  // The newest payload (what a PATH_CHALLENGE sent now carries).
  func.func @qc_chal_data(%c: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %n = layout.load %c, @quic_conn::@chal_n : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    %i = arith.andi %n1, %c7 : i64
    %o = arith.muli %i, %c8 : i64
    %h = layout.addr %c, @quic_conn::@chal_hist : !llvm.ptr
    %p = llvm.getelementptr %h[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // True when the 8 bytes at data are one of the kept payloads.  O(8).
  func.func @qc_chal_match(%c: !llvm.ptr, %data: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %f = arith.constant false
    %n = layout.load %c, @quic_conn::@chal_n : !llvm.ptr -> i64
    %k = arith.minsi %n, %c8 : i64
    %h = layout.addr %c, @quic_conn::@chal_hist : !llvm.ptr
    %hit = scf.for %i = %c0 to %k step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %o = arith.muli %i, %c8 : i64
      %p = llvm.getelementptr %h[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = func.call @qc_same(%p, %data, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %a2 = arith.ori %a, %m : i1
      scf.yield %a2 : i1
    }
    return %hit : i1
  }

  // PATH_CHALLENGE to the given target (1 current path, 2 alternative):
  // resent with exponential backoff from the PTO (PTO, 2 PTO, 4 PTO, ...,
  // as Initial packets are retransmitted; §8.2.1 asks for no more), the
  // payloads kept as above, abandoned after 3 x max(PTO, PTO at
  // kInitialRtt) (§8.2.4).
  func.func private @challenge_start(%c: !llvm.ptr, %target: i64, %now: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ipto = arith.constant 999000000 : i64
    %c0n = arith.constant 0 : i64
    layout.store %c0n, %c, @quic_conn::@chal_n : i64, !llvm.ptr
    %d = func.call @qc_chal_new(%c) : (!llvm.ptr) -> !llvm.ptr
    layout.store %target, %c, @quic_conn::@chal_target : i64, !llvm.ptr
    layout.store %c1, %c, @quic_conn::@chal_pending : i64, !llvm.ptr
    %c0 = arith.constant 0 : i64
    layout.store %c0, %c, @quic_conn::@chal_unexpanded : i64, !llvm.ptr
    %pto = func.call @qr_pto_ns(%c) : (!llvm.ptr) -> i64
    %m = arith.maxsi %pto, %ipto : i64
    %m3 = arith.muli %m, %c3 : i64
    %dl = arith.addi %now, %m3 : i64
    layout.store %dl, %c, @quic_conn::@chal_deadline : i64, !llvm.ptr
    %rs = arith.addi %now, %pto : i64
    layout.store %rs, %c, @quic_conn::@chal_next : i64, !llvm.ptr
    return
  }

  // PATH_CHALLENGE received (§8.2.2): answered on the path it came on.
  func.func @qc_path_challenge(%c: !llvm.ptr, %data: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %cls = func.call @qc_rx_path(%c) : (!llvm.ptr) -> i64
    %iscur = arith.cmpi eq, %cls, %c0 : i64
    scf.if %iscur {
      %dst = layout.addr %c, @quic_conn::@resp_data : !llvm.ptr
      %m = llvm.call @memcpy(%dst, %data, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %c1, %c, @quic_conn::@resp_pending : i64, !llvm.ptr
    } else {
      %rxi = layout.load %c, @quic_conn::@rxi : !llvm.ptr -> !llvm.ptr
      %s = layout.load %rxi, @quic_rxi::@slot : !llvm.ptr -> i64
      %p = layout.load %rxi, @quic_rxi::@port : !llvm.ptr -> i64
      %n = layout.load %rxi, @quic_rxi::@len : !llvm.ptr -> i64
      %ra = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
      %da = layout.addr %c, @quic_conn::@oresp_addr : !llvm.ptr
      %m1 = llvm.call @memcpy(%da, %ra, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %s, %c, @quic_conn::@oresp_slot : i64, !llvm.ptr
      layout.store %p, %c, @quic_conn::@oresp_port : i64, !llvm.ptr
      layout.store %n, %c, @quic_conn::@oresp_dgram_len : i64, !llvm.ptr
      %dd = layout.addr %c, @quic_conn::@oresp_data : !llvm.ptr
      %m2 = llvm.call @memcpy(%dd, %data, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      layout.store %c1, %c, @quic_conn::@oresp_pending : i64, !llvm.ptr
    }
    return
  }

  // Moves the peer ID in use to an unused one (§9.5) and retires the old
  // one; false when no unused ID is available.
  func.func private @next_peer_cid(%c: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %cur = layout.load %c, @quic_conn::@peer_slot : !llvm.ptr -> i64
    %slot = func.call @spare_peer_cid(%c) : (!llvm.ptr) -> i64
    %have = arith.cmpi sge, %slot, %c0 : i64
    scf.if %have {
      func.call @retire_peer_slot(%c, %cur) : (!llvm.ptr, i64) -> ()
      layout.store %slot, %c, @quic_conn::@peer_slot : i64, !llvm.ptr
    }
    return %have : i1
  }
  // A peer ID slot in use other than the current one (-1 none).
  func.func private @spare_peer_cid(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %m1 = arith.constant -1 : i64
    %cur = layout.load %c, @quic_conn::@peer_slot : !llvm.ptr -> i64
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %sl = func.call @qc_peer_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_peer_cid::@seq : !llvm.ptr -> i64
      %used = arith.cmpi sge, %seq, %c0 : i64
      %other = arith.cmpi ne, %i, %cur : i64
      %none = arith.cmpi slt, %f, %c0 : i64
      %a = arith.andi %used, %other : i1
      %take = arith.andi %a, %none : i1
      %f2 = arith.select %take, %i, %f : i64
      scf.yield %f2 : i64
    }
    return %r : i64
  }
  // Retires the ID in peer slot i and remembers its sequence number among
  // the last 8 we retired (qc_new_cid ignores them when they come again).
  func.func private @retire_peer_slot(%c: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %m1 = arith.constant -1 : i64
    %sl = func.call @qc_peer_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %seq = layout.load %sl, @quic_peer_cid::@seq : !llvm.ptr -> i64
    %q = func.call @qc_queue_retire(%c, %seq) : (!llvm.ptr, i64) -> i1
    layout.store %m1, %sl, @quic_peer_cid::@seq : i64, !llvm.ptr
    %n = layout.load %c, @quic_conn::@peer_retired_n : !llvm.ptr -> i64
    %at = arith.andi %n, %c7 : i64
    layout.store %seq, %c, @quic_conn::@peer_retired[%at] : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %c, @quic_conn::@peer_retired_n : i64, !llvm.ptr
    return
  }
  // Socket slot s leaves this connection: closed by the endpoint if we
  // opened it.
  func.func private @release_sock(%c: !llvm.ptr, %s: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %b = arith.shli %c1, %s : i64
    %own = layout.load %c, @quic_conn::@owned_slots : !llvm.ptr -> i64
    %h = arith.andi %own, %b : i64
    %mine = arith.cmpi ne, %h, %c0 : i64
    scf.if %mine {
      %nb = arith.xori %b, %m1 : i64
      %own2 = arith.andi %own, %nb : i64
      layout.store %own2, %c, @quic_conn::@owned_slots : i64, !llvm.ptr
      %rel = layout.load %c, @quic_conn::@slots_to_close : !llvm.ptr -> i64
      %rel2 = arith.ori %rel, %b : i64
      layout.store %rel2, %c, @quic_conn::@slots_to_close : i64, !llvm.ptr
    }
    return
  }

  // A path passed validation (§8.2.3).  A current-path challenge that
  // left in a datagram below 1200 bytes (anti-amplification) validated
  // the address only: the limit is gone and a second validation, now
  // expanded, checks the path MTU before the path counts as validated
  // (the fallback stays meanwhile).
  func.func private @path_validated(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %target = layout.load %c, @quic_conn::@chal_target : !llvm.ptr -> i64
    layout.store %c0, %c, @quic_conn::@chal_target : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@chal_pending : i64, !llvm.ptr
    layout.store %c1, %c, @quic_conn::@validated : i64, !llvm.ptr
    %iscur = arith.cmpi eq, %target, %c1 : i64
    %ux = layout.load %c, @quic_conn::@chal_unexpanded : !llvm.ptr -> i64
    %unexp = arith.cmpi ne, %ux, %c0 : i64
    %mtu = arith.andi %iscur, %unexp : i1
    cf.cond_br %mtu, ^mtu, ^done
  ^mtu:
    %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
    func.call @challenge_start(%c, %c1, %now) : (!llvm.ptr, i64, i64) -> ()
    return
  ^done:
    %ly43 = layout.load %c, @quic_conn::@paths_validated : !llvm.ptr -> i64
    %ly44 = arith.addi %ly43, %c1 : i64
    layout.store %ly44, %c, @quic_conn::@paths_validated : i64, !llvm.ptr
    %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
    %k14 = arith.constant 14 : i64
    func.call @quic_ep_count(%ep, %k14) : (!llvm.ptr, i64) -> ()
    scf.if %iscur {
      // The fallback path is no longer needed.
      %alt = layout.load %c, @quic_conn::@alt : !llvm.ptr -> i64
      %fb = arith.cmpi eq, %alt, %c2 : i64
      scf.if %fb {
        %as = layout.load %c, @quic_conn::@alt_slot : !llvm.ptr -> i64
        %cs = layout.load %c, @quic_conn::@sock_slot : !llvm.ptr -> i64
        %diff = arith.cmpi ne, %as, %cs : i64
        scf.if %diff {
          func.call @release_sock(%c, %as) : (!llvm.ptr, i64) -> ()
        }
        layout.store %c0, %c, @quic_conn::@alt : i64, !llvm.ptr
      }
    } else {
      // The client moves to the probed path with its new connection ID.
      %old = layout.load %c, @quic_conn::@sock_slot : !llvm.ptr -> i64
      %new = layout.load %c, @quic_conn::@alt_slot : !llvm.ptr -> i64
      %moved = arith.cmpi ne, %old, %new : i64
      scf.if %moved {
        func.call @release_sock(%c, %old) : (!llvm.ptr, i64) -> ()
      }
      layout.store %new, %c, @quic_conn::@sock_slot : i64, !llvm.ptr
      %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
      %aa = layout.addr %c, @quic_conn::@alt_addr : !llvm.ptr
      %m = llvm.call @memcpy(%pa, %aa, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %ap = layout.load %c, @quic_conn::@alt_port : !llvm.ptr -> i64
      layout.store %ap, %c, @quic_conn::@peer_port : i64, !llvm.ptr
      %ns = layout.load %c, @quic_conn::@alt_peer_slot : !llvm.ptr -> i64
      %cur = layout.load %c, @quic_conn::@peer_slot : !llvm.ptr -> i64
      %hasn = arith.cmpi sge, %ns, %c0 : i64
      %other = arith.cmpi ne, %ns, %cur : i64
      %sw = arith.andi %hasn, %other : i1
      scf.if %sw {
        func.call @retire_peer_slot(%c, %cur) : (!llvm.ptr, i64) -> ()
        layout.store %ns, %c, @quic_conn::@peer_slot : i64, !llvm.ptr
      }
      %rx = layout.load %c, @quic_conn::@alt_rcvd : !llvm.ptr -> i64
      %tx = layout.load %c, @quic_conn::@alt_sent : !llvm.ptr -> i64
      layout.store %rx, %c, @quic_conn::@bytes_rcvd : i64, !llvm.ptr
      layout.store %tx, %c, @quic_conn::@bytes_sent : i64, !llvm.ptr
      layout.store %c0, %c, @quic_conn::@alt : i64, !llvm.ptr
      %ly48 = layout.load %c, @quic_conn::@path_switches : !llvm.ptr -> i64
      %ly49 = arith.addi %ly48, %c1 : i64
      layout.store %ly49, %c, @quic_conn::@path_switches : i64, !llvm.ptr
      // A new path: congestion control and RTT start over (§9.4).
      func.call @qr_reset_path(%c) : (!llvm.ptr) -> ()
    }
    return
  }

  // Validation failed (§8.2.4, §9.3.2).
  func.func @qc_path_failed(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %target = layout.load %c, @quic_conn::@chal_target : !llvm.ptr -> i64
    layout.store %c0, %c, @quic_conn::@chal_target : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@chal_pending : i64, !llvm.ptr
    %ly50 = layout.load %c, @quic_conn::@validation_failures : !llvm.ptr -> i64
    %ly51 = arith.addi %ly50, %c1 : i64
    layout.store %ly51, %c, @quic_conn::@validation_failures : i64, !llvm.ptr
    %alt = layout.load %c, @quic_conn::@alt : !llvm.ptr -> i64
    %as = layout.load %c, @quic_conn::@alt_slot : !llvm.ptr -> i64
    %cs = layout.load %c, @quic_conn::@sock_slot : !llvm.ptr -> i64
    %isalt = arith.cmpi eq, %target, %c2 : i64
    cf.cond_br %isalt, ^abandon, ^current
  ^abandon:
    %diff = arith.cmpi ne, %as, %cs : i64
    scf.if %diff {
      func.call @release_sock(%c, %as) : (!llvm.ptr, i64) -> ()
    }
    layout.store %c0, %c, @quic_conn::@alt : i64, !llvm.ptr
    return
  ^current:
    %fb = arith.cmpi eq, %alt, %c2 : i64
    cf.cond_br %fb, ^revert, ^dead
  ^revert:
    // Back to the last validated path.
    %diff2 = arith.cmpi ne, %as, %cs : i64
    scf.if %diff2 {
      func.call @release_sock(%c, %cs) : (!llvm.ptr, i64) -> ()
    }
    layout.store %as, %c, @quic_conn::@sock_slot : i64, !llvm.ptr
    %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %aa = layout.addr %c, @quic_conn::@alt_addr : !llvm.ptr
    %m = llvm.call @memcpy(%pa, %aa, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ap = layout.load %c, @quic_conn::@alt_port : !llvm.ptr -> i64
    layout.store %ap, %c, @quic_conn::@peer_port : i64, !llvm.ptr
    %v = layout.load %c, @quic_conn::@alt_validated : !llvm.ptr -> i64
    layout.store %v, %c, @quic_conn::@validated : i64, !llvm.ptr
    %rx = layout.load %c, @quic_conn::@alt_rcvd : !llvm.ptr -> i64
    %tx = layout.load %c, @quic_conn::@alt_sent : !llvm.ptr -> i64
    layout.store %rx, %c, @quic_conn::@bytes_rcvd : i64, !llvm.ptr
    layout.store %tx, %c, @quic_conn::@bytes_sent : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@alt : i64, !llvm.ptr
    func.call @qr_reset_path(%c) : (!llvm.ptr) -> ()
    return
  ^dead:
    // No validated path left: the connection ends silently.
    %etimedout = arith.constant -110 : i64
    layout.store %c5, %c, @quic_conn::@state : i64, !llvm.ptr
    layout.store %etimedout, %c, @quic_conn::@closed_code : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@closed_app : i64, !llvm.ptr
    return
  }

  // PATH_RESPONSE received (§8.2.3): data of one of the outstanding
  // validation's challenges.
  func.func @qc_path_response(%c: !llvm.ptr, %data: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %tg = layout.load %c, @quic_conn::@chal_target : !llvm.ptr -> i64
    %pending = arith.cmpi ne, %tg, %c0 : i64
    scf.if %pending {
      %m = func.call @qc_chal_match(%c, %data) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.if %m {
        func.call @path_validated(%c) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  // Server: a non-probing packet with the highest packet number arrived on
  // another path (§9.3): move there now, validate it, keep the old one as
  // fallback.  seq: which of our IDs the packet carried.
  func.func @qc_peer_moved(%c: !llvm.ptr, %rxi: !llvm.ptr, %seq: i64, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %true0c = arith.constant true
    %back = func.call @alt_path_is(%c, %rxi) : (!llvm.ptr, !llvm.ptr) -> i1
    %altv = layout.load %c, @quic_conn::@alt_validated : !llvm.ptr -> i64
    %altok = arith.cmpi ne, %altv, %c0 : i64
    %wasval = arith.andi %back, %altok : i1
    %arx = layout.load %c, @quic_conn::@alt_rcvd : !llvm.ptr -> i64
    %atx = layout.load %c, @quic_conn::@alt_sent : !llvm.ptr -> i64
    %cs = layout.load %c, @quic_conn::@sock_slot : !llvm.ptr -> i64
    %cp = layout.load %c, @quic_conn::@peer_port : !llvm.ptr -> i64
    %cv = layout.load %c, @quic_conn::@validated : !llvm.ptr -> i64
    %crx = layout.load %c, @quic_conn::@bytes_rcvd : !llvm.ptr -> i64
    %ctx = layout.load %c, @quic_conn::@bytes_sent : !llvm.ptr -> i64
    %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %aa = layout.addr %c, @quic_conn::@alt_addr : !llvm.ptr
    %ra = layout.addr %rxi, @quic_rxi::@addr : !llvm.ptr
    %rs = layout.load %rxi, @quic_rxi::@slot : !llvm.ptr -> i64
    %rp = layout.load %rxi, @quic_rxi::@port : !llvm.ptr -> i64
    %rn = layout.load %rxi, @quic_rxi::@len : !llvm.ptr -> i64
    %samea = func.call @addr_eq(%pa, %ra) : (!llvm.ptr, !llvm.ptr) -> i1
    %sames = arith.cmpi eq, %cs, %rs : i64
    %portonly = arith.andi %samea, %sames : i1
    // A previous fallback on another socket than the new current one is
    // dropped; the current path becomes the fallback.
    %oldalt = layout.load %c, @quic_conn::@alt : !llvm.ptr -> i64
    %hadfb = arith.cmpi eq, %oldalt, %c2 : i64
    %oas = layout.load %c, @quic_conn::@alt_slot : !llvm.ptr -> i64
    %fbs0 = arith.cmpi ne, %oas, %cs : i64
    %fbs1 = arith.cmpi ne, %oas, %rs : i64
    %fbs = arith.andi %fbs0, %fbs1 : i1
    %dropfb0 = arith.andi %hadfb, %fbs : i1
    %nb = arith.xori %back, %true0c : i1
    %dropfb = arith.andi %dropfb0, %nb : i1
    scf.if %dropfb {
      func.call @release_sock(%c, %oas) : (!llvm.ptr, i64) -> ()
    }
    %m1 = llvm.call @memcpy(%aa, %pa, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %cs, %c, @quic_conn::@alt_slot : i64, !llvm.ptr
    layout.store %cp, %c, @quic_conn::@alt_port : i64, !llvm.ptr
    layout.store %cv, %c, @quic_conn::@alt_validated : i64, !llvm.ptr
    layout.store %crx, %c, @quic_conn::@alt_rcvd : i64, !llvm.ptr
    layout.store %ctx, %c, @quic_conn::@alt_sent : i64, !llvm.ptr
    layout.store %c2, %c, @quic_conn::@alt : i64, !llvm.ptr
    %m2 = llvm.call @memcpy(%pa, %ra, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rs, %c, @quic_conn::@sock_slot : i64, !llvm.ptr
    layout.store %rp, %c, @quic_conn::@peer_port : i64, !llvm.ptr
    %nv = arith.extui %wasval : i1 to i64
    layout.store %nv, %c, @quic_conn::@validated : i64, !llvm.ptr
    %nrx = arith.select %back, %arx, %rn : i64
    %ntx = arith.select %back, %atx, %c0 : i64
    layout.store %nrx, %c, @quic_conn::@bytes_rcvd : i64, !llvm.ptr
    layout.store %ntx, %c, @quic_conn::@bytes_sent : i64, !llvm.ptr
    %pov = arith.extui %portonly : i1 to i64
    layout.store %pov, %c, @quic_conn::@peer_move_port_only : i64, !llvm.ptr
    %ly52 = layout.load %c, @quic_conn::@peer_moves : !llvm.ptr -> i64
    %ly53 = arith.addi %ly52, %c1 : i64
    layout.store %ly53, %c, @quic_conn::@peer_moves : i64, !llvm.ptr
    %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
    %k13 = arith.constant 13 : i64
    func.call @quic_ep_count(%ep, %k13) : (!llvm.ptr, i64) -> ()
    // Congestion state belongs to the old path unless only the port
    // changed (§9.4).
    %newpath = arith.xori %portonly, %true0c : i1
    scf.if %newpath {
      func.call @qr_reset_path(%c) : (!llvm.ptr) -> ()
    }
    // The peer changed its connection ID: so do we (§9.5).
    %used = layout.load %c, @quic_conn::@peer_used_seq : !llvm.ptr -> i64
    %chg = arith.cmpi ne, %used, %seq : i64
    scf.if %chg {
      %x = func.call @next_peer_cid(%c) : (!llvm.ptr) -> i1
      layout.store %seq, %c, @quic_conn::@peer_used_seq : i64, !llvm.ptr
    }
    %val = arith.xori %wasval, %true0c : i1
    scf.if %val {
      func.call @challenge_start(%c, %c1, %now) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Client migration (§9.2) onto socket slot s: probe the current peer
  // address from it with an unused peer connection ID (§9.5).
  func.func @qc_migrate(%c: !llvm.ptr, %s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %eagain = arith.constant -11 : i64
    %eperm = arith.constant -1 : i64
    %ebusy = arith.constant -16 : i64
    %srv = layout.load %c, @quic_conn::@is_server : !llvm.ptr -> i64
    %closing = func.call @qc_closing(%c) : (!llvm.ptr) -> i1
    %issrv = arith.cmpi ne, %srv, %c0 : i64
    %bad = arith.ori %issrv, %closing : i1
    cf.cond_br %bad, ^inval, ^conf
  ^inval:
    return %einval : i64
  ^conf:
    %cf = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
    %notconf = arith.cmpi eq, %cf, %c0 : i64
    cf.cond_br %notconf, ^again, ^perm
  ^again:
    return %eagain : i64
  ^perm:
    %dis = layout.load %c, @quic_conn::@peer_no_migration : !llvm.ptr -> i64
    %disabled = arith.cmpi ne, %dis, %c0 : i64
    cf.cond_br %disabled, ^noperm, ^busy_q
  ^noperm:
    return %eperm : i64
  ^busy_q:
    %alt = layout.load %c, @quic_conn::@alt : !llvm.ptr -> i64
    %busy = arith.cmpi ne, %alt, %c0 : i64
    cf.cond_br %busy, ^isbusy, ^cid
  ^isbusy:
    return %ebusy : i64
  ^cid:
    %slot = func.call @spare_peer_cid(%c) : (!llvm.ptr) -> i64
    %none = arith.cmpi slt, %slot, %c0 : i64
    cf.cond_br %none, ^again, ^go
  ^go:
    %own = layout.load %c, @quic_conn::@owned_slots : !llvm.ptr -> i64
    %b = arith.shli %c1, %s : i64
    %own2 = arith.ori %own, %b : i64
    layout.store %own2, %c, @quic_conn::@owned_slots : i64, !llvm.ptr
    layout.store %c1, %c, @quic_conn::@alt : i64, !llvm.ptr
    layout.store %s, %c, @quic_conn::@alt_slot : i64, !llvm.ptr
    %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %aa = layout.addr %c, @quic_conn::@alt_addr : !llvm.ptr
    %m = llvm.call @memcpy(%aa, %pa, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cp = layout.load %c, @quic_conn::@peer_port : !llvm.ptr -> i64
    layout.store %cp, %c, @quic_conn::@alt_port : i64, !llvm.ptr
    layout.store %slot, %c, @quic_conn::@alt_peer_slot : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@alt_rcvd : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@alt_sent : i64, !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    layout.store %now, %c, @quic_conn::@now : i64, !llvm.ptr
    %c2 = arith.constant 2 : i64
    func.call @challenge_start(%c, %c2, %now) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }

  // Client: probe the server's preferred address (§9.6.1) with the
  // connection ID from the transport parameter (sequence 1).
  func.func @qc_probe_preferred(%c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %m1 = arith.constant -1 : i64
    %has = layout.load %c, @quic_conn::@pref_present : !llvm.ptr -> i64
    %alt = layout.load %c, @quic_conn::@alt : !llvm.ptr -> i64
    %h = arith.cmpi ne, %has, %c0 : i64
    %free = arith.cmpi eq, %alt, %c0 : i64
    %go0 = arith.andi %h, %free : i1
    %slot = scf.for %i = %c0 to %c4 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %sl = func.call @qc_peer_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_peer_cid::@seq : !llvm.ptr -> i64
      %is1 = arith.cmpi eq, %seq, %c1 : i64
      %f2 = arith.select %is1, %i, %f : i64
      scf.yield %f2 : i64
    }
    %hs = arith.cmpi sge, %slot, %c0 : i64
    %go = arith.andi %go0, %hs : i1
    scf.if %go {
      layout.store %c0, %c, @quic_conn::@pref_present : i64, !llvm.ptr
      layout.store %c1, %c, @quic_conn::@alt : i64, !llvm.ptr
      %cs = layout.load %c, @quic_conn::@sock_slot : !llvm.ptr -> i64
      layout.store %cs, %c, @quic_conn::@alt_slot : i64, !llvm.ptr
      %aa = layout.addr %c, @quic_conn::@alt_addr : !llvm.ptr
      %pa = layout.addr %c, @quic_conn::@pref_addr : !llvm.ptr
      %m = llvm.call @memcpy(%aa, %pa, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %pp = layout.load %c, @quic_conn::@pref_port : !llvm.ptr -> i64
      layout.store %pp, %c, @quic_conn::@alt_port : i64, !llvm.ptr
      layout.store %slot, %c, @quic_conn::@alt_peer_slot : i64, !llvm.ptr
      layout.store %c0, %c, @quic_conn::@alt_rcvd : i64, !llvm.ptr
      layout.store %c0, %c, @quic_conn::@alt_sent : i64, !llvm.ptr
      func.call @challenge_start(%c, %c2, %now) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Sequence number of our connection ID cid (-1: the original one).
  func.func @qc_cid_seq(%c: !llvm.ptr, %cid: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %is8 = arith.cmpi eq, %len, %c8 : i64
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%f = %m1) -> (i64) : i64 {
      %sl = func.call @qc_our_slot(%c, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %sl, @quic_our_cid::@seq : !llvm.ptr -> i64
      %used = arith.cmpi sge, %seq, %c0 : i64
      %chk = arith.andi %used, %is8 : i1
      %hit = scf.if %chk -> (i1) {
        %id = layout.addr %sl, @quic_our_cid::@id : !llvm.ptr
        %e = func.call @qc_same(%id, %cid, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %e : i1
      } else {
        %f0 = arith.constant false
        scf.yield %f0 : i1
      }
      %f2 = arith.select %hit, %seq, %f : i64
      scf.yield %f2 : i64
    }
    return %r : i64
  }

  func.func @qc_set_token(%c: !llvm.ptr, %tok: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %n_z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %buf, %n_z : !llvm.ptr
    %r = scf.if %n -> (i64) {
      scf.yield %enomem : i64
    } else {
      %m = llvm.call @memcpy(%buf, %tok, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %old = layout.load %c, @quic_conn::@token : !llvm.ptr -> !llvm.ptr
      func.call @qc_free_if(%old) : (!llvm.ptr) -> ()
      layout.store %buf, %c, @quic_conn::@token : !llvm.ptr, !llvm.ptr
      layout.store %len, %c, @quic_conn::@token_len : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Client: a NEW_TOKEN token for future connections to this server.
  func.func @qc_new_token_rx(%c: !llvm.ptr, %tok: !llvm.ptr, %len: i64) {
    %ep = layout.load %c, @quic_conn::@ep : !llvm.ptr -> !llvm.ptr
    %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %port = layout.load %c, @quic_conn::@peer_port : !llvm.ptr -> i64
    func.call @quic_ep_token_store(%ep, %pa, %port, %tok, %len) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }

  func.func @qc_release_sockets(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %v = layout.load %c, @quic_conn::@slots_to_close : !llvm.ptr -> i64
    layout.store %c0, %c, @quic_conn::@slots_to_close : i64, !llvm.ptr
    return %v : i64
  }
  func.func @qc_owned_sockets(%c: !llvm.ptr) -> i64 {
    %v = layout.load %c, @quic_conn::@owned_slots : !llvm.ptr -> i64
    return %v : i64
  }
  // Server: the first 1-RTT packet arrived; the 0-RTT key goes three PTOs
  // later (RFC 9001 §4.9.3).
  func.func @qc_first_1rtt(%c: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %k = layout.load %c, @quic_conn::@zrtt_keys : !llvm.ptr -> !llvm.ptr
    %kn_z = llvm.mlir.zero : !llvm.ptr
    %kn = llvm.icmp "eq" %k, %kn_z : !llvm.ptr
    %d = layout.load %c, @quic_conn::@zrtt_discard : !llvm.ptr -> i64
    %unset = arith.cmpi eq, %d, %c0 : i64
    %t = arith.constant true
    %hk = arith.xori %kn, %t : i1
    %go = arith.andi %hk, %unset : i1
    scf.if %go {
      %pto = func.call @qr_pto_ns(%c) : (!llvm.ptr) -> i64
      %p3 = arith.muli %pto, %c3 : i64
      %dl = arith.addi %now, %p3 : i64
      layout.store %dl, %c, @quic_conn::@zrtt_discard : i64, !llvm.ptr
    }
    return
  }

  //===-- path MTU (DPLPMTUD, RFC 9000 §14.3, RFC 8899) ---------------===//

  // The largest UDP payload worth probing on the current path: the
  // peer's max_udp_payload_size, our datagram buffers (QUIC_DGRAM_BYTES)
  // and the IP layer's MTU towards the peer (pmtu_get: a Packet Too Big
  // estimate or the link MTU) less the IPv4 (20) or IPv6 (40) and UDP (8)
  // headers.
  func.func private @pmtu_ceiling(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c28 = arith.constant 28 : i64
    %c48 = arith.constant 48 : i64
    %mapped = arith.constant 4294901760 : i64
    %pa = layout.addr %c, @quic_conn::@peer_addr : !llvm.ptr
    %w0 = llvm.load %pa {alignment = 1 : i64} : !llvm.ptr -> i64
    %p8 = llvm.getelementptr %pa[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %w1 = llvm.load %p8 {alignment = 1 : i64} : !llvm.ptr -> i32
    %w1x = arith.extui %w1 : i32 to i64
    %z0 = arith.cmpi eq, %w0, %c0 : i64
    %ff = arith.cmpi eq, %w1x, %mapped : i64
    %v4 = arith.andi %z0, %ff : i1
    %hdr = arith.select %v4, %c28, %c48 : i64
    %mtu = func.call @pmtu_get(%pa) : (!llvm.ptr) -> i64
    %ip = arith.subi %mtu, %hdr : i64
    %peer = layout.load %c, @quic_conn::@peer_max_udp : !llvm.ptr -> i64
    %buf = layout.constant @QUIC_DGRAM_BYTES
    %m0 = arith.minsi %ip, %peer : i64
    %m = arith.minsi %m0, %buf : i64
    return %m : i64
  }

  // The next probe size of the search over (lo, hi): hi - 1 first (most
  // paths carry the ceiling), then binary search; the search is over
  // (state 2, next search PMTU_RAISE_TIMER = 600 s later, RFC 8899
  // §5.1.1) once fewer than 16 bytes separate lo and hi.
  func.func private @pmtu_step(%c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %raise = arith.constant 600000000000 : i64
    %lo = layout.load %c, @quic_conn::@pmtu_lo : !llvm.ptr -> i64
    %hi = layout.load %c, @quic_conn::@pmtu_hi : !llvm.ptr -> i64
    %gap = arith.subi %hi, %lo : i64
    %done = arith.cmpi sle, %gap, %c16 : i64
    scf.if %done {
      layout.store %c2, %c, @quic_conn::@pmtu_state : i64, !llvm.ptr
      %now = layout.load %c, @quic_conn::@now : !llvm.ptr -> i64
      %at = arith.addi %now, %raise : i64
      layout.store %at, %c, @quic_conn::@pmtu_next : i64, !llvm.ptr
    } else {
      %sum = arith.addi %lo, %hi : i64
      %mid = arith.divui %sum, %c2 : i64
      layout.store %mid, %c, @quic_conn::@pmtu_size : i64, !llvm.ptr
    }
    return
  }

  // A (new) search from the validated size up to the current ceiling.
  func.func private @pmtu_search(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %lo = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
    %ceil = func.call @pmtu_ceiling(%c) : (!llvm.ptr) -> i64
    %hi = arith.addi %ceil, %c1 : i64
    layout.store %lo, %c, @quic_conn::@pmtu_lo : i64, !llvm.ptr
    layout.store %hi, %c, @quic_conn::@pmtu_hi : i64, !llvm.ptr
    layout.store %ceil, %c, @quic_conn::@pmtu_size : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@pmtu_fails : i64, !llvm.ptr
    layout.store %c1, %c, @quic_conn::@pmtu_state : i64, !llvm.ptr
    %gap = arith.subi %hi, %lo : i64
    %done = arith.cmpi sle, %gap, %c16 : i64
    scf.if %done {
      func.call @pmtu_step(%c) : (!llvm.ptr) -> ()
    }
    return
  }

  // The size of a PMTU probe to send now, 0 for none: the handshake is
  // confirmed, no probe is in flight, a search is on (or the raise timer
  // restarts one).
  func.func @qc_pmtu_due(%c: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %conf = layout.load %c, @quic_conn::@confirmed : !llvm.ptr -> i64
    %out = layout.load %c, @quic_conn::@pmtu_out : !llvm.ptr -> i64
    %isconf = arith.cmpi ne, %conf, %c0 : i64
    %idle = arith.cmpi eq, %out, %c0 : i64
    %may = arith.andi %isconf, %idle : i1
    cf.cond_br %may, ^state, ^none
  ^state:
    %st = layout.load %c, @quic_conn::@pmtu_state : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %st, %c0 : i64
    %over = arith.cmpi eq, %st, %c2 : i64
    %at = layout.load %c, @quic_conn::@pmtu_next : !llvm.ptr -> i64
    %late = arith.cmpi sge, %now, %at : i64
    %again = arith.andi %over, %late : i1
    %start = arith.ori %fresh, %again : i1
    scf.if %start {
      func.call @pmtu_search(%c) : (!llvm.ptr) -> ()
    }
    %st2 = layout.load %c, @quic_conn::@pmtu_state : !llvm.ptr -> i64
    %on = arith.cmpi eq, %st2, %c1 : i64
    cf.cond_br %on, ^size, ^none
  ^size:
    %sz = layout.load %c, @quic_conn::@pmtu_size : !llvm.ptr -> i64
    return %sz : i64
  ^none:
    return %c0 : i64
  }

  func.func @qc_pmtu_sent(%c: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %c, @quic_conn::@pmtu_out : i64, !llvm.ptr
    return
  }

  // The probe of size bytes was acknowledged: the path carries it.
  func.func @qc_pmtu_acked(%c: !llvm.ptr, %size: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c0, %c, @quic_conn::@pmtu_out : i64, !llvm.ptr
    %st = layout.load %c, @quic_conn::@pmtu_state : !llvm.ptr -> i64
    %on = arith.cmpi eq, %st, %c1 : i64
    %cur = layout.load %c, @quic_conn::@pmtu_size : !llvm.ptr -> i64
    %same = arith.cmpi eq, %cur, %size : i64
    %use = arith.andi %on, %same : i1
    scf.if %use {
      %md = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
      %md2 = arith.maxsi %md, %size : i64
      layout.store %md2, %c, @quic_conn::@max_dgram : i64, !llvm.ptr
      layout.store %size, %c, @quic_conn::@pmtu_lo : i64, !llvm.ptr
      layout.store %c0, %c, @quic_conn::@pmtu_fails : i64, !llvm.ptr
      layout.store %c0, %c, @quic_conn::@pmtu_big_lost : i64, !llvm.ptr
      func.call @pmtu_step(%c) : (!llvm.ptr) -> ()
    }
    return
  }

  // The probe of size bytes was lost; MAX_PROBES = 3 losses in a row
  // (RFC 8899 §5.1.2) make size the new upper bound.
  func.func @qc_pmtu_lost(%c: !llvm.ptr, %size: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    layout.store %c0, %c, @quic_conn::@pmtu_out : i64, !llvm.ptr
    %st = layout.load %c, @quic_conn::@pmtu_state : !llvm.ptr -> i64
    %on = arith.cmpi eq, %st, %c1 : i64
    %cur = layout.load %c, @quic_conn::@pmtu_size : !llvm.ptr -> i64
    %same = arith.cmpi eq, %cur, %size : i64
    %use = arith.andi %on, %same : i1
    scf.if %use {
      %f = layout.load %c, @quic_conn::@pmtu_fails : !llvm.ptr -> i64
      %f1 = arith.addi %f, %c1 : i64
      %enough = arith.cmpi sge, %f1, %c3 : i64
      scf.if %enough {
        layout.store %c0, %c, @quic_conn::@pmtu_fails : i64, !llvm.ptr
        layout.store %size, %c, @quic_conn::@pmtu_hi : i64, !llvm.ptr
        func.call @pmtu_step(%c) : (!llvm.ptr) -> ()
      } else {
        layout.store %f1, %c, @quic_conn::@pmtu_fails : i64, !llvm.ptr
      }
    }
    return
  }

  // Black-hole detection (RFC 8899 §4.3, RFC 9000 §14.4): an
  // ack-eliciting packet above 1200 bytes was lost (big = true) or
  // acknowledged.  Three such losses with no such acknowledgement between
  // them mean the path no longer carries the validated size: back to 1200
  // bytes and search again below the size that failed.
  func.func @qc_pmtu_big(%c: !llvm.ptr, %lost: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %base = arith.constant 1200 : i64
    scf.if %lost {
      %n = layout.load %c, @quic_conn::@pmtu_big_lost : !llvm.ptr -> i64
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %c, @quic_conn::@pmtu_big_lost : i64, !llvm.ptr
      %md = layout.load %c, @quic_conn::@max_dgram : !llvm.ptr -> i64
      %raised = arith.cmpi sgt, %md, %base : i64
      %three = arith.cmpi sge, %n1, %c3 : i64
      %hole = arith.andi %raised, %three : i1
      scf.if %hole {
        layout.store %base, %c, @quic_conn::@max_dgram : i64, !llvm.ptr
        layout.store %base, %c, @quic_conn::@pmtu_lo : i64, !llvm.ptr
        layout.store %md, %c, @quic_conn::@pmtu_hi : i64, !llvm.ptr
        layout.store %c0, %c, @quic_conn::@pmtu_fails : i64, !llvm.ptr
        layout.store %c0, %c, @quic_conn::@pmtu_big_lost : i64, !llvm.ptr
        layout.store %c1, %c, @quic_conn::@pmtu_state : i64, !llvm.ptr
        %bh = layout.load %c, @quic_conn::@pmtu_black_holes : !llvm.ptr -> i64
        %bh1 = arith.addi %bh, %c1 : i64
        layout.store %bh1, %c, @quic_conn::@pmtu_black_holes : i64, !llvm.ptr
        func.call @pmtu_step(%c) : (!llvm.ptr) -> ()
      }
    } else {
      layout.store %c0, %c, @quic_conn::@pmtu_big_lost : i64, !llvm.ptr
    }
    return
  }

  // A new path: 1200 bytes until a search on it (once the handshake is
  // confirmed) validates more (RFC 9000 §14.3: the PMTU is per path).
  func.func @qc_pmtu_reset(%c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %base = arith.constant 1200 : i64
    layout.store %base, %c, @quic_conn::@max_dgram : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@pmtu_state : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@pmtu_out : i64, !llvm.ptr
    layout.store %c0, %c, @quic_conn::@pmtu_big_lost : i64, !llvm.ptr
    return
  }
}
