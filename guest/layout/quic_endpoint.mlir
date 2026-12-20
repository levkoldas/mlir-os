// QUIC endpoint records (net/quic/endpoint.mlir).
module {
  // Worker shards of a started endpoint (at most; one per CPU, so
  // MAX_CPUS; the QUIC-LB server ID octet holds up to 255).
  layout.const @QUIC_MAX_SHARDS = 64
  // Streams one connection holds at once (net/quic/conn_frames.mlir).
  layout.const @QUIC_MAX_STREAMS = 256
  // Datagrams a shard's mailbox holds.
  layout.const @QUIC_MBOX_SLOTS = 64
  // Mailbox entries a shard takes at once (consecutive 1-RTT datagrams of
  // one connection among them are opened as one AEAD batch).
  layout.const @QUIC_RX_BATCH = 8
  // Largest datagram received (and the transmit buffer).
  layout.const @QUIC_DGRAM_BYTES = 2048

  // Application callbacks (QUIC_APP_BYTES, see quic_ep_new).
  layout.struct @quic_app expect_size 40 {
    layout.field @on_established : !llvm.ptr
    layout.field @on_readable : !llvm.ptr
    layout.field @on_writable : !llvm.ptr
    layout.field @on_closed : !llvm.ptr
    layout.field @ctx : !llvm.ptr
  }

  // Received datagram path (QUIC_RXI_BYTES).
  layout.struct @quic_rxi expect_size 48 {
    layout.field @slot : i64
    layout.field @addr : i8 count 16
    layout.field @port : i64
    layout.field @ecn : i64
    layout.field @len : i64
  }

  // Datagram to send: path and ECN codepoint (QUIC_TXD_BYTES).
  layout.struct @quic_txd expect_size 40 {
    layout.field @slot : i64
    layout.field @addr : i8 count 16
    layout.field @port : i64
    layout.field @ecn : i64
  }

  // Client NEW_TOKEN cache entry, keyed by server address and port.
  layout.struct @quic_token_cache expect_size 168 {
    layout.field @used : i64
    layout.field @addr : i8 count 16
    layout.field @port : i64
    layout.field @len : i64
    layout.field @token : i8 count 128
  }

  // A received datagram queued for a shard (its mailbox, an MPSC queue
  // of these): the UDP packet itself (no copy), its payload, its path;
  // kind 0 to process, 1 a stateless reset candidate that `hops` shards
  // found no connection for.
  layout.struct @quic_mbox_ent expect_size 80 {
    layout.field @pkt : !llvm.ptr
    layout.field @data : !llvm.ptr
    layout.field @rxi : @quic_rxi
    layout.field @kind : i64
    layout.field @hops : i64
  }

  // One worker of an endpoint: its connections, timers, wait object and
  // mailbox (net/quic/endpoint.mlir).
  layout.struct @quic_shard expect_size 208 {
    layout.field @ep : !llvm.ptr
    layout.field @index : i64
    layout.field @cpu : i64             // home CPU (spawned near it), -1 while polled by a caller
    layout.field @conns : !llvm.ptr     // connection list (quic_conn::@next)
    layout.field @nconns : i64          // read by other shards (placement)
    layout.field @handshaking : i64     // published after each poll (Retry policy)
    layout.field @task : !llvm.ptr
    layout.field @wait : i8 count 32    // wait object
    layout.field @txbuf : !llvm.ptr     // QUIC_DGRAM_BYTES
    layout.field @own_slots : i64       // socket slots of this shard's connections
    layout.field @post_fn : !llvm.ptr   // quic_ep_post: fn(ctx, shard) | null
    layout.field @post_ctx : !llvm.ptr
    layout.field @adopt_lock : i64      // spinlock (i32): adoptions
    layout.field @mbox : !llvm.ptr      // MPSC queue (core/queue.mlir) of QUIC_MBOX_SLOTS @quic_mbox_ent
    layout.field @adopt : !llvm.ptr     // connections handed over by quic_ep_connect
    layout.field @placed : i64          // connections placed here so far
    layout.field @dgrams : i64          // datagrams processed
    layout.field @handed : i64          // datagrams received through the mailbox
    layout.field @mbox_drops : i64      // mailbox full
    layout.field @polls : i64
    layout.field @last_cpu : i64        // CPU of the last poll
    layout.field @txarea : !llvm.ptr    // flush's seal queue and datagram buffers (allocated on first use)
    layout.field @cids : !llvm.ptr      // our 8-byte connection IDs -> connection (lib/container/hashmap)
  }

  // QUIC endpoint (net/quic/endpoint.mlir).
  layout.struct @quic_endpoint expect_size 896 {
    layout.field @sock0 : !llvm.ptr
    layout.field @is_server : i64
    layout.field @tls_cfg : !llvm.ptr  // TLS configuration template (the caller's)
    layout.field @tls_snap : !llvm.ptr  // tls_config_dup snapshot of it shared by connections | null
    layout.field @tls_snap_gen : i64  // tls_config_gen of the template when snapped
    layout.field @app : !llvm.ptr  // quic_app
    layout.field @nshards : i64
    layout.field @shards : !llvm.ptr count @QUIC_MAX_SHARDS
    layout.field @started : i64
    layout.field @stop : i64
    layout.field @drop_every : i64
    layout.field @offered : i64  // datagrams offered to the drop hook
    // The four limits are copied together into the 0-RTT context.
    layout.field @conn_window : i64  // initial_max_data
    layout.field @stream_window : i64  // power of two
    layout.field @max_bidi : i64
    layout.field @max_uni : i64
    layout.field @idle_ms : i64
    layout.field @dgram_max : i64  // max_datagram_frame_size for new connections (0: none)
    layout.field @stats : !llvm.ptr     // per-CPU counters (core/pcpuctr.mlir), quic_ep_stat keys 0..15
    layout.field @retry_policy : i64
    layout.field @secret : !llvm.ptr  // QUIC_SECRET_BYTES
    layout.field @token_cache : !llvm.ptr  // quic_token_cache x16
    layout.field @zrtt_enabled : i64
    layout.field @zrtt_app : !llvm.ptr  // application 0-RTT context (heap)
    layout.field @zrtt_app_len : i64
    layout.field @zrtt_ctx : !llvm.ptr  // full 0-RTT context (heap)
    layout.field @zrtt_ctx_len : i64
    layout.field @pref_slot : i64  // -1 none
    layout.field @pref_port : i64
    layout.field @reset_window : i64
    layout.field @resets_in_window : i64
    layout.field @socks : !llvm.ptr count 8
    layout.field @slot_used : i64  // allocated socket slots (sock_lock)
    layout.field @shared_slots : i64  // slot 0 and the preferred-address slot
    layout.field @rr : i64  // client placement tie-break
    // Spinlocks (i32 in an i64): socket slots, configuration vs.
    // connection setup, token cache, reset rate limit, posted calls.
    layout.field @sock_lock : i64
    layout.field @cfg_lock : i64
    layout.field @tc_lock : i64
    layout.field @reset_lock : i64
    layout.field @post_lock : i64
    layout.field @cc_id : i64  // congestion controller of new connections (net/cc.mlir), -1 the system default
    layout.field @token_strike : !llvm.ptr  // server: strike register of used NEW_TOKEN tokens (TLS_STRIKE_BYTES)
  }
}
