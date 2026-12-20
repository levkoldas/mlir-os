// Transmit payload by reference (spec §10.3: "construct headers in the
// reserved headroom or a small separate segment, reference payload
// directly").  A pkt's frame may end in bytes that live in a payload ring
// instead of its own buffer: @pkt::@ext / @ext_off / @ext_len
// (guest/layout/pkt.mlir; ext_len counts in @pkt::@len).  The headers are
// built in the pkt buffer as before; the device receives the frame as a
// descriptor chain {headers, ring piece[, ring piece at the wrap]}
// (virtio 1.2 §5.1.6.2: the header and packet are one device-readable
// buffer that the driver may split over several descriptors), so the
// payload bytes are not copied on transmit.  This is the design of Linux MSG_ZEROCOPY (de
// Bruijn and Dumazet, "sendmsg copy avoidance with MSG_ZEROCOPY", netdev
// 2.1, 2017: skb frags referencing user pages, released by a completion
// callback, ubuf_info) and of IX / Arrakis transmit (Belay et al., OSDI
// 2014; Peter et al., OSDI 2014: the stack hands the NIC references to
// application buffers that stay owned until transmit completion), with
// the owner's send ring as the referenced memory.
//
// Payload ring (@pkt_ring): cap bytes (a power of two >= 4096, so a heap
// buddy block) designated a DMA pool (io/dma.mlir dma_pool_mark): a
// translated device maps the block once through the mapping cache (also
// under VT-d / virtio-iommu translation), instead of per packet.  Lifetime:
//   - every referencing pkt holds a reference on the ring (refs) and one
//     pin on each chunk (cap / 64 bytes of the owner's offset space,
//     counted modulo 128 chunks) its bytes touch; pkt_free (any
//     path: transmit completion, a drop in a queue, an error) releases
//     both (pkt_ring_release);
//   - the owner (net/tcp_out.mlir: the send buffer) holds one reference
//     and asks pkt_ring_free_from before it overwrites bytes it no longer
//     needs (acknowledged data): bytes in a pinned chunk wait until the
//     device has completed every packet that references the chunk;
//   - when the owner found a pin it is woken (work.wake on its waiter)
//     by the next release (Dekker handshake: the owner publishes want
//     before reading pins, a release drops its pins before reading want,
//     both seq_cst, so one of them sees the other);
//   - pkt_ring_put detaches the waiter (under the ring lock, which a
//     release holds while it wakes) and drops the owner's reference; the
//     last reference frees the bytes and the ring.
//
// Packets that a path must read as one linear buffer get the bytes
// copied in (pkt_linearize): IPv4/IPv6 source fragmentation, TCP's
// loopback delivery to a local address and the TCP output hook (the
// tracer and tests).  The software L4 checksum reads them where they are
// (pkt_csum_add).  pkt_linearize needs the pkt's buffer to have room
// (callers allocate it so for frames up to the MTU; a GSO frame is never
// fragmented or delivered locally).
//
// API:
//   pkt_ring_new(cap, waiter) -> ring | null   (cap not a power of two
//       >= 4096, no memory, or the block not a DMA pool)
//   pkt_ring_put(ring)                the owner is done with it
//   pkt_attach(pkt, ring, off, len)   pkt's frame continues with the ring
//       bytes at the owner's offset off (index off & (cap - 1)), len <=
//       cap; the referenced offsets must lie within the last cap bytes
//       the owner wrote
//   pkt_ring_free_from(ring, lo, hi) -> the first offset in [lo, hi)
//       whose chunk a packet still pins (aligned down to the chunk, at
//       least lo), else hi; arms the waiter when a pin limits it
//   pkt_ring_release(ring, off, len)  (pkt_free) unpins, drops the ref
//   pkt_nsg(pkt) -> 1..PKT_SG_MAX     descriptors the frame needs
//   pkt_sg(pkt, sg) -> n              the frame as n @sg pieces
//   pkt_linearize(pkt) -> 0 | -ENOBUFS   copies the ring bytes into the
//       pkt's buffer and drops the reference
//   pkt_csum_add(sum, pkt) -> sum     inet_csum_add over the whole frame
//       (RFC 1071 §2(B): a piece starting at an odd frame offset adds its
//       byte-swapped sum)
//
// Complexity: attach and release O(chunks touched) atomic updates (at most
// 17 for a 64 KiB GSO frame in a 256 KiB ring); free_from O(65); pkt_sg
// O(1); linearize and csum O(len).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @dma_pool_mark(!llvm.ptr) -> i64
  llvm.func @inet_csum_add(i64, !llvm.ptr, i64) -> i64
  llvm.func @inet_csum_add_at(i64, !llvm.ptr, i64, i1) -> i64
  func.func private @spin_lock_irqsave(!llvm.ptr) -> i64
  func.func private @spin_unlock_irqrestore(!llvm.ptr, i64)
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)

  func.func @pkt_ring_new(%cap: i64, %waiter: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %min = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cm1 = arith.subi %cap, %c1 : i64
    %and = arith.andi %cap, %cm1 : i64
    %pow = arith.cmpi eq, %and, %c0 : i64
    %big = arith.cmpi uge, %cap, %min : i64
    %valid = arith.andi %pow, %big : i1
    %r = scf.if %valid -> (!llvm.ptr) {
      %sz = layout.size @pkt_ring
      %rg = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %b = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %rok = llvm.icmp "ne" %rg, %null : !llvm.ptr
      %bok = llvm.icmp "ne" %b, %null : !llvm.ptr
      %both = arith.andi %rok, %bok : i1
      %mk = scf.if %both -> (i64) {
        %m = llvm.call @dma_pool_mark(%b) : (!llvm.ptr) -> i64
        scf.yield %m : i64
      } else {
        %enomem = arith.constant -12 : i64
        scf.yield %enomem : i64
      }
      %ok = arith.cmpi eq, %mk, %c0 : i64
      %x = scf.if %ok -> (!llvm.ptr) {
        // shift = log2(cap / PKT_RING_CHUNKS) (both powers of two).
        %chunks = layout.constant @PKT_RING_CHUNKS
        %csz = arith.divui %cap, %chunks : i64
        %lz = math.ctlz %csz : i64
        %c63 = arith.constant 63 : i64
        %sh = arith.subi %c63, %lz : i64
        layout.store %b, %rg, @pkt_ring::@base : !llvm.ptr, !llvm.ptr
        layout.store %cap, %rg, @pkt_ring::@cap : i64, !llvm.ptr
        layout.store %sh, %rg, @pkt_ring::@shift : i64, !llvm.ptr
        layout.store %c1, %rg, @pkt_ring::@refs : i64, !llvm.ptr
        layout.store %waiter, %rg, @pkt_ring::@waiter : !llvm.ptr, !llvm.ptr
        scf.yield %rg : !llvm.ptr
      } else {
        llvm.call @free(%b) : (!llvm.ptr) -> ()
        llvm.call @free(%rg) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Drops one reference; the last frees the bytes and the ring.
  func.func private @ref_put(%rg: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %rg, @pkt_ring::@refs : !llvm.ptr
    %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    %last = arith.cmpi eq, %o, %c1 : i64
    scf.if %last {
      %b = layout.load %rg, @pkt_ring::@base : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%b) : (!llvm.ptr) -> ()
      llvm.call @free(%rg) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @pkt_ring_put(%rg: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %fl = func.call @spin_lock_irqsave(%rg) : (!llvm.ptr) -> i64
    layout.store %null, %rg, @pkt_ring::@waiter : !llvm.ptr, !llvm.ptr
    func.call @spin_unlock_irqrestore(%rg, %fl) : (!llvm.ptr, i64) -> ()
    func.call @ref_put(%rg) : (!llvm.ptr) -> ()
    return
  }

  // Adds d to the pin count of every chunk of [off, off + len) (owner
  // offsets: chunk c = off >> shift counts in pins[c mod 128]; the bytes a
  // packet may reference lie within one ring length, at most 65 chunks,
  // so no two live chunks share a counter).
  func.func private @pin(%rg: !llvm.ptr, %off: i64, %len: i64, %d: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %npins = layout.constant @PKT_RING_PINS
    %cm = arith.subi %npins, %c1 : i64
    %sh = layout.load %rg, @pkt_ring::@shift : !llvm.ptr -> i64
    %first = arith.shrsi %off, %sh : i64
    %end = arith.addi %off, %len : i64
    %endm1 = arith.subi %end, %c1 : i64
    %last = arith.shrsi %endm1, %sh : i64
    %n0 = arith.subi %last, %first : i64
    %n = arith.addi %n0, %c1 : i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %j0 = arith.addi %first, %k : i64
      %j = arith.andi %j0, %cm : i64
      %p = layout.addr %rg, @pkt_ring::@pins[%j] : !llvm.ptr
      %o = llvm.atomicrmw add %p, %d seq_cst : !llvm.ptr, i64
    }
    return
  }

  func.func @pkt_attach(%pkt: !llvm.ptr, %rg: !llvm.ptr, %off: i64, %len: i64) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %rg, @pkt_ring::@refs : !llvm.ptr
    %o1 = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    %pp = layout.addr %rg, @pkt_ring::@pinned : !llvm.ptr
    %o2 = llvm.atomicrmw add %pp, %c1 seq_cst : !llvm.ptr, i64
    func.call @pin(%rg, %off, %len, %c1) : (!llvm.ptr, i64, i64, i64) -> ()
    layout.store %rg, %pkt, @pkt::@ext : !llvm.ptr, !llvm.ptr
    layout.store %off, %pkt, @pkt::@ext_off : i64, !llvm.ptr
    layout.store %len, %pkt, @pkt::@ext_len : i64, !llvm.ptr
    %l = layout.load %pkt, @pkt::@len : !llvm.ptr -> i64
    %l1 = arith.addi %l, %len : i64
    layout.store %l1, %pkt, @pkt::@len : i64, !llvm.ptr
    return
  }

  func.func @pkt_ring_release(%rg: !llvm.ptr, %off: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @pin(%rg, %off, %len, %m1) : (!llvm.ptr, i64, i64, i64) -> ()
    %pp = layout.addr %rg, @pkt_ring::@pinned : !llvm.ptr
    %o = llvm.atomicrmw add %pp, %m1 seq_cst : !llvm.ptr, i64
    %want = layout.load %rg, @pkt_ring::@want atomic seq_cst : !llvm.ptr -> i64
    %waits = arith.cmpi ne, %want, %c0 : i64
    scf.if %waits {
      %fl = func.call @spin_lock_irqsave(%rg) : (!llvm.ptr) -> i64
      layout.store %c0, %rg, @pkt_ring::@want atomic seq_cst : i64, !llvm.ptr
      %w = layout.load %rg, @pkt_ring::@waiter : !llvm.ptr -> !llvm.ptr
      %hasw = llvm.icmp "ne" %w, %null : !llvm.ptr
      scf.if %hasw {
        work.wake %w, %c0
      }
      func.call @spin_unlock_irqrestore(%rg, %fl) : (!llvm.ptr, i64) -> ()
    }
    func.call @ref_put(%rg) : (!llvm.ptr) -> ()
    return
  }

  func.func @pkt_ring_free_from(%rg: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %npins = layout.constant @PKT_RING_PINS
    %pmask = arith.subi %npins, %c1 : i64
    %pinned = layout.load %rg, @pkt_ring::@pinned atomic seq_cst : !llvm.ptr -> i64
    %any = arith.cmpi ne, %pinned, %c0 : i64
    %r = scf.if %any -> (i64) {
      %sh = layout.load %rg, @pkt_ring::@shift : !llvm.ptr -> i64
      %csz = arith.shli %c1, %sh : i64
      %cm = arith.subi %csz, %c1 : i64
      // (offset, found)
      %w:2 = scf.while (%q = %lo, %f = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %q, %hi : i64
        %nf = arith.cmpi eq, %f, %c0 : i64
        %go = arith.andi %more, %nf : i1
        scf.condition(%go) %q, %f : i64, i64
      } do {
      ^bb0(%q: i64, %f: i64):
        %ch0 = arith.shrsi %q, %sh : i64
        %ch = arith.andi %ch0, %pmask : i64
        %p = layout.addr %rg, @pkt_ring::@pins[%ch] : !llvm.ptr
        %v = llvm.load %p atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
        %hit0 = arith.cmpi ne, %v, %c0 : i64
        // A pin: publish want, then look again (a release in between
        // either is seen here or sees want and wakes the owner).
        %hit = scf.if %hit0 -> (i1) {
          layout.store %c1, %rg, @pkt_ring::@want atomic seq_cst : i64, !llvm.ptr
          %v2 = llvm.load %p atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
          %h2 = arith.cmpi ne, %v2, %c0 : i64
          scf.yield %h2 : i1
        } else {
          %f0 = arith.constant false
          scf.yield %f0 : i1
        }
        %qn0 = arith.ori %q, %cm : i64
        %qn = arith.addi %qn0, %c1 : i64
        %nq = arith.select %hit, %q, %qn : i64
        %nf = arith.extui %hit : i1 to i64
        scf.yield %nq, %nf : i64, i64
      }
      %found = arith.cmpi ne, %w#1, %c0 : i64
      %at = arith.select %found, %w#0, %hi : i64
      scf.yield %at : i64
    } else {
      scf.yield %hi : i64
    }
    return %r : i64
  }

  // The ring pieces of pkt's external bytes: (p0, n0, p1, n1).
  func.func private @pieces(%pkt: !llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %rg = layout.load %pkt, @pkt::@ext : !llvm.ptr -> !llvm.ptr
    %off = layout.load %pkt, @pkt::@ext_off : !llvm.ptr -> i64
    %len = layout.load %pkt, @pkt::@ext_len : !llvm.ptr -> i64
    %b = layout.load %rg, @pkt_ring::@base : !llvm.ptr -> !llvm.ptr
    %cap = layout.load %rg, @pkt_ring::@cap : !llvm.ptr -> i64
    %mask = arith.subi %cap, %c1 : i64
    %idx = arith.andi %off, %mask : i64
    %room = arith.subi %cap, %idx : i64
    %n0 = arith.minui %len, %room : i64
    %n1 = arith.subi %len, %n0 : i64
    %p0 = llvm.getelementptr %b[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p0, %n0, %b, %n1 : !llvm.ptr, i64, !llvm.ptr, i64
  }

  func.func @pkt_nsg(%pkt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rg = layout.load %pkt, @pkt::@ext : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %rg, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %p0, %n0, %p1, %n1 = func.call @pieces(%pkt) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, i64)
      %wrap = arith.cmpi ne, %n1, %c0 : i64
      %e = arith.extui %wrap : i1 to i64
      %c2 = arith.constant 2 : i64
      %n = arith.addi %c2, %e : i64
      scf.yield %n : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func @pkt_sg(%pkt: !llvm.ptr, %sg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %d = layout.load %pkt, @pkt::@data : !llvm.ptr -> i64
    %len = layout.load %pkt, @pkt::@len : !llvm.ptr -> i64
    %el = layout.load %pkt, @pkt::@ext_len : !llvm.ptr -> i64
    %lin = arith.subi %len, %el : i64
    %f = llvm.getelementptr %pkt[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @sg_set(%sg, %c0, %f, %lin) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %n = func.call @pkt_nsg(%pkt) : (!llvm.ptr) -> i64
    %ext = arith.cmpi sgt, %n, %c1 : i64
    scf.if %ext {
      %p0, %n0, %p1, %n1 = func.call @pieces(%pkt) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, i64)
      func.call @sg_set(%sg, %c1, %p0, %n0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %wrap = arith.cmpi ne, %n1, %c0 : i64
      scf.if %wrap {
        func.call @sg_set(%sg, %c2, %p1, %n1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      }
    }
    return %n : i64
  }

  func.func @pkt_linearize(%pkt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rg = layout.load %pkt, @pkt::@ext : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %rg, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %d = layout.load %pkt, @pkt::@data : !llvm.ptr -> i64
      %len = layout.load %pkt, @pkt::@len : !llvm.ptr -> i64
      %cap = layout.load %pkt, @pkt::@cap : !llvm.ptr -> i64
      %end = arith.addi %d, %len : i64
      %fits = arith.cmpi ule, %end, %cap : i64
      %x = scf.if %fits -> (i64) {
        %el = layout.load %pkt, @pkt::@ext_len : !llvm.ptr -> i64
        %eoff = layout.load %pkt, @pkt::@ext_off : !llvm.ptr -> i64
        %lin = arith.subi %len, %el : i64
        %at = arith.addi %d, %lin : i64
        %dst = llvm.getelementptr %pkt[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p0, %n0, %p1, %n1 = func.call @pieces(%pkt) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, i64)
        %m0 = llvm.call @memcpy(%dst, %p0, %n0) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %dst1 = llvm.getelementptr %dst[%n0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m1 = llvm.call @memcpy(%dst1, %p1, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        layout.store %null, %pkt, @pkt::@ext : !llvm.ptr, !llvm.ptr
        layout.store %c0, %pkt, @pkt::@ext_off : i64, !llvm.ptr
        layout.store %c0, %pkt, @pkt::@ext_len : i64, !llvm.ptr
        func.call @pkt_ring_release(%rg, %eoff, %el) : (!llvm.ptr, i64, i64) -> ()
        scf.yield %c0 : i64
      } else {
        scf.yield %enobufs : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @pkt_csum_add(%sum: i64, %pkt: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = layout.load %pkt, @pkt::@data : !llvm.ptr -> i64
    %len = layout.load %pkt, @pkt::@len : !llvm.ptr -> i64
    %el = layout.load %pkt, @pkt::@ext_len : !llvm.ptr -> i64
    %lin = arith.subi %len, %el : i64
    %f = llvm.getelementptr %pkt[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s0 = llvm.call @inet_csum_add(%sum, %f, %lin) : (i64, !llvm.ptr, i64) -> i64
    %rg = layout.load %pkt, @pkt::@ext : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %rg, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %p0, %n0, %p1, %n1 = func.call @pieces(%pkt) : (!llvm.ptr) -> (!llvm.ptr, i64, !llvm.ptr, i64)
      %o0 = arith.andi %lin, %c1 : i64
      %odd0 = arith.cmpi ne, %o0, %c0 : i64
      %s1 = llvm.call @inet_csum_add_at(%s0, %p0, %n0, %odd0) : (i64, !llvm.ptr, i64, i1) -> i64
      %at1 = arith.addi %lin, %n0 : i64
      %o1 = arith.andi %at1, %c1 : i64
      %odd1 = arith.cmpi ne, %o1, %c0 : i64
      %s2 = llvm.call @inet_csum_add_at(%s1, %p1, %n1, %odd1) : (i64, !llvm.ptr, i64, i1) -> i64
      scf.yield %s2 : i64
    } else {
      scf.yield %s0 : i64
    }
    return %r : i64
  }
}
