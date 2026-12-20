// Virtqueue ring layouts: split (virtio 1.2 §2.7) and packed (§2.8).
//
// This module owns everything that depends on the ring layout; the PCI
// transport (io/virtio.mlir) owns queue creation, locking, the in-flight
// token table and completion dispatch.  Every function here runs under the
// queue lock, except vring_enable_cb / vring_disable_cb /
// vring_used_pending, which only the single active reaper calls (the
// reaping flag in io/virtio.mlir), and vring_free, which the transport
// calls once the queue is closed (no submitter or reaper touches it).
//
// io-dialect ABI (compiler/lib/Conversion/LowerLibrary.cpp): `io.vq_publish`,
// `io.vq_kick` and `io.vq_reap` lower to
//   vq_{split,packed}_publish(q, i16 head)  make the chain `head` available
//   vq_{split,packed}_kick(q) -> i1         whether the device asks to be
//                                           notified (event suppression);
//                                           the transport rings the
//                                           doorbell after the queue lock
//   vq_{split,packed}_reap(q) -> i64        -1, or (used len << 16) | head;
//                                           head 0xFFFF when the device named
//                                           an id >= queue size
// A reaped head whose chain is in flight has its descriptors (and indirect
// table) released here; a head that is not in flight releases nothing (the
// transport reports it as a bad id).
//
// Device ordering (spec §40.2) is stated with `io.device_fence`: the
// rings are coherent memory, so publication needs only release stores
// (x86-TSO) and the Dekker-style checks of the kicks and of re-arming
// interrupts (an index store, then a read of the device's event index or
// used index) need store-load order, the one MFENCE.  Buffers are mapped
// with `io.dma_map_sg`, which names the device-read (n_out) and
// device-written (n_in) elements.
//
// Device addresses (spec §7.4, io/dma.mlir): every address a descriptor
// carries comes from the DMA API of the queue's DMA device (the PCI record,
// null when the device uses physical addresses: then a buffer on a kernel
// stack, above the identity map, is translated to its physical pages,
// phys_chain).  The ring memory is one
// dma_alloc_coherent buffer; a chain's buffers are mapped with dma_map_sg
// (element by element, device-readable before device-writable) when it is
// added and unmapped element by element when it is released; an indirect
// table is mapped device-readable.  A premapped chain (vring_add with premapped = 1)
// already carries device addresses: its buffers are neither mapped nor
// unmapped.  The mapping of each descriptor is kept driver-side in the
// extra array {address u64, len u32, flags u16, next u16} (flags: 1
// device-writable, 2 mapped here, 4 indirect table, 8 table entries mapped
// here), never read back from memory the device can write (the packed ring
// overwrites descriptors with used elements).  Release unmaps through one
// gather, so transient mappings cost one invalidation per chain.
//
// Split ring.  Descriptor table 16 B x N {addr u64, len u32, flags u16,
// next u16}; available ring {flags u16, idx u16, ring[N] u16, used_event u16};
// used ring {flags u16, idx u16, ring[N] {id u32, len u32}, avail_event u16}.
// N is a power of two.  Free descriptors form a list through `next`; a chain
// takes descriptors in free-list order, so its `next` links are the list
// links and freeing a chain splices it back in front of the list.  Extra
// entry i belongs to descriptor i.
//
// Packed ring.  One descriptor ring 16 B x N {addr u64, len u32, id u16,
// flags u16} plus driver and device event suppression structures
// {off_wrap u16, flags u16}.  The driver's and device's wrap counters start
// at 1; a descriptor is available when AVAIL (bit 7) equals the driver wrap
// counter and USED (bit 15) differs, used when both equal the used wrap
// counter (§2.8.1).  Each descriptor of a chain takes an extra entry from
// the extra free list (linked through `next`); the first entry's index is
// the buffer id, written into every descriptor of the chain; the device
// returns it in one used descriptor, after which the driver skips the
// chain's descriptor count (§2.8.6, §2.8.9) and splices the chain's extra
// entries back.  The first descriptor's flags are stored last, after a
// release fence, which publishes the whole chain (§2.8.21.1).
//
// Indirect descriptors (§2.7.5.3, §2.8.19): with VIRTIO_RING_F_INDIRECT_DESC
// a chain of 5..VRING_IND_MAX buffers occupies one ring descriptor pointing
// at a table of n descriptors (split format with NEXT links, or packed
// format laid out sequentially without NEXT).  The tables are preallocated,
// one of VRING_IND_MAX entries per head (the head's descriptor index or
// buffer id, so at most one chain uses a table at a time), in the ring's
// coherent allocation after the rings: an indirect chain costs no
// allocation, mapping or unmapping beyond its buffers' (the Linux driver
// allocates and maps a table per request).  A longer chain takes direct
// descriptors.  Table memory: N * VRING_IND_MAX * 16 bytes per queue.
//
// Notification suppression with VIRTIO_F_EVENT_IDX (§2.7.10, §2.8.10): the
// doorbell is rung when vring_need_event(event, new, old), i.e. when the
// device's event index lies in [old, new) modulo 2^16 (the Linux
// vring_need_event formula); for interrupts the driver publishes the index of
// the next used element it expects (used_event / driver off_wrap with
// flags DESC).  Without EVENT_IDX the split ring uses the NO_INTERRUPT /
// NO_NOTIFY flags and the packed ring the ENABLE / DISABLE flags.
//
// Per-head bookkeeping (one allocation, 56 B per head): descriptor count,
// the transport's token, kind and release (@vq_rel, the release function
// of a request the consumer cancelled, io/virtio.mlir vq_cancel) and the
// extra entry.  vring_reset leaves the transport's arrays alone.
//
// Queue object: `layout.struct @vq` (guest/layout/vq.mlir), shared with
// io/virtio.mlir; ring records: @vring_desc, @vring_pdesc, @vring_ext,
// @vring_avail, @vring_used(_elem), @vring_event (same file); scatter
// lists: @sg (guest/layout/sg.mlir).
module {
  llvm.mlir.global internal constant @msg_unmap("vring: unmap failed, error \00")
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @dma_alloc_coherent(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @paging_translate(i64) -> i64
  llvm.func @dma_free_coherent(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @dma_gather_init(!llvm.ptr)
  llvm.func @dma_unmap_gather(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @dma_gather_sync(!llvm.ptr, !llvm.ptr) -> i64

  // Descriptor i of the ring (split @vring_desc or packed @vring_pdesc;
  // both 16 B).
  func.func private @desc(%q: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @vring_desc
    %b = layout.load %q, @vq::@desc : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Extra entry i (@vring_ext).
  func.func private @ext(%q: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @vring_ext
    %b = layout.load %q, @vq::@extra : !llvm.ptr -> !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @ext_get(%q: !llvm.ptr, %i: i64) -> (i64, i64, i64, i64) {
    %e = func.call @ext(%q, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = layout.load %e, @vring_ext::@addr : !llvm.ptr -> i64
    %l32 = layout.load %e, @vring_ext::@len : !llvm.ptr -> i32
    %f16 = layout.load %e, @vring_ext::@flags : !llvm.ptr -> i16
    %n16 = layout.load %e, @vring_ext::@next : !llvm.ptr -> i16
    %l = arith.extui %l32 : i32 to i64
    %f = arith.extui %f16 : i16 to i64
    %n = arith.extui %n16 : i16 to i64
    return %a, %l, %f, %n : i64, i64, i64, i64
  }
  func.func private @ext_set(%q: !llvm.ptr, %i: i64, %a: i64, %l: i64, %f: i64) {
    %e = func.call @ext(%q, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %a, %e, @vring_ext::@addr : i64, !llvm.ptr
    %l32 = arith.trunci %l : i64 to i32
    layout.store %l32, %e, @vring_ext::@len : i32, !llvm.ptr
    %f16 = arith.trunci %f : i64 to i16
    layout.store %f16, %e, @vring_ext::@flags : i16, !llvm.ptr
    return
  }
  func.func private @ext_link(%q: !llvm.ptr, %i: i64, %n: i64) {
    %e = func.call @ext(%q, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %n16 = arith.trunci %n : i64 to i16
    layout.store %n16, %e, @vring_ext::@next : i16, !llvm.ptr
    return
  }
  func.func private @has_flag(%q: !llvm.ptr, %bit: i64) -> i1 {
    %f = layout.load %q, @vq::@flags : !llvm.ptr -> i64
    %m = arith.andi %f, %bit : i64
    %c0 = arith.constant 0 : i64
    %r = arith.cmpi ne, %m, %c0 : i64
    return %r : i1
  }
  func.func private @packed(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %mode = layout.load %q, @vq::@mode : !llvm.ptr -> i64
    %r = arith.cmpi ne, %mode, %c0 : i64
    return %r : i1
  }

  // Event-index test (§2.7.10): true when `event` lies in [old, new) modulo
  // 2^16, i.e. (u16)(new - event - 1) < (u16)(new - old).
  func.func @vring_need_event(%event: i16, %new: i16, %old: i16) -> i1 {
    %c1 = arith.constant 1 : i16
    %a0 = arith.subi %new, %event : i16
    %a = arith.subi %a0, %c1 : i16
    %b = arith.subi %new, %old : i16
    %r = arith.cmpi ult, %a, %b : i16
    return %r : i1
  }

  //===-- allocation and reset ---------------------------------------===//

  // Byte offset of the split used ring: after the descriptor table and the
  // available ring, aligned to 4.
  func.func private @split_used_off(%n: i64) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m4 = arith.constant -4 : i64
    %dsz = layout.size @vring_desc
    %hdr = layout.size @vring_avail
    %d = arith.muli %n, %dsz : i64
    %a = arith.muli %n, %c2 : i64
    %e0 = arith.addi %d, %a : i64
    %ev = arith.addi %hdr, %c2 : i64
    %e1 = arith.addi %e0, %ev : i64
    %e2 = arith.addi %e1, %c3 : i64
    %r = arith.andi %e2, %m4 : i64
    return %r : i64
  }

  // Allocates the ring (DMA-coherent memory of the queue's DMA device, at
  // least one page, so page aligned; with INDIRECT_DESC followed by the
  // heads' indirect tables) and the per-head arrays for q's size and mode,
  // then resets the ring.  0 or an errno (-ENOMEM, DMA errors).
  func.func @vring_alloc(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2i = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %m16 = arith.constant -16 : i64
    %c56 = arith.constant 56 : i64
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %packed = func.call @packed(%q) : (!llvm.ptr) -> i1
    %dsz = layout.size @vring_desc
    %esz = layout.size @vring_used_elem
    %uhdr = layout.size @vring_used
    %evsz = layout.size @vring_event
    %c2 = arith.constant 2 : i64
    %dbytes = arith.muli %n, %dsz : i64
    %uoff = func.call @split_used_off(%n) : (i64) -> i64
    %ubytes = arith.muli %n, %esz : i64
    %s0 = arith.addi %uoff, %ubytes : i64
    %s1 = arith.addi %s0, %uhdr : i64
    %split_total = arith.addi %s1, %c2 : i64
    %evs = arith.muli %evsz, %c2 : i64
    %packed_total = arith.addi %dbytes, %evs : i64
    %rings = arith.select %packed, %packed_total, %split_total : i64
    // Indirect tables, 16-byte aligned after the rings.
    %indcap = func.call @has_flag(%q, %c2i) : (!llvm.ptr, i64) -> i1
    %r15 = arith.addi %rings, %c15 : i64
    %toff = arith.andi %r15, %m16 : i64
    %imax = layout.constant @VRING_IND_MAX
    %tper = arith.muli %imax, %dsz : i64
    %tall = arith.muli %n, %tper : i64
    %withtab = arith.addi %toff, %tall : i64
    %total = arith.select %indcap, %withtab, %rings : i64
    %bytes = arith.maxui %total, %c4096 : i64
    %dev = layout.load %q, @vq::@dma_dev : !llvm.ptr -> !llvm.ptr
    %addrp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ring = llvm.call @dma_alloc_coherent(%dev, %bytes, %addrp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %daddr = llvm.load %addrp : !llvm.ptr -> i64
    %ri = llvm.ptrtoint %ring : !llvm.ptr to i64
    %rok = arith.cmpi ne, %ri, %c0 : i64
    %r = scf.if %rok -> (i64) {
      // ndesc, token, kind (8 B each), extra (16 B) and the release of a
      // cancelled request (@vq_rel, 16 B) per head.
      %metab = arith.muli %n, %c56 : i64
      %meta = llvm.call @alloc_zeroed(%metab) : (i64) -> !llvm.ptr
      %mi = llvm.ptrtoint %meta : !llvm.ptr to i64
      %mok = arith.cmpi ne, %mi, %c0 : i64
      %rr = scf.if %mok -> (i64) {
        layout.store %ring, %q, @vq::@ring : !llvm.ptr, !llvm.ptr
        layout.store %bytes, %q, @vq::@ring_bytes : i64, !llvm.ptr
        layout.store %daddr, %q, @vq::@ring_daddr : i64, !llvm.ptr
        layout.store %ring, %q, @vq::@desc : !llvm.ptr, !llvm.ptr
        %drv = llvm.getelementptr %ring[%dbytes] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %drv, %q, @vq::@driver_area : !llvm.ptr, !llvm.ptr
        %devoff = arith.addi %dbytes, %evsz : i64
        %doff = arith.select %packed, %devoff, %uoff : i64
        %dv = llvm.getelementptr %ring[%doff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %dv, %q, @vq::@device_area : !llvm.ptr, !llvm.ptr
        %n8 = arith.muli %n, %c8 : i64
        %a1 = llvm.getelementptr %meta[%n8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a2 = llvm.getelementptr %a1[%n8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a3 = llvm.getelementptr %a2[%n8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %meta, %q, @vq::@ndesc : !llvm.ptr, !llvm.ptr
        layout.store %a1, %q, @vq::@token : !llvm.ptr, !llvm.ptr
        layout.store %a2, %q, @vq::@kind : !llvm.ptr, !llvm.ptr
        layout.store %a3, %q, @vq::@extra : !llvm.ptr, !llvm.ptr
        %n16 = arith.muli %n8, %c2 : i64
        %a4 = llvm.getelementptr %a3[%n16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %a4, %q, @vq::@rel : !llvm.ptr, !llvm.ptr
        %tabs = llvm.getelementptr %ring[%toff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tp = llvm.select %indcap, %tabs, %null : i1, !llvm.ptr
        %tdaddr = arith.addi %daddr, %toff : i64
        %td = arith.select %indcap, %tdaddr, %c0 : i64
        layout.store %tp, %q, @vq::@ind_tables : !llvm.ptr, !llvm.ptr
        layout.store %td, %q, @vq::@ind_daddr : i64, !llvm.ptr
        func.call @vring_reset(%q) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %fr = llvm.call @dma_free_coherent(%dev, %ring, %bytes, %daddr) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %enomem : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %daddr : i64
    }
    return %r : i64
  }

  // Releases the chain of k descriptors at `head` (descriptor index for
  // split, buffer id for packed): unmaps what vring_add mapped (one gather),
  // its indirect table's buffers included.  Returns the index of the chain's last
  // descriptor (split) or extra entry (packed).  An unmap the IOMMU refuses
  // is reported and counted (@vq::@unmap_failures); the range then stays allocated.
  func.func private @chain_release(%q: !llvm.ptr, %head: i64, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %packed = func.call @packed(%q) : (!llvm.ptr) -> i1
    %dev = layout.load %q, @vq::@dma_dev : !llvm.ptr -> !llvm.ptr
    %gsz = layout.size @dma_gather
    %gt = llvm.alloca %gsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @dma_gather_init(%gt) : (!llvm.ptr) -> ()
    // Every descriptor this module mapped (direct buffers).
    %walk:3 = scf.for %i = %c0 to %k step %c1 iter_args(%cur = %head, %prev = %head, %err = %c0) -> (i64, i64, i64) : i64 {
      %a, %l, %f, %n = func.call @ext_get(%q, %cur) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      %mb = arith.andi %f, %c2 : i64
      %mapped = arith.cmpi ne, %mb, %c0 : i64
      %e = scf.if %mapped -> (i64) {
        %end = arith.addi %a, %l : i64
        %x = llvm.call @dma_unmap_gather(%dev, %gt, %a, %end) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %nx = scf.if %packed -> (i64) {
        scf.yield %n : i64
      } else {
        %d = func.call @desc(%q, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
        %nx16 = layout.load %d, @vring_desc::@next : !llvm.ptr -> i16
        %x = arith.extui %nx16 : i16 to i64
        scf.yield %x : i64
      }
      %clean = arith.cmpi eq, %err, %c0 : i64
      %err1 = arith.select %clean, %e, %err : i64
      scf.yield %nx, %cur, %err1 : i64, i64, i64
    }
    %a0, %l0, %f0, %n0 = func.call @ext_get(%q, %head) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %indb = arith.andi %f0, %c4 : i64
    %ind = arith.cmpi ne, %indb, %c0 : i64
    %err = scf.if %ind -> (i64) {
      %t, %td = func.call @ind_at(%q, %head) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
      %eb = arith.andi %f0, %c8 : i64
      %ents = arith.cmpi ne, %eb, %c0 : i64
      %tsz = layout.size @vring_desc
      %ne = arith.divui %l0, %tsz : i64
      %ub = arith.select %ents, %ne, %c0 : i64
      // The table's entries hold the buffers' device addresses.
      %e1 = scf.for %j = %c0 to %ub step %c1 iter_args(%acc = %walk#2) -> (i64) : i64 {
        %off = arith.muli %j, %tsz : i64
        %ep = llvm.getelementptr %t[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ea = layout.load %ep, @vring_desc::@addr : !llvm.ptr -> i64
        %el32 = layout.load %ep, @vring_desc::@len : !llvm.ptr -> i32
        %el = arith.extui %el32 : i32 to i64
        %end = arith.addi %ea, %el : i64
        %x = llvm.call @dma_unmap_gather(%dev, %gt, %ea, %end) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %clean = arith.cmpi eq, %acc, %c0 : i64
        %y = arith.select %clean, %x, %acc : i64
        scf.yield %y : i64
      }
      scf.yield %e1 : i64
    } else {
      scf.yield %walk#2 : i64
    }
    %s = llvm.call @dma_gather_sync(%dev, %gt) : (!llvm.ptr, !llvm.ptr) -> i64
    %okr = arith.cmpi eq, %err, %c0 : i64
    %res = arith.select %okr, %s, %err : i64
    %bad = arith.cmpi ne, %res, %c0 : i64
    scf.if %bad {
      %bo39 = layout.load %q, @vq::@unmap_failures : !llvm.ptr -> i64
      %bn39 = arith.addi %bo39, %c1 : i64
      layout.store %bn39, %q, @vq::@unmap_failures : i64, !llvm.ptr
      %m = llvm.mlir.addressof @msg_unmap : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      %pos = arith.subi %c0, %res : i64
      llvm.call @putu64(%pos) : (i64) -> ()
      %nl10 = arith.constant 10 : i8
      llvm.call @putc(%nl10) : (i8) -> ()
    }
    return %walk#1 : i64
  }

  // Releases every in-flight chain (unmapped).
  func.func private @release_chains(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %ab40 = layout.load %q, @vq::@ndesc : !llvm.ptr -> !llvm.ptr
      %np = llvm.getelementptr %ab40[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %np : !llvm.ptr -> i64
      %live = arith.cmpi ne, %k, %c0 : i64
      scf.if %live {
        %last = func.call @chain_release(%q, %i, %k) : (!llvm.ptr, i64, i64) -> i64
        llvm.store %c0, %np : i64, !llvm.ptr
      }
    }
    return
  }

  // Releases q's ring for good (the device no longer reads it): every
  // in-flight chain released, the ring memory returned to the DMA API and
  // the per-head arrays (token/kind/rel included) freed; the queue is left
  // without a ring.  0 or dma_free_coherent's error.
  func.func @vring_free(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @release_chains(%q) : (!llvm.ptr) -> ()
    %dev = layout.load %q, @vq::@dma_dev : !llvm.ptr -> !llvm.ptr
    %ring = layout.load %q, @vq::@ring : !llvm.ptr -> !llvm.ptr
    %bytes = layout.load %q, @vq::@ring_bytes : !llvm.ptr -> i64
    %daddr = layout.load %q, @vq::@ring_daddr : !llvm.ptr -> i64
    %r = llvm.call @dma_free_coherent(%dev, %ring, %bytes, %daddr) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %meta = layout.load %q, @vq::@ndesc : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%meta) : (!llvm.ptr) -> ()
    layout.store %null, %q, @vq::@desc : !llvm.ptr, !llvm.ptr
    layout.store %null, %q, @vq::@driver_area : !llvm.ptr, !llvm.ptr
    layout.store %null, %q, @vq::@device_area : !llvm.ptr, !llvm.ptr
    layout.store %null, %q, @vq::@ndesc : !llvm.ptr, !llvm.ptr
    layout.store %null, %q, @vq::@ind_tables : !llvm.ptr, !llvm.ptr
    layout.store %c0, %q, @vq::@ind_daddr : i64, !llvm.ptr
    layout.store %null, %q, @vq::@extra : !llvm.ptr, !llvm.ptr
    layout.store %null, %q, @vq::@token : !llvm.ptr, !llvm.ptr
    layout.store %null, %q, @vq::@kind : !llvm.ptr, !llvm.ptr
    layout.store %null, %q, @vq::@rel : !llvm.ptr, !llvm.ptr
    layout.store %null, %q, @vq::@ring : !llvm.ptr, !llvm.ptr
    layout.store %c0, %q, @vq::@ring_bytes : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@ring_daddr : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@free : i64, !llvm.ptr
    return %r : i64
  }

  // Returns the ring to its initial state: every in-flight chain released
  // (unmapped), every descriptor free, indices zero,
  // wrap counters 1.  The token/kind arrays belong to the transport and are
  // left alone.
  func.func @vring_reset(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %packed = func.call @packed(%q) : (!llvm.ptr) -> i1
    func.call @release_chains(%q) : (!llvm.ptr) -> ()
    %ring = layout.load %q, @vq::@ring : !llvm.ptr -> !llvm.ptr
    %bytes = layout.load %q, @vq::@ring_bytes : !llvm.ptr -> i64
    %z8 = arith.constant 0 : i8
    %m = llvm.call @memset(%ring, %z8, %bytes) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %nx = arith.addi %i, %c1 : i64
      func.call @ext_set(%q, %i, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @ext_link(%q, %i, %nx) : (!llvm.ptr, i64, i64) -> ()
      scf.if %packed {
      } else {
        %d = func.call @desc(%q, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %n16 = arith.trunci %nx : i64 to i16
        layout.store %n16, %d, @vring_desc::@next : i16, !llvm.ptr
      }
    }
    layout.store %n, %q, @vq::@free : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@free_head : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@avail_next : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@used_next : i64, !llvm.ptr
    layout.store %c3, %q, @vq::@wrap : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@kick_mark : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@pend_slot : i64, !llvm.ptr
    layout.store %c0, %q, @vq::@pend_flags : i64, !llvm.ptr
    return
  }

  //===-- adding chains -----------------------------------------------===//

  // Indirect table of `head` (VRING_IND_MAX descriptors in the ring's
  // coherent memory) and its device address.
  func.func private @ind_at(%q: !llvm.ptr, %head: i64) -> (!llvm.ptr, i64) {
    %dsz = layout.size @vring_desc
    %imax = layout.constant @VRING_IND_MAX
    %tper = arith.muli %imax, %dsz : i64
    %o = arith.muli %head, %tper : i64
    %b = layout.load %q, @vq::@ind_tables : !llvm.ptr -> !llvm.ptr
    %t = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d0 = layout.load %q, @vq::@ind_daddr : !llvm.ptr -> i64
    %d = arith.addi %d0, %o : i64
    return %t, %d : !llvm.ptr, i64
  }

  // Fills head's indirect table from the device-address list ds[0..n)
  // ({addr, len} pairs, n <= VRING_IND_MAX): split format (flags
  // WRITE/NEXT, next i+1) or packed format (flags WRITE only).  Returns the
  // table and its device address.
  func.func private @ind_table(%q: !llvm.ptr, %head: i64, %ds: !llvm.ptr, %n: i64, %nout: i64, %packed: i1) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %dsz = layout.size @vring_desc
    %t, %td = func.call @ind_at(%q, %head) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a, %len = func.call @ds_at(%ds, %i) : (!llvm.ptr, i64) -> (i64, i64)
      %o = arith.muli %i, %dsz : i64
      %d = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %a, %d, @vring_desc::@addr : i64, !llvm.ptr
      %l32 = arith.trunci %len : i64 to i32
      layout.store %l32, %d, @vring_desc::@len : i32, !llvm.ptr
      %w = arith.cmpi uge, %i, %nout : i64
      %c2_16 = arith.constant 2 : i16
      %c0_16 = arith.constant 0 : i16
      %c1_16 = arith.constant 1 : i16
      %fw = arith.select %w, %c2_16, %c0_16 : i16
      %nx = arith.addi %i, %c1 : i64
      %more = arith.cmpi ult, %nx, %n : i64
      %fn = arith.select %more, %c1_16, %c0_16 : i16
      %fsplit = arith.ori %fw, %fn : i16
      scf.if %packed {
        layout.store %c0_16, %d, @vring_pdesc::@id : i16, !llvm.ptr
        layout.store %fw, %d, @vring_pdesc::@flags : i16, !llvm.ptr
      } else {
        layout.store %fsplit, %d, @vring_desc::@flags : i16, !llvm.ptr
        %n16 = arith.trunci %nx : i64 to i16
        layout.store %n16, %d, @vring_desc::@next : i16, !llvm.ptr
      }
    }
    return %t, %td : !llvm.ptr, i64
  }

  // Address and length of element i of a 16-byte {u64, i64 len} list (a
  // scatter list's pointer read as its address, or a device address).
  func.func private @ds_at(%ds: !llvm.ptr, %i: i64) -> (i64, i64) {
    %sz = layout.size @sg
    %o = arith.muli %i, %sz : i64
    %s = llvm.getelementptr %ds[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a = layout.load %s, @sg::@addr : !llvm.ptr -> i64
    %len = layout.load %s, @sg::@len : !llvm.ptr -> i64
    return %a, %len : i64, i64
  }

  // out[i] = {physical address, len} of sg[i] = {ptr, len}: the identity
  // map, except kernel stacks (mm/paging.mlir), whose pages are translated.
  // 0, or -EINVAL when a buffer is not mapped.
  func.func private @phys_chain(%sg: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %kb = layout.constant @KSTACK_BASE
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %a, %len = func.call @ds_at(%sg, %i) : (!llvm.ptr, i64) -> (i64, i64)
      %onstack = arith.cmpi uge, %a, %kb : i64
      %pa = scf.if %onstack -> (i64) {
        %t = llvm.call @paging_translate(%a) : (i64) -> i64
        scf.yield %t : i64
      } else {
        scf.yield %a : i64
      }
      %sz = layout.size @sg
      %o = arith.muli %i, %sz : i64
      %d = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %pa, %d, @sg::@addr : i64, !llvm.ptr
      layout.store %len, %d, @sg::@len : i64, !llvm.ptr
      %bad = arith.cmpi slt, %pa, %c0 : i64
      %e = arith.select %bad, %einval, %err : i64
      scf.yield %e : i64
    }
    return %r : i64
  }

  // Writes the chain sg[0..n_out) device-readable then sg[n_out..n_out+n_in)
  // device-writable into free descriptors.  sg holds {ptr, len} buffers,
  // mapped here through the queue's DMA device, or with premapped = 1
  // {device address, len} pairs used as they are.  Returns the head (split:
  // first descriptor index; packed: buffer id) to pass to the publish step,
  // or -EINVAL (empty chain, more buffers than the queue size, a length
  // above 2^32 - 1), -ENOSPC (not enough free descriptors), or the DMA
  // API's errno.
  func.func @vring_add(%q: !llvm.ptr, %sg: !llvm.ptr, %nout: i64, %nin: i64, %premapped: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %u32 = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = arith.addi %nout, %nin : i64
    %size = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %cnt = arith.minui %n, %size : i64
    %sgsz = layout.size @sg
    %tmpb = arith.muli %cnt, %sgsz : i64
    %tmp = llvm.alloca %tmpb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %maxlen = scf.for %i = %c0 to %cnt step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %a, %l = func.call @ds_at(%sg, %i) : (!llvm.ptr, i64) -> (i64, i64)
      %mm = arith.maxui %m, %l : i64
      scf.yield %mm : i64
    }
    %empty = arith.cmpi eq, %n, %c0 : i64
    %toolong = arith.cmpi ugt, %n, %size : i64
    %toobig = arith.cmpi ugt, %maxlen, %u32 : i64
    %b0 = arith.ori %empty, %toolong : i1
    %bad = arith.ori %b0, %toobig : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %indcap = func.call @has_flag(%q, %c2) : (!llvm.ptr, i64) -> i1
      %long = arith.cmpi ugt, %n, %c4 : i64
      %imax = layout.constant @VRING_IND_MAX
      %fits = arith.cmpi ule, %n, %imax : i64
      %ind0 = arith.andi %indcap, %long : i1
      %ind = arith.andi %ind0, %fits : i1
      %need = arith.select %ind, %c1, %n : i64
      %free = layout.load %q, @vq::@free : !llvm.ptr -> i64
      %room = arith.cmpi ule, %need, %free : i64
      %rr = scf.if %room -> (i64) {
        %packed = func.call @packed(%q) : (!llvm.ptr) -> i1
        %dev = layout.load %q, @vq::@dma_dev : !llvm.ptr -> !llvm.ptr
        %hasdev = llvm.icmp "ne" %dev, %null : !llvm.ptr
        %raw = arith.cmpi eq, %premapped, %c0 : i64
        %translate = arith.andi %hasdev, %raw : i1
        // The chain's buffers in device addresses (all or nothing): mapped
        // through the DMA device, or physical addresses for a device that
        // addresses memory directly.
        %mapres = scf.if %translate -> (i64) {
          %x = io.dma_map_sg %dev, %sg to_device %nout from_device %nin into %tmp
          scf.yield %x : i64
        } else {
          %x = scf.if %raw -> (i64) {
            %y = func.call @phys_chain(%sg, %n, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            scf.yield %y : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %x : i64
        }
        %src = llvm.select %raw, %tmp, %sg : i1, !llvm.ptr
        %mapok = arith.cmpi eq, %mapres, %c0 : i64
        %mflag = arith.select %translate, %c2, %c0 : i64
        %h = scf.if %mapok -> (i64) {
          // The chain's head: the first free descriptor (split) or the
          // first free extra entry, its buffer id (packed).
          %head = layout.load %q, @vq::@free_head : !llvm.ptr -> i64
          %tbl, %tdev = scf.if %ind -> (!llvm.ptr, i64) {
            %t, %td = func.call @ind_table(%q, %head, %src, %n, %nout, %packed) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i1) -> (!llvm.ptr, i64)
            scf.yield %t, %td : !llvm.ptr, i64
          } else {
            scf.yield %null, %c0 : !llvm.ptr, i64
          }
          %ementries = arith.select %translate, %c8, %c0 : i64
          %tflags = arith.ori %c4, %ementries : i64
          %x = scf.if %packed -> (i64) {
            %y = func.call @packed_add(%q, %src, %nout, %n, %need, %tbl, %tdev, %tflags, %mflag) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
            scf.yield %y : i64
          } else {
            %y = func.call @split_add(%q, %src, %nout, %n, %need, %tbl, %tdev, %tflags, %mflag) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
            scf.yield %y : i64
          }
          %inc = arith.select %ind, %c1, %c0 : i64
          %bo41 = layout.load %q, @vq::@indirect_chains : !llvm.ptr -> i64
          %bn41 = arith.addi %bo41, %inc : i64
          layout.store %bn41, %q, @vq::@indirect_chains : i64, !llvm.ptr
          scf.yield %x : i64
        } else {
          scf.yield %mapres : i64
        }
        scf.yield %h : i64
      } else {
        scf.yield %enospc : i64
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Address, length and extra flags of descriptor i of a chain: the
  // indirect table (tbl non-null) or element i of the device-address list.
  func.func private @chain_elem(%src: !llvm.ptr, %i: i64, %nout: i64, %n: i64, %tbl: !llvm.ptr, %tdev: i64, %tflags: i64, %mflag: i64) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ind = llvm.icmp "ne" %tbl, %null : !llvm.ptr
    %a, %l, %f = scf.if %ind -> (i64, i64, i64) {
      %tl = arith.muli %n, %c16 : i64
      scf.yield %tdev, %tl, %tflags : i64, i64, i64
    } else {
      %a0, %l0 = func.call @ds_at(%src, %i) : (!llvm.ptr, i64) -> (i64, i64)
      %w = arith.cmpi uge, %i, %nout : i64
      %wf = arith.select %w, %c1, %c0 : i64
      %f0 = arith.ori %wf, %mflag : i64
      scf.yield %a0, %l0, %f0 : i64, i64, i64
    }
    return %a, %l, %f : i64, i64, i64
  }

  // Split: `need` descriptors from the free list (1 when `tbl` is an
  // indirect table of n entries).
  func.func private @split_add(%q: !llvm.ptr, %src: !llvm.ptr, %nout: i64, %n: i64, %need: i64, %tbl: !llvm.ptr, %tdev: i64, %tflags: i64, %mflag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ind = llvm.icmp "ne" %tbl, %null : !llvm.ptr
    %head = layout.load %q, @vq::@free_head : !llvm.ptr -> i64
    %last = scf.for %i = %c0 to %need step %c1 iter_args(%cur = %head) -> (i64) : i64 {
      %d = func.call @desc(%q, %cur) : (!llvm.ptr, i64) -> !llvm.ptr
      %nx16 = layout.load %d, @vring_desc::@next : !llvm.ptr -> i16
      %nx = arith.extui %nx16 : i16 to i64
      %a, %l, %ef = func.call @chain_elem(%src, %i, %nout, %n, %tbl, %tdev, %tflags, %mflag) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      func.call @ext_set(%q, %cur, %a, %l, %ef) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      layout.store %a, %d, @vring_desc::@addr : i64, !llvm.ptr
      %l32 = arith.trunci %l : i64 to i32
      layout.store %l32, %d, @vring_desc::@len : i32, !llvm.ptr
      %c0_16 = arith.constant 0 : i16
      %c1_16 = arith.constant 1 : i16
      %c2_16 = arith.constant 2 : i16
      %c4_16 = arith.constant 4 : i16
      %w = arith.cmpi uge, %i, %nout : i64
      %fw = arith.select %w, %c2_16, %c0_16 : i16
      %i1 = arith.addi %i, %c1 : i64
      %more = arith.cmpi ult, %i1, %need : i64
      %fn = arith.select %more, %c1_16, %c0_16 : i16
      %fd = arith.ori %fw, %fn : i16
      %f = arith.select %ind, %c4_16, %fd : i16
      layout.store %f, %d, @vring_desc::@flags : i16, !llvm.ptr
      scf.yield %nx : i64
    }
    layout.store %last, %q, @vq::@free_head : i64, !llvm.ptr
    %free = layout.load %q, @vq::@free : !llvm.ptr -> i64
    %f2 = arith.subi %free, %need : i64
    layout.store %f2, %q, @vq::@free : i64, !llvm.ptr
    %ab42 = layout.load %q, @vq::@ndesc : !llvm.ptr -> !llvm.ptr
    %ndp = llvm.getelementptr %ab42[%head] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %need, %ndp : i64, !llvm.ptr
    return %head : i64
  }

  // Packed: `need` ring descriptors from the next available slot and
  // `need` extra entries from their free list; the first entry's index is
  // the buffer id.  The first descriptor's flags are held back for
  // vq_packed_publish.
  func.func private @packed_add(%q: !llvm.ptr, %src: !llvm.ptr, %nout: i64, %n: i64, %need: i64, %tbl: !llvm.ptr, %tdev: i64, %tflags: i64, %mflag: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ind = llvm.icmp "ne" %tbl, %null : !llvm.ptr
    %size = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %id = layout.load %q, @vq::@free_head : !llvm.ptr -> i64
    %id16 = arith.trunci %id : i64 to i16
    %slot0 = layout.load %q, @vq::@avail_next : !llvm.ptr -> i64
    %wr0 = layout.load %q, @vq::@wrap : !llvm.ptr -> i64
    %w0 = arith.andi %wr0, %c1 : i64
    %end:3 = scf.for %i = %c0 to %need step %c1 iter_args(%slot = %slot0, %w = %w0, %cur = %id) -> (i64, i64, i64) : i64 {
      %d = func.call @desc(%q, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
      %a, %l, %ef = func.call @chain_elem(%src, %i, %nout, %n, %tbl, %tdev, %tflags, %mflag) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
      %ea, %el, %efl, %enx = func.call @ext_get(%q, %cur) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      func.call @ext_set(%q, %cur, %a, %l, %ef) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      layout.store %a, %d, @vring_pdesc::@addr : i64, !llvm.ptr
      %l32 = arith.trunci %l : i64 to i32
      layout.store %l32, %d, @vring_pdesc::@len : i32, !llvm.ptr
      layout.store %id16, %d, @vring_pdesc::@id : i16, !llvm.ptr
      %c0_16 = arith.constant 0 : i16
      %c1_16 = arith.constant 1 : i16
      %c2_16 = arith.constant 2 : i16
      %c4_16 = arith.constant 4 : i16
      %avail = arith.constant 128 : i16
      %used = arith.constant -32768 : i16
      %wb = arith.cmpi uge, %i, %nout : i64
      %fw = arith.select %wb, %c2_16, %c0_16 : i16
      %i1 = arith.addi %i, %c1 : i64
      %more = arith.cmpi ult, %i1, %need : i64
      %fn = arith.select %more, %c1_16, %c0_16 : i16
      %fd = arith.ori %fw, %fn : i16
      %f0 = arith.select %ind, %c4_16, %fd : i16
      %won = arith.cmpi ne, %w, %c0 : i64
      %fwrap = arith.select %won, %avail, %used : i16
      %f = arith.ori %f0, %fwrap : i16
      %first = arith.cmpi eq, %i, %c0 : i64
      scf.if %first {
        layout.store %slot, %q, @vq::@pend_slot : i64, !llvm.ptr
        %f64 = arith.extui %f : i16 to i64
        layout.store %f64, %q, @vq::@pend_flags : i64, !llvm.ptr
      } else {
        layout.store %f, %d, @vring_pdesc::@flags : i16, !llvm.ptr
      }
      %s1 = arith.addi %slot, %c1 : i64
      %wrap = arith.cmpi eq, %s1, %size : i64
      %s2 = arith.select %wrap, %c0, %s1 : i64
      %wx = arith.xori %w, %c1 : i64
      %w2 = arith.select %wrap, %wx, %w : i64
      scf.yield %s2, %w2, %enx : i64, i64, i64
    }
    layout.store %end#2, %q, @vq::@free_head : i64, !llvm.ptr
    layout.store %end#0, %q, @vq::@avail_next : i64, !llvm.ptr
    %m2 = arith.constant -2 : i64
    %wkeep = arith.andi %wr0, %m2 : i64
    %wnew = arith.ori %wkeep, %end#1 : i64
    layout.store %wnew, %q, @vq::@wrap : i64, !llvm.ptr
    %free = layout.load %q, @vq::@free : !llvm.ptr -> i64
    %f2 = arith.subi %free, %need : i64
    layout.store %f2, %q, @vq::@free : i64, !llvm.ptr
    %bo44 = layout.load %q, @vq::@kick_mark : !llvm.ptr -> i64
    %bn44 = arith.addi %bo44, %need : i64
    layout.store %bn44, %q, @vq::@kick_mark : i64, !llvm.ptr
    %ab45 = layout.load %q, @vq::@ndesc : !llvm.ptr -> !llvm.ptr
    %ndp = llvm.getelementptr %ab45[%id] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %need, %ndp : i64, !llvm.ptr
    return %id : i64
  }

  //===-- split ring: publish, kick, reap -----------------------------===//

  func.func @vq_split_publish(%q: !llvm.ptr, %head: i16) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %avail = layout.load %q, @vq::@driver_area : !llvm.ptr -> !llvm.ptr
    %shadow = layout.load %q, @vq::@avail_next : !llvm.ptr -> i64
    %nm1 = arith.subi %n, %c1 : i64
    %slot = arith.andi %shadow, %nm1 : i64
    %hdr = layout.size @vring_avail
    %o0 = arith.muli %slot, %c2 : i64
    %o = arith.addi %o0, %hdr : i64
    %rp = llvm.getelementptr %avail[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %head, %rp : i16, !llvm.ptr
    %s1 = arith.addi %shadow, %c1 : i64
    %s16 = arith.trunci %s1 : i64 to i16
    layout.store %s16, %avail, @vring_avail::@idx atomic release : i16, !llvm.ptr
    layout.store %s1, %q, @vq::@avail_next : i64, !llvm.ptr
    return
  }

  func.func @vq_split_kick(%q: !llvm.ptr) -> i1 {
    %c1 = arith.constant 1 : i64
    // The avail index store must be visible before avail_event / the used
    // flags are read (§2.7.13.4).
    io.device_fence store_load coherent
    %new64 = layout.load %q, @vq::@avail_next : !llvm.ptr -> i64
    %old64 = layout.load %q, @vq::@kick_mark : !llvm.ptr -> i64
    layout.store %new64, %q, @vq::@kick_mark : i64, !llvm.ptr
    %new = arith.trunci %new64 : i64 to i16
    %old = arith.trunci %old64 : i64 to i16
    %used = layout.load %q, @vq::@device_area : !llvm.ptr -> !llvm.ptr
    %evidx = func.call @has_flag(%q, %c1) : (!llvm.ptr, i64) -> i1
    %need = scf.if %evidx -> (i1) {
      %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
      // avail_event follows ring[N].
      %esz = layout.size @vring_used_elem
      %hdr = layout.size @vring_used
      %o0 = arith.muli %n, %esz : i64
      %o = arith.addi %o0, %hdr : i64
      %ep = llvm.getelementptr %used[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ev = llvm.load %ep atomic monotonic {alignment = 2 : i64} : !llvm.ptr -> i16
      %r = func.call @vring_need_event(%ev, %new, %old) : (i16, i16, i16) -> i1
      scf.yield %r : i1
    } else {
      %uf = layout.load %used, @vring_used::@flags atomic monotonic : !llvm.ptr -> i16
      %c1_16 = arith.constant 1 : i16
      %c0_16 = arith.constant 0 : i16
      %nn = arith.andi %uf, %c1_16 : i16
      %allowed = arith.cmpi eq, %nn, %c0_16 : i16
      %added = arith.cmpi ne, %new, %old : i16
      %r = arith.andi %allowed, %added : i1
      scf.yield %r : i1
    }
    return %need : i1
  }

  // Releases the chain at `head` (unmapped, descriptors back to the free
  // list, indirect table freed) when it is in flight; returns whether it
  // was.
  func.func private @split_free(%q: !llvm.ptr, %head: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
    %inrange = arith.cmpi ult, %head, %n : i64
    %valid = scf.if %inrange -> (i1) {
      %ab48 = layout.load %q, @vq::@ndesc : !llvm.ptr -> !llvm.ptr
      %ndp = llvm.getelementptr %ab48[%head] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %ndp : !llvm.ptr -> i64
      %live = arith.cmpi ne, %k, %c0 : i64
      scf.if %live {
        %last = func.call @chain_release(%q, %head, %k) : (!llvm.ptr, i64, i64) -> i64
        %fh = layout.load %q, @vq::@free_head : !llvm.ptr -> i64
        %dl = func.call @desc(%q, %last) : (!llvm.ptr, i64) -> !llvm.ptr
        %fh16 = arith.trunci %fh : i64 to i16
        layout.store %fh16, %dl, @vring_desc::@next : i16, !llvm.ptr
        layout.store %head, %q, @vq::@free_head : i64, !llvm.ptr
        %bo49 = layout.load %q, @vq::@free : !llvm.ptr -> i64
        %bn49 = arith.addi %bo49, %k : i64
        layout.store %bn49, %q, @vq::@free : i64, !llvm.ptr
        llvm.store %c0, %ndp : i64, !llvm.ptr
      }
      scf.yield %live : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %valid : i1
  }

  func.func private @pack_used(%id: i64, %len: i64, %n: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %bad = arith.constant 65535 : i64
    %ok = arith.cmpi ult, %id, %n : i64
    %h = arith.select %ok, %id, %bad : i64
    %l = arith.shli %len, %c16 : i64
    %r = arith.ori %l, %h : i64
    return %r : i64
  }

  func.func @vq_split_reap(%q: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c65535 = arith.constant 65535 : i64
    %none = arith.constant -1 : i64
    %used = layout.load %q, @vq::@device_area : !llvm.ptr -> !llvm.ptr
    %last = layout.load %q, @vq::@used_next : !llvm.ptr -> i64
    %idx16 = layout.load %used, @vring_used::@idx atomic acquire : !llvm.ptr -> i16
    %idx = arith.extui %idx16 : i16 to i64
    %l16 = arith.andi %last, %c65535 : i64
    %any = arith.cmpi ne, %idx, %l16 : i64
    %r = scf.if %any -> (i64) {
      %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
      %nm1 = arith.subi %n, %c1 : i64
      %slot = arith.andi %last, %nm1 : i64
      %esz = layout.size @vring_used_elem
      %hdr = layout.size @vring_used
      %o0 = arith.muli %slot, %esz : i64
      %o = arith.addi %o0, %hdr : i64
      %e = llvm.getelementptr %used[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %id32 = layout.load %e, @vring_used_elem::@id : !llvm.ptr -> i32
      %len32 = layout.load %e, @vring_used_elem::@len : !llvm.ptr -> i32
      %last1 = arith.addi %last, %c1 : i64
      layout.store %last1, %q, @vq::@used_next : i64, !llvm.ptr
      %id = arith.extui %id32 : i32 to i64
      %len = arith.extui %len32 : i32 to i64
      %freed = func.call @split_free(%q, %id) : (!llvm.ptr, i64) -> i1
      %p = func.call @pack_used(%id, %len, %n) : (i64, i64, i64) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %none : i64
    }
    return %r : i64
  }

  //===-- packed ring: publish, kick, reap ----------------------------===//

  func.func @vq_packed_publish(%q: !llvm.ptr, %head: i16) {
    %slot = layout.load %q, @vq::@pend_slot : !llvm.ptr -> i64
    %f64 = layout.load %q, @vq::@pend_flags : !llvm.ptr -> i64
    %f = arith.trunci %f64 : i64 to i16
    %d = func.call @desc(%q, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %f, %d, @vring_pdesc::@flags atomic release : i16, !llvm.ptr
    return
  }

  func.func @vq_packed_kick(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    io.device_fence store_load coherent
    %dev = layout.load %q, @vq::@device_area : !llvm.ptr -> !llvm.ptr
    // The device event structure, both @vring_event fields in one load.
    %ev = llvm.load %dev atomic monotonic {alignment = 4 : i64} : !llvm.ptr -> i32
    %next = layout.load %q, @vq::@avail_next : !llvm.ptr -> i64
    %added = layout.load %q, @vq::@kick_mark : !llvm.ptr -> i64
    layout.store %c0, %q, @vq::@kick_mark : i64, !llvm.ptr
    %new = arith.trunci %next : i64 to i16
    %a16 = arith.trunci %added : i64 to i16
    %old = arith.subi %new, %a16 : i16
    %c16_32 = arith.constant 16 : i32
    %fl32 = arith.shrui %ev, %c16_32 : i32
    %flags = arith.trunci %fl32 : i32 to i16
    %offwrap = arith.trunci %ev : i32 to i16
    %c1_16 = arith.constant 1 : i16
    %c2_16 = arith.constant 2 : i16
    %some = arith.cmpi ne, %added, %c0 : i64
    %isdesc = arith.cmpi eq, %flags, %c2_16 : i16
    %need = scf.if %isdesc -> (i1) {
      %m = arith.constant 32767 : i16
      %c15 = arith.constant 15 : i16
      %e0 = arith.andi %offwrap, %m : i16
      %wc = arith.shrui %offwrap, %c15 : i16
      %wr = layout.load %q, @vq::@wrap : !llvm.ptr -> i64
      %aw = arith.andi %wr, %c1 : i64
      %aw16 = arith.trunci %aw : i64 to i16
      %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
      %n16 = arith.trunci %n : i64 to i16
      %other = arith.cmpi ne, %wc, %aw16 : i16
      %e1 = arith.subi %e0, %n16 : i16
      %e = arith.select %other, %e1, %e0 : i16
      %r = func.call @vring_need_event(%e, %new, %old) : (i16, i16, i16) -> i1
      scf.yield %r : i1
    } else {
      %en = arith.cmpi ne, %flags, %c1_16 : i16
      %r = arith.andi %en, %some : i1
      scf.yield %r : i1
    }
    return %need : i1
  }

  // True when the descriptor at the next used slot has been used.
  func.func private @packed_ready(%q: !llvm.ptr) -> (i1, !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %slot = layout.load %q, @vq::@used_next : !llvm.ptr -> i64
    %wr = layout.load %q, @vq::@wrap : !llvm.ptr -> i64
    %uw0 = arith.shrui %wr, %c1 : i64
    %uw = arith.andi %uw0, %c1 : i64
    %d = func.call @desc(%q, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
    %f16 = layout.load %d, @vring_pdesc::@flags atomic acquire : !llvm.ptr -> i16
    %f = arith.extui %f16 : i16 to i64
    %c7 = arith.constant 7 : i64
    %c15 = arith.constant 15 : i64
    %a0 = arith.shrui %f, %c7 : i64
    %a = arith.andi %a0, %c1 : i64
    %u0 = arith.shrui %f, %c15 : i64
    %u = arith.andi %u0, %c1 : i64
    %e1 = arith.cmpi eq, %a, %u : i64
    %e2 = arith.cmpi eq, %u, %uw : i64
    %r = arith.andi %e1, %e2 : i1
    return %r, %d : i1, !llvm.ptr
  }

  func.func @vq_packed_reap(%q: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %none = arith.constant -1 : i64
    %ready, %d = func.call @packed_ready(%q) : (!llvm.ptr) -> (i1, !llvm.ptr)
    %r = scf.if %ready -> (i64) {
      %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
      %id16 = layout.load %d, @vring_pdesc::@id : !llvm.ptr -> i16
      %len32 = layout.load %d, @vring_pdesc::@len : !llvm.ptr -> i32
      %id = arith.extui %id16 : i16 to i64
      %len = arith.extui %len32 : i32 to i64
      %inrange = arith.cmpi ult, %id, %n : i64
      %k = scf.if %inrange -> (i64) {
        %ab50 = layout.load %q, @vq::@ndesc : !llvm.ptr -> !llvm.ptr
        %ndp = llvm.getelementptr %ab50[%id] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %kk = llvm.load %ndp : !llvm.ptr -> i64
        scf.yield %kk : i64
      } else {
        scf.yield %c0 : i64
      }
      %valid = arith.cmpi ne, %k, %c0 : i64
      %step = arith.select %valid, %k, %c1 : i64
      %slot = layout.load %q, @vq::@used_next : !llvm.ptr -> i64
      %s1 = arith.addi %slot, %step : i64
      %wrap = arith.cmpi uge, %s1, %n : i64
      %s1w = arith.subi %s1, %n : i64
      %s2 = arith.select %wrap, %s1w, %s1 : i64
      layout.store %s2, %q, @vq::@used_next : i64, !llvm.ptr
      %wr = layout.load %q, @vq::@wrap : !llvm.ptr -> i64
      %flip = arith.select %wrap, %c2, %c0 : i64
      %wr2 = arith.xori %wr, %flip : i64
      layout.store %wr2, %q, @vq::@wrap : i64, !llvm.ptr
      scf.if %valid {
        %ab51 = layout.load %q, @vq::@ndesc : !llvm.ptr -> !llvm.ptr
        %ndp = llvm.getelementptr %ab51[%id] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c0, %ndp : i64, !llvm.ptr
        %last = func.call @chain_release(%q, %id, %k) : (!llvm.ptr, i64, i64) -> i64
        %fh = layout.load %q, @vq::@free_head : !llvm.ptr -> i64
        func.call @ext_link(%q, %last, %fh) : (!llvm.ptr, i64, i64) -> ()
        layout.store %id, %q, @vq::@free_head : i64, !llvm.ptr
        %bo52 = layout.load %q, @vq::@free : !llvm.ptr -> i64
        %bn52 = arith.addi %bo52, %k : i64
        layout.store %bn52, %q, @vq::@free : i64, !llvm.ptr
      }
      %p = func.call @pack_used(%id, %len, %n) : (i64, i64, i64) -> i64
      scf.yield %p : i64
    } else {
      scf.yield %none : i64
    }
    return %r : i64
  }

  //===-- interrupt suppression ---------------------------------------===//

  // True when the device has used a buffer the driver has not reaped.
  func.func @vring_used_pending(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c65535 = arith.constant 65535 : i64
    %mode = layout.load %q, @vq::@mode : !llvm.ptr -> i64
    %packed = arith.cmpi ne, %mode, %c0 : i64
    %r = scf.if %packed -> (i1) {
      %ready, %d = func.call @packed_ready(%q) : (!llvm.ptr) -> (i1, !llvm.ptr)
      scf.yield %ready : i1
    } else {
      %used = layout.load %q, @vq::@device_area : !llvm.ptr -> !llvm.ptr
      %idx16 = layout.load %used, @vring_used::@idx atomic acquire : !llvm.ptr -> i16
      %idx = arith.extui %idx16 : i16 to i64
      %last = layout.load %q, @vq::@used_next atomic monotonic : !llvm.ptr -> i64
      %l16 = arith.andi %last, %c65535 : i64
      %any = arith.cmpi ne, %idx, %l16 : i64
      scf.yield %any : i1
    }
    return %r : i1
  }

  // Asks the device to interrupt for the next used buffer, then returns
  // whether one is already pending (the caller must reap it: the device may
  // have used it before seeing the request).
  func.func @vring_enable_cb(%q: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %mode = layout.load %q, @vq::@mode : !llvm.ptr -> i64
    %packed = arith.cmpi ne, %mode, %c0 : i64
    %evidx = func.call @has_flag(%q, %c1) : (!llvm.ptr, i64) -> i1
    %drv = layout.load %q, @vq::@driver_area : !llvm.ptr -> !llvm.ptr
    %last = layout.load %q, @vq::@used_next : !llvm.ptr -> i64
    %c0_16 = arith.constant 0 : i16
    scf.if %packed {
      scf.if %evidx {
        %wr = layout.load %q, @vq::@wrap : !llvm.ptr -> i64
        %uw0 = arith.shrui %wr, %c1 : i64
        %uw = arith.andi %uw0, %c1 : i64
        %c15 = arith.constant 15 : i64
        %wb = arith.shli %uw, %c15 : i64
        %ow = arith.ori %last, %wb : i64
        %ow16 = arith.trunci %ow : i64 to i16
        layout.store %ow16, %drv, @vring_event::@off_wrap atomic monotonic : i16, !llvm.ptr
        %c2_16 = arith.constant 2 : i16
        layout.store %c2_16, %drv, @vring_event::@flags atomic release : i16, !llvm.ptr
      } else {
        layout.store %c0_16, %drv, @vring_event::@flags atomic release : i16, !llvm.ptr
      }
    } else {
      scf.if %evidx {
        %n = layout.load %q, @vq::@size : !llvm.ptr -> i64
        // used_event follows ring[N].
        %hdr = layout.size @vring_avail
        %o0 = arith.muli %n, %c2 : i64
        %o = arith.addi %o0, %hdr : i64
        %ep = llvm.getelementptr %drv[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l16 = arith.trunci %last : i64 to i16
        llvm.store %l16, %ep atomic release {alignment = 2 : i64} : i16, !llvm.ptr
      } else {
        layout.store %c0_16, %drv, @vring_avail::@flags atomic release : i16, !llvm.ptr
      }
    }
    // The request must be visible before the used index is re-read
    // (§2.7.10: a full barrier between writing used_event and reading idx).
    io.device_fence store_load coherent
    %p = func.call @vring_used_pending(%q) : (!llvm.ptr) -> i1
    return %p : i1
  }

  // Asks the device not to interrupt.  With EVENT_IDX on a split ring this
  // is implicit: the device stays quiet until used_event is advanced again.
  func.func @vring_disable_cb(%q: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mode = layout.load %q, @vq::@mode : !llvm.ptr -> i64
    %packed = arith.cmpi ne, %mode, %c0 : i64
    %evidx = func.call @has_flag(%q, %c1) : (!llvm.ptr, i64) -> i1
    %drv = layout.load %q, @vq::@driver_area : !llvm.ptr -> !llvm.ptr
    %c1_16 = arith.constant 1 : i16
    %true = arith.constant true
    scf.if %packed {
      layout.store %c1_16, %drv, @vring_event::@flags atomic monotonic : i16, !llvm.ptr
    } else {
      %noev = arith.xori %evidx, %true : i1
      scf.if %noev {
        layout.store %c1_16, %drv, @vring_avail::@flags atomic monotonic : i16, !llvm.ptr
      }
    }
    return
  }
}
