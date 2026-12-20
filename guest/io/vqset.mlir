// Per-CPU request queue sets for virtio drivers whose device offers several
// request queues of one kind (virtio-scsi request queues, virtio-fs request
// queues, virtio-crypto data queues).
//
// Queue model: Linux blk-mq's static CPU -> hardware queue map
// (block/blk-mq-cpumap.c blk_mq_map_queues, without the SMT-sibling
// grouping): the driver creates n = min(device queues, CPUs) queues and a
// submitter on CPU c uses queue c mod n, so with n = CPUs every CPU has a
// queue of its own and submissions from different CPUs never share a ring
// lock.  Every queue is created with owner_cpu -1 (io/virtio.mlir): its
// MSI-X vector moves to the first CPU that submits on it after DRIVER_OK,
// so completions are taken on the submitting CPU (Linux: managed interrupt
// affinity per hardware queue).  A task that migrates between the pick and
// the submission still submits correctly (the queue lock serialises its
// ring); it only loses locality for that request.  io/blk.mlir keeps its
// per-queue state (@blk_queue) indexed by vqset_index; net/netdrv.mlir
// applies the same map to its queue pairs.
//
// The map is cpu mod n rather than a consistent hash such as jump hash
// (Lamping & Veach, "A Fast, Minimal Memory, Consistent Hash Algorithm",
// arXiv:1406.2294, 2014): n is fixed when the set is created, so a
// consistent hash's only advantage (minimal remapping when n changes) never
// applies, while cpu mod n is a bijection when n = CPUs and balanced to
// within one CPU per queue otherwise, where a hash of the CPU id would put
// several CPUs on one queue while others idle.
//
// Costs: vqset_index / vqset_pick O(1) (one CPU-id read and one
// division); vqset_new O(n) queue creations; a set takes 8 + 8 * MAX_CPUS
// bytes.
//
//   vqset_size(vdev, first, want) -> n   the queue count vqset_new uses:
//       min(max(want, 1), CPUs, virtio_num_queues(vdev) - first, MAX_CPUS)
//   vqset_new(vdev, first, want, cb, ctxs) -> set|null   before
//       virtio_driver_ok: creates queues first .. first + n - 1 (n =
//       vqset_size), queue k with vq_create(vdev, first + k, -1, cb,
//       ctxs ? ctxs[k] : null); a queue vq_create refuses ends the set
//       there.  Null when not even the first queue exists or memory runs
//       out.  free(set) releases the set (its queues belong to the device:
//       virtio_close tears them down).
//   vqset_index(set) -> k          the calling CPU's queue number, cpu mod n
//   vqset_pick(set) -> vq          the calling CPU's queue
//   vqset_count(set) -> n          vqset_vq(set, k) -> queue k (k < n)
//
// Set object: `layout.struct @vqset` (guest/layout/vqset.mlir).
module {
  llvm.mlir.global external @acpi_cpu_count() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @cpu_id() -> i64
  llvm.func @virtio_num_queues(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr

  func.func @vqset_size(%vdev: !llvm.ptr, %first: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = layout.constant @MAX_CPUS
    %gc = llvm.mlir.addressof @acpi_cpu_count : !llvm.ptr
    %cpus0 = llvm.load %gc : !llvm.ptr -> i64
    %cpus = arith.maxui %cpus0, %c1 : i64
    %total = llvm.call @virtio_num_queues(%vdev) : (!llvm.ptr) -> i64
    %has = arith.cmpi ugt, %total, %first : i64
    %rest = arith.subi %total, %first : i64
    %avail = arith.select %has, %rest, %c0 : i64
    %w = arith.maxui %want, %c1 : i64
    %n0 = arith.minui %w, %cpus : i64
    %n1 = arith.minui %n0, %avail : i64
    %n = arith.minui %n1, %max : i64
    return %n : i64
  }

  func.func @vqset_new(%vdev: !llvm.ptr, %first: i64, %want: i64, %cb: !llvm.ptr, %ctxs: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %n = func.call @vqset_size(%vdev, %first, %want) : (!llvm.ptr, i64, i64) -> i64
    %shared = llvm.icmp "eq" %ctxs, %null : !llvm.ptr
    %size = layout.size @vqset
    %set = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %nomem = llvm.icmp "eq" %set, %null : !llvm.ptr
    %r = scf.if %nomem -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %follow = arith.constant -1 : i64
      %made:2 = scf.while (%k = %c0, %go = %true) : (i64, i1) -> (i64, i1) {
        %more = arith.cmpi ult, %k, %n : i64
        %g = arith.andi %more, %go : i1
        scf.condition(%g) %k, %go : i64, i1
      } do {
      ^bb0(%k0: i64, %g0: i1):
        %idx = arith.addi %first, %k0 : i64
        %ctx = scf.if %shared -> (!llvm.ptr) {
          scf.yield %null : !llvm.ptr
        } else {
          %cp = llvm.getelementptr %ctxs[%k0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %cx = llvm.load %cp : !llvm.ptr -> !llvm.ptr
          scf.yield %cx : !llvm.ptr
        }
        %vq = llvm.call @vq_create(%vdev, %idx, %follow, %cb, %ctx) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %none = llvm.icmp "eq" %vq, %null : !llvm.ptr
        %next:2 = scf.if %none -> (i64, i1) {
          scf.yield %k0, %false : i64, i1
        } else {
          layout.store %vq, %set, @vqset::@vq[%k0] : !llvm.ptr, !llvm.ptr
          %k1 = arith.addi %k0, %c1 : i64
          scf.yield %k1, %true : i64, i1
        }
        scf.yield %next#0, %next#1 : i64, i1
      }
      layout.store %made#0, %set, @vqset::@n : i64, !llvm.ptr
      %empty = arith.cmpi eq, %made#0, %c0 : i64
      %res = scf.if %empty -> (!llvm.ptr) {
        llvm.call @free(%set) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        scf.yield %set : !llvm.ptr
      }
      scf.yield %res : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @vqset_index(%set: !llvm.ptr) -> i64 {
    %cpu = llvm.call @cpu_id() : () -> i64
    %n = layout.load %set, @vqset::@n : !llvm.ptr -> i64
    %k = arith.remui %cpu, %n : i64
    return %k : i64
  }

  func.func @vqset_pick(%set: !llvm.ptr) -> !llvm.ptr {
    %k = func.call @vqset_index(%set) : (!llvm.ptr) -> i64
    %vq = layout.load %set, @vqset::@vq[%k] : !llvm.ptr -> !llvm.ptr
    return %vq : !llvm.ptr
  }

  func.func @vqset_count(%set: !llvm.ptr) -> i64 {
    %n = layout.load %set, @vqset::@n : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @vqset_vq(%set: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %vq = layout.load %set, @vqset::@vq[%k] : !llvm.ptr -> !llvm.ptr
    return %vq : !llvm.ptr
  }
}
