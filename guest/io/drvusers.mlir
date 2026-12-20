// Driver user counts: how a remove hook (io/device.mlir device_remove)
// waits for the callers still inside a driver's API before it frees what
// they use.  A driver keeps one i64 counter per device it binds.  An API
// call enters (drv_enter) before it loads the driver's published queue or
// state pointer and exits (drv_exit) when it no longer touches anything
// the remove hook frees; the remove hook unpublishes (a sequentially
// consistent store of null) and then drains (drv_drain).  With the
// sequentially consistent increment and unpublishing store either the
// caller sees nothing published (and answers -ENODEV) or the remover sees
// the caller and waits for it.  The callers it waits for are in requests
// on a device the hook closed first, so they finish with -EIO at once.
// O(1) per call; the drain waits for the slowest caller inside.
//
//   drv_enter(users)   a caller is inside (before it loads the pointer)
//   drv_exit(users)    it left
//   drv_drain(users)   waits until no caller is inside (yields when the
//                      caller may block, else spins)
//   drv_bound(gdev, pci) -> vdev | null   the virtio device the driver
//                      published in the global gdev when it was opened on
//                      pci (the remove hook's own-device check), else null
module {
  llvm.func @sched_may_block() -> i1
  llvm.func @sched_yield()
  llvm.func @virtio_pci(!llvm.ptr) -> !llvm.ptr

  func.func @drv_bound(%gdev: !llvm.ptr, %pci: !llvm.ptr) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %dev = llvm.load %gdev atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %has -> (!llvm.ptr) {
      %p = llvm.call @virtio_pci(%dev) : (!llvm.ptr) -> !llvm.ptr
      %same = llvm.icmp "eq" %p, %pci : !llvm.ptr
      %x = llvm.select %same, %dev, %null : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @drv_enter(%users: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %o = llvm.atomicrmw add %users, %c1 seq_cst {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  func.func @drv_exit(%users: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %o = llvm.atomicrmw sub %users, %c1 release {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  func.func @drv_drain(%users: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    scf.while : () -> () {
      %n = llvm.load %users atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> i64
      %inside = arith.cmpi ne, %n, %c0 : i64
      scf.condition(%inside)
    } do {
      %may = llvm.call @sched_may_block() : () -> i1
      scf.if %may {
        llvm.call @sched_yield() : () -> ()
      } else {
        native.pause
      }
      scf.yield
    }
    return
  }
}
