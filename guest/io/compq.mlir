// Completion record queue for virtqueue callbacks.  A queue callback may
// run in interrupt context, where it must not block or process protocol
// data; it records {token, len, aux} here and the driver's polling consumer
// (after vq_reap) pops the records in order.
//
// Any number of producers (callbacks of several virtqueues, each running on
// whichever CPU reaps it), exactly one consumer at a time.  Producers never
// wait: the caller guarantees that at most `cap` records are outstanding
// (pushed and not yet popped) - drivers bound this by the number of buffers
// they keep posted.  Tokens must be non-zero (a zero token marks an empty
// slot).
//
//   compq_new(cap) -> q | null     cap must be a power of two
//   compq_push(q, token, len, aux)  interrupt-safe
//   compq_pop(q, out) -> i1         out = {token, len, aux} (3 x i64)
//
// Layout: `layout.struct @compq` header followed by @compq_rec slots
// (guest/layout/compq.mlir).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr

  func.func private @slot(%q: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %hdr = layout.size @compq
    %rsz = layout.size @compq_rec
    %mask = layout.load %q, @compq::@mask : !llvm.ptr -> i64
    %k = arith.andi %i, %mask : i64
    %o0 = arith.muli %k, %rsz : i64
    %o = arith.addi %o0, %hdr : i64
    %p = llvm.getelementptr %q[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @compq_new(%cap: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %hdr = layout.size @compq
    %rsz = layout.size @compq_rec
    %slots = arith.muli %cap, %rsz : i64
    %size = arith.addi %slots, %hdr : i64
    %q = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %q, %null : !llvm.ptr
    scf.if %ok {
      %mask = arith.subi %cap, %c1 : i64
      layout.store %mask, %q, @compq::@mask : i64, !llvm.ptr
    }
    return %q : !llvm.ptr
  }

  func.func @compq_push(%q: !llvm.ptr, %token: i64, %len: i64, %aux: i64) {
    %c1 = arith.constant 1 : i64
    %hp = layout.addr %q, @compq::@head : !llvm.ptr
    %i = llvm.atomicrmw add %hp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %s = func.call @slot(%q, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %len, %s, @compq_rec::@len : i64, !llvm.ptr
    layout.store %aux, %s, @compq_rec::@aux : i64, !llvm.ptr
    layout.store %token, %s, @compq_rec::@token atomic release : i64, !llvm.ptr
    return
  }

  func.func @compq_pop(%q: !llvm.ptr, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = layout.load %q, @compq::@tail : !llvm.ptr -> i64
    %s = func.call @slot(%q, %t) : (!llvm.ptr, i64) -> !llvm.ptr
    %tok = layout.load %s, @compq_rec::@token atomic acquire : !llvm.ptr -> i64
    %got = arith.cmpi ne, %tok, %c0 : i64
    scf.if %got {
      %len = layout.load %s, @compq_rec::@len : !llvm.ptr -> i64
      %aux = layout.load %s, @compq_rec::@aux : !llvm.ptr -> i64
      layout.store %c0, %s, @compq_rec::@token atomic release : i64, !llvm.ptr
      %t1 = arith.addi %t, %c1 : i64
      layout.store %t1, %q, @compq::@tail : i64, !llvm.ptr
      layout.store %tok, %out, @compq_rec::@token : i64, !llvm.ptr
      layout.store %len, %out, @compq_rec::@len : i64, !llvm.ptr
      layout.store %aux, %out, @compq_rec::@aux : i64, !llvm.ptr
    }
    return %got : i1
  }
}
