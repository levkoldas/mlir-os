// System clipboard: the one text selection of the desktop, set by the
// client that copies and read by any client that pastes.
//
// Model: Wayland's selection (wl_data_device.set_selection with a
// wl_data_source; https://wayland.freedesktop.org/docs/html/apa.html
// #protocol-spec-wl_data_device): there is a single selection with a
// single owner, the client that set it last; a new set replaces the old
// one (its source is cancelled), and a set of nothing clears it.  Wayland
// transfers lazily: the owner keeps the data and writes it into a pipe
// for each paste, so the data dies with the owner unless a clipboard
// manager copies it.  Here every client lives in one address space, so
// the transfer happens once, at the set: the text is copied into an
// immutable buffer the clipboard owns, which outlives the window that
// copied it (as a clipboard manager or the macOS pasteboard keep it) and
// costs a paste no round trip through the owner's task.  Text only
// (Wayland's "text/plain;charset=utf-8" offer).
//
// A selection is an immutable reference-counted buffer (@clip_buf, its
// bytes after the header): clip_set builds the new buffer outside the
// lock and swaps the pointer under it; clip_get takes a reference under
// the lock and copies outside it, so the lock is held O(1) whatever the
// size and a reader never sees a buffer freed under it.
//
// API (errors negative errno):
//   clip_set(text, len) -> 0 | -EINVAL (len < 0) | -E2BIG (len >
//       CLIP_MAX) | -ENOMEM: the selection becomes a copy of text[0, len)
//       (len 0: no selection).  O(len)
//   clip_get(buf, cap) -> len | -ENODATA (no selection) | -EMSGSIZE (cap
//       below its length; nothing copied): the selection's bytes.  O(len)
//   clip_len() -> the selection's length (0: none).  O(1)
// Any task.  State: @clipboard (guest/layout/clipboard.mlir), one static
// instance.
module {
  llvm.mlir.global internal @clip(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)

  // The current buffer with a reference taken (null: none).
  func.func private @take() -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %cb = llvm.mlir.addressof @clip : !llvm.ptr
    %lk = layout.addr %cb, @clipboard::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %b = layout.load %cb, @clipboard::@buf : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %b, %z : !llvm.ptr
    scf.if %has {
      %rp = layout.addr %b, @clip_buf::@refs : !llvm.ptr
      %o = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %b : !llvm.ptr
  }

  func.func private @drop(%b: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %b, %z : !llvm.ptr
    scf.if %has {
      %rp = layout.addr %b, @clip_buf::@refs : !llvm.ptr
      %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
      %last = arith.cmpi eq, %o, %c1 : i64
      scf.if %last {
        llvm.call @free(%b) : (!llvm.ptr) -> ()
      }
    }
    return
  }

  func.func @clip_set(%text: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %e2big = arith.constant -7 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @CLIP_MAX
    %neg = arith.cmpi slt, %len, %c0 : i64
    cf.cond_br %neg, ^out(%einval : i64), ^size
  ^size:
    %big = arith.cmpi sgt, %len, %max : i64
    cf.cond_br %big, ^out(%e2big : i64), ^make
  ^make:
    %empty = arith.cmpi eq, %len, %c0 : i64
    %nb = scf.if %empty -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %hs = layout.size @clip_buf
      %sz = arith.addi %hs, %len : i64
      %b = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %b, %z : !llvm.ptr
      scf.if %ok {
        layout.store %c1, %b, @clip_buf::@refs : i64, !llvm.ptr
        layout.store %len, %b, @clip_buf::@len : i64, !llvm.ptr
        %d = llvm.getelementptr %b[%hs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %y = llvm.call @memcpy(%d, %text, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      scf.yield %b : !llvm.ptr
    }
    %failed = llvm.icmp "eq" %nb, %z : !llvm.ptr
    %t = arith.constant true
    %nempty = arith.xori %empty, %t : i1
    %nomem = arith.andi %failed, %nempty : i1
    cf.cond_br %nomem, ^out(%enomem : i64), ^swap
  ^swap:
    %cb = llvm.mlir.addressof @clip : !llvm.ptr
    %lk = layout.addr %cb, @clipboard::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %old = layout.load %cb, @clipboard::@buf : !llvm.ptr -> !llvm.ptr
    layout.store %nb, %cb, @clipboard::@buf : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    func.call @drop(%old) : (!llvm.ptr) -> ()
    cf.br ^out(%c0 : i64)
  ^out(%r: i64):
    return %r : i64
  }

  func.func @clip_get(%buf: !llvm.ptr, %cap: i64) -> i64 {
    %enodata = arith.constant -61 : i64
    %emsgsize = arith.constant -90 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %b = func.call @take() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %b, %z : !llvm.ptr
    cf.cond_br %none, ^out(%enodata : i64), ^len
  ^len:
    %n = layout.load %b, @clip_buf::@len : !llvm.ptr -> i64
    %fits = arith.cmpi sle, %n, %cap : i64
    %r = scf.if %fits -> (i64) {
      %hs = layout.size @clip_buf
      %s = llvm.getelementptr %b[%hs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %y = llvm.call @memcpy(%buf, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %n : i64
    } else {
      scf.yield %emsgsize : i64
    }
    func.call @drop(%b) : (!llvm.ptr) -> ()
    cf.br ^out(%r : i64)
  ^out(%res: i64):
    return %res : i64
  }

  func.func @clip_len() -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %b = func.call @take() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %b, %z : !llvm.ptr
    %n = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %l = layout.load %b, @clip_buf::@len : !llvm.ptr -> i64
      func.call @drop(%b) : (!llvm.ptr) -> ()
      scf.yield %l : i64
    }
    return %n : i64
  }
}
