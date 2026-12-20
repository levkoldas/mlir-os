// Theme (docs/DESIGN.md): the current colour scheme and its colour roles.
//
// Two schemes, dark (the default) and light, each a table of TH_ROLES
// premultiplied sRGB colours indexed by the TH_* roles of
// guest/layout/theme.mlir.  theme_set_scheme switches the table and calls
// every listener (the compositor re-tints its frost, the desktop restyles
// its scenes); a switch costs one re-render of what the listeners redraw,
// never per frame work.
//
//   theme_color(role) -> colour of the current scheme (role < TH_ROLES)
//   theme_color_of(scheme, role) -> colour of that scheme
//   theme_scheme() -> SCHEME_DARK | SCHEME_LIGHT
//   theme_set_scheme(scheme) -> 1 changed | 0 same | -EINVAL: calls the
//       listeners (outside any lock, in registration order) when changed
//   theme_listen(fn, ctx) -> 0 | -ENOSPC (THEME_LISTENERS registered):
//       fn(ctx, scheme) after every change
// O(1) each; theme_set_scheme O(listeners).  Scheme changes come from one
// task at a time (the desktop); readers see the old or the new table.
// Listeners register from any task (the compositor, the desktop and the
// wallpaper do so concurrently at start): under @theme_lock, each slot's
// fn and ctx written before the count that publishes it (a release
// store), which theme_set_scheme reads with acquire, so it calls only
// complete registrations.
module {
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.mlir.global internal constant @theme_dark(dense<[0xFF141416, 0xFF1E1E20, 0xFF2A2A2D, 0xFF3A3A3D, 0x1A1A1A1A, 0xB8161617, 0xFFF5F5F7, 0xFFA1A1A6, 0xFF6E6E73, 0xFF0A84FF, 0x40032140, 0xFF0064E0, 0xFFFF453A, 0xFFFF9F0A, 0xFF32D74B, 0x80000000, 0x99000000, 0x66000000, 0xFF4A4A4D, 0xFF353538, 0xFF1470E2, 0xFF005CCE]> : tensor<22xi64>) {alignment = 64 : i64} : !llvm.array<22 x i64>
  llvm.mlir.global internal constant @theme_light(dense<[0xFFE8E8ED, 0xFFFFFFFF, 0xFFF5F5F7, 0xFFE5E5EA, 0x1A000000, 0xB3ACACAD, 0xFF1D1D1F, 0xFF6E6E73, 0xFFAEAEB2, 0xFF007AFF, 0x40001F40, 0xFF0064E0, 0xFFFF3B30, 0xFFFF9500, 0xFF28CD41, 0x40000000, 0x4D000000, 0x33000000, 0xFFE7E7EC, 0xFFD3D3D7, 0xFF1470E2, 0xFF005CCE]> : tensor<22xi64>) {alignment = 64 : i64} : !llvm.array<22 x i64>
  // {scheme, listener count, fn[8], ctx[8]}; registrations serialised by
  // @theme_lock.
  llvm.mlir.global internal @theme_lock(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @theme_state(dense<[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<18xi64>) {alignment = 64 : i64} : !llvm.array<18 x i64>

  func.func private @table(%scheme: i64) -> !llvm.ptr {
    %dark = llvm.mlir.addressof @theme_dark : !llvm.ptr
    %light = llvm.mlir.addressof @theme_light : !llvm.ptr
    %sd = layout.constant @SCHEME_DARK
    %is = arith.cmpi eq, %scheme, %sd : i64
    %t = arith.select %is, %dark, %light : !llvm.ptr
    return %t : !llvm.ptr
  }

  func.func @theme_scheme() -> i64 {
    %s = llvm.mlir.addressof @theme_state : !llvm.ptr
    %v = llvm.load %s atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @theme_color_of(%scheme: i64, %role: i64) -> i64 {
    %t = func.call @table(%scheme) : (i64) -> !llvm.ptr
    %p = llvm.getelementptr %t[%role] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @theme_color(%role: i64) -> i64 {
    %s = func.call @theme_scheme() : () -> i64
    %v = func.call @theme_color_of(%s, %role) : (i64, i64) -> i64
    return %v : i64
  }

  func.func @theme_listen(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c0 = arith.constant 0 : i64
    %max = layout.constant @THEME_LISTENERS
    %enospc = arith.constant -28 : i64
    %s = llvm.mlir.addressof @theme_state : !llvm.ptr
    %lk = llvm.mlir.addressof @theme_lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %np = llvm.getelementptr %s[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %full = arith.cmpi uge, %n, %max : i64
    %r = scf.if %full -> (i64) {
      scf.yield %enospc : i64
    } else {
      %fi = arith.addi %n, %c2 : i64
      %ci0 = arith.addi %fi, %max : i64
      %fp = llvm.getelementptr %s[%fi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %cp = llvm.getelementptr %s[%ci0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %fv = llvm.ptrtoint %fn : !llvm.ptr to i64
      %cv = llvm.ptrtoint %ctx : !llvm.ptr to i64
      llvm.store %fv, %fp : i64, !llvm.ptr
      llvm.store %cv, %cp : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      llvm.store %n1, %np atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @theme_set_scheme(%scheme: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %max = layout.constant @THEME_LISTENERS
    %sd = layout.constant @SCHEME_DARK
    %sl = layout.constant @SCHEME_LIGHT
    %s = llvm.mlir.addressof @theme_state : !llvm.ptr
    %isd = arith.cmpi eq, %scheme, %sd : i64
    %isl = arith.cmpi eq, %scheme, %sl : i64
    %ok = arith.ori %isd, %isl : i1
    %r = scf.if %ok -> (i64) {
      %old = llvm.load %s atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %same = arith.cmpi eq, %old, %scheme : i64
      %res = scf.if %same -> (i64) {
        scf.yield %c0 : i64
      } else {
        llvm.store %scheme, %s atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %np = llvm.getelementptr %s[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %n = llvm.load %np atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        scf.for %i = %c0 to %n step %c1 : i64 {
          %fi = arith.addi %i, %c2 : i64
          %ci = arith.addi %fi, %max : i64
          %fp = llvm.getelementptr %s[%fi] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %cp = llvm.getelementptr %s[%ci] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %fv = llvm.load %fp : !llvm.ptr -> i64
          %cv = llvm.load %cp : !llvm.ptr -> i64
          %f = llvm.inttoptr %fv : i64 to !llvm.ptr
          %ctx = llvm.inttoptr %cv : i64 to !llvm.ptr
          llvm.call %f(%ctx, %scheme) : !llvm.ptr, (!llvm.ptr, i64) -> ()
        }
        scf.yield %c1 : i64
      }
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
