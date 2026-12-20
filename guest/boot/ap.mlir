// AP startup trampoline, copied to AP_TRAMPOLINE (guest/layout/boot.mlir,
// 0x7000, SIPI vector 0x07) by cpu_init.
module {
  llvm.func @ap_entry()
  native.ap_trampoline @ap_entry at 28672
}
