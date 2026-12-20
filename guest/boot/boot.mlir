// PVH entry of the production image: a 4 GiB 2 MiB-page identity map, long
// mode, then kmain(start_info_paddr) on a 64 KiB boot stack (native lowering).
module {
  llvm.func @kmain(i64)
  native.boot_entry @kmain stack 65536
}
