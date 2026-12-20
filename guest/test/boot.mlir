// PVH entry of the test image: same boot path, entering kmain_test.
module {
  llvm.func @kmain_test(i64)
  native.boot_entry @kmain_test stack 65536
}
