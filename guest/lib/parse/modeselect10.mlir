// Build a SCSI MODE SELECT(10) command descriptor block (opcode 0x55;
// T10 SPC-4 sec. 6.12).
//
// CDB (10 bytes):
//   [0] 0x55   [1] PF << 4 | SP   [2..6] 0 (reserved)
//   [7..8] parameter list length, big-endian   [9] CONTROL
//
// API:
//   mode_select10_cdb(cdb, param_len, pf, sp, control) -> i64
//       fills cdb[0..9]; 0, or -1 (cdb untouched) if param_len > 65535,
//       pf > 1, sp > 1 or control > 255
//
// Complexity: O(1).
module {
  llvm.func @mode_select10_cdb(%arg0: !llvm.ptr, %arg1: i64, %arg2: i64, %arg3: i64, %arg4: i64) -> i64 {
    %0 = llvm.mlir.constant(65535 : i64) : i64
    %1 = llvm.mlir.constant(1 : i64) : i64
    %2 = llvm.mlir.constant(255 : i64) : i64
    %3 = llvm.mlir.constant(-1 : i64) : i64
    %4 = llvm.mlir.constant(0 : i64) : i64
    %5 = llvm.mlir.constant(85 : i8) : i8
    %6 = llvm.mlir.constant(4 : i64) : i64
    %7 = llvm.mlir.constant(2 : i64) : i64
    %8 = llvm.mlir.constant(3 : i64) : i64
    %9 = llvm.mlir.constant(5 : i64) : i64
    %10 = llvm.mlir.constant(6 : i64) : i64
    %11 = llvm.mlir.constant(0 : i8) : i8
    %12 = llvm.mlir.constant(8 : i64) : i64
    %13 = llvm.mlir.constant(7 : i64) : i64
    %14 = llvm.mlir.constant(9 : i64) : i64
    %15 = llvm.icmp "ule" %arg1, %0 : i64
    %16 = llvm.icmp "ule" %arg2, %1 : i64
    %17 = llvm.icmp "ule" %arg3, %1 : i64
    %18 = llvm.icmp "ule" %arg4, %2 : i64
    %19 = llvm.and %15, %16 : i1
    %20 = llvm.and %19, %17 : i1
    %21 = llvm.and %20, %18 : i1
    llvm.cond_br %21, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %22 = llvm.getelementptr %arg0[%4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %5, %22 {alignment = 1 : i64} : i8, !llvm.ptr
    %23 = llvm.shl %arg2, %6 : i64
    %24 = llvm.or %23, %arg3 : i64
    %25 = llvm.trunc %24 : i64 to i8
    %26 = llvm.getelementptr %arg0[%1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %25, %26 {alignment = 1 : i64} : i8, !llvm.ptr
    %27 = llvm.getelementptr %arg0[%7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %28 = llvm.getelementptr %arg0[%8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %29 = llvm.getelementptr %arg0[%6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %30 = llvm.getelementptr %arg0[%9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %31 = llvm.getelementptr %arg0[%10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %11, %27 {alignment = 1 : i64} : i8, !llvm.ptr
    llvm.store %11, %28 {alignment = 1 : i64} : i8, !llvm.ptr
    llvm.store %11, %29 {alignment = 1 : i64} : i8, !llvm.ptr
    llvm.store %11, %30 {alignment = 1 : i64} : i8, !llvm.ptr
    llvm.store %11, %31 {alignment = 1 : i64} : i8, !llvm.ptr
    %32 = llvm.lshr %arg1, %12 : i64
    %33 = llvm.trunc %32 : i64 to i8
    %34 = llvm.getelementptr %arg0[%13] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %33, %34 {alignment = 1 : i64} : i8, !llvm.ptr
    %35 = llvm.and %arg1, %2 : i64
    %36 = llvm.trunc %35 : i64 to i8
    %37 = llvm.getelementptr %arg0[%12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %36, %37 {alignment = 1 : i64} : i8, !llvm.ptr
    %38 = llvm.trunc %arg4 : i64 to i8
    %39 = llvm.getelementptr %arg0[%14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %38, %39 {alignment = 1 : i64} : i8, !llvm.ptr
    llvm.return %4 : i64
  ^bb2:  // pred: ^bb0
    llvm.return %3 : i64
  }
}
