// Sorting network for at most 16 unsigned 64-bit keys, ascending, in place.
//
//   sort16_u64(ptr a, i64 n)    n <= 16
//
// The 60-comparator, 10-layer network for 16 inputs of M. W. Green
// ("Some improvements in non-adaptive sorting algorithms", 1969; layer list
// as published in B. Dobbelaere's list of smallest and fastest sorting
// networks, SorterHunter), checked by the 0-1 principle (Knuth, TAOCP
// vol. 3, 5.3.4, Theorem Z: all 2^16 0-1 inputs come out sorted).  The
// keys are copied into a 16-slot frame buffer padded with UINT64_MAX (the
// padding sorts last, so the first n outputs are the n keys sorted), held
// in SSA values through the network, every comparator a branchless pair
// (umin, umax) with no data-dependent branch, and the first n written back.
// Used for sort_u64's inputs of at most 16 keys and for pdqsort's ranges of
// at most 16 (guest/lib/sort/pdqsort.mlir), where the fixed 60
// compare-exchanges beat insertion sort's mispredicted branches on random
// data.  Time O(1) (60 compare-exchanges whatever n); space 128 bytes of
// stack.  Not stable (irrelevant for plain keys).
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func @sort16_u64(%a: !llvm.ptr, %n: i64) {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %buf = llvm.alloca %c16 x i64 {alignment = 32 : i64} : (i64) -> !llvm.ptr
    %pad = arith.constant dense<-1> : vector<16xi64>
    llvm.store %pad, %buf {alignment = 32 : i64} : vector<16xi64>, !llvm.ptr
    %bytes = arith.muli %n, %c8 : i64
    %cp = llvm.call @memcpy(%buf, %a, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p0 = llvm.getelementptr %buf[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %v0_0 = llvm.load %p0 : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %buf[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %v1_0 = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %buf[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %v2_0 = llvm.load %p2 : !llvm.ptr -> i64
    %p3 = llvm.getelementptr %buf[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %v3_0 = llvm.load %p3 : !llvm.ptr -> i64
    %p4 = llvm.getelementptr %buf[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %v4_0 = llvm.load %p4 : !llvm.ptr -> i64
    %p5 = llvm.getelementptr %buf[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %v5_0 = llvm.load %p5 : !llvm.ptr -> i64
    %p6 = llvm.getelementptr %buf[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %v6_0 = llvm.load %p6 : !llvm.ptr -> i64
    %p7 = llvm.getelementptr %buf[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %v7_0 = llvm.load %p7 : !llvm.ptr -> i64
    %p8 = llvm.getelementptr %buf[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %v8_0 = llvm.load %p8 : !llvm.ptr -> i64
    %p9 = llvm.getelementptr %buf[9] : (!llvm.ptr) -> !llvm.ptr, i64
    %v9_0 = llvm.load %p9 : !llvm.ptr -> i64
    %p10 = llvm.getelementptr %buf[10] : (!llvm.ptr) -> !llvm.ptr, i64
    %v10_0 = llvm.load %p10 : !llvm.ptr -> i64
    %p11 = llvm.getelementptr %buf[11] : (!llvm.ptr) -> !llvm.ptr, i64
    %v11_0 = llvm.load %p11 : !llvm.ptr -> i64
    %p12 = llvm.getelementptr %buf[12] : (!llvm.ptr) -> !llvm.ptr, i64
    %v12_0 = llvm.load %p12 : !llvm.ptr -> i64
    %p13 = llvm.getelementptr %buf[13] : (!llvm.ptr) -> !llvm.ptr, i64
    %v13_0 = llvm.load %p13 : !llvm.ptr -> i64
    %p14 = llvm.getelementptr %buf[14] : (!llvm.ptr) -> !llvm.ptr, i64
    %v14_0 = llvm.load %p14 : !llvm.ptr -> i64
    %p15 = llvm.getelementptr %buf[15] : (!llvm.ptr) -> !llvm.ptr, i64
    %v15_0 = llvm.load %p15 : !llvm.ptr -> i64
    // layer 1
    %v0_1 = arith.minui %v0_0, %v13_0 : i64
    %v13_1 = arith.maxui %v0_0, %v13_0 : i64
    %v1_1 = arith.minui %v1_0, %v12_0 : i64
    %v12_1 = arith.maxui %v1_0, %v12_0 : i64
    %v2_1 = arith.minui %v2_0, %v15_0 : i64
    %v15_1 = arith.maxui %v2_0, %v15_0 : i64
    %v3_1 = arith.minui %v3_0, %v14_0 : i64
    %v14_1 = arith.maxui %v3_0, %v14_0 : i64
    %v4_1 = arith.minui %v4_0, %v8_0 : i64
    %v8_1 = arith.maxui %v4_0, %v8_0 : i64
    %v5_1 = arith.minui %v5_0, %v6_0 : i64
    %v6_1 = arith.maxui %v5_0, %v6_0 : i64
    %v7_1 = arith.minui %v7_0, %v11_0 : i64
    %v11_1 = arith.maxui %v7_0, %v11_0 : i64
    %v9_1 = arith.minui %v9_0, %v10_0 : i64
    %v10_1 = arith.maxui %v9_0, %v10_0 : i64
    // layer 2
    %v0_2 = arith.minui %v0_1, %v5_1 : i64
    %v5_2 = arith.maxui %v0_1, %v5_1 : i64
    %v1_2 = arith.minui %v1_1, %v7_1 : i64
    %v7_2 = arith.maxui %v1_1, %v7_1 : i64
    %v2_2 = arith.minui %v2_1, %v9_1 : i64
    %v9_2 = arith.maxui %v2_1, %v9_1 : i64
    %v3_2 = arith.minui %v3_1, %v4_1 : i64
    %v4_2 = arith.maxui %v3_1, %v4_1 : i64
    %v6_2 = arith.minui %v6_1, %v13_1 : i64
    %v13_2 = arith.maxui %v6_1, %v13_1 : i64
    %v8_2 = arith.minui %v8_1, %v14_1 : i64
    %v14_2 = arith.maxui %v8_1, %v14_1 : i64
    %v10_2 = arith.minui %v10_1, %v15_1 : i64
    %v15_2 = arith.maxui %v10_1, %v15_1 : i64
    %v11_2 = arith.minui %v11_1, %v12_1 : i64
    %v12_2 = arith.maxui %v11_1, %v12_1 : i64
    // layer 3
    %v0_3 = arith.minui %v0_2, %v1_2 : i64
    %v1_3 = arith.maxui %v0_2, %v1_2 : i64
    %v2_3 = arith.minui %v2_2, %v3_2 : i64
    %v3_3 = arith.maxui %v2_2, %v3_2 : i64
    %v4_3 = arith.minui %v4_2, %v5_2 : i64
    %v5_3 = arith.maxui %v4_2, %v5_2 : i64
    %v6_3 = arith.minui %v6_2, %v8_2 : i64
    %v8_3 = arith.maxui %v6_2, %v8_2 : i64
    %v7_3 = arith.minui %v7_2, %v9_2 : i64
    %v9_3 = arith.maxui %v7_2, %v9_2 : i64
    %v10_3 = arith.minui %v10_2, %v11_2 : i64
    %v11_3 = arith.maxui %v10_2, %v11_2 : i64
    %v12_3 = arith.minui %v12_2, %v13_2 : i64
    %v13_3 = arith.maxui %v12_2, %v13_2 : i64
    %v14_3 = arith.minui %v14_2, %v15_2 : i64
    %v15_3 = arith.maxui %v14_2, %v15_2 : i64
    // layer 4
    %v0_4 = arith.minui %v0_3, %v2_3 : i64
    %v2_4 = arith.maxui %v0_3, %v2_3 : i64
    %v1_4 = arith.minui %v1_3, %v3_3 : i64
    %v3_4 = arith.maxui %v1_3, %v3_3 : i64
    %v4_4 = arith.minui %v4_3, %v10_3 : i64
    %v10_4 = arith.maxui %v4_3, %v10_3 : i64
    %v5_4 = arith.minui %v5_3, %v11_3 : i64
    %v11_4 = arith.maxui %v5_3, %v11_3 : i64
    %v6_4 = arith.minui %v6_3, %v7_3 : i64
    %v7_4 = arith.maxui %v6_3, %v7_3 : i64
    %v8_4 = arith.minui %v8_3, %v9_3 : i64
    %v9_4 = arith.maxui %v8_3, %v9_3 : i64
    %v12_4 = arith.minui %v12_3, %v14_3 : i64
    %v14_4 = arith.maxui %v12_3, %v14_3 : i64
    %v13_4 = arith.minui %v13_3, %v15_3 : i64
    %v15_4 = arith.maxui %v13_3, %v15_3 : i64
    // layer 5
    %v1_5 = arith.minui %v1_4, %v2_4 : i64
    %v2_5 = arith.maxui %v1_4, %v2_4 : i64
    %v3_5 = arith.minui %v3_4, %v12_4 : i64
    %v12_5 = arith.maxui %v3_4, %v12_4 : i64
    %v4_5 = arith.minui %v4_4, %v6_4 : i64
    %v6_5 = arith.maxui %v4_4, %v6_4 : i64
    %v5_5 = arith.minui %v5_4, %v7_4 : i64
    %v7_5 = arith.maxui %v5_4, %v7_4 : i64
    %v8_5 = arith.minui %v8_4, %v10_4 : i64
    %v10_5 = arith.maxui %v8_4, %v10_4 : i64
    %v9_5 = arith.minui %v9_4, %v11_4 : i64
    %v11_5 = arith.maxui %v9_4, %v11_4 : i64
    %v13_5 = arith.minui %v13_4, %v14_4 : i64
    %v14_5 = arith.maxui %v13_4, %v14_4 : i64
    // layer 6
    %v1_6 = arith.minui %v1_5, %v4_5 : i64
    %v4_6 = arith.maxui %v1_5, %v4_5 : i64
    %v2_6 = arith.minui %v2_5, %v6_5 : i64
    %v6_6 = arith.maxui %v2_5, %v6_5 : i64
    %v5_6 = arith.minui %v5_5, %v8_5 : i64
    %v8_6 = arith.maxui %v5_5, %v8_5 : i64
    %v7_6 = arith.minui %v7_5, %v10_5 : i64
    %v10_6 = arith.maxui %v7_5, %v10_5 : i64
    %v9_6 = arith.minui %v9_5, %v13_5 : i64
    %v13_6 = arith.maxui %v9_5, %v13_5 : i64
    %v11_6 = arith.minui %v11_5, %v14_5 : i64
    %v14_6 = arith.maxui %v11_5, %v14_5 : i64
    // layer 7
    %v2_7 = arith.minui %v2_6, %v4_6 : i64
    %v4_7 = arith.maxui %v2_6, %v4_6 : i64
    %v3_6 = arith.minui %v3_5, %v6_6 : i64
    %v6_7 = arith.maxui %v3_5, %v6_6 : i64
    %v9_7 = arith.minui %v9_6, %v12_5 : i64
    %v12_6 = arith.maxui %v9_6, %v12_5 : i64
    %v11_7 = arith.minui %v11_6, %v13_6 : i64
    %v13_7 = arith.maxui %v11_6, %v13_6 : i64
    // layer 8
    %v3_7 = arith.minui %v3_6, %v5_6 : i64
    %v5_7 = arith.maxui %v3_6, %v5_6 : i64
    %v6_8 = arith.minui %v6_7, %v8_6 : i64
    %v8_7 = arith.maxui %v6_7, %v8_6 : i64
    %v7_7 = arith.minui %v7_6, %v9_7 : i64
    %v9_8 = arith.maxui %v7_6, %v9_7 : i64
    %v10_7 = arith.minui %v10_6, %v12_6 : i64
    %v12_7 = arith.maxui %v10_6, %v12_6 : i64
    // layer 9
    %v3_8 = arith.minui %v3_7, %v4_7 : i64
    %v4_8 = arith.maxui %v3_7, %v4_7 : i64
    %v5_8 = arith.minui %v5_7, %v6_8 : i64
    %v6_9 = arith.maxui %v5_7, %v6_8 : i64
    %v7_8 = arith.minui %v7_7, %v8_7 : i64
    %v8_8 = arith.maxui %v7_7, %v8_7 : i64
    %v9_9 = arith.minui %v9_8, %v10_7 : i64
    %v10_8 = arith.maxui %v9_8, %v10_7 : i64
    %v11_8 = arith.minui %v11_7, %v12_7 : i64
    %v12_8 = arith.maxui %v11_7, %v12_7 : i64
    // layer 10
    %v6_10 = arith.minui %v6_9, %v7_8 : i64
    %v7_9 = arith.maxui %v6_9, %v7_8 : i64
    %v8_9 = arith.minui %v8_8, %v9_9 : i64
    %v9_10 = arith.maxui %v8_8, %v9_9 : i64
    llvm.store %v0_4, %p0 : i64, !llvm.ptr
    llvm.store %v1_6, %p1 : i64, !llvm.ptr
    llvm.store %v2_7, %p2 : i64, !llvm.ptr
    llvm.store %v3_8, %p3 : i64, !llvm.ptr
    llvm.store %v4_8, %p4 : i64, !llvm.ptr
    llvm.store %v5_8, %p5 : i64, !llvm.ptr
    llvm.store %v6_10, %p6 : i64, !llvm.ptr
    llvm.store %v7_9, %p7 : i64, !llvm.ptr
    llvm.store %v8_9, %p8 : i64, !llvm.ptr
    llvm.store %v9_10, %p9 : i64, !llvm.ptr
    llvm.store %v10_8, %p10 : i64, !llvm.ptr
    llvm.store %v11_8, %p11 : i64, !llvm.ptr
    llvm.store %v12_8, %p12 : i64, !llvm.ptr
    llvm.store %v13_7, %p13 : i64, !llvm.ptr
    llvm.store %v14_6, %p14 : i64, !llvm.ptr
    llvm.store %v15_4, %p15 : i64, !llvm.ptr
    %back = llvm.call @memcpy(%a, %buf, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }
}
