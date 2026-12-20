// QUIC variable-length integer tests (net/quic/varint.mlir, RFC 9000 §16).
//
// test_varint_rfc9000_a1  RFC 9000 Appendix A.1 sample values decoded and
//   re-encoded byte-exact (8/4/2/1-byte forms, non-minimal 0x4025 accepted),
//   the 63/64/100000/2^40 boundary encodings, quic_varint_len boundaries,
//   truncated input rejected, fixed-width quic_varint_put_n forms and their
//   range checks.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @quic_varint_len(i64) -> i64
  func.func private @quic_varint_put(!llvm.ptr, i64) -> i64
  func.func private @quic_varint_put_n(!llvm.ptr, i64, i64) -> i64
  func.func private @quic_varint_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @va8("\C2\19\7C\5E\FF\14\E8\8C") {addr_space = 0 : i32}  // 8 B
  llvm.mlir.global internal constant @va4("\9D\7F\3E\7D") {addr_space = 0 : i32}  // 4 B
  llvm.mlir.global internal constant @va2("\7B\BD") {addr_space = 0 : i32}  // 2 B
  llvm.mlir.global internal constant @va1("\25") {addr_space = 0 : i32}  // 1 B
  llvm.mlir.global internal constant @va2n("\40\25") {addr_space = 0 : i32}  // 2 B
  llvm.mlir.global internal constant @vb63("\3F") {addr_space = 0 : i32}  // 1 B
  llvm.mlir.global internal constant @vb64("\40\40") {addr_space = 0 : i32}  // 2 B
  llvm.mlir.global internal constant @vb100k("\80\01\86\A0") {addr_space = 0 : i32}  // 4 B
  llvm.mlir.global internal constant @vb2p40("\C0\00\01\00\00\00\00\00") {addr_space = 0 : i32}  // 8 B
  llvm.mlir.global internal constant @vn4("\80\00\00\25") {addr_space = 0 : i32}  // 4 B
  llvm.mlir.global internal constant @vn8("\C0\00\00\00\00\00\00\25") {addr_space = 0 : i32}  // 8 B

  // First failing check wins: prev if nonzero, else 0 when ok, else code.


  func.func @test_varint_rfc9000_a1() -> i64 {
    %k0 = arith.constant 1 : i64
    %k1 = arith.constant 8 : i64
    %k2 = arith.constant 151288809941952652 : i64
    %k3 = arith.constant 2 : i64
    %k4 = arith.constant 3 : i64
    %k5 = arith.constant 4 : i64
    %k6 = arith.constant 7 : i64
    %k7 = arith.constant -1 : i64
    %k8 = arith.constant 5 : i64
    %k9 = arith.constant 6 : i64
    %k10 = arith.constant 494878333 : i64
    %k11 = arith.constant 9 : i64
    %k12 = arith.constant 10 : i64
    %k13 = arith.constant 11 : i64
    %k14 = arith.constant 15293 : i64
    %k15 = arith.constant 12 : i64
    %k16 = arith.constant 13 : i64
    %k17 = arith.constant 14 : i64
    %k18 = arith.constant 15 : i64
    %k19 = arith.constant 16 : i64
    %k20 = arith.constant 37 : i64
    %k21 = arith.constant 17 : i64
    %k22 = arith.constant 18 : i64
    %k23 = arith.constant 19 : i64
    %k24 = arith.constant 0 : i64
    %k25 = arith.constant 20 : i64
    %k26 = arith.constant 21 : i64
    %k27 = arith.constant 22 : i64
    %k28 = arith.constant 23 : i64
    %k29 = arith.constant 24 : i64
    %k30 = arith.constant 25 : i64
    %k31 = arith.constant 26 : i64
    %k32 = arith.constant 63 : i64
    %k33 = arith.constant 27 : i64
    %k34 = arith.constant 28 : i64
    %k35 = arith.constant 29 : i64
    %k36 = arith.constant 30 : i64
    %k37 = arith.constant 31 : i64
    %k38 = arith.constant 64 : i64
    %k39 = arith.constant 32 : i64
    %k40 = arith.constant 33 : i64
    %k41 = arith.constant 34 : i64
    %k42 = arith.constant 35 : i64
    %k43 = arith.constant 36 : i64
    %k44 = arith.constant 100000 : i64
    %k45 = arith.constant 38 : i64
    %k46 = arith.constant 39 : i64
    %k47 = arith.constant 40 : i64
    %k48 = arith.constant 41 : i64
    %k49 = arith.constant 1099511627776 : i64
    %k50 = arith.constant 42 : i64
    %k51 = arith.constant 43 : i64
    %k52 = arith.constant 44 : i64
    %k53 = arith.constant 45 : i64
    %k54 = arith.constant 46 : i64
    %k55 = arith.constant 47 : i64
    %k56 = arith.constant 48 : i64
    %k57 = arith.constant 49 : i64
    %k58 = arith.constant 50 : i64
    %k59 = arith.constant 51 : i64
    %k60 = arith.constant 52 : i64
    %k61 = arith.constant 53 : i64
    %k62 = arith.constant 54 : i64
    %k63 = arith.constant 55 : i64
    %k64 = arith.constant 56 : i64
    %k65 = arith.constant 57 : i64
    %k66 = arith.constant 58 : i64
    %k67 = arith.constant 16383 : i64
    %k68 = arith.constant 59 : i64
    %k69 = arith.constant 16384 : i64
    %k70 = arith.constant 60 : i64
    %k71 = arith.constant 1073741823 : i64
    %k72 = arith.constant 61 : i64
    %k73 = arith.constant 1073741824 : i64
    %k74 = arith.constant 62 : i64
    %k75 = arith.constant 4611686018427387903 : i64
    %k76 = arith.constant 4611686018427387904 : i64
    %k77 = arith.constant 65 : i64
    %k78 = arith.constant 66 : i64
    %k79 = arith.constant 67 : i64
    %k80 = arith.constant 68 : i64
    %k81 = arith.constant 69 : i64
    %k82 = arith.constant 70 : i64
    %k83 = arith.constant 71 : i64
    %k84 = arith.constant 72 : i64
    %k85 = arith.constant 73 : i64
    %k86 = arith.constant 74 : i64
    %k87 = arith.constant 75 : i64
    %k88 = arith.constant 76 : i64
    %k89 = arith.constant 77 : i64
    %k90 = arith.constant 78 : i64
    %k91 = arith.constant 79 : i64
    %k92 = arith.constant 80 : i64
    %k93 = arith.constant 81 : i64
    %k94 = arith.constant 82 : i64
    %k95 = arith.constant 83 : i64
    %k96 = arith.constant 84 : i64
    %k97 = arith.constant 85 : i64
    %k98 = arith.constant 86 : i64
    %f0 = arith.constant 0 : i64
    %v1 = llvm.alloca %k0 x !llvm.array<16 x i8> {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %v2 = llvm.alloca %k0 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %v3 = llvm.mlir.addressof @va8 : !llvm.ptr
    %v4 = func.call @quic_varint_get(%v3, %k1, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v5 = arith.cmpi eq, %v4, %k1 : i64
    %v6 = func.call @t_expect(%f0, %v5, %k0) : (i64, i1, i64) -> i64
    %v7 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v8 = arith.cmpi eq, %v7, %k2 : i64
    %v9 = func.call @t_expect(%v6, %v8, %k3) : (i64, i1, i64) -> i64
    %v10 = func.call @quic_varint_put(%v1, %k2) : (!llvm.ptr, i64) -> i64
    %v11 = arith.cmpi eq, %v10, %k1 : i64
    %v12 = func.call @t_expect(%v9, %v11, %k4) : (i64, i1, i64) -> i64
    %v13 = func.call @t_memeq(%v1, %v3, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v14 = func.call @t_expect(%v12, %v13, %k5) : (i64, i1, i64) -> i64
    %v15 = func.call @quic_varint_get(%v3, %k6, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v16 = arith.cmpi eq, %v15, %k7 : i64
    %v17 = func.call @t_expect(%v14, %v16, %k8) : (i64, i1, i64) -> i64
    %v18 = llvm.mlir.addressof @va4 : !llvm.ptr
    %v19 = func.call @quic_varint_get(%v18, %k5, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v20 = arith.cmpi eq, %v19, %k5 : i64
    %v21 = func.call @t_expect(%v17, %v20, %k9) : (i64, i1, i64) -> i64
    %v22 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v23 = arith.cmpi eq, %v22, %k10 : i64
    %v24 = func.call @t_expect(%v21, %v23, %k6) : (i64, i1, i64) -> i64
    %v25 = func.call @quic_varint_put(%v1, %k10) : (!llvm.ptr, i64) -> i64
    %v26 = arith.cmpi eq, %v25, %k5 : i64
    %v27 = func.call @t_expect(%v24, %v26, %k1) : (i64, i1, i64) -> i64
    %v28 = func.call @t_memeq(%v1, %v18, %k5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v29 = func.call @t_expect(%v27, %v28, %k11) : (i64, i1, i64) -> i64
    %v30 = func.call @quic_varint_get(%v18, %k4, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v31 = arith.cmpi eq, %v30, %k7 : i64
    %v32 = func.call @t_expect(%v29, %v31, %k12) : (i64, i1, i64) -> i64
    %v33 = llvm.mlir.addressof @va2 : !llvm.ptr
    %v34 = func.call @quic_varint_get(%v33, %k3, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v35 = arith.cmpi eq, %v34, %k3 : i64
    %v36 = func.call @t_expect(%v32, %v35, %k13) : (i64, i1, i64) -> i64
    %v37 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v38 = arith.cmpi eq, %v37, %k14 : i64
    %v39 = func.call @t_expect(%v36, %v38, %k15) : (i64, i1, i64) -> i64
    %v40 = func.call @quic_varint_put(%v1, %k14) : (!llvm.ptr, i64) -> i64
    %v41 = arith.cmpi eq, %v40, %k3 : i64
    %v42 = func.call @t_expect(%v39, %v41, %k16) : (i64, i1, i64) -> i64
    %v43 = func.call @t_memeq(%v1, %v33, %k3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v44 = func.call @t_expect(%v42, %v43, %k17) : (i64, i1, i64) -> i64
    %v45 = func.call @quic_varint_get(%v33, %k0, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v46 = arith.cmpi eq, %v45, %k7 : i64
    %v47 = func.call @t_expect(%v44, %v46, %k18) : (i64, i1, i64) -> i64
    %v48 = llvm.mlir.addressof @va1 : !llvm.ptr
    %v49 = func.call @quic_varint_get(%v48, %k0, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v50 = arith.cmpi eq, %v49, %k0 : i64
    %v51 = func.call @t_expect(%v47, %v50, %k19) : (i64, i1, i64) -> i64
    %v52 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v53 = arith.cmpi eq, %v52, %k20 : i64
    %v54 = func.call @t_expect(%v51, %v53, %k21) : (i64, i1, i64) -> i64
    %v55 = func.call @quic_varint_put(%v1, %k20) : (!llvm.ptr, i64) -> i64
    %v56 = arith.cmpi eq, %v55, %k0 : i64
    %v57 = func.call @t_expect(%v54, %v56, %k22) : (i64, i1, i64) -> i64
    %v58 = func.call @t_memeq(%v1, %v48, %k0) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v59 = func.call @t_expect(%v57, %v58, %k23) : (i64, i1, i64) -> i64
    %v60 = func.call @quic_varint_get(%v48, %k24, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v61 = arith.cmpi eq, %v60, %k7 : i64
    %v62 = func.call @t_expect(%v59, %v61, %k25) : (i64, i1, i64) -> i64
    %v63 = llvm.mlir.addressof @va2n : !llvm.ptr
    %v64 = func.call @quic_varint_get(%v63, %k3, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v65 = arith.cmpi eq, %v64, %k3 : i64
    %v66 = func.call @t_expect(%v62, %v65, %k26) : (i64, i1, i64) -> i64
    %v67 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v68 = arith.cmpi eq, %v67, %k20 : i64
    %v69 = func.call @t_expect(%v66, %v68, %k27) : (i64, i1, i64) -> i64
    %v70 = func.call @quic_varint_put_n(%v1, %k20, %k3) : (!llvm.ptr, i64, i64) -> i64
    %v71 = arith.cmpi eq, %v70, %k3 : i64
    %v72 = func.call @t_expect(%v69, %v71, %k28) : (i64, i1, i64) -> i64
    %v73 = func.call @t_memeq(%v1, %v63, %k3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v74 = func.call @t_expect(%v72, %v73, %k29) : (i64, i1, i64) -> i64
    %v75 = func.call @quic_varint_get(%v63, %k0, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v76 = arith.cmpi eq, %v75, %k7 : i64
    %v77 = func.call @t_expect(%v74, %v76, %k30) : (i64, i1, i64) -> i64
    %v78 = llvm.mlir.addressof @vb63 : !llvm.ptr
    %v79 = func.call @quic_varint_get(%v78, %k0, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v80 = arith.cmpi eq, %v79, %k0 : i64
    %v81 = func.call @t_expect(%v77, %v80, %k31) : (i64, i1, i64) -> i64
    %v82 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v83 = arith.cmpi eq, %v82, %k32 : i64
    %v84 = func.call @t_expect(%v81, %v83, %k33) : (i64, i1, i64) -> i64
    %v85 = func.call @quic_varint_put(%v1, %k32) : (!llvm.ptr, i64) -> i64
    %v86 = arith.cmpi eq, %v85, %k0 : i64
    %v87 = func.call @t_expect(%v84, %v86, %k34) : (i64, i1, i64) -> i64
    %v88 = func.call @t_memeq(%v1, %v78, %k0) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v89 = func.call @t_expect(%v87, %v88, %k35) : (i64, i1, i64) -> i64
    %v90 = func.call @quic_varint_get(%v78, %k24, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v91 = arith.cmpi eq, %v90, %k7 : i64
    %v92 = func.call @t_expect(%v89, %v91, %k36) : (i64, i1, i64) -> i64
    %v93 = llvm.mlir.addressof @vb64 : !llvm.ptr
    %v94 = func.call @quic_varint_get(%v93, %k3, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v95 = arith.cmpi eq, %v94, %k3 : i64
    %v96 = func.call @t_expect(%v92, %v95, %k37) : (i64, i1, i64) -> i64
    %v97 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v98 = arith.cmpi eq, %v97, %k38 : i64
    %v99 = func.call @t_expect(%v96, %v98, %k39) : (i64, i1, i64) -> i64
    %v100 = func.call @quic_varint_put(%v1, %k38) : (!llvm.ptr, i64) -> i64
    %v101 = arith.cmpi eq, %v100, %k3 : i64
    %v102 = func.call @t_expect(%v99, %v101, %k40) : (i64, i1, i64) -> i64
    %v103 = func.call @t_memeq(%v1, %v93, %k3) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v104 = func.call @t_expect(%v102, %v103, %k41) : (i64, i1, i64) -> i64
    %v105 = func.call @quic_varint_get(%v93, %k0, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v106 = arith.cmpi eq, %v105, %k7 : i64
    %v107 = func.call @t_expect(%v104, %v106, %k42) : (i64, i1, i64) -> i64
    %v108 = llvm.mlir.addressof @vb100k : !llvm.ptr
    %v109 = func.call @quic_varint_get(%v108, %k5, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v110 = arith.cmpi eq, %v109, %k5 : i64
    %v111 = func.call @t_expect(%v107, %v110, %k43) : (i64, i1, i64) -> i64
    %v112 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v113 = arith.cmpi eq, %v112, %k44 : i64
    %v114 = func.call @t_expect(%v111, %v113, %k20) : (i64, i1, i64) -> i64
    %v115 = func.call @quic_varint_put(%v1, %k44) : (!llvm.ptr, i64) -> i64
    %v116 = arith.cmpi eq, %v115, %k5 : i64
    %v117 = func.call @t_expect(%v114, %v116, %k45) : (i64, i1, i64) -> i64
    %v118 = func.call @t_memeq(%v1, %v108, %k5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v119 = func.call @t_expect(%v117, %v118, %k46) : (i64, i1, i64) -> i64
    %v120 = func.call @quic_varint_get(%v108, %k4, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v121 = arith.cmpi eq, %v120, %k7 : i64
    %v122 = func.call @t_expect(%v119, %v121, %k47) : (i64, i1, i64) -> i64
    %v123 = llvm.mlir.addressof @vb2p40 : !llvm.ptr
    %v124 = func.call @quic_varint_get(%v123, %k1, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v125 = arith.cmpi eq, %v124, %k1 : i64
    %v126 = func.call @t_expect(%v122, %v125, %k48) : (i64, i1, i64) -> i64
    %v127 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v128 = arith.cmpi eq, %v127, %k49 : i64
    %v129 = func.call @t_expect(%v126, %v128, %k50) : (i64, i1, i64) -> i64
    %v130 = func.call @quic_varint_put(%v1, %k49) : (!llvm.ptr, i64) -> i64
    %v131 = arith.cmpi eq, %v130, %k1 : i64
    %v132 = func.call @t_expect(%v129, %v131, %k51) : (i64, i1, i64) -> i64
    %v133 = func.call @t_memeq(%v1, %v123, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v134 = func.call @t_expect(%v132, %v133, %k52) : (i64, i1, i64) -> i64
    %v135 = func.call @quic_varint_get(%v123, %k6, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v136 = arith.cmpi eq, %v135, %k7 : i64
    %v137 = func.call @t_expect(%v134, %v136, %k53) : (i64, i1, i64) -> i64
    %v138 = llvm.mlir.addressof @vn4 : !llvm.ptr
    %v139 = func.call @quic_varint_get(%v138, %k5, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v140 = arith.cmpi eq, %v139, %k5 : i64
    %v141 = func.call @t_expect(%v137, %v140, %k54) : (i64, i1, i64) -> i64
    %v142 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v143 = arith.cmpi eq, %v142, %k20 : i64
    %v144 = func.call @t_expect(%v141, %v143, %k55) : (i64, i1, i64) -> i64
    %v145 = func.call @quic_varint_put_n(%v1, %k20, %k5) : (!llvm.ptr, i64, i64) -> i64
    %v146 = arith.cmpi eq, %v145, %k5 : i64
    %v147 = func.call @t_expect(%v144, %v146, %k56) : (i64, i1, i64) -> i64
    %v148 = func.call @t_memeq(%v1, %v138, %k5) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v149 = func.call @t_expect(%v147, %v148, %k57) : (i64, i1, i64) -> i64
    %v150 = func.call @quic_varint_get(%v138, %k4, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v151 = arith.cmpi eq, %v150, %k7 : i64
    %v152 = func.call @t_expect(%v149, %v151, %k58) : (i64, i1, i64) -> i64
    %v153 = llvm.mlir.addressof @vn8 : !llvm.ptr
    %v154 = func.call @quic_varint_get(%v153, %k1, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v155 = arith.cmpi eq, %v154, %k1 : i64
    %v156 = func.call @t_expect(%v152, %v155, %k59) : (i64, i1, i64) -> i64
    %v157 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v158 = arith.cmpi eq, %v157, %k20 : i64
    %v159 = func.call @t_expect(%v156, %v158, %k60) : (i64, i1, i64) -> i64
    %v160 = func.call @quic_varint_put_n(%v1, %k20, %k1) : (!llvm.ptr, i64, i64) -> i64
    %v161 = arith.cmpi eq, %v160, %k1 : i64
    %v162 = func.call @t_expect(%v159, %v161, %k61) : (i64, i1, i64) -> i64
    %v163 = func.call @t_memeq(%v1, %v153, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %v164 = func.call @t_expect(%v162, %v163, %k62) : (i64, i1, i64) -> i64
    %v165 = func.call @quic_varint_get(%v153, %k6, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v166 = arith.cmpi eq, %v165, %k7 : i64
    %v167 = func.call @t_expect(%v164, %v166, %k63) : (i64, i1, i64) -> i64
    %v168 = func.call @quic_varint_len(%k24) : (i64) -> i64
    %v169 = arith.cmpi eq, %v168, %k0 : i64
    %v170 = func.call @t_expect(%v167, %v169, %k64) : (i64, i1, i64) -> i64
    %v171 = func.call @quic_varint_len(%k32) : (i64) -> i64
    %v172 = arith.cmpi eq, %v171, %k0 : i64
    %v173 = func.call @t_expect(%v170, %v172, %k65) : (i64, i1, i64) -> i64
    %v174 = func.call @quic_varint_len(%k38) : (i64) -> i64
    %v175 = arith.cmpi eq, %v174, %k3 : i64
    %v176 = func.call @t_expect(%v173, %v175, %k66) : (i64, i1, i64) -> i64
    %v177 = func.call @quic_varint_len(%k67) : (i64) -> i64
    %v178 = arith.cmpi eq, %v177, %k3 : i64
    %v179 = func.call @t_expect(%v176, %v178, %k68) : (i64, i1, i64) -> i64
    %v180 = func.call @quic_varint_len(%k69) : (i64) -> i64
    %v181 = arith.cmpi eq, %v180, %k5 : i64
    %v182 = func.call @t_expect(%v179, %v181, %k70) : (i64, i1, i64) -> i64
    %v183 = func.call @quic_varint_len(%k71) : (i64) -> i64
    %v184 = arith.cmpi eq, %v183, %k5 : i64
    %v185 = func.call @t_expect(%v182, %v184, %k72) : (i64, i1, i64) -> i64
    %v186 = func.call @quic_varint_len(%k73) : (i64) -> i64
    %v187 = arith.cmpi eq, %v186, %k1 : i64
    %v188 = func.call @t_expect(%v185, %v187, %k74) : (i64, i1, i64) -> i64
    %v189 = func.call @quic_varint_len(%k75) : (i64) -> i64
    %v190 = arith.cmpi eq, %v189, %k1 : i64
    %v191 = func.call @t_expect(%v188, %v190, %k32) : (i64, i1, i64) -> i64
    %v192 = func.call @quic_varint_len(%k76) : (i64) -> i64
    %v193 = arith.cmpi eq, %v192, %k24 : i64
    %v194 = func.call @t_expect(%v191, %v193, %k38) : (i64, i1, i64) -> i64
    %v195 = func.call @quic_varint_len(%k7) : (i64) -> i64
    %v196 = arith.cmpi eq, %v195, %k24 : i64
    %v197 = func.call @t_expect(%v194, %v196, %k77) : (i64, i1, i64) -> i64
    %v198 = func.call @quic_varint_put(%v1, %k76) : (!llvm.ptr, i64) -> i64
    %v199 = arith.cmpi eq, %v198, %k7 : i64
    %v200 = func.call @t_expect(%v197, %v199, %k78) : (i64, i1, i64) -> i64
    %v201 = func.call @quic_varint_put(%v1, %k7) : (!llvm.ptr, i64) -> i64
    %v202 = arith.cmpi eq, %v201, %k7 : i64
    %v203 = func.call @t_expect(%v200, %v202, %k79) : (i64, i1, i64) -> i64
    %v204 = func.call @quic_varint_put_n(%v1, %k38, %k0) : (!llvm.ptr, i64, i64) -> i64
    %v205 = arith.cmpi eq, %v204, %k7 : i64
    %v206 = func.call @t_expect(%v203, %v205, %k80) : (i64, i1, i64) -> i64
    %v207 = func.call @quic_varint_put_n(%v1, %k69, %k3) : (!llvm.ptr, i64, i64) -> i64
    %v208 = arith.cmpi eq, %v207, %k7 : i64
    %v209 = func.call @t_expect(%v206, %v208, %k81) : (i64, i1, i64) -> i64
    %v210 = func.call @quic_varint_put_n(%v1, %k73, %k5) : (!llvm.ptr, i64, i64) -> i64
    %v211 = arith.cmpi eq, %v210, %k7 : i64
    %v212 = func.call @t_expect(%v209, %v211, %k82) : (i64, i1, i64) -> i64
    %v213 = func.call @quic_varint_put_n(%v1, %k76, %k1) : (!llvm.ptr, i64, i64) -> i64
    %v214 = arith.cmpi eq, %v213, %k7 : i64
    %v215 = func.call @t_expect(%v212, %v214, %k83) : (i64, i1, i64) -> i64
    %v216 = func.call @quic_varint_put_n(%v1, %k8, %k4) : (!llvm.ptr, i64, i64) -> i64
    %v217 = arith.cmpi eq, %v216, %k7 : i64
    %v218 = func.call @t_expect(%v215, %v217, %k84) : (i64, i1, i64) -> i64
    %v219 = func.call @quic_varint_put_n(%v1, %k8, %k24) : (!llvm.ptr, i64, i64) -> i64
    %v220 = arith.cmpi eq, %v219, %k7 : i64
    %v221 = func.call @t_expect(%v218, %v220, %k85) : (i64, i1, i64) -> i64
    %v222 = func.call @quic_varint_put_n(%v1, %k8, %k19) : (!llvm.ptr, i64, i64) -> i64
    %v223 = arith.cmpi eq, %v222, %k7 : i64
    %v224 = func.call @t_expect(%v221, %v223, %k86) : (i64, i1, i64) -> i64
    %v225 = func.call @quic_varint_put_n(%v1, %k32, %k0) : (!llvm.ptr, i64, i64) -> i64
    %v226 = arith.cmpi eq, %v225, %k0 : i64
    %v227 = func.call @t_expect(%v224, %v226, %k87) : (i64, i1, i64) -> i64
    %v228 = func.call @quic_varint_get(%v1, %k0, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v229 = arith.cmpi eq, %v228, %k0 : i64
    %v230 = func.call @t_expect(%v227, %v229, %k88) : (i64, i1, i64) -> i64
    %v231 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v232 = arith.cmpi eq, %v231, %k32 : i64
    %v233 = func.call @t_expect(%v230, %v232, %k89) : (i64, i1, i64) -> i64
    %v234 = func.call @quic_varint_put_n(%v1, %k67, %k3) : (!llvm.ptr, i64, i64) -> i64
    %v235 = arith.cmpi eq, %v234, %k3 : i64
    %v236 = func.call @t_expect(%v233, %v235, %k90) : (i64, i1, i64) -> i64
    %v237 = func.call @quic_varint_get(%v1, %k3, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v238 = arith.cmpi eq, %v237, %k3 : i64
    %v239 = func.call @t_expect(%v236, %v238, %k91) : (i64, i1, i64) -> i64
    %v240 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v241 = arith.cmpi eq, %v240, %k67 : i64
    %v242 = func.call @t_expect(%v239, %v241, %k92) : (i64, i1, i64) -> i64
    %v243 = func.call @quic_varint_put_n(%v1, %k71, %k5) : (!llvm.ptr, i64, i64) -> i64
    %v244 = arith.cmpi eq, %v243, %k5 : i64
    %v245 = func.call @t_expect(%v242, %v244, %k93) : (i64, i1, i64) -> i64
    %v246 = func.call @quic_varint_get(%v1, %k5, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v247 = arith.cmpi eq, %v246, %k5 : i64
    %v248 = func.call @t_expect(%v245, %v247, %k94) : (i64, i1, i64) -> i64
    %v249 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v250 = arith.cmpi eq, %v249, %k71 : i64
    %v251 = func.call @t_expect(%v248, %v250, %k95) : (i64, i1, i64) -> i64
    %v252 = func.call @quic_varint_put_n(%v1, %k75, %k1) : (!llvm.ptr, i64, i64) -> i64
    %v253 = arith.cmpi eq, %v252, %k1 : i64
    %v254 = func.call @t_expect(%v251, %v253, %k96) : (i64, i1, i64) -> i64
    %v255 = func.call @quic_varint_get(%v1, %k1, %v2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %v256 = arith.cmpi eq, %v255, %k1 : i64
    %v257 = func.call @t_expect(%v254, %v256, %k97) : (i64, i1, i64) -> i64
    %v258 = llvm.load %v2 {alignment = 8 : i64} : !llvm.ptr -> i64
    %v259 = arith.cmpi eq, %v258, %k75 : i64
    %v260 = func.call @t_expect(%v257, %v259, %k98) : (i64, i1, i64) -> i64
    return %v260 : i64
  }
}
