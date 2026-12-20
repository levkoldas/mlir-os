// X25519 Diffie-Hellman (RFC 7748 §5): Montgomery ladder over Curve25519
// with constant-time conditional swaps, 255 ladder steps of 5
// multiplications + 4 squarings + 1 multiplication by a24, then one
// inversion.  No branch or memory index depends on the scalar.
//
// Field representation chosen by CPU (core/cpufeat.mlir), measured: with
// BMI2 and ADX, 4 x 64-bit limbs in SSA values with 64 x 64 -> 128-bit
// MULX products and ADC/SBB carry chains, the product folded with
// 2^256 = 38 (the radix-2^64 approach of Oliveira, Lopez, Hisil,
// Faz-Hernandez, Rodriguez-Henriquez, "How to (pre-)compute a ladder",
// SAC 2017); otherwise 5 x 51-bit limbs (crypto/fe25519.mlir).  Same boot,
// minimum of 20 x 64 ladders (test_x25519_rate host, i7-1370P under KVM):
// 117k cycles (4 x 64) against 135k (5 x 51), so the 4 x 64 path is used
// wherever MULX/ADX exist.
//
//   x25519(out[32], scalar[32], u[32]) -> 1 | 0
//   x25519_base(out[32], scalar[32]) -> 1 | 0      (u = 9)
// The result is 0 when the output is all zero (u of small order, RFC 7748
// §6.1); callers performing key agreement must reject it.
module {
  llvm.func @fe25519_frombytes(!llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_tobytes(!llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_zero(!llvm.ptr)
  llvm.func @fe25519_one(!llvm.ptr)
  llvm.func @fe25519_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_add(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_sub(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_mul(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_sq(!llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_mul_small(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @fe25519_invert(!llvm.ptr, !llvm.ptr)
  llvm.func @fe25519_cswap(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @fe25519_iszero(!llvm.ptr) -> i64
  llvm.func @ct_wipe(!llvm.ptr, i64)
  llvm.func @ed25519_base_u(!llvm.ptr, !llvm.ptr)
  func.func private @cpu_features() -> i64

  func.func private @fe(%base: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c5 = arith.constant 5 : i64
    %o = arith.muli %i, %c5 : i64
    %p = llvm.getelementptr %base[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  func.func @x25519(%out: !llvm.ptr, %scalar: !llvm.ptr, %u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c32 = arith.constant 32 : i64
    %c255 = arith.constant 255 : i64
    %c480 = arith.constant 480 : i64
    %a24 = arith.constant 121665 : i64
    %m248 = arith.constant -8 : i8
    %m127 = arith.constant 127 : i8
    %b64 = arith.constant 64 : i8
    %n1 = arith.constant 1 : i32
    %k = llvm.alloca %n1 x !llvm.array<32 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    "llvm.intr.memcpy"(%k, %scalar, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k0 = llvm.load %k : !llvm.ptr -> i8
    %k0c = arith.andi %k0, %m248 : i8
    llvm.store %k0c, %k : i8, !llvm.ptr
    %k31p = llvm.getelementptr %k[31] : (!llvm.ptr) -> !llvm.ptr, i8
    %k31 = llvm.load %k31p : !llvm.ptr -> i8
    %k31a = arith.andi %k31, %m127 : i8
    %k31c = arith.ori %k31a, %b64 : i8
    llvm.store %k31c, %k31p : i8, !llvm.ptr
    %bmi2 = layout.constant @CPUF_BMI2
    %adx = layout.constant @CPUF_ADX
    %need = arith.ori %bmi2, %adx : i64
    %feat = func.call @cpu_features() : () -> i64
    %have = arith.andi %feat, %need : i64
    %wide = arith.cmpi eq, %have, %need : i64
    %res = scf.if %wide -> (i64) {
      %ok64 = func.call @x25519_64(%out, %k, %u) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %ok64 : i64
    } else {
      %ok51 = func.call @x25519_51(%out, %k, %u) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %ok51 : i64
    }
    llvm.call @ct_wipe(%k, %c32) : (!llvm.ptr, i64) -> ()
    return %res : i64
  }

  // X25519 on 5 x 51-bit limbs (crypto/fe25519.mlir).
  func.func private @x25519_51(%out: !llvm.ptr, %k: !llvm.ptr, %u: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c255 = arith.constant 255 : i64
    %c480 = arith.constant 480 : i64
    %a24 = arith.constant 121665 : i64
    %n1 = arith.constant 1 : i32
    // 12 field elements: x1 x2 z2 x3 z3 A AA B BB E C D(=DA, CB scratch)
    %buf = llvm.alloca %n1 x !llvm.array<60 x i64> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %x1 = func.call @fe(%buf, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %x2 = func.call @fe(%buf, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %z2 = func.call @fe(%buf, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %x3 = func.call @fe(%buf, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %z3 = func.call @fe(%buf, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %fa = func.call @fe(%buf, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
    %aa = func.call @fe(%buf, %c6) : (!llvm.ptr, i64) -> !llvm.ptr
    %fb = func.call @fe(%buf, %c7) : (!llvm.ptr, i64) -> !llvm.ptr
    %bb = func.call @fe(%buf, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
    %fe_ = func.call @fe(%buf, %c9) : (!llvm.ptr, i64) -> !llvm.ptr
    %fc = func.call @fe(%buf, %c10) : (!llvm.ptr, i64) -> !llvm.ptr
    %fd = func.call @fe(%buf, %c11) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @fe25519_frombytes(%x1, %u) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_one(%x2) : (!llvm.ptr) -> ()
    llvm.call @fe25519_zero(%z2) : (!llvm.ptr) -> ()
    llvm.call @fe25519_copy(%x3, %x1) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_one(%z3) : (!llvm.ptr) -> ()
    %swap = scf.for %i = %c0 to %c255 step %c1 iter_args(%sw = %c0) -> (i64) : i64 {
      // t = 254 - i
      %c254 = arith.constant 254 : i64
      %t = arith.subi %c254, %i : i64
      %byte = arith.shrui %t, %c3 : i64
      %bit = arith.andi %t, %c7 : i64
      %bp = llvm.getelementptr %k[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bv = llvm.load %bp : !llvm.ptr -> i8
      %bw = arith.extui %bv : i8 to i64
      %sh = arith.shrui %bw, %bit : i64
      %kt = arith.andi %sh, %c1 : i64
      %s = arith.xori %sw, %kt : i64
      llvm.call @fe25519_cswap(%x2, %x3, %s) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @fe25519_cswap(%z2, %z3, %s) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @fe25519_add(%fa, %x2, %z2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_sq(%aa, %fa) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_sub(%fb, %x2, %z2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_sq(%bb, %fb) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_sub(%fe_, %aa, %bb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_add(%fc, %x3, %z3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_sub(%fd, %x3, %z3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      // DA into D, CB into C
      llvm.call @fe25519_mul(%fd, %fd, %fa) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_mul(%fc, %fc, %fb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      // x3 = (DA + CB)^2, z3 = x1 (DA - CB)^2
      llvm.call @fe25519_add(%x3, %fd, %fc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_sq(%x3, %x3) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_sub(%z3, %fd, %fc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_sq(%z3, %z3) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_mul(%z3, %z3, %x1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      // x2 = AA BB, z2 = E (AA + a24 E)
      llvm.call @fe25519_mul(%x2, %aa, %bb) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_mul_small(%z2, %fe_, %a24) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      llvm.call @fe25519_add(%z2, %z2, %aa) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @fe25519_mul(%z2, %z2, %fe_) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      scf.yield %kt : i64
    }
    llvm.call @fe25519_cswap(%x2, %x3, %swap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @fe25519_cswap(%z2, %z3, %swap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @fe25519_invert(%z2, %z2) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_mul(%x2, %x2, %z2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.call @fe25519_tobytes(%out, %x2) : (!llvm.ptr, !llvm.ptr) -> ()
    %zero = llvm.call @fe25519_iszero(%x2) : (!llvm.ptr) -> i64
    %ok = arith.xori %zero, %c1 : i64
    llvm.call @ct_wipe(%buf, %c480) : (!llvm.ptr, i64) -> ()
    return %ok : i64
  }
  // a b mod p, both in [0, 2^256): 4 x 4 schoolbook rows of 64 x 64 ->
  // 128-bit products (MULX) with add-with-carry chains, then the 512-bit
  // product folded with 2^256 = 38 (mod p).  Result in [0, 2^256).
  func.func private @f64_mul(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %b0: i64, %b1: i64, %b2: i64, %b3: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %s64 = arith.constant 64 : i128
    %a0w = arith.extui %a0 : i64 to i128
    %a1w = arith.extui %a1 : i64 to i128
    %a2w = arith.extui %a2 : i64 to i128
    %a3w = arith.extui %a3 : i64 to i128
    %b0w = arith.extui %b0 : i64 to i128
    %b1w = arith.extui %b1 : i64 to i128
    %b2w = arith.extui %b2 : i64 to i128
    %b3w = arith.extui %b3 : i64 to i128
    %v1 = arith.muli %a0w, %b0w : i128
    %v2 = arith.trunci %v1 : i128 to i64
    %v3 = arith.shrui %v1, %s64 : i128
    %v4 = arith.trunci %v3 : i128 to i64
    %v5 = arith.muli %a0w, %b1w : i128
    %v6 = arith.extui %v4 : i64 to i128
    %v7 = arith.addi %v5, %v6 : i128
    %v8 = arith.trunci %v7 : i128 to i64
    %v9 = arith.shrui %v7, %s64 : i128
    %v10 = arith.trunci %v9 : i128 to i64
    %v11 = arith.muli %a0w, %b2w : i128
    %v12 = arith.extui %v10 : i64 to i128
    %v13 = arith.addi %v11, %v12 : i128
    %v14 = arith.trunci %v13 : i128 to i64
    %v15 = arith.shrui %v13, %s64 : i128
    %v16 = arith.trunci %v15 : i128 to i64
    %v17 = arith.muli %a0w, %b3w : i128
    %v18 = arith.extui %v16 : i64 to i128
    %v19 = arith.addi %v17, %v18 : i128
    %v20 = arith.trunci %v19 : i128 to i64
    %v21 = arith.shrui %v19, %s64 : i128
    %v22 = arith.trunci %v21 : i128 to i64
    %v23 = arith.muli %a1w, %b0w : i128
    %v24 = arith.extui %v8 : i64 to i128
    %v25 = arith.addi %v23, %v24 : i128
    %v26 = arith.trunci %v25 : i128 to i64
    %v27 = arith.shrui %v25, %s64 : i128
    %v28 = arith.trunci %v27 : i128 to i64
    %v29 = arith.muli %a1w, %b1w : i128
    %v30 = arith.extui %v14 : i64 to i128
    %v31 = arith.addi %v29, %v30 : i128
    %v32 = arith.extui %v28 : i64 to i128
    %v33 = arith.addi %v31, %v32 : i128
    %v34 = arith.trunci %v33 : i128 to i64
    %v35 = arith.shrui %v33, %s64 : i128
    %v36 = arith.trunci %v35 : i128 to i64
    %v37 = arith.muli %a1w, %b2w : i128
    %v38 = arith.extui %v20 : i64 to i128
    %v39 = arith.addi %v37, %v38 : i128
    %v40 = arith.extui %v36 : i64 to i128
    %v41 = arith.addi %v39, %v40 : i128
    %v42 = arith.trunci %v41 : i128 to i64
    %v43 = arith.shrui %v41, %s64 : i128
    %v44 = arith.trunci %v43 : i128 to i64
    %v45 = arith.muli %a1w, %b3w : i128
    %v46 = arith.extui %v22 : i64 to i128
    %v47 = arith.addi %v45, %v46 : i128
    %v48 = arith.extui %v44 : i64 to i128
    %v49 = arith.addi %v47, %v48 : i128
    %v50 = arith.trunci %v49 : i128 to i64
    %v51 = arith.shrui %v49, %s64 : i128
    %v52 = arith.trunci %v51 : i128 to i64
    %v53 = arith.muli %a2w, %b0w : i128
    %v54 = arith.extui %v34 : i64 to i128
    %v55 = arith.addi %v53, %v54 : i128
    %v56 = arith.trunci %v55 : i128 to i64
    %v57 = arith.shrui %v55, %s64 : i128
    %v58 = arith.trunci %v57 : i128 to i64
    %v59 = arith.muli %a2w, %b1w : i128
    %v60 = arith.extui %v42 : i64 to i128
    %v61 = arith.addi %v59, %v60 : i128
    %v62 = arith.extui %v58 : i64 to i128
    %v63 = arith.addi %v61, %v62 : i128
    %v64 = arith.trunci %v63 : i128 to i64
    %v65 = arith.shrui %v63, %s64 : i128
    %v66 = arith.trunci %v65 : i128 to i64
    %v67 = arith.muli %a2w, %b2w : i128
    %v68 = arith.extui %v50 : i64 to i128
    %v69 = arith.addi %v67, %v68 : i128
    %v70 = arith.extui %v66 : i64 to i128
    %v71 = arith.addi %v69, %v70 : i128
    %v72 = arith.trunci %v71 : i128 to i64
    %v73 = arith.shrui %v71, %s64 : i128
    %v74 = arith.trunci %v73 : i128 to i64
    %v75 = arith.muli %a2w, %b3w : i128
    %v76 = arith.extui %v52 : i64 to i128
    %v77 = arith.addi %v75, %v76 : i128
    %v78 = arith.extui %v74 : i64 to i128
    %v79 = arith.addi %v77, %v78 : i128
    %v80 = arith.trunci %v79 : i128 to i64
    %v81 = arith.shrui %v79, %s64 : i128
    %v82 = arith.trunci %v81 : i128 to i64
    %v83 = arith.muli %a3w, %b0w : i128
    %v84 = arith.extui %v64 : i64 to i128
    %v85 = arith.addi %v83, %v84 : i128
    %v86 = arith.trunci %v85 : i128 to i64
    %v87 = arith.shrui %v85, %s64 : i128
    %v88 = arith.trunci %v87 : i128 to i64
    %v89 = arith.muli %a3w, %b1w : i128
    %v90 = arith.extui %v72 : i64 to i128
    %v91 = arith.addi %v89, %v90 : i128
    %v92 = arith.extui %v88 : i64 to i128
    %v93 = arith.addi %v91, %v92 : i128
    %v94 = arith.trunci %v93 : i128 to i64
    %v95 = arith.shrui %v93, %s64 : i128
    %v96 = arith.trunci %v95 : i128 to i64
    %v97 = arith.muli %a3w, %b2w : i128
    %v98 = arith.extui %v80 : i64 to i128
    %v99 = arith.addi %v97, %v98 : i128
    %v100 = arith.extui %v96 : i64 to i128
    %v101 = arith.addi %v99, %v100 : i128
    %v102 = arith.trunci %v101 : i128 to i64
    %v103 = arith.shrui %v101, %s64 : i128
    %v104 = arith.trunci %v103 : i128 to i64
    %v105 = arith.muli %a3w, %b3w : i128
    %v106 = arith.extui %v82 : i64 to i128
    %v107 = arith.addi %v105, %v106 : i128
    %v108 = arith.extui %v104 : i64 to i128
    %v109 = arith.addi %v107, %v108 : i128
    %v110 = arith.trunci %v109 : i128 to i64
    %v111 = arith.shrui %v109, %s64 : i128
    %v112 = arith.trunci %v111 : i128 to i64
    %r:4 = func.call @f64_fold(%v2, %v26, %v56, %v86, %v94, %v102, %v110, %v112) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // t0..t3 + 38 (t4..t7) reduced to [0, 2^256).
  func.func private @f64_fold(%t0: i64, %t1: i64, %t2: i64, %t3: i64, %t4: i64, %t5: i64, %t6: i64, %t7: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %s64 = arith.constant 64 : i128
    %k38 = arith.constant 38 : i128
    %z = arith.constant 0 : i128
    %l0, %c0 = func.call @f64_mac(%t0, %t4, %z) : (i64, i64, i128) -> (i64, i128)
    %l1, %c1 = func.call @f64_mac(%t1, %t5, %c0) : (i64, i64, i128) -> (i64, i128)
    %l2, %c2 = func.call @f64_mac(%t2, %t6, %c1) : (i64, i64, i128) -> (i64, i128)
    %l3, %c3 = func.call @f64_mac(%t3, %t7, %c2) : (i64, i64, i128) -> (i64, i128)
    %c3x = arith.trunci %c3 : i128 to i64
    %r:4 = func.call @f64_addsmall(%l0, %l1, %l2, %l3, %c3x) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // (low 64 bits, carry) of x + 38 y + c.
  func.func private @f64_mac(%x: i64, %y: i64, %c: i128) -> (i64, i128) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %s64 = arith.constant 64 : i128
    %k38 = arith.constant 38 : i128
    %xw = arith.extui %x : i64 to i128
    %yw = arith.extui %y : i64 to i128
    %p = arith.muli %yw, %k38 : i128
    %s0 = arith.addi %xw, %p : i128
    %s = arith.addi %s0, %c : i128
    %l = arith.trunci %s : i128 to i64
    %h = arith.shrui %s, %s64 : i128
    return %l, %h : i64, i128
  }

  // r + 38 c (c < 2^58) for r in [0, 2^256): the carry out of the top limb
  // is folded once more as 38 (it can only be set when the low limb is
  // small, so the second fold carries no further).
  func.func private @f64_addsmall(%r0: i64, %r1: i64, %r2: i64, %r3: i64, %c: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %k38 = arith.constant 38 : i64
    %zz = arith.constant 0 : i64
    %f = arith.muli %c, %k38 : i64
    %a:5 = func.call @f64_add4(%r0, %r1, %r2, %r3, %f, %zz, %zz, %zz) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %g = arith.muli %a#4, %k38 : i64
    %n0 = arith.addi %a#0, %g : i64
    return %n0, %a#1, %a#2, %a#3 : i64, i64, i64, i64
  }

  // 256-bit a + b: four limbs and the carry out (0 or 1).
  func.func private @f64_add4(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %b0: i64, %b1: i64, %b2: i64, %b3: i64) -> (i64, i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %f = arith.constant false
    %s0, %k0 = func.call @adc(%a0, %b0, %f) : (i64, i64, i1) -> (i64, i1)
    %s1, %k1 = func.call @adc(%a1, %b1, %k0) : (i64, i64, i1) -> (i64, i1)
    %s2, %k2 = func.call @adc(%a2, %b2, %k1) : (i64, i64, i1) -> (i64, i1)
    %s3, %k3 = func.call @adc(%a3, %b3, %k2) : (i64, i64, i1) -> (i64, i1)
    %c = arith.extui %k3 : i1 to i64
    return %s0, %s1, %s2, %s3, %c : i64, i64, i64, i64, i64
  }

  // 256-bit a - b: four limbs and the borrow out (0 or 1).
  func.func private @f64_sub4(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %b0: i64, %b1: i64, %b2: i64, %b3: i64) -> (i64, i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %f = arith.constant false
    %s0, %k0 = func.call @sbb(%a0, %b0, %f) : (i64, i64, i1) -> (i64, i1)
    %s1, %k1 = func.call @sbb(%a1, %b1, %k0) : (i64, i64, i1) -> (i64, i1)
    %s2, %k2 = func.call @sbb(%a2, %b2, %k1) : (i64, i64, i1) -> (i64, i1)
    %s3, %k3 = func.call @sbb(%a3, %b3, %k2) : (i64, i64, i1) -> (i64, i1)
    %c = arith.extui %k3 : i1 to i64
    return %s0, %s1, %s2, %s3, %c : i64, i64, i64, i64, i64
  }

  // x + y + carry (ADC).
  func.func private @adc(%x: i64, %y: i64, %ci: i1) -> (i64, i1) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %c = arith.extui %ci : i1 to i8
    %r = llvm.call_intrinsic "llvm.x86.addcarry.64"(%c, %x, %y) : (i8, i64, i64) -> !llvm.struct<(i8, i64)>
    %co = llvm.extractvalue %r[0] : !llvm.struct<(i8, i64)>
    %s = llvm.extractvalue %r[1] : !llvm.struct<(i8, i64)>
    %z = arith.constant 0 : i8
    %k = arith.cmpi ne, %co, %z : i8
    return %s, %k : i64, i1
  }

  // x - y - borrow (SBB).
  func.func private @sbb(%x: i64, %y: i64, %bi: i1) -> (i64, i1) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %b = arith.extui %bi : i1 to i8
    %r = llvm.call_intrinsic "llvm.x86.subborrow.64"(%b, %x, %y) : (i8, i64, i64) -> !llvm.struct<(i8, i64)>
    %bo = llvm.extractvalue %r[0] : !llvm.struct<(i8, i64)>
    %s = llvm.extractvalue %r[1] : !llvm.struct<(i8, i64)>
    %z = arith.constant 0 : i8
    %k = arith.cmpi ne, %bo, %z : i8
    return %s, %k : i64, i1
  }

  func.func private @f64_add(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %b0: i64, %b1: i64, %b2: i64, %b3: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %s:5 = func.call @f64_add4(%a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %r:4 = func.call @f64_addsmall(%s#0, %s#1, %s#2, %s#3, %s#4) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // a - b: a borrow out of 2^256 subtracts 38 (2^256 = 38 mod p), twice
  // at most.
  func.func private @f64_sub(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %b0: i64, %b1: i64, %b2: i64, %b3: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %k38 = arith.constant 38 : i64
    %z = arith.constant 0 : i64
    %d:5 = func.call @f64_sub4(%a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %f = arith.muli %d#4, %k38 : i64
    %e:5 = func.call @f64_sub4(%d#0, %d#1, %d#2, %d#3, %f, %z, %z, %z) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %g = arith.muli %e#4, %k38 : i64
    %n0 = arith.subi %e#0, %g : i64
    return %n0, %e#1, %e#2, %e#3 : i64, i64, i64, i64
  }

  // a * 121665 (the ladder's a24 = (486662 - 2) / 4).
  func.func private @f64_mul_a24(%a0: i64, %a1: i64, %a2: i64, %a3: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %s64 = arith.constant 64 : i128
    %k = arith.constant 121665 : i128
    %z = arith.constant 0 : i128
    %l0, %c0 = func.call @f64_mulk(%a0, %k, %z) : (i64, i128, i128) -> (i64, i128)
    %l1, %c1 = func.call @f64_mulk(%a1, %k, %c0) : (i64, i128, i128) -> (i64, i128)
    %l2, %c2 = func.call @f64_mulk(%a2, %k, %c1) : (i64, i128, i128) -> (i64, i128)
    %l3, %c3 = func.call @f64_mulk(%a3, %k, %c2) : (i64, i128, i128) -> (i64, i128)
    %c = arith.trunci %c3 : i128 to i64
    %r:4 = func.call @f64_addsmall(%l0, %l1, %l2, %l3, %c) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  func.func private @f64_mulk(%x: i64, %k: i128, %c: i128) -> (i64, i128) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %s64 = arith.constant 64 : i128
    %xw = arith.extui %x : i64 to i128
    %p = arith.muli %xw, %k : i128
    %s = arith.addi %p, %c : i128
    %l = arith.trunci %s : i128 to i64
    %h = arith.shrui %s, %s64 : i128
    return %l, %h : i64, i128
  }

  // a^2: the six cross products a_i a_j (i < j) once, doubled by a shift,
  // plus the four squares a_i^2 (10 products instead of 16), then the
  // same fold as f64_mul.
  func.func private @f64_sq(%a0: i64, %a1: i64, %a2: i64, %a3: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %z = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    // cross products at word offsets 1..6
    %t1, %k1 = func.call @f64_mac2(%a0, %a1, %z, %z) : (i64, i64, i64, i64) -> (i64, i64)
    %t2a, %k2 = func.call @f64_mac2(%a0, %a2, %z, %k1) : (i64, i64, i64, i64) -> (i64, i64)
    %t3a, %t4a = func.call @f64_mac2(%a0, %a3, %z, %k2) : (i64, i64, i64, i64) -> (i64, i64)
    %t3, %k3 = func.call @f64_mac2(%a1, %a2, %t3a, %z) : (i64, i64, i64, i64) -> (i64, i64)
    %t4b, %t5a = func.call @f64_mac2(%a1, %a3, %t4a, %k3) : (i64, i64, i64, i64) -> (i64, i64)
    %t5, %t6 = func.call @f64_mac2(%a2, %a3, %t5a, %z) : (i64, i64, i64, i64) -> (i64, i64)
    // doubled: d1..d7
    %d1 = arith.shli %t1, %c1 : i64
    %u1 = arith.shrui %t1, %c63 : i64
    %d2s = arith.shli %t2a, %c1 : i64
    %d2 = arith.ori %d2s, %u1 : i64
    %u2 = arith.shrui %t2a, %c63 : i64
    %d3s = arith.shli %t3, %c1 : i64
    %d3 = arith.ori %d3s, %u2 : i64
    %u3 = arith.shrui %t3, %c63 : i64
    %d4s = arith.shli %t4b, %c1 : i64
    %d4 = arith.ori %d4s, %u3 : i64
    %u4 = arith.shrui %t4b, %c63 : i64
    %d5s = arith.shli %t5, %c1 : i64
    %d5 = arith.ori %d5s, %u4 : i64
    %u5 = arith.shrui %t5, %c63 : i64
    %d6s = arith.shli %t6, %c1 : i64
    %d6 = arith.ori %d6s, %u5 : i64
    %d7 = arith.shrui %t6, %c63 : i64
    // + the squares
    %q0l, %q0h = func.call @f64_mac2(%a0, %a0, %z, %z) : (i64, i64, i64, i64) -> (i64, i64)
    %q1l, %q1h = func.call @f64_mac2(%a1, %a1, %z, %z) : (i64, i64, i64, i64) -> (i64, i64)
    %q2l, %q2h = func.call @f64_mac2(%a2, %a2, %z, %z) : (i64, i64, i64, i64) -> (i64, i64)
    %q3l, %q3h = func.call @f64_mac2(%a3, %a3, %z, %z) : (i64, i64, i64, i64) -> (i64, i64)
    %f = arith.constant false
    %s1, %e1 = func.call @adc(%d1, %q0h, %f) : (i64, i64, i1) -> (i64, i1)
    %s2, %e2 = func.call @adc(%d2, %q1l, %e1) : (i64, i64, i1) -> (i64, i1)
    %s3, %e3 = func.call @adc(%d3, %q1h, %e2) : (i64, i64, i1) -> (i64, i1)
    %s4, %e4 = func.call @adc(%d4, %q2l, %e3) : (i64, i64, i1) -> (i64, i1)
    %s5, %e5 = func.call @adc(%d5, %q2h, %e4) : (i64, i64, i1) -> (i64, i1)
    %s6, %e6 = func.call @adc(%d6, %q3l, %e5) : (i64, i64, i1) -> (i64, i1)
    %s7, %e7 = func.call @adc(%d7, %q3h, %e6) : (i64, i64, i1) -> (i64, i1)
    %r:4 = func.call @f64_fold(%q0l, %s1, %s2, %s3, %s4, %s5, %s6, %s7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // (lo, hi) = a b + c + d (below 2^128).
  func.func private @f64_mac2(%a: i64, %b: i64, %c: i64, %d: i64) -> (i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %s64 = arith.constant 64 : i128
    %x = arith.extui %a : i64 to i128
    %y = arith.extui %b : i64 to i128
    %cw = arith.extui %c : i64 to i128
    %dw = arith.extui %d : i64 to i128
    %m = arith.muli %x, %y : i128
    %t = arith.addi %m, %cw : i128
    %u = arith.addi %t, %dw : i128
    %lo = arith.trunci %u : i128 to i64
    %h = arith.shrui %u, %s64 : i128
    %hi = arith.trunci %h : i128 to i64
    return %lo, %hi : i64, i64
  }

  // a^(2^n).
  func.func private @f64_sqn(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %n: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r:4 = scf.for %i = %c0 to %n step %c1 iter_args(%x0 = %a0, %x1 = %a1, %x2 = %a2, %x3 = %a3) -> (i64, i64, i64, i64) : i64 {
      %s:4 = func.call @f64_sq(%x0, %x1, %x2, %x3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
      scf.yield %s#0, %s#1, %s#2, %s#3 : i64, i64, i64, i64
    }
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // z^(p - 2) = 1 / z (Fermat), the ref10 addition chain: 254 squarings and
  // 11 multiplications.
  func.func private @f64_invert(%z0: i64, %z1: i64, %z2: i64, %z3: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %t2:4 = func.call @f64_sq(%z0, %z1, %z2, %z3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %t8:4 = func.call @f64_sqn(%t2#0, %t2#1, %t2#2, %t2#3, %c2) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %t9:4 = func.call @f64_mul(%t8#0, %t8#1, %t8#2, %t8#3, %z0, %z1, %z2, %z3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %t11:4 = func.call @f64_mul(%t9#0, %t9#1, %t9#2, %t9#3, %t2#0, %t2#1, %t2#2, %t2#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %t22:4 = func.call @f64_sq(%t11#0, %t11#1, %t11#2, %t11#3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a5:4 = func.call @f64_mul(%t22#0, %t22#1, %t22#2, %t22#3, %t9#0, %t9#1, %t9#2, %t9#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %b5:4 = func.call @f64_sqn(%a5#0, %a5#1, %a5#2, %a5#3, %c5) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a10:4 = func.call @f64_mul(%b5#0, %b5#1, %b5#2, %b5#3, %a5#0, %a5#1, %a5#2, %a5#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %b10:4 = func.call @f64_sqn(%a10#0, %a10#1, %a10#2, %a10#3, %c10) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a20:4 = func.call @f64_mul(%b10#0, %b10#1, %b10#2, %b10#3, %a10#0, %a10#1, %a10#2, %a10#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %b20:4 = func.call @f64_sqn(%a20#0, %a20#1, %a20#2, %a20#3, %c20) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a40:4 = func.call @f64_mul(%b20#0, %b20#1, %b20#2, %b20#3, %a20#0, %a20#1, %a20#2, %a20#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %b40:4 = func.call @f64_sqn(%a40#0, %a40#1, %a40#2, %a40#3, %c10) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a50:4 = func.call @f64_mul(%b40#0, %b40#1, %b40#2, %b40#3, %a10#0, %a10#1, %a10#2, %a10#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %b50:4 = func.call @f64_sqn(%a50#0, %a50#1, %a50#2, %a50#3, %c50) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a100:4 = func.call @f64_mul(%b50#0, %b50#1, %b50#2, %b50#3, %a50#0, %a50#1, %a50#2, %a50#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %b100:4 = func.call @f64_sqn(%a100#0, %a100#1, %a100#2, %a100#3, %c100) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a200:4 = func.call @f64_mul(%b100#0, %b100#1, %b100#2, %b100#3, %a100#0, %a100#1, %a100#2, %a100#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %b200:4 = func.call @f64_sqn(%a200#0, %a200#1, %a200#2, %a200#3, %c50) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %a250:4 = func.call @f64_mul(%b200#0, %b200#1, %b200#2, %b200#3, %a50#0, %a50#1, %a50#2, %a50#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %b250:4 = func.call @f64_sqn(%a250#0, %a250#1, %a250#2, %a250#3, %c5) : (i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %r:4 = func.call @f64_mul(%b250#0, %b250#1, %b250#2, %b250#3, %t11#0, %t11#1, %t11#2, %t11#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    return %r#0, %r#1, %r#2, %r#3 : i64, i64, i64, i64
  }

  // Conditional swap of a and b when bit = 1, by mask.
  func.func private @f64_cswap(%a0: i64, %a1: i64, %a2: i64, %a3: i64, %b0: i64, %b1: i64, %b2: i64, %b3: i64, %bit: i64) -> (i64, i64, i64, i64, i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %c0 = arith.constant 0 : i64
    %bb = native.value_barrier %bit : i64
    %m = arith.subi %c0, %bb : i64
    %d0 = arith.xori %a0, %b0 : i64
    %d1 = arith.xori %a1, %b1 : i64
    %d2 = arith.xori %a2, %b2 : i64
    %d3 = arith.xori %a3, %b3 : i64
    %e0 = arith.andi %d0, %m : i64
    %e1 = arith.andi %d1, %m : i64
    %e2 = arith.andi %d2, %m : i64
    %e3 = arith.andi %d3, %m : i64
    %x0 = arith.xori %a0, %e0 : i64
    %x1 = arith.xori %a1, %e1 : i64
    %x2 = arith.xori %a2, %e2 : i64
    %x3 = arith.xori %a3, %e3 : i64
    %y0 = arith.xori %b0, %e0 : i64
    %y1 = arith.xori %b1, %e1 : i64
    %y2 = arith.xori %b2, %e2 : i64
    %y3 = arith.xori %b3, %e3 : i64
    return %x0, %x1, %x2, %x3, %y0, %y1, %y2, %y3 : i64, i64, i64, i64, i64, i64, i64, i64
  }

  // Canonical value in [0, p) of a in [0, 2^256): bit 255 folded as 19
  // twice (2^255 = 19 mod p).
  func.func private @f64_canon(%a0: i64, %a1: i64, %a2: i64, %a3: i64) -> (i64, i64, i64, i64) attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %c63 = arith.constant 63 : i64
    %c19 = arith.constant 19 : i64
    %z = arith.constant 0 : i64
    %top = arith.constant 9223372036854775807 : i64
    %h = arith.shrui %a3, %c63 : i64
    %t3 = arith.andi %a3, %top : i64
    %f = arith.muli %h, %c19 : i64
    %s:5 = func.call @f64_add4(%a0, %a1, %a2, %t3, %f, %z, %z, %z) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    // s < 2^255 + 19; s >= p exactly when s + 19 has bit 255 set.
    %u:5 = func.call @f64_add4(%s#0, %s#1, %s#2, %s#3, %c19, %z, %z, %z) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64)
    %h2r = arith.shrui %u#3, %c63 : i64
    %h2 = native.value_barrier %h2r : i64
    %m = arith.subi %z, %h2 : i64
    %u3 = arith.andi %u#3, %top : i64
    %d0 = arith.xori %s#0, %u#0 : i64
    %d1 = arith.xori %s#1, %u#1 : i64
    %d2 = arith.xori %s#2, %u#2 : i64
    %d3 = arith.xori %s#3, %u3 : i64
    %e0 = arith.andi %d0, %m : i64
    %e1 = arith.andi %d1, %m : i64
    %e2 = arith.andi %d2, %m : i64
    %e3 = arith.andi %d3, %m : i64
    %r0 = arith.xori %s#0, %e0 : i64
    %r1 = arith.xori %s#1, %e1 : i64
    %r2 = arith.xori %s#2, %e2 : i64
    %r3 = arith.xori %s#3, %e3 : i64
    return %r0, %r1, %r2, %r3 : i64, i64, i64, i64
  }

  // X25519 on 4 x 64-bit limbs (the ladder of x25519 below).
  func.func private @x25519_64(%out: !llvm.ptr, %k: !llvm.ptr, %u: !llvm.ptr) -> i64 attributes {llvm.target_features = #llvm.target_features<["+bmi2", "+adx"]>} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c255 = arith.constant 255 : i64
    %c254 = arith.constant 254 : i64
    %top = arith.constant 9223372036854775807 : i64
    %up1 = llvm.getelementptr %u[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %up2 = llvm.getelementptr %u[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %up3 = llvm.getelementptr %u[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %u0 = llvm.load %u {alignment = 1 : i64} : !llvm.ptr -> i64
    %u1 = llvm.load %up1 {alignment = 1 : i64} : !llvm.ptr -> i64
    %u2 = llvm.load %up2 {alignment = 1 : i64} : !llvm.ptr -> i64
    %u3r = llvm.load %up3 {alignment = 1 : i64} : !llvm.ptr -> i64
    %u3 = arith.andi %u3r, %top : i64
    %r:17 = scf.for %i = %c0 to %c255 step %c1 iter_args(%x20 = %c1, %x21 = %c0, %x22 = %c0, %x23 = %c0, %z20 = %c0, %z21 = %c0, %z22 = %c0, %z23 = %c0, %x30 = %u0, %x31 = %u1, %x32 = %u2, %x33 = %u3, %z30 = %c1, %z31 = %c0, %z32 = %c0, %z33 = %c0, %sw = %c0) -> (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) : i64 {
      %t = arith.subi %c254, %i : i64
      %byte = arith.shrui %t, %c3 : i64
      %bit = arith.andi %t, %c7 : i64
      %bp = llvm.getelementptr %k[%byte] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bv = llvm.load %bp : !llvm.ptr -> i8
      %bw = arith.extui %bv : i8 to i64
      %sh = arith.shrui %bw, %bit : i64
      %kt = arith.andi %sh, %c1 : i64
      %s = arith.xori %sw, %kt : i64
      %X:8 = func.call @f64_cswap(%x20, %x21, %x22, %x23, %x30, %x31, %x32, %x33, %s) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
      %Z:8 = func.call @f64_cswap(%z20, %z21, %z22, %z23, %z30, %z31, %z32, %z33, %s) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
      %A:4 = func.call @f64_add(%X#0, %X#1, %X#2, %X#3, %Z#0, %Z#1, %Z#2, %Z#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %AA:4 = func.call @f64_sq(%A#0, %A#1, %A#2, %A#3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %B:4 = func.call @f64_sub(%X#0, %X#1, %X#2, %X#3, %Z#0, %Z#1, %Z#2, %Z#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %BB:4 = func.call @f64_sq(%B#0, %B#1, %B#2, %B#3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %E:4 = func.call @f64_sub(%AA#0, %AA#1, %AA#2, %AA#3, %BB#0, %BB#1, %BB#2, %BB#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %C:4 = func.call @f64_add(%X#4, %X#5, %X#6, %X#7, %Z#4, %Z#5, %Z#6, %Z#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %D:4 = func.call @f64_sub(%X#4, %X#5, %X#6, %X#7, %Z#4, %Z#5, %Z#6, %Z#7) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %DA:4 = func.call @f64_mul(%D#0, %D#1, %D#2, %D#3, %A#0, %A#1, %A#2, %A#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %CB:4 = func.call @f64_mul(%C#0, %C#1, %C#2, %C#3, %B#0, %B#1, %B#2, %B#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %P:4 = func.call @f64_add(%DA#0, %DA#1, %DA#2, %DA#3, %CB#0, %CB#1, %CB#2, %CB#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %nx3:4 = func.call @f64_sq(%P#0, %P#1, %P#2, %P#3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %M:4 = func.call @f64_sub(%DA#0, %DA#1, %DA#2, %DA#3, %CB#0, %CB#1, %CB#2, %CB#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %MM:4 = func.call @f64_sq(%M#0, %M#1, %M#2, %M#3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %nz3:4 = func.call @f64_mul(%MM#0, %MM#1, %MM#2, %MM#3, %u0, %u1, %u2, %u3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %nx2:4 = func.call @f64_mul(%AA#0, %AA#1, %AA#2, %AA#3, %BB#0, %BB#1, %BB#2, %BB#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %E24:4 = func.call @f64_mul_a24(%E#0, %E#1, %E#2, %E#3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %Q:4 = func.call @f64_add(%E24#0, %E24#1, %E24#2, %E24#3, %AA#0, %AA#1, %AA#2, %AA#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      %nz2:4 = func.call @f64_mul(%Q#0, %Q#1, %Q#2, %Q#3, %E#0, %E#1, %E#2, %E#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
      scf.yield %nx2#0, %nx2#1, %nx2#2, %nx2#3, %nz2#0, %nz2#1, %nz2#2, %nz2#3, %nx3#0, %nx3#1, %nx3#2, %nx3#3, %nz3#0, %nz3#1, %nz3#2, %nz3#3, %kt : i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64
    }
    %FX:8 = func.call @f64_cswap(%r#0, %r#1, %r#2, %r#3, %r#8, %r#9, %r#10, %r#11, %r#16) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %FZ:8 = func.call @f64_cswap(%r#4, %r#5, %r#6, %r#7, %r#12, %r#13, %r#14, %r#15, %r#16) : (i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64, i64, i64, i64, i64)
    %zi:4 = func.call @f64_invert(%FZ#0, %FZ#1, %FZ#2, %FZ#3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %x:4 = func.call @f64_mul(%FX#0, %FX#1, %FX#2, %FX#3, %zi#0, %zi#1, %zi#2, %zi#3) : (i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %y:4 = func.call @f64_canon(%x#0, %x#1, %x#2, %x#3) : (i64, i64, i64, i64) -> (i64, i64, i64, i64)
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %y#0, %out {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %y#1, %o1 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %y#2, %o2 {alignment = 1 : i64} : i64, !llvm.ptr
    llvm.store %y#3, %o3 {alignment = 1 : i64} : i64, !llvm.ptr
    %a = arith.ori %y#0, %y#1 : i64
    %b = arith.ori %y#2, %y#3 : i64
    %ab = arith.ori %a, %b : i64
    %nz = arith.cmpi ne, %ab, %c0 : i64
    %ok = arith.extui %nz : i1 to i64
    return %ok : i64
  }


  // X25519(scalar, 9) = u([k] B) for the clamped k (bit 255 clear), from
  // Ed25519's fixed-base table (crypto/ed25519.mlir ed25519_base_u): 64
  // mixed Edwards additions instead of a 255-step ladder (BoringSSL's
  // X25519_public_from_private takes the same route).
  func.func @x25519_base(%out: !llvm.ptr, %scalar: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %m248 = arith.constant -8 : i8
    %m127 = arith.constant 127 : i8
    %b64 = arith.constant 64 : i8
    %n1 = arith.constant 1 : i32
    %k = llvm.alloca %n1 x !llvm.array<32 x i8> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    "llvm.intr.memcpy"(%k, %scalar, %c32) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k0 = llvm.load %k : !llvm.ptr -> i8
    %k0c = arith.andi %k0, %m248 : i8
    llvm.store %k0c, %k : i8, !llvm.ptr
    %k31p = llvm.getelementptr %k[31] : (!llvm.ptr) -> !llvm.ptr, i8
    %k31 = llvm.load %k31p : !llvm.ptr -> i8
    %k31a = arith.andi %k31, %m127 : i8
    %k31c = arith.ori %k31a, %b64 : i8
    llvm.store %k31c, %k31p : i8, !llvm.ptr
    llvm.call @ed25519_base_u(%out, %k) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @ct_wipe(%k, %c32) : (!llvm.ptr, i64) -> ()
    %o1 = llvm.getelementptr %out[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %o2 = llvm.getelementptr %out[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %o3 = llvm.getelementptr %out[24] : (!llvm.ptr) -> !llvm.ptr, i8
    %w0 = llvm.load %out {alignment = 1 : i64} : !llvm.ptr -> i64
    %w1 = llvm.load %o1 {alignment = 1 : i64} : !llvm.ptr -> i64
    %w2 = llvm.load %o2 {alignment = 1 : i64} : !llvm.ptr -> i64
    %w3 = llvm.load %o3 {alignment = 1 : i64} : !llvm.ptr -> i64
    %a = arith.ori %w0, %w1 : i64
    %b = arith.ori %w2, %w3 : i64
    %ab = arith.ori %a, %b : i64
    %nz = arith.cmpi ne, %ab, %c0 : i64
    %ok = arith.extui %nz : i1 to i64
    return %ok : i64
  }
}
