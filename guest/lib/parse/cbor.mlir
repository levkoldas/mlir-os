// CBOR data-item head encode/decode (RFC 8949 sec. 3): the initial byte
// (major type << 5 | additional info) plus a 0/1/2/4/8-byte big-endian
// argument.  Only heads: no payload, tags, floats or nesting.
//
// API:
//   cbor_head(out, major, value) -> i64
//       writes the shortest head (preferred serialization, sec. 4.2.1) for
//       major type 0..7 and argument value; returns bytes written: 1 if
//       value < 24, 2 if < 2^8, 3 if < 2^16, 5 if < 2^32, else 9.  major is
//       not range-checked; out needs 9 bytes.
//   cbor_decode_head(buf, n, out) -> i64
//       the head's length (1, 2, 3, 5 or 9 bytes) with out[0] = major type
//       (0..7) and out[1] = the whole 64-bit argument (i64 out[2]), or -1
//       (out untouched) on n == 0, a truncated argument, or additional
//       info 28..31 (reserved values and indefinite length are not
//       supported).
//
// Complexity: O(1).  Uses parse/be.mlir.
module {
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64
  func.func private @be64_ld(!llvm.ptr) -> i64
  func.func private @be16_st(!llvm.ptr, i64)
  func.func private @be32_st(!llvm.ptr, i64)
  func.func private @be64_st(!llvm.ptr, i64)

  func.func @cbor_head(%out: !llvm.ptr, %major: i64, %value: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %c2p8 = arith.constant 256 : i64
    %c2p16 = arith.constant 65536 : i64
    %c2p32 = arith.constant 4294967296 : i64
    %mt = arith.shli %major, %c5 : i64
    %argp = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %tiny = arith.cmpi ult, %value, %c24 : i64
    %len = scf.if %tiny -> (i64) {
      %ib = arith.ori %mt, %value : i64
      %ib8 = arith.trunci %ib : i64 to i8
      llvm.store %ib8, %out : i8, !llvm.ptr
      scf.yield %c1 : i64
    } else {
      %fits8 = arith.cmpi ult, %value, %c2p8 : i64
      %l8 = scf.if %fits8 -> (i64) {
        %ib = arith.ori %mt, %c24 : i64
        %ib8 = arith.trunci %ib : i64 to i8
        llvm.store %ib8, %out : i8, !llvm.ptr
        %v8 = arith.trunci %value : i64 to i8
        llvm.store %v8, %argp : i8, !llvm.ptr
        scf.yield %c2 : i64
      } else {
        %fits16 = arith.cmpi ult, %value, %c2p16 : i64
        %l16 = scf.if %fits16 -> (i64) {
          %ib = arith.ori %mt, %c25 : i64
          %ib8 = arith.trunci %ib : i64 to i8
          llvm.store %ib8, %out : i8, !llvm.ptr
          func.call @be16_st(%argp, %value) : (!llvm.ptr, i64) -> ()
          scf.yield %c3 : i64
        } else {
          %fits32 = arith.cmpi ult, %value, %c2p32 : i64
          %l32 = scf.if %fits32 -> (i64) {
            %ib = arith.ori %mt, %c26 : i64
            %ib8 = arith.trunci %ib : i64 to i8
            llvm.store %ib8, %out : i8, !llvm.ptr
            func.call @be32_st(%argp, %value) : (!llvm.ptr, i64) -> ()
            scf.yield %c5 : i64
          } else {
            %ib = arith.ori %mt, %c27 : i64
            %ib8 = arith.trunci %ib : i64 to i8
            llvm.store %ib8, %out : i8, !llvm.ptr
            func.call @be64_st(%argp, %value) : (!llvm.ptr, i64) -> ()
            scf.yield %c9 : i64
          }
          scf.yield %l32 : i64
        }
        scf.yield %l16 : i64
      }
      scf.yield %l8 : i64
    }
    return %len : i64
  }

  func.func @cbor_decode_head(%buf: !llvm.ptr, %n: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c28 = arith.constant 28 : i64
    %c31 = arith.constant 31 : i64
    %cm1 = arith.constant -1 : i64
    %nonempty = arith.cmpi ugt, %n, %c0 : i64
    %res = scf.if %nonempty -> (i64) {
      %ib8 = llvm.load %buf : !llvm.ptr -> i8
      %ib = arith.extui %ib8 : i8 to i64
      %ai = arith.andi %ib, %c31 : i64
      %major = arith.shrui %ib, %c5 : i64
      // Head length 1, or 1 + 2^(ai - 24) for ai in 24..27.
      %direct = arith.cmpi ult, %ai, %c24 : i64
      %is24 = arith.cmpi eq, %ai, %c24 : i64
      %is25 = arith.cmpi eq, %ai, %c25 : i64
      %is26 = arith.cmpi eq, %ai, %c26 : i64
      %n26 = arith.select %is26, %c5, %c9 : i64
      %n25 = arith.select %is25, %c3, %n26 : i64
      %n24 = arith.select %is24, %c2, %n25 : i64
      %need = arith.select %direct, %c1, %n24 : i64
      %known = arith.cmpi ult, %ai, %c28 : i64
      %avail = arith.cmpi uge, %n, %need : i64
      %ok = arith.andi %known, %avail : i1
      %r2 = scf.if %ok -> (i64) {
        %ap = llvm.getelementptr %buf[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %arg = scf.if %direct -> (i64) {
          scf.yield %ai : i64
        } else {
          %a8 = scf.if %is24 -> (i64) {
            %b8 = llvm.load %ap : !llvm.ptr -> i8
            %b = arith.extui %b8 : i8 to i64
            scf.yield %b : i64
          } else {
            %a16 = scf.if %is25 -> (i64) {
              %b = func.call @be16_ld(%ap) : (!llvm.ptr) -> i64
              scf.yield %b : i64
            } else {
              %a32 = scf.if %is26 -> (i64) {
                %b = func.call @be32_ld(%ap) : (!llvm.ptr) -> i64
                scf.yield %b : i64
              } else {
                %b = func.call @be64_ld(%ap) : (!llvm.ptr) -> i64
                scf.yield %b : i64
              }
              scf.yield %a32 : i64
            }
            scf.yield %a16 : i64
          }
          scf.yield %a8 : i64
        }
        llvm.store %major, %out : i64, !llvm.ptr
        %op1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %arg, %op1 : i64, !llvm.ptr
        scf.yield %need : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %res : i64
  }
}
