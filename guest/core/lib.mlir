// Freestanding memory and string primitives (spec §21.2).
//   memcpy, memset: paths by size and CPU (core/cpufeat.mlir), in the
//     manner of glibc's memmove-vec-unaligned-erms:
//       n <= 16       two overlapping scalar accesses (8/4/2 bytes) or 1
//       16 < n <= 64  16-byte vectors from both ends
//       n > 64        64 bytes per step in 16-byte vectors, or 128 bytes
//                     in 32-byte vectors with AVX, and a last overlapping
//                     step from the end
//       n >= 2048 (copy: 4096 with AVX), with ERMS: REP MOVSB / REP STOSB
//       footprint >= 3/4 of the last-level cache (both buffers for copy):
//                     streaming stores of whole 64-byte lines, then SFENCE
//     memcpy's every load precedes the overlapping stores of its step, so
//     only non-overlapping buffers are allowed (memmove handles overlap).
//   memmove: memcpy's paths when the buffers do not overlap and for any
//     n <= 64 (those paths load everything first); overlapping buffers 8
//     bytes per step with unaligned accesses (x86-64 handles those at full
//     speed), forward unless dst overlaps src from above, then backward
//     (tail bytes first, then words downward), so no source byte is
//     overwritten before it is read.
//   memcmp: 8 bytes per step with unaligned accesses, O(n) with n/8 + 7
//     iterations.
//   memcmp: compares words; at the first differing word the lowest
//     differing byte is at cttz(a ^ b) / 8 (little endian).
//   strlen: byte steps to 8-byte alignment, then aligned words tested with
//     the SWAR zero-byte test (Mycroft; Warren, "Hacker's Delight", 2nd
//     ed., 6-1) of lib/text/swarscan.mlir (swar_eq8); an aligned word never
//     crosses a page, so reading past the terminator is safe.  O(len).
// guest/test/core/lib_test.mlir checks them and prints cycles/byte against
// byte loops.
module {
  llvm.func @swar_eq8(i64, i8) -> i64
  func.func private @cpu_features() -> i64
  // Streaming cache budget: 3/4 of the last-level cache after cpufeat_init.
  llvm.mlir.global external @mem_nt_threshold(-1 : i64) {alignment = 8 : i64} : i64

  //===-- memcpy / memset paths -----------------------------------------===//

  // n <= 16 bytes: two possibly overlapping accesses of the largest power
  // of two not above n (8, 4, 2) cover [0, n); 1 byte alone.
  func.func private @copy_small(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64) attributes {llvm.passthrough = ["no-builtins"]} {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %ge8 = arith.cmpi uge, %n, %c8 : i64
    %ge4 = arith.cmpi uge, %n, %c4 : i64
    %ge2 = arith.cmpi uge, %n, %c2 : i64
    %ge1 = arith.cmpi uge, %n, %c1 : i64
    scf.if %ge8 {
      %o = arith.subi %n, %c8 : i64
      %s2 = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d2 = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %a = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i64
      %b = llvm.load %s2 {alignment = 1 : i64} : !llvm.ptr -> i64
      llvm.store %a, %dst {alignment = 1 : i64} : i64, !llvm.ptr
      llvm.store %b, %d2 {alignment = 1 : i64} : i64, !llvm.ptr
    } else {
      scf.if %ge4 {
        %o = arith.subi %n, %c4 : i64
        %s2 = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d2 = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %a = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i32
        %b = llvm.load %s2 {alignment = 1 : i64} : !llvm.ptr -> i32
        llvm.store %a, %dst {alignment = 1 : i64} : i32, !llvm.ptr
        llvm.store %b, %d2 {alignment = 1 : i64} : i32, !llvm.ptr
      } else {
        scf.if %ge2 {
          %o = arith.subi %n, %c2 : i64
          %s2 = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %d2 = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %a = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i16
          %b = llvm.load %s2 {alignment = 1 : i64} : !llvm.ptr -> i16
          llvm.store %a, %dst {alignment = 1 : i64} : i16, !llvm.ptr
          llvm.store %b, %d2 {alignment = 1 : i64} : i16, !llvm.ptr
        } else {
          scf.if %ge1 {
            %a = llvm.load %src : !llvm.ptr -> i8
            llvm.store %a, %dst : i8, !llvm.ptr
          }
        }
      }
    }
    return
  }

  // 16 < n <= 64: 16-byte vectors from both ends ([0, 32) and [n - 32, n)
  // when n > 32), every load before any store.
  func.func private @copy_mid(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64) attributes {llvm.passthrough = ["no-builtins"]} {
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %e16 = arith.subi %n, %c16 : i64
    %big = arith.cmpi ugt, %n, %c32 : i64
    %e32 = arith.subi %n, %c32 : i64
    // Second-from-each-end vectors coincide with the first ones when
    // n <= 32 (offsets clamp to 0 and n - 16).
    %c0x = arith.constant 0 : i64
    %o2 = arith.select %big, %c16, %c0x : i64
    %o3 = arith.select %big, %e32, %e16 : i64
    %s1 = llvm.getelementptr %src[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s2 = llvm.getelementptr %src[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %s3 = llvm.getelementptr %src[%e16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b = llvm.load %s1 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %c = llvm.load %s2 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %d = llvm.load %s3 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %d1 = llvm.getelementptr %dst[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d2 = llvm.getelementptr %dst[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d3 = llvm.getelementptr %dst[%e16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %a, %dst {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %b, %d1 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %c, %d2 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %d, %d3 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    return
  }

  // n > 64: 64 bytes per step with 16-byte vectors, then the last 64
  // bytes from the end (overlapping the previous step).
  func.func private @copy_vec16(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64) attributes {llvm.passthrough = ["no-builtins"]} {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %end = arith.subi %n, %c64 : i64
    scf.for %o = %c0 to %end step %c64 : i64 {
      %s = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @mov64(%d, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %s = llvm.getelementptr %src[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.getelementptr %dst[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @mov64(%d, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  func.func private @mov64(%d: !llvm.ptr, %s: !llvm.ptr) attributes {llvm.passthrough = ["no-builtins"]} {
    %s1 = llvm.getelementptr %s[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %s2 = llvm.getelementptr %s[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %s3 = llvm.getelementptr %s[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %a = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %b = llvm.load %s1 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %c = llvm.load %s2 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %e = llvm.load %s3 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %d1 = llvm.getelementptr %d[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %d2 = llvm.getelementptr %d[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %d3 = llvm.getelementptr %d[48] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %a, %d {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %b, %d1 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %c, %d2 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %e, %d3 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    return
  }

  // n > 64 with AVX: 128 bytes per step in 32-byte registers, then the
  // last 128 bytes (or the n - 64 remaining of a short copy) from the end.
  llvm.func internal @copy_vec32(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64) attributes {passthrough = ["no-builtins"], target_features = #llvm.target_features<["+avx"]>} {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %short = arith.cmpi ule, %n, %c128 : i64
    scf.if %short {
      // 64 < n <= 128: [0, 64) and [n - 64, n), loads first.
      %e = arith.subi %n, %c64 : i64
      %se = llvm.getelementptr %src[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %se1 = llvm.getelementptr %se[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %s1 = llvm.getelementptr %src[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %a = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
      %b = llvm.load %s1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
      %c = llvm.load %se {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
      %d = llvm.load %se1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
      %de = llvm.getelementptr %dst[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %de1 = llvm.getelementptr %de[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %d1 = llvm.getelementptr %dst[32] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %a, %dst {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
      llvm.store %b, %d1 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
      llvm.store %c, %de {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
      llvm.store %d, %de1 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    } else {
      %end = arith.subi %n, %c128 : i64
      %m31 = arith.constant 31 : i64
      %di = llvm.ptrtoint %dst : !llvm.ptr to i64
      %neg = arith.subi %c0, %di : i64
      %head = arith.andi %neg, %m31 : i64
      %unaligned = arith.cmpi ne, %head, %c0 : i64
      scf.if %unaligned {
        %first = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
        llvm.store %first, %dst {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
      }
      scf.for %o = %head to %end step %c128 : i64 {
        %s = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @mov128(%d, %s) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      %s = llvm.getelementptr %src[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.getelementptr %dst[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.call @mov128(%d, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    llvm.return
  }

  llvm.func internal @mov128(%d: !llvm.ptr, %s: !llvm.ptr) attributes {passthrough = ["no-builtins"], target_features = #llvm.target_features<["+avx"]>} {
    %s1 = llvm.getelementptr %s[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %s2 = llvm.getelementptr %s[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %s3 = llvm.getelementptr %s[96] : (!llvm.ptr) -> !llvm.ptr, i8
    %a = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %b = llvm.load %s1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %c = llvm.load %s2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %e = llvm.load %s3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
    %d1 = llvm.getelementptr %d[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %d2 = llvm.getelementptr %d[64] : (!llvm.ptr) -> !llvm.ptr, i8
    %d3 = llvm.getelementptr %d[96] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %a, %d {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %b, %d1 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %c, %d2 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.store %e, %d3 {alignment = 1 : i64} : vector<4xi64>, !llvm.ptr
    llvm.return
  }

  llvm.func internal @stream_pairs(%dst: !llvm.ptr, %src: !llvm.ptr, %head: i64, %end: i64) -> i64 attributes {passthrough = ["no-builtins"], target_features = #llvm.target_features<["+avx"]>} {
    %c64 = arith.constant 64 : i64
    %page = arith.constant 4096 : i64
    %pair = arith.constant 8192 : i64
    %mask = arith.constant -8192 : i64
    %len = arith.subi %end, %head : i64
    %full = arith.andi %len, %mask : i64
    %stop = arith.addi %head, %full : i64
    scf.for %base = %head to %stop step %pair : i64 {
      %next = arith.addi %base, %page : i64
      scf.for %i = %base to %next step %c64 : i64 {
        %s = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s1 = llvm.getelementptr %s[32] : (!llvm.ptr) -> !llvm.ptr, i8
        %s2 = llvm.getelementptr %s[4096] : (!llvm.ptr) -> !llvm.ptr, i8
        %s3 = llvm.getelementptr %s[4128] : (!llvm.ptr) -> !llvm.ptr, i8
        %a = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
        %b = llvm.load %s1 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
        %c = llvm.load %s2 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
        %e = llvm.load %s3 {alignment = 1 : i64} : !llvm.ptr -> vector<4xi64>
        %d = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d1 = llvm.getelementptr %d[32] : (!llvm.ptr) -> !llvm.ptr, i8
        %d2 = llvm.getelementptr %d[4096] : (!llvm.ptr) -> !llvm.ptr, i8
        %d3 = llvm.getelementptr %d[4128] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %a, %d {alignment = 32 : i64, nontemporal} : vector<4xi64>, !llvm.ptr
        llvm.store %b, %d1 {alignment = 32 : i64, nontemporal} : vector<4xi64>, !llvm.ptr
        llvm.store %c, %d2 {alignment = 32 : i64, nontemporal} : vector<4xi64>, !llvm.ptr
        llvm.store %e, %d3 {alignment = 32 : i64, nontemporal} : vector<4xi64>, !llvm.ptr
      }
    }
    llvm.return %stop : i64
  }

  func.func private @copy_nt(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64, %avx: i1) attributes {llvm.passthrough = ["no-builtins"]} {
    %c0 = arith.constant 0 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %m64 = arith.constant -64 : i64
    %di = llvm.ptrtoint %dst : !llvm.ptr to i64
    %neg = arith.subi %c0, %di : i64
    %head = arith.andi %neg, %c63 : i64
    %prefix = arith.cmpi ne, %head, %c0 : i64
    scf.if %prefix {
      func.call @mov64(%dst, %src) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    %rem = arith.subi %n, %head : i64
    %whole = arith.andi %rem, %m64 : i64
    %end = arith.addi %head, %whole : i64
    %start = scf.if %avx -> (i64) {
      %stop = llvm.call @stream_pairs(%dst, %src, %head, %end) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %stop : i64
    } else {
      scf.yield %head : i64
    }
    scf.for %o = %start to %end step %c64 : i64 {
      %s = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %s1 = llvm.getelementptr %s[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %s2 = llvm.getelementptr %s[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %s3 = llvm.getelementptr %s[48] : (!llvm.ptr) -> !llvm.ptr, i8
      %a = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %b = llvm.load %s1 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %c = llvm.load %s2 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %e = llvm.load %s3 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %d1 = llvm.getelementptr %d[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %d2 = llvm.getelementptr %d[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %d3 = llvm.getelementptr %d[48] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %a, %d {alignment = 16 : i64, nontemporal} : vector<2xi64>, !llvm.ptr
      llvm.store %b, %d1 {alignment = 16 : i64, nontemporal} : vector<2xi64>, !llvm.ptr
      llvm.store %c, %d2 {alignment = 16 : i64, nontemporal} : vector<2xi64>, !llvm.ptr
      llvm.store %e, %d3 {alignment = 16 : i64, nontemporal} : vector<2xi64>, !llvm.ptr
    }
    native.fence store
    %suffix = arith.cmpi ne, %end, %n : i64
    scf.if %suffix {
      %last = arith.subi %n, %c64 : i64
      %s = llvm.getelementptr %src[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.getelementptr %dst[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @mov64(%d, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func private @bulk_path(%n: i64, %rep: i64, %footprint: i64, %f: i64) -> (i1, i1) {
    %c0 = arith.constant 0 : i64
    %ermsb = layout.constant @CPUF_ERMS
    %e = arith.andi %f, %ermsb : i64
    %erms = arith.cmpi ne, %e, %c0 : i64
    %ntp = llvm.mlir.addressof @mem_nt_threshold : !llvm.ptr
    %nt = llvm.load %ntp {alignment = 8 : i64} : !llvm.ptr -> i64
    %stream = arith.cmpi uge, %footprint, %nt : i64
    %cached = arith.cmpi ult, %footprint, %nt : i64
    %long = arith.cmpi uge, %n, %rep : i64
    %fast = arith.andi %erms, %long : i1
    %use_rep = arith.andi %fast, %cached : i1
    return %use_rep, %stream : i1, i1
  }

  func.func @memcpy(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> !llvm.ptr attributes {llvm.passthrough = ["no-builtins"]} {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %small = arith.cmpi ule, %n, %c16 : i64
    %mid = arith.cmpi ule, %n, %c64 : i64
    cf.cond_br %small, ^small, ^notsmall
  ^small:
    func.call @copy_small(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %dst : !llvm.ptr
  ^notsmall:
    cf.cond_br %mid, ^mid, ^bulk
  ^mid:
    func.call @copy_mid(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return %dst : !llvm.ptr
  ^bulk:
    %f = func.call @cpu_features() : () -> i64
    %avxb = layout.constant @CPUF_AVX
    %a = arith.andi %f, %avxb : i64
    %avx = arith.cmpi ne, %a, %c0 : i64
    %t16 = arith.constant 2048 : i64
    %t32 = arith.constant 4096 : i64
    %rep = arith.select %avx, %t32, %t16 : i64
    %footprint = arith.addi %n, %n : i64
    %isrep, %isnt = func.call @bulk_path(%n, %rep, %footprint, %f) : (i64, i64, i64, i64) -> (i1, i1)
    cf.cond_br %isrep, ^rep, ^vec
  ^rep:
    native.rep_movsb %dst, %src, %n
    return %dst : !llvm.ptr
  ^vec:
    cf.cond_br %isnt, ^nt, ^loop
  ^nt:
    func.call @copy_nt(%dst, %src, %n, %avx) : (!llvm.ptr, !llvm.ptr, i64, i1) -> ()
    return %dst : !llvm.ptr
  ^loop:
    scf.if %avx {
      llvm.call @copy_vec32(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    } else {
      func.call @copy_vec16(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    return %dst : !llvm.ptr
  }

  // Overlap-safe copy.  Buffers that do not overlap, and any n <= 64
  // (copy_small and copy_mid load everything before they store), take
  // memcpy's paths, as glibc's memmove-vec-unaligned-erms does;
  // overlapping ones are copied a word at a time, backwards when dst lies
  // inside (src, src + n).
  func.func @memmove(%dst: !llvm.ptr, %src: !llvm.ptr, %n: i64) -> !llvm.ptr attributes {llvm.passthrough = ["no-builtins"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %di = llvm.ptrtoint %dst : !llvm.ptr to i64
    %si = llvm.ptrtoint %src : !llvm.ptr to i64
    %gap = arith.subi %di, %si : i64
    %rgap = arith.subi %si, %di : i64
    %clear0 = arith.cmpi uge, %gap, %n : i64
    %clear1 = arith.cmpi uge, %rgap, %n : i64
    %apart = arith.andi %clear0, %clear1 : i1
    %tiny = arith.cmpi ule, %n, %c64 : i64
    %direct = arith.ori %apart, %tiny : i1
    cf.cond_br %direct, ^copy, ^overlap
  ^copy:
    %cp = func.call @memcpy(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %dst : !llvm.ptr
  ^overlap:
    %above = arith.cmpi ugt, %di, %si : i64
    %near = arith.cmpi ult, %gap, %n : i64
    %backward = arith.andi %above, %near : i1
    %words = arith.divui %n, %c8 : i64
    %done = arith.muli %words, %c8 : i64
    scf.if %backward {
      %rem = arith.subi %n, %done : i64
      scf.for %k = %c0 to %rem step %c1 : i64 {
        %r = arith.subi %n, %k : i64
        %i = arith.subi %r, %c1 : i64
        %s = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %s : !llvm.ptr -> i8
        llvm.store %v, %d : i8, !llvm.ptr
      }
      scf.for %k = %c0 to %words step %c1 : i64 {
        %r = arith.subi %words, %k : i64
        %w = arith.subi %r, %c1 : i64
        %o = arith.muli %w, %c8 : i64
        %s = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> i64
        llvm.store %v, %d {alignment = 1 : i64} : i64, !llvm.ptr
      }
    } else {
      scf.for %w = %c0 to %words step %c1 : i64 {
        %o = arith.muli %w, %c8 : i64
        %s = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %s {alignment = 1 : i64} : !llvm.ptr -> i64
        llvm.store %v, %d {alignment = 1 : i64} : i64, !llvm.ptr
      }
      scf.for %i = %done to %n step %c1 : i64 {
        %s = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %d = llvm.getelementptr %dst[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %s : !llvm.ptr -> i8
        llvm.store %v, %d : i8, !llvm.ptr
      }
    }
    return %dst : !llvm.ptr
  }

  // Fills [d, d + n) with the 16-byte pattern v: n <= 16 by two
  // overlapping scalar stores, 16 < n <= 64 by vectors from both ends,
  // longer by 64-byte steps and the last 64 bytes from the end; streaming
  // stores (MOVNTDQ + SFENCE) from the non-temporal threshold on.
  func.func private @fill_vec(%d: !llvm.ptr, %v: vector<2xi64>, %n: i64, %stream: i1) attributes {llvm.passthrough = ["no-builtins"]} {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %end = arith.subi %n, %c64 : i64
    scf.if %stream {
      func.call @put64(%d, %v) : (!llvm.ptr, vector<2xi64>) -> ()
      %m64 = arith.constant -64 : i64
      %di = llvm.ptrtoint %d : !llvm.ptr to i64
      %up = arith.addi %di, %c64 : i64
      %al = arith.andi %up, %m64 : i64
      %head = arith.subi %al, %di : i64
      scf.for %o = %head to %end step %c64 : i64 {
        %p = llvm.getelementptr %d[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p1 = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i8
        %p2 = llvm.getelementptr %p[32] : (!llvm.ptr) -> !llvm.ptr, i8
        %p3 = llvm.getelementptr %p[48] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %v, %p {alignment = 16 : i64, nontemporal} : vector<2xi64>, !llvm.ptr
        llvm.store %v, %p1 {alignment = 16 : i64, nontemporal} : vector<2xi64>, !llvm.ptr
        llvm.store %v, %p2 {alignment = 16 : i64, nontemporal} : vector<2xi64>, !llvm.ptr
        llvm.store %v, %p3 {alignment = 16 : i64, nontemporal} : vector<2xi64>, !llvm.ptr
      }
      native.fence store
    } else {
      scf.for %o = %c0 to %end step %c64 : i64 {
        %p = llvm.getelementptr %d[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @put64(%p, %v) : (!llvm.ptr, vector<2xi64>) -> ()
      }
    }
    %p = llvm.getelementptr %d[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @put64(%p, %v) : (!llvm.ptr, vector<2xi64>) -> ()
    return
  }

  func.func private @put64(%p: !llvm.ptr, %v: vector<2xi64>) attributes {llvm.passthrough = ["no-builtins"]} {
    %p1 = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %p[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %p3 = llvm.getelementptr %p[48] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %v, %p {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %v, %p1 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %v, %p2 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %v, %p3 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    return
  }

  func.func @memset(%dst: !llvm.ptr, %v: i8, %n: i64) -> !llvm.ptr attributes {llvm.passthrough = ["no-builtins"]} {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %b = arith.extui %v : i8 to i64
    %splat = arith.constant 72340172838076673 : i64
    %w = arith.muli %b, %splat : i64
    %small = arith.cmpi ule, %n, %c16 : i64
    %mid = arith.cmpi ule, %n, %c64 : i64
    cf.cond_br %small, ^small, ^notsmall
  ^small:
    %ge8 = arith.cmpi uge, %n, %c8 : i64
    %ge4 = arith.cmpi uge, %n, %c4 : i64
    %ge2 = arith.cmpi uge, %n, %c2 : i64
    %ge1 = arith.cmpi uge, %n, %c1 : i64
    scf.if %ge8 {
      %o = arith.subi %n, %c8 : i64
      %d2 = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %w, %dst {alignment = 1 : i64} : i64, !llvm.ptr
      llvm.store %w, %d2 {alignment = 1 : i64} : i64, !llvm.ptr
    } else {
      scf.if %ge4 {
        %o = arith.subi %n, %c4 : i64
        %d2 = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %w4 = arith.trunci %w : i64 to i32
        llvm.store %w4, %dst {alignment = 1 : i64} : i32, !llvm.ptr
        llvm.store %w4, %d2 {alignment = 1 : i64} : i32, !llvm.ptr
      } else {
        scf.if %ge2 {
          %o = arith.subi %n, %c2 : i64
          %d2 = llvm.getelementptr %dst[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %w2 = arith.trunci %w : i64 to i16
          llvm.store %w2, %dst {alignment = 1 : i64} : i16, !llvm.ptr
          llvm.store %w2, %d2 {alignment = 1 : i64} : i16, !llvm.ptr
        } else {
          scf.if %ge1 {
            llvm.store %v, %dst : i8, !llvm.ptr
          }
        }
      }
    }
    return %dst : !llvm.ptr
  ^notsmall:
    %vec = vector.broadcast %w : i64 to vector<2xi64>
    cf.cond_br %mid, ^mid, ^bulk
  ^mid:
    %e16 = arith.subi %n, %c16 : i64
    %big = arith.cmpi ugt, %n, %c32 : i64
    %e32 = arith.subi %n, %c32 : i64
    %z = arith.constant 0 : i64
    %o2 = arith.select %big, %c16, %z : i64
    %o3 = arith.select %big, %e32, %e16 : i64
    %d1 = llvm.getelementptr %dst[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d2 = llvm.getelementptr %dst[%o3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d3 = llvm.getelementptr %dst[%e16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %vec, %dst {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %vec, %d1 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %vec, %d2 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    llvm.store %vec, %d3 {alignment = 1 : i64} : vector<2xi64>, !llvm.ptr
    return %dst : !llvm.ptr
  ^bulk:
    // REP STOSB from 2048 bytes (glibc's rep_stosb_threshold).
    %rep = arith.constant 2048 : i64
    %f = func.call @cpu_features() : () -> i64
    %isrep, %isnt = func.call @bulk_path(%n, %rep, %n, %f) : (i64, i64, i64, i64) -> (i1, i1)
    cf.cond_br %isrep, ^rep, ^vecfill
  ^rep:
    native.rep_stosb %dst, %v, %n
    return %dst : !llvm.ptr
  ^vecfill:
    func.call @fill_vec(%dst, %vec, %n, %isnt) : (!llvm.ptr, vector<2xi64>, i64, i1) -> ()
    return %dst : !llvm.ptr
  }

  // memset of the part [dst, dst + n) of a fill of `total` bytes split
  // among tasks (mm/heap.mlir zero_bulk's 2 MiB stripes): streaming
  // stores when the whole fill reaches mem_nt_threshold, though one part
  // alone does not; memset's own paths otherwise.
  func.func @memset_part(%dst: !llvm.ptr, %v: i8, %n: i64, %total: i64) attributes {llvm.passthrough = ["no-builtins"]} {
    %c64 = arith.constant 64 : i64
    %ntp = llvm.mlir.addressof @mem_nt_threshold : !llvm.ptr
    %nt = llvm.load %ntp {alignment = 8 : i64} : !llvm.ptr -> i64
    %big = arith.cmpi uge, %total, %nt : i64
    %long = arith.cmpi ugt, %n, %c64 : i64
    %stream = arith.andi %big, %long : i1
    scf.if %stream {
      %b = arith.extui %v : i8 to i64
      %splat = arith.constant 72340172838076673 : i64
      %w = arith.muli %b, %splat : i64
      %vec = vector.broadcast %w : i64 to vector<2xi64>
      %t = arith.constant true
      func.call @fill_vec(%dst, %vec, %n, %t) : (!llvm.ptr, vector<2xi64>, i64, i1) -> ()
    } else {
      %r = func.call @memset(%dst, %v, %n) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    }
    return
  }

  // Difference of the first differing bytes (unsigned), 0 if equal.
  func.func @memcmp(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i32 attributes {llvm.passthrough = ["no-builtins"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %words = arith.divui %n, %c8 : i64
    // Index of the first differing word, or `words`.
    %w = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %words : i64
      %same = scf.if %more -> (i1) {
        %o = arith.muli %i, %c8 : i64
        %pa = llvm.getelementptr %a[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pb = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %va = llvm.load %pa {alignment = 1 : i64} : !llvm.ptr -> i64
        %vb = llvm.load %pb {alignment = 1 : i64} : !llvm.ptr -> i64
        %eq = arith.cmpi eq, %va, %vb : i64
        scf.yield %eq : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%same) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %inword = arith.cmpi ult, %w, %words : i64
    %wo = arith.muli %w, %c8 : i64
    // First differing byte: inside word w, else scanned in the tail.
    %pos = scf.if %inword -> (i64) {
      %pa = llvm.getelementptr %a[%wo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %b[%wo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %va = llvm.load %pa {alignment = 1 : i64} : !llvm.ptr -> i64
      %vb = llvm.load %pb {alignment = 1 : i64} : !llvm.ptr -> i64
      %x = arith.xori %va, %vb : i64
      %tz = math.cttz %x : i64
      %byte = arith.shrui %tz, %c3 : i64
      %p = arith.addi %wo, %byte : i64
      scf.yield %p : i64
    } else {
      %t = scf.while (%i = %wo) : (i64) -> i64 {
        %more = arith.cmpi ult, %i, %n : i64
        %same = scf.if %more -> (i1) {
          %pa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %va = llvm.load %pa : !llvm.ptr -> i8
          %vb = llvm.load %pb : !llvm.ptr -> i8
          %eq = arith.cmpi eq, %va, %vb : i8
          scf.yield %eq : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%same) %i : i64
      } do {
      ^bb0(%i: i64):
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      }
      scf.yield %t : i64
    }
    %end = arith.cmpi uge, %pos, %n : i64
    %d = scf.if %end -> (i32) {
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    } else {
      %pa = llvm.getelementptr %a[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %pb = llvm.getelementptr %b[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %va = llvm.load %pa : !llvm.ptr -> i8
      %vb = llvm.load %pb : !llvm.ptr -> i8
      %xa = arith.extui %va : i8 to i32
      %xb = arith.extui %vb : i8 to i32
      %diff = arith.subi %xa, %xb : i32
      scf.yield %diff : i32
    }
    return %d : i32
  }

  // Kept out of line: its aligned word loads may read past the terminator
  // (never past the page), which is only sound on an opaque pointer.
  func.func @strlen(%s: !llvm.ptr) -> i64 attributes {llvm.passthrough = ["no-builtins", "noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %z8 = arith.constant 0 : i8
    %si = llvm.ptrtoint %s : !llvm.ptr to i64
    // Bytes up to alignment: (i, found).
    %head:2 = scf.while (%i = %c0) : (i64) -> (i64, i1) {
      %a = arith.addi %si, %i : i64
      %mis = arith.andi %a, %c7 : i64
      %unaligned = arith.cmpi ne, %mis, %c0 : i64
      %r:2 = scf.if %unaligned -> (i1, i1) {
        %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %p : !llvm.ptr -> i8
        %nul = arith.cmpi eq, %v, %z8 : i8
        %t = arith.constant true
        %go = arith.xori %nul, %t : i1
        scf.yield %go, %nul : i1, i1
      } else {
        %f = arith.constant false
        scf.yield %f, %f : i1, i1
      }
      scf.condition(%r#0) %i, %r#1 : i64, i1
    } do {
    ^bb0(%i: i64, %found: i1):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %n = scf.if %head#1 -> (i64) {
      scf.yield %head#0 : i64
    } else {
      %zero = arith.constant 0 : i8
      %w:2 = scf.while (%i = %head#0) : (i64) -> (i64, i64) {
        %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> i64
        %m = llvm.call @swar_eq8(%v, %zero) : (i64, i8) -> i64
        %none = arith.cmpi eq, %m, %c0 : i64
        scf.condition(%none) %i, %m : i64, i64
      } do {
      ^bb0(%i: i64, %m: i64):
        %i8 = arith.addi %i, %c8 : i64
        scf.yield %i8 : i64
      }
      %tz = math.cttz %w#1 : i64
      %byte = arith.shrui %tz, %c3 : i64
      %len = arith.addi %w#0, %byte : i64
      scf.yield %len : i64
    }
    return %n : i64
  }
}
