// Boot command line (the PVH start info's cmdline_paddr: QEMU -append).
//
// Design: system_init copies the NUL-terminated string once into a static
// buffer before the page allocator can reuse the memory it lives in; the
// command line is then read-only, so lookups need no lock.  It is a list of
// words separated by spaces; a word "key=value" binds key.
//
// The start info is @hvm_start_info (guest/layout/boot.mlir).
//
//   boot_cmdline_init(start_info_paddr)   copies at most 1023 bytes
//   boot_cmdline(len_out) -> ptr          the whole command line (NUL-
//       terminated) and its length
//   boot_arg(key, keylen, len_out) -> ptr  the value of the first word
//       "key=value" (not NUL-terminated, length in *len_out), null when no
//       word binds key.  O(command line length).
//   boot_arg_num(key, keylen, dflt) -> i64  the integer part of a decimal
//       "key=value" (lib/parse/decbin.mlir f64_parse: e.g. 50, 2.5, 1e4),
//       dflt when absent, malformed, negative or not below 2^53 (where
//       doubles stop holding every integer).  O(command line length).
module {
  llvm.func @f64_parse(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal @line(dense<0> : tensor<1024xi8>) {alignment = 8 : i64} : !llvm.array<1024 x i8>
  llvm.mlir.global internal @line_len(0 : i64) {alignment = 8 : i64} : i64

  func.func @boot_cmdline_init(%si: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cap = arith.constant 1023 : i64
    %sp = llvm.inttoptr %si : i64 to !llvm.ptr
    %magic = layout.load %sp, @hvm_start_info::@magic : !llvm.ptr -> i32
    %want64 = layout.constant @HVM_START_MAGIC
    %want = arith.trunci %want64 : i64 to i32
    %good = arith.cmpi eq, %magic, %want : i32
    %pa = scf.if %good -> (i64) {
      %v = layout.load %sp, @hvm_start_info::@cmdline_paddr : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    %src = llvm.inttoptr %pa : i64 to !llvm.ptr
    %buf = llvm.mlir.addressof @line : !llvm.ptr
    %has = arith.cmpi ne, %pa, %c0 : i64
    %n = scf.if %has -> (i64) {
      %z = arith.constant 0 : i8
      %len = scf.while (%i = %c0) : (i64) -> i64 {
        %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %more = arith.cmpi ne, %b, %z : i8
        %room = arith.cmpi ult, %i, %cap : i64
        %go = arith.andi %more, %room : i1
        scf.condition(%go) %i : i64
      } do {
      ^bb0(%i: i64):
        %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %b, %q : i8, !llvm.ptr
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      }
      scf.yield %len : i64
    } else {
      scf.yield %c0 : i64
    }
    %lg = llvm.mlir.addressof @line_len : !llvm.ptr
    llvm.store %n, %lg : i64, !llvm.ptr
    return
  }

  func.func @boot_cmdline(%len_out: !llvm.ptr) -> !llvm.ptr {
    %lg = llvm.mlir.addressof @line_len : !llvm.ptr
    %n = llvm.load %lg : !llvm.ptr -> i64
    llvm.store %n, %len_out : i64, !llvm.ptr
    %buf = llvm.mlir.addressof @line : !llvm.ptr
    return %buf : !llvm.ptr
  }

  // Scans word by word: a word starts at %i, ends at the next space or
  // the end; it binds key when it is longer than keylen, starts with key
  // and has '=' right after it.
  func.func @boot_arg(%key: !llvm.ptr, %keylen: i64, %len_out: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %space = arith.constant 32 : i8
    %eq = arith.constant 61 : i8
    %m1 = arith.constant -1 : i64
    %buf = llvm.mlir.addressof @line : !llvm.ptr
    %lg = llvm.mlir.addressof @line_len : !llvm.ptr
    %n = llvm.load %lg : !llvm.ptr -> i64
    // (word start, value offset or -1, value length)
    %res:3 = scf.while (%i = %c0, %vo = %m1, %vl = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      %none = arith.cmpi slt, %vo, %c0 : i64
      %go = arith.andi %more, %none : i1
      scf.condition(%go) %i, %vo, %vl : i64, i64, i64
    } do {
    ^bb0(%i: i64, %vo0: i64, %vl0: i64):
      // End of the word starting at %i.
      %end = scf.while (%j = %i) : (i64) -> i64 {
        %in = arith.cmpi ult, %j, %n : i64
        %c = scf.if %in -> (i1) {
          %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %ns = arith.cmpi ne, %b, %space : i8
          scf.yield %ns : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%c) %j : i64
      } do {
      ^bb0(%j: i64):
        %j1 = arith.addi %j, %c1 : i64
        scf.yield %j1 : i64
      }
      %wlen = arith.subi %end, %i : i64
      %long = arith.cmpi ugt, %wlen, %keylen : i64
      %hit = scf.if %long -> (i1) {
        %ep = arith.addi %i, %keylen : i64
        %epp = llvm.getelementptr %buf[%ep] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %eb = llvm.load %epp : !llvm.ptr -> i8
        %iseq = arith.cmpi eq, %eb, %eq : i8
        %same = scf.for %k = %c0 to %keylen step %c1 iter_args(%acc = %iseq) -> (i1) : i64 {
          %ik = arith.addi %i, %k : i64
          %ap = llvm.getelementptr %buf[%ik] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %kp = llvm.getelementptr %key[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %a = llvm.load %ap : !llvm.ptr -> i8
          %b = llvm.load %kp : !llvm.ptr -> i8
          %e = arith.cmpi eq, %a, %b : i8
          %r = arith.andi %acc, %e : i1
          scf.yield %r : i1
        }
        scf.yield %same : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %vstart = arith.addi %i, %keylen : i64
      %vstart1 = arith.addi %vstart, %c1 : i64
      %vlen = arith.subi %end, %vstart1 : i64
      %vo = arith.select %hit, %vstart1, %vo0 : i64
      %vl = arith.select %hit, %vlen, %vl0 : i64
      %next = arith.addi %end, %c1 : i64
      scf.yield %next, %vo, %vl : i64, i64, i64
    }
    %found = arith.cmpi sge, %res#1, %c0 : i64
    %vp = llvm.getelementptr %buf[%res#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %null = llvm.mlir.zero : !llvm.ptr
    %out = arith.select %found, %vp, %null : !llvm.ptr
    %len = arith.select %found, %res#2, %c0 : i64
    llvm.store %len, %len_out : i64, !llvm.ptr
    return %out : !llvm.ptr
  }

  func.func @boot_arg_num(%key: !llvm.ptr, %keylen: i64, %dflt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %zero = arith.constant 0.0 : f64
    %lim = arith.constant 9007199254740992.0 : f64
    %null = llvm.mlir.zero : !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %out = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
    %v = func.call @boot_arg(%key, %keylen, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %v, %null : !llvm.ptr
    %r = scf.if %has -> (i64) {
      %n = llvm.load %lenp : !llvm.ptr -> i64
      %e = llvm.call @f64_parse(%v, %n, %c0, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %f = llvm.load %out : !llvm.ptr -> f64
      %ge = arith.cmpf oge, %f, %zero : f64
      %lt = arith.cmpf olt, %f, %lim : f64
      %inr = arith.andi %ge, %lt : i1
      %good = arith.andi %ok, %inr : i1
      %fs = arith.select %good, %f, %zero : f64
      %i = arith.fptoui %fs : f64 to i64
      %x = arith.select %good, %i, %dflt : i64
      scf.yield %x : i64
    } else {
      scf.yield %dflt : i64
    }
    return %r : i64
  }
}
