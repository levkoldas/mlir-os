// Kernel symbol lookup for symbolic stack traces (spec 22.4), the guest
// half of `r0-gen ksyms` (compiler/tools/r0-gen): a kallsyms-style table
// (Linux kernel/kallsyms.c) of every text symbol of the linked image,
// sorted by address, in the output section .ksyms (from __ksyms) that
// build/linker.ld places behind the loaded sections:
//   [0, 8)                 n, the number of symbols (0: empty table)
//   [8, 8 + 8n)            i64 addresses, ascending
//   [8 + 8n, 8 + 12n)      i32 name offsets into the blob
//   [8 + 12n, ...)         NUL-terminated names
// The link reserves the section zero-filled and build.sh writes the table
// into the linked image (so its size never moves code and the image is
// linked once); the count makes the table self-describing.
// A symbol covers the addresses up to the next symbol (the last one up to
// __text_end), so padding between functions resolves to the function
// before it, as in kallsyms.  Lookup is a binary search, O(log n), with no
// lock and no allocation: the panic report (core/idt.mlir) uses it.
//
// Stack walk.  Every function keeps a frame pointer (llc
// -frame-pointer=all, build/build.sh): [rbp] is the caller's rbp and
// [rbp + 8] the return address.  ksym_walk follows that chain and never
// faults: a frame pointer is accepted only when it is 8-aligned, lies with
// its two words inside a kernel stack (the kernel-stack region of
// guest/layout/kstack.mlir or the boot stack r0_boot_stack ..
// r0_boot_stack_top) and both words are mapped (paging_translate); the
// next frame must lie strictly above, at most KSTACK_MAX bytes higher.  A
// return into an interrupt stub (symbol r0_isr_*) means the next frame is
// the stub's: its "return address" is the interrupted rip of the
// @irq_frame above it.  O(frames * (page walk + log n)).
module {
  llvm.mlir.global external @__ksyms() : i8
  llvm.mlir.global external @__text_end() : i8
  llvm.mlir.global external @r0_boot_stack() : i8
  llvm.mlir.global external @r0_boot_stack_top() : i8
  llvm.mlir.global internal constant @isr_prefix("r0_isr_\00")

  llvm.func @paging_translate(i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32

  // Name of the symbol containing text address `addr` (NUL-terminated, in
  // the image) and addr's offset from it in *off; null (and *off = 0) for
  // an address outside the image's text.
  func.func @ksym_lookup(%addr: i64, %off: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %kp = llvm.mlir.addressof @__ksyms : !llvm.ptr
    %tp = llvm.mlir.addressof @__text_end : !llvm.ptr
    %te = llvm.ptrtoint %tp : !llvm.ptr to i64
    %n = llvm.load %kp : !llvm.ptr -> i64
    %ap = llvm.getelementptr %kp[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %op = llvm.getelementptr %ap[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %np = llvm.getelementptr %op[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    llvm.store %c0, %off : i64, !llvm.ptr
    %some = arith.cmpi ne, %n, %c0 : i64
    %r = scf.if %some -> (!llvm.ptr) {
      %first = llvm.load %ap : !llvm.ptr -> i64
      %ge = arith.cmpi uge, %addr, %first : i64
      %lt = arith.cmpi ult, %addr, %te : i64
      %in = arith.andi %ge, %lt : i1
      %r2 = scf.if %in -> (!llvm.ptr) {
        // Invariant: addrs[lo] <= addr < addrs[hi] (addrs[n] = infinity).
        %res:2 = scf.while (%lo = %c0, %hi = %n) : (i64, i64) -> (i64, i64) {
          %w = arith.subi %hi, %lo : i64
          %more = arith.cmpi ugt, %w, %c1 : i64
          scf.condition(%more) %lo, %hi : i64, i64
        } do {
        ^bb0(%lo1: i64, %hi1: i64):
          %s = arith.addi %lo1, %hi1 : i64
          %mid = arith.shrui %s, %c1 : i64
          %mp = llvm.getelementptr %ap[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %mv = llvm.load %mp : !llvm.ptr -> i64
          %le = arith.cmpi ule, %mv, %addr : i64
          %lo2 = arith.select %le, %mid, %lo1 : i64
          %hi2 = arith.select %le, %hi1, %mid : i64
          scf.yield %lo2, %hi2 : i64, i64
        }
        %sp = llvm.getelementptr %ap[%res#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %sv = llvm.load %sp : !llvm.ptr -> i64
        %d = arith.subi %addr, %sv : i64
        llvm.store %d, %off : i64, !llvm.ptr
        %pp = llvm.getelementptr %op[%res#0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %no = llvm.load %pp : !llvm.ptr -> i32
        %no64 = arith.extui %no : i32 to i64
        %name = llvm.getelementptr %np[%no64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        scf.yield %name : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // [lo, hi) is the range a and a + 16 must fall in.
  func.func private @inside(%a: i64, %lo: i64, %hi: i64) -> i1 {
    %c16 = arith.constant 16 : i64
    %e = arith.addi %a, %c16 : i64
    %ge = arith.cmpi uge, %a, %lo : i64
    %le = arith.cmpi ule, %e, %hi : i64
    %r = arith.andi %ge, %le : i1
    return %r : i1
  }

  // f is a frame pointer whose two words may be read.
  func.func private @frame_ok(%f: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %page = arith.constant 4096 : i64
    %neg = arith.constant -1 : i64
    %false = arith.constant false
    %low = arith.andi %f, %c7 : i64
    %aligned = arith.cmpi eq, %low, %c0 : i64
    %kb = layout.constant @KSTACK_BASE
    %slots = layout.constant @KSTACK_SLOTS
    %spages = layout.constant @KSTACK_SLOT_PAGES
    %np = arith.muli %slots, %spages : i64
    %nb = arith.muli %np, %page : i64
    %ke = arith.addi %kb, %nb : i64
    %bs = llvm.mlir.addressof @r0_boot_stack : !llvm.ptr
    %bt = llvm.mlir.addressof @r0_boot_stack_top : !llvm.ptr
    %bsi = llvm.ptrtoint %bs : !llvm.ptr to i64
    %bti = llvm.ptrtoint %bt : !llvm.ptr to i64
    %ink = func.call @inside(%f, %kb, %ke) : (i64, i64, i64) -> i1
    %inb = func.call @inside(%f, %bsi, %bti) : (i64, i64, i64) -> i1
    %stack = arith.ori %ink, %inb : i1
    %cand = arith.andi %aligned, %stack : i1
    %r = scf.if %cand -> (i1) {
      %p0 = llvm.call @paging_translate(%f) : (i64) -> i64
      %f8 = arith.addi %f, %c8 : i64
      %p1 = llvm.call @paging_translate(%f8) : (i64) -> i64
      %m0 = arith.cmpi ne, %p0, %neg : i64
      %m1 = arith.cmpi ne, %p1, %neg : i64
      %m = arith.andi %m0, %m1 : i1
      scf.yield %m : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Return address ret lies in an interrupt stub.
  func.func private @in_stub(%ret: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %z32 = arith.constant 0 : i32
    %false = arith.constant false
    %offp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %name = func.call @ksym_lookup(%ret, %offp) : (i64, !llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %name, %z : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %pre = llvm.mlir.addressof @isr_prefix : !llvm.ptr
      %c = llvm.call @memcmp(%name, %pre, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      scf.yield %false : i1
    }
    return %r : i1
  }

  // Return addresses of the frame chain from frame pointer fp, innermost
  // first, into out[0 .. max); returns how many.
  func.func @ksym_walk(%fp: i64, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %true = arith.constant true
    %false = arith.constant false
    %step = layout.constant @KSTACK_MAX
    %ripo0 = layout.offset @irq_frame::@rip
    %ripo = arith.addi %ripo0, %c8 : i64
    %res:4 = scf.while (%f = %fp, %n = %c0, %stub = %false, %go = %true) : (i64, i64, i1, i1) -> (i64, i64, i1, i1) {
      %room = arith.cmpi ult, %n, %max : i64
      %g = arith.andi %go, %room : i1
      %ok = scf.if %g -> (i1) {
        %v = func.call @frame_ok(%f) : (i64) -> i1
        scf.yield %v : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%ok) %f, %n, %stub, %go : i64, i64, i1, i1
    } do {
    ^bb0(%f1: i64, %n1: i64, %stub1: i1, %go1: i1):
      %fptr = llvm.inttoptr %f1 : i64 to !llvm.ptr
      %next = llvm.load %fptr : !llvm.ptr -> i64
      // A stub frame: rip of the @irq_frame at rbp + 8 (checked readable).
      %ra = arith.select %stub1, %ripo, %c8 : i64
      %rslot = arith.addi %f1, %ra : i64
      %rok = scf.if %stub1 -> (i1) {
        %ro = arith.subi %rslot, %c8 : i64
        %v = func.call @frame_ok(%ro) : (i64) -> i1
        scf.yield %v : i1
      } else {
        scf.yield %true : i1
      }
      %ret = scf.if %rok -> (i64) {
        %rp = llvm.inttoptr %rslot : i64 to !llvm.ptr
        %v = llvm.load %rp : !llvm.ptr -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %some = arith.cmpi ne, %ret, %c0 : i64
      scf.if %some {
        %op = llvm.getelementptr %out[%n1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %ret, %op : i64, !llvm.ptr
      }
      %n2 = arith.addi %n1, %c1 : i64
      %n3 = arith.select %some, %n2, %n1 : i64
      %up = arith.cmpi ugt, %next, %f1 : i64
      %d = arith.subi %next, %f1 : i64
      %near = arith.cmpi ule, %d, %step : i64
      %mono = arith.andi %up, %near : i1
      %cont = arith.andi %mono, %some : i1
      %nstub = func.call @in_stub(%ret) : (i64) -> i1
      scf.yield %next, %n3, %nstub, %cont : i64, i64, i1, i1
    }
    return %res#1 : i64
  }
}
