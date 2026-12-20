// Kernel page-table tests (mm/paging.mlir).
//
// test_stack_guard: a 64 KiB and a 16 KiB kstack_alloc stack lie in the
// kernel-stack region; walking the page tables (paging_translate) finds
// the page below each stack not present and every stack page present,
// backed by one physically contiguous block; kstack_overflow flags the
// guard page and not the stack; after kstack_free the stack is unmapped at
// once.  A spawned task's local variable lives in that region too (task
// stacks come from it).
// Codes (bits): 1 allocation failed, 2 a stack outside the region, 4 a
// guard page present, 8 a stack page missing or not contiguous, 16
// kstack_overflow wrong, 32 still mapped after kstack_free, 64 a task's
// stack outside the region.
module {
  llvm.func @kstack_alloc(i64) -> !llvm.ptr
  llvm.func @kstack_free(!llvm.ptr)
  llvm.func @kstack_overflow(i64) -> i1
  llvm.func @paging_translate(i64) -> i64

  // Error bits of one stack of `size` bytes at p.
  func.func private @check_stack(%p: !llvm.ptr, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %neg = arith.constant -1 : i64
    %page = arith.constant 4096 : i64
    %va = llvm.ptrtoint %p : !llvm.ptr to i64
    %kb = layout.constant @KSTACK_BASE
    %inr = arith.cmpi uge, %va, %kb : i64
    %e0 = arith.select %inr, %c0, %c2 : i64
    %guard = arith.subi %va, %page : i64
    %gpa = llvm.call @paging_translate(%guard) : (i64) -> i64
    %gone = arith.cmpi eq, %gpa, %neg : i64
    %e1 = arith.select %gone, %c0, %c4 : i64
    %base = llvm.call @paging_translate(%va) : (i64) -> i64
    %pages = arith.divui %size, %page : i64
    %bad = scf.for %i = %c0 to %pages step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %page : i64
      %a = arith.addi %va, %o : i64
      %pa = llvm.call @paging_translate(%a) : (i64) -> i64
      %want = arith.addi %base, %o : i64
      %ok0 = arith.cmpi eq, %pa, %want : i64
      %ok1 = arith.cmpi ne, %base, %neg : i64
      %ok = arith.andi %ok0, %ok1 : i1
      %e = arith.select %ok, %c0, %c8 : i64
      %n = arith.ori %acc, %e : i64
      scf.yield %n : i64
    }
    %ovg = llvm.call @kstack_overflow(%guard) : (i64) -> i1
    %ovs = llvm.call @kstack_overflow(%va) : (i64) -> i1
    %true = arith.constant true
    %nots = arith.xori %ovs, %true : i1
    %ovok = arith.andi %ovg, %nots : i1
    %e3 = arith.select %ovok, %c0, %c16 : i64
    %r0 = arith.ori %e0, %e1 : i64
    %r1 = arith.ori %r0, %bad : i64
    %r2 = arith.ori %r1, %e3 : i64
    return %r2 : i64
  }

  // Frees the stack at p; 32 when any of its pages stays mapped.
  func.func private @free_check(%p: !llvm.ptr, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %neg = arith.constant -1 : i64
    %page = arith.constant 4096 : i64
    llvm.call @kstack_free(%p) : (!llvm.ptr) -> ()
    %va = llvm.ptrtoint %p : !llvm.ptr to i64
    %pages = arith.divui %size, %page : i64
    %bad = scf.for %i = %c0 to %pages step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %o = arith.muli %i, %page : i64
      %a = arith.addi %va, %o : i64
      %pa = llvm.call @paging_translate(%a) : (i64) -> i64
      %gone = arith.cmpi eq, %pa, %neg : i64
      %e = arith.select %gone, %c0, %c32 : i64
      %n = arith.ori %acc, %e : i64
      scf.yield %n : i64
    }
    return %bad : i64
  }

  // Task body: the address of one of its locals.
  func.func private @local_addr(%arg: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %x = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store volatile %c1, %x : i64, !llvm.ptr
    %a = llvm.ptrtoint %x : !llvm.ptr to i64
    return %a : i64
  }

  func.func @test_stack_guard() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %big = arith.constant 65536 : i64
    %small = arith.constant 16384 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %a = llvm.call @kstack_alloc(%big) : (i64) -> !llvm.ptr
    %b = llvm.call @kstack_alloc(%small) : (i64) -> !llvm.ptr
    %na = llvm.icmp "eq" %a, %z : !llvm.ptr
    %nb = llvm.icmp "eq" %b, %z : !llvm.ptr
    %none = arith.ori %na, %nb : i1
    %r = scf.if %none -> (i64) {
      scf.yield %c1 : i64
    } else {
      %ea = func.call @check_stack(%a, %big) : (!llvm.ptr, i64) -> i64
      %eb = func.call @check_stack(%b, %small) : (!llvm.ptr, i64) -> i64
      %fa = func.call @free_check(%a, %big) : (!llvm.ptr, i64) -> i64
      %fb = func.call @free_check(%b, %small) : (!llvm.ptr, i64) -> i64
      %t = work.spawn @local_addr(%z) batch
      %nt = llvm.icmp "eq" %t, %z : !llvm.ptr
      %et = scf.if %nt -> (i64) {
        scf.yield %c1 : i64
      } else {
        %loc = work.join %t
        %kb = layout.constant @KSTACK_BASE
        %inr = arith.cmpi uge, %loc, %kb : i64
        %e = arith.select %inr, %c0, %c64 : i64
        scf.yield %e : i64
      }
      %r0 = arith.ori %ea, %eb : i64
      %r1 = arith.ori %r0, %fa : i64
      %r2 = arith.ori %r1, %fb : i64
      %r3 = arith.ori %r2, %et : i64
      scf.yield %r3 : i64
    }
    return %r : i64
  }

  // test_kstack_slots: one task per CPU (up to 8) takes 40 kernel stacks at
  // once (per-CPU slot magazines refilled from the region's free list),
  // marks each with its CPU and index, yields so the others run, checks
  // every mark (no slot or page handed out twice) and frees them, 5
  // rounds.  Prints "bench: kstack alloc+free <cycles> per stack on <n>
  // CPUs".
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @sched_yield()
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_ka("bench: kstack alloc+free \00")
  llvm.mlir.global internal constant @m_kb(" cycles per stack on \00")
  llvm.mlir.global internal constant @m_kc(" CPUs\0A\00")
  func.func private @kstack_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %n = arith.constant 40 : i64
    %rounds = arith.constant 5 : i64
    %size = arith.constant 65536 : i64
    %neg = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %id = llvm.ptrtoint %arg : !llvm.ptr to i64
    %hi = arith.shli %id, %c32 : i64
    %st = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %t0 = native.rdtsc
    %bad = scf.for %r = %c0 to %rounds step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.call @kstack_alloc(%size) : (i64) -> !llvm.ptr
        %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %sp : !llvm.ptr, !llvm.ptr
        %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
        scf.if %ok {
          %tag = arith.ori %hi, %i : i64
          llvm.store %tag, %p : i64, !llvm.ptr
        }
      }
      scf.for %k = %c0 to %c4 step %c1 : i64 {
        llvm.call @sched_yield() : () -> ()
      }
      %b = scf.for %i = %c0 to %n step %c1 iter_args(%a = %acc) -> (i64) : i64 {
        %sp = llvm.getelementptr %st[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %sp : !llvm.ptr -> !llvm.ptr
        %ok = llvm.icmp "ne" %p, %z : !llvm.ptr
        %e = scf.if %ok -> (i64) {
          %v = llvm.load %p : !llvm.ptr -> i64
          %tag = arith.ori %hi, %i : i64
          %same = arith.cmpi eq, %v, %tag : i64
          llvm.call @kstack_free(%p) : (!llvm.ptr) -> ()
          %x = arith.select %same, %c0, %c1 : i64
          scf.yield %x : i64
        } else {
          scf.yield %c1 : i64
        }
        %a1 = arith.addi %a, %e : i64
        scf.yield %a1 : i64
      }
      scf.yield %b : i64
    }
    %t1 = native.rdtsc
    %dt = arith.subi %t1, %t0 : i64
    %tot = arith.muli %n, %rounds : i64
    %per = arith.divui %dt, %tot : i64
    %fail = arith.cmpi ne, %bad, %c0 : i64
    %r = arith.select %fail, %neg, %per : i64
    return %r : i64
  }

  func.func @test_kstack_slots() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %neg = arith.constant -1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %nc = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %n = arith.minui %nc, %c8 : i64
    %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a = llvm.inttoptr %i : i64 to !llvm.ptr
      %t = work.spawn @kstack_worker(%a) io on %i
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %c0, %sum = %c0) -> (i64, i64) : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
      %bad = arith.cmpi eq, %r, %neg : i64
      %e1 = arith.select %bad, %c1, %e : i64
      %s1 = arith.addi %sum, %r : i64
      scf.yield %e1, %s1 : i64, i64
    }
    %avg = arith.divui %res#1, %n : i64
    %m1 = llvm.mlir.addressof @m_ka : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%avg) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_kb : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_kc : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    return %res#0 : i64
  }
}
