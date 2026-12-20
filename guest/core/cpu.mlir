// Boot information and SMP bring-up.
//
// boot_info_parse() records the RSDP and memory map from the PVH start_info
// before ACPI runs.
//
// cpu_init() brings every AP listed in the MADT up at once (parallel
// bring-up, after Linux 6.5's x86 parallel CPU bring-up, Gleixner and
// Woodhouse, arch/x86/kernel/smpboot.c and head_64.S):
//   1. prepare: per AP, a 64 KiB stack (kstack_alloc, guard page below)
//      whose top goes into the trampoline page's table indexed by xAPIC id
//      (@ap_page::@stack, read by the trampoline after it switches to long
//      mode), and the AP's slot in @ap_state is marked KICKED;
//   2. kick: INIT to every AP, one INIT-to-SIPI delay for all of them (none
//      on a hypervisor, 10 ms on bare metal: Linux smp_quirk_init_udelay
//      drops it for modern CPUs too, which this does not detect), then
//      SIPI, 200 us, and a second SIPI to every AP that has not arrived
//      (Intel SDM vol. 3A 9.4.4.1 INIT-SIPI-SIPI, batched over all APs);
//   3. arrival: each AP, on its own stack, claims its slot KICKED ->
//      ARRIVED with one CAS and waits for the release.  The BSP waits until
//      every kicked AP arrived or 1 s passed, then retires the slots still
//      KICKED with KICKED -> ABANDONED (an AP that arrives later loses the
//      CAS and halts), so arrival and abandonment never race;
//   4. release: logical ids go to the arrived APs in MADT order (dense ids,
//      BSP 0, as before, deterministic whatever the arrival order), with
//      their NUMA nodes; one release store lets every AP run its per-CPU
//      initialisation (PAT, xstate, GDT/TSS and IST stacks, clock, LAPIC,
//      tick) concurrently, and the BSP waits for all of them to report.
// Cost: O(APs) IPIs and one INIT delay + 200 us (+ 200 us) of fixed delay
// in total, against INIT delay + 400 us + the AP's own initialisation per
// AP when they were started one after another (at least 10.4 ms per AP
// with the bare-metal delay); the per-AP initialisation runs on all APs in
// parallel.  Measured (KVM, cpu: line "APs online in").
//
// pat_cpu_init() programs IA32_PAT (Intel SDM vol. 3A 11.12.2) with Linux's
// layout (PAT_LINUX, layout/x86.mlir) on every CPU: the BSP before
// paging_init, each AP first thing in ap_entry, so a PTE selects the same
// memory type on every CPU (mm/paging.mlir paging_map: PWT alone is WC,
// PCD|PWT stays UC).  A CPU without PAT (CPUID.1:EDX bit 16) panics.  No
// mapping selects PA1 (the only entry that changes, WT -> WC) before this
// runs; the CR3 reload drops TLB entries cached under the old PAT.
module {
  llvm.mlir.global external @cpu_count(1 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @rsdp_paddr(0 : i64) {alignment = 8 : i64} : i64
  // CPUs that finished ap_entry's initialisation, the BSP included.
  llvm.mlir.global internal @ap_started(1 : i64) {alignment = 64 : i64} : i64
  // APs that claimed their slot (KICKED -> ARRIVED).
  llvm.mlir.global internal @ap_arrived(0 : i64) {alignment = 64 : i64} : i64
  // Set once the logical ids are published; arrived APs wait for it.
  llvm.mlir.global internal @ap_release(0 : i64) {alignment = 64 : i64} : i64
  // Per xAPIC id: bring-up state (0 none, @AP_KICKED, @AP_ARRIVED,
  // @AP_ABANDONED) and the logical id the BSP assigned.
  llvm.mlir.global internal @ap_state(dense<0> : tensor<256xi64>) {alignment = 64 : i64} : !llvm.array<256 x i64>
  llvm.mlir.global internal @ap_logical_of(dense<0> : tensor<256xi64>) {alignment = 64 : i64} : !llvm.array<256 x i64>

  llvm.mlir.global external @ap_trampoline() : i8
  llvm.mlir.global external @ap_trampoline_end() : i8
  llvm.mlir.global external @acpi_cpu_count() : i64
  llvm.mlir.global external @acpi_cpu_node() : !llvm.array<64 x i64>
  llvm.mlir.global external @boot_memmap() : i64
  llvm.mlir.global external @boot_memmap_entries() : i64

  llvm.mlir.global internal constant @msg_no_si("cpu: no PVH start_info\0A\00") : !llvm.array<24 x i8>
  llvm.mlir.global internal constant @msg_ap_ready("AP online:  \00") : !llvm.array<13 x i8>
  llvm.mlir.global internal constant @msg_nostack("cpu: no memory for the stack of AP\00")
  llvm.mlir.global internal constant @msg_nopat("cpu: no PAT, cpuid.1:edx\00")
  llvm.mlir.global internal constant @msg_ap_lost("AP did not start: \00") : !llvm.array<19 x i8>
  llvm.mlir.global internal constant @msg_ap_wide("cpu: APIC id beyond xAPIC range, AP not started: \00")
  llvm.mlir.global internal constant @msg_ap_stall("cpu: APs stuck in initialisation, online\00")
  llvm.mlir.global internal constant @msg_tramp("cpu: AP trampoline larger than its page area\00")
  llvm.mlir.global internal constant @msg_up("cpu: APs online \00")
  llvm.mlir.global internal constant @msg_up_us(" in us \00")

  llvm.func @acpi_apic_id(i64) -> i64
  llvm.func @kstack_alloc(i64) -> !llvm.ptr
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @idt_load()
  llvm.func @lapic_ap_init(i32)
  llvm.func @lapic_id() -> i32
  llvm.func @lapic_ipi(i32, i32)
  llvm.func @monotonic_ns() -> i64
  llvm.func @timer_cpu_start()
  llvm.func @sched_idle()
  llvm.func @clock_tsc_hz() -> i64
  llvm.func @spin_tsc(i64)
  llvm.func @xstate_cpu_init()
  llvm.func @gdt_cpu_init()
  llvm.func @percpu_ap_init(i64)
  llvm.func @clock_cpu_init()
  llvm.func @percpu_set_node(i64, i64)

  func.func @pat_cpu_init() {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a, %b, %c, %d = native.cpuid %c1, %c0
    %patbit = arith.constant 65536 : i32
    %hp = arith.andi %d, %patbit : i32
    %has = arith.cmpi ne, %hp, %c0 : i32
    scf.if %has {
    } else {
      %m = llvm.mlir.addressof @msg_nopat : !llvm.ptr
      %d64 = arith.extui %d : i32 to i64
      llvm.call @r0_panic(%m, %d64) : (!llvm.ptr, i64) -> ()
    }
    %msr64 = layout.constant @MSR_PAT
    %msr = arith.trunci %msr64 : i64 to i32
    %v = layout.constant @PAT_LINUX
    native.wrmsr %msr, %v
    %cr3 = native.cr_read 3
    native.cr_write 3, %cr3
    return
  }

  func.func @enable_xapic() {
    %msr = arith.constant 27 : i32
    %v = native.rdmsr %msr
    %en = arith.constant 2048 : i64
    %x2 = arith.constant -1025 : i64
    %on = arith.ori %v, %en : i64
    %xa = arith.andi %on, %x2 : i64
    native.wrmsr %msr, %xa
    return
  }

  // @hvm_start_info (guest/layout/boot.mlir); memmap entries are
  // @memmap_entry.
  func.func @boot_info_parse(%si: i64) {
    %sp = llvm.inttoptr %si : i64 to !llvm.ptr
    %magic = layout.load %sp, @hvm_start_info::@magic : !llvm.ptr -> i32
    %want64 = layout.constant @HVM_START_MAGIC
    %want = arith.trunci %want64 : i64 to i32
    %good = arith.cmpi eq, %magic, %want : i32
    scf.if %good {
      %r = layout.load %sp, @hvm_start_info::@rsdp_paddr : !llvm.ptr -> i64
      %rg = llvm.mlir.addressof @rsdp_paddr : !llvm.ptr
      llvm.store %r, %rg : i64, !llvm.ptr
      %mm = layout.load %sp, @hvm_start_info::@memmap_paddr : !llvm.ptr -> i64
      %ne32 = layout.load %sp, @hvm_start_info::@memmap_entries : !llvm.ptr -> i32
      %mmg = llvm.mlir.addressof @boot_memmap : !llvm.ptr
      llvm.store %mm, %mmg : i64, !llvm.ptr
      %ne64 = arith.extui %ne32 : i32 to i64
      %neg = llvm.mlir.addressof @boot_memmap_entries : !llvm.ptr
      llvm.store %ne64, %neg : i64, !llvm.ptr
    } else {
      %m = llvm.mlir.addressof @msg_no_si : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    return
  }

  // Busy-wait for `ns` nanoseconds using the calibrated TSC.
  func.func private @delay_ns(%ns: i64) {
    %hz = llvm.call @clock_tsc_hz() : () -> i64
    %prod = arith.muli %hz, %ns : i64
    %giga = arith.constant 1000000000 : i64
    %cycles = arith.divui %prod, %giga : i64
    llvm.call @spin_tsc(%cycles) : (i64) -> ()
    return
  }

  // Records the BSP's NUMA node from its MADT entry.
  func.func @cpu_bsp_numa() {
    %bspid = llvm.call @lapic_id() : () -> i32
    %bsp = arith.extui %bspid : i32 to i64
    %ac = llvm.mlir.addressof @acpi_cpu_count : !llvm.ptr
    %n = llvm.load %ac : !llvm.ptr -> i64
    %nodes = llvm.mlir.addressof @acpi_cpu_node : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %apic = llvm.call @acpi_apic_id(%i) : (i64) -> i64
      %me = arith.cmpi eq, %apic, %bsp : i64
      scf.if %me {
        %np = llvm.getelementptr %nodes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %node = llvm.load %np : !llvm.ptr -> i64
        llvm.call @percpu_set_node(%c0, %node) : (i64, i64) -> ()
      }
    }
    return
  }

  // The INIT-to-SIPI delay: none under a hypervisor (CPUID.1:ECX bit 31),
  // whose virtual CPUs take a SIPI right after INIT; the MP specification's
  // 10 ms on bare metal.
  func.func private @init_delay_ns() -> i64 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a, %b, %c, %d = native.cpuid %c1, %c0
    %hvbit = arith.constant -2147483648 : i32
    %h = arith.andi %c, %hvbit : i32
    %hv = arith.cmpi ne, %h, %c0 : i32
    %z = arith.constant 0 : i64
    %t10ms = arith.constant 10000000 : i64
    %r = arith.select %hv, %z, %t10ms : i64
    return %r : i64
  }

  func.func private @ap_slot(%apic: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @ap_state : !llvm.ptr
    %p = llvm.getelementptr %g[%apic] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Sends `cmd` to every AP whose slot is still KICKED (MADT entries
  // 0 .. n-1).
  func.func private @ipi_kicked(%n: i64, %cmd: i32) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kicked = layout.constant @AP_KICKED
    %ids = layout.constant @AP_APIC_IDS
    scf.for %i = %c0 to %n step %c1 : i64 {
      %apic = llvm.call @acpi_apic_id(%i) : (i64) -> i64
      %inr = arith.cmpi ult, %apic, %ids : i64
      scf.if %inr {
        %sp = func.call @ap_slot(%apic) : (i64) -> !llvm.ptr
        %st = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %k = arith.cmpi eq, %st, %kicked : i64
        scf.if %k {
          %d = arith.trunci %apic : i64 to i32
          llvm.call @lapic_ipi(%d, %cmd) : (i32, i32) -> ()
        }
      }
    }
    return
  }

  // Spins until the counter at `g` reaches `want` or `deadline` (monotonic
  // ns) passes; returns its last value.
  func.func private @wait_count(%g: !llvm.ptr, %want: i64, %deadline: i64) -> i64 {
    %true = arith.constant true
    scf.while : () -> () {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %short = arith.cmpi ult, %v, %want : i64
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi ult, %now, %deadline : i64
      %go = arith.andi %short, %early : i1
      scf.condition(%go)
    } do {
      native.pause
      scf.yield
    }
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // Starts every AP named in the MADT at once (see the header); returns
  // the number of online CPUs.
  func.func @cpu_init() -> i64 {
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nl = arith.constant 10 : i8
    %ac = llvm.mlir.addressof @acpi_cpu_count : !llvm.ptr
    %madt = llvm.load %ac : !llvm.ptr -> i64
    %max = layout.constant @MAX_CPUS
    %want0 = arith.maxui %madt, %c1 : i64
    %want = arith.minui %want0, %max : i64

    // Trampoline image at AP_TRAMPOLINE; @ap_page::@cr3 for the AP's
    // long-mode switch.
    %src = llvm.mlir.addressof @ap_trampoline : !llvm.ptr
    %end = llvm.mlir.addressof @ap_trampoline_end : !llvm.ptr
    %s = llvm.ptrtoint %src : !llvm.ptr to i64
    %e = llvm.ptrtoint %end : !llvm.ptr to i64
    %len = arith.subi %e, %s : i64
    %room = layout.offset @ap_page::@cr3
    %big = arith.cmpi ugt, %len, %room : i64
    scf.if %big {
      %m = llvm.mlir.addressof @msg_tramp : !llvm.ptr
      llvm.call @r0_panic(%m, %len) : (!llvm.ptr, i64) -> ()
    }
    %dsta = layout.constant @AP_TRAMPOLINE
    %ap = llvm.inttoptr %dsta : i64 to !llvm.ptr
    %cp = llvm.call @memcpy(%ap, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cr3 = native.cr_read 3
    layout.store %cr3, %ap, @ap_page::@cr3 : i64, !llvm.ptr
    func.call @enable_xapic() : () -> ()

    // 1. Stacks and slots, then INIT (level assert) to each AP.
    %bspid = llvm.call @lapic_id() : () -> i32
    %bsp = arith.extui %bspid : i32 to i64
    %ids = layout.constant @AP_APIC_IDS
    %kicked = layout.constant @AP_KICKED
    %arrived = layout.constant @AP_ARRIVED
    %abandoned = layout.constant @AP_ABANDONED
    %ssz = arith.constant 65536 : i64
    %init = arith.constant 17664 : i32
    %deassert = arith.constant 34048 : i32
    %sipi = arith.constant 1543 : i32
    %znull = llvm.mlir.zero : !llvm.ptr
    %nk = scf.for %i = %c0 to %want step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %apic = llvm.call @acpi_apic_id(%i) : (i64) -> i64
      %isbsp = arith.cmpi eq, %apic, %bsp : i64
      %r = scf.if %isbsp -> (i64) {
        scf.yield %k : i64
      } else {
        %wide = arith.cmpi uge, %apic, %ids : i64
        %r2 = scf.if %wide -> (i64) {
          %m = llvm.mlir.addressof @msg_ap_wide : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          llvm.call @putu64(%apic) : (i64) -> ()
          llvm.call @putc(%nl) : (i8) -> ()
          scf.yield %k : i64
        } else {
          // 64 KiB stack with a guard page below (mm/paging.mlir).
          %stack = llvm.call @kstack_alloc(%ssz) : (i64) -> !llvm.ptr
          %nostack = llvm.icmp "eq" %stack, %znull : !llvm.ptr
          scf.if %nostack {
            %mns = llvm.mlir.addressof @msg_nostack : !llvm.ptr
            llvm.call @r0_panic(%mns, %apic) : (!llvm.ptr, i64) -> ()
          }
          %top = llvm.getelementptr %stack[65536] : (!llvm.ptr) -> !llvm.ptr, i8
          %topi = llvm.ptrtoint %top : !llvm.ptr to i64
          layout.store %topi, %ap, @ap_page::@stack[%apic] : i64, !llvm.ptr
          %sp = func.call @ap_slot(%apic) : (i64) -> !llvm.ptr
          llvm.store %kicked, %sp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          %d = arith.trunci %apic : i64 to i32
          llvm.call @lapic_ipi(%d, %init) : (i32, i32) -> ()
          %k1 = arith.addi %k, %c1 : i64
          scf.yield %k1 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r : i64
    }

    // 2. One INIT delay for all, INIT deassert, SIPI, 200 us, a second
    // SIPI to the APs that have not arrived yet.
    %idl = func.call @init_delay_ns() : () -> i64
    func.call @delay_ns(%idl) : (i64) -> ()
    func.call @ipi_kicked(%want, %deassert) : (i64, i32) -> ()
    func.call @ipi_kicked(%want, %sipi) : (i64, i32) -> ()
    %t200us = arith.constant 200000 : i64
    func.call @delay_ns(%t200us) : (i64) -> ()
    func.call @ipi_kicked(%want, %sipi) : (i64, i32) -> ()

    // 3. Arrival, then retire the slots still KICKED.
    %sec = arith.constant 1000000000 : i64
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t1, %sec : i64
    %ag = llvm.mlir.addressof @ap_arrived : !llvm.ptr
    %got = func.call @wait_count(%ag, %nk, %dl) : (!llvm.ptr, i64, i64) -> i64
    scf.for %i = %c0 to %want step %c1 : i64 {
      %apic = llvm.call @acpi_apic_id(%i) : (i64) -> i64
      %inr = arith.cmpi ult, %apic, %ids : i64
      scf.if %inr {
        %sp = func.call @ap_slot(%apic) : (i64) -> !llvm.ptr
        %pair = llvm.cmpxchg %sp, %kicked, %abandoned acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
        %lost = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        scf.if %lost {
          %m = llvm.mlir.addressof @msg_ap_lost : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          llvm.call @putu64(%apic) : (i64) -> ()
          llvm.call @putc(%nl) : (i8) -> ()
        }
      }
    }

    // 4. Dense logical ids in MADT order for the arrived APs, their nodes,
    // then the release.
    %lg = llvm.mlir.addressof @ap_logical_of : !llvm.ptr
    %nodes = llvm.mlir.addressof @acpi_cpu_node : !llvm.ptr
    %online = scf.for %i = %c0 to %want step %c1 iter_args(%next = %c1) -> (i64) : i64 {
      %apic = llvm.call @acpi_apic_id(%i) : (i64) -> i64
      %inr = arith.cmpi ult, %apic, %ids : i64
      %r = scf.if %inr -> (i64) {
        %sp = func.call @ap_slot(%apic) : (i64) -> !llvm.ptr
        %st = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %here = arith.cmpi eq, %st, %arrived : i64
        %r2 = scf.if %here -> (i64) {
          %lp = llvm.getelementptr %lg[%apic] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %next, %lp : i64, !llvm.ptr
          %np = llvm.getelementptr %nodes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %node = llvm.load %np : !llvm.ptr -> i64
          llvm.call @percpu_set_node(%next, %node) : (i64, i64) -> ()
          %n1 = arith.addi %next, %c1 : i64
          scf.yield %n1 : i64
        } else {
          scf.yield %next : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %next : i64
      }
      scf.yield %r : i64
    }
    %rg = llvm.mlir.addressof @ap_release : !llvm.ptr
    llvm.store %c1, %rg atomic release {alignment = 8 : i64} : i64, !llvm.ptr

    // Every released AP initialises itself in parallel and reports.
    %t2 = llvm.call @monotonic_ns() : () -> i64
    %dl2 = arith.addi %t2, %sec : i64
    %g = llvm.mlir.addressof @ap_started : !llvm.ptr
    %up = func.call @wait_count(%g, %online, %dl2) : (!llvm.ptr, i64, i64) -> i64
    %stall = arith.cmpi ult, %up, %online : i64
    scf.if %stall {
      %m = llvm.mlir.addressof @msg_ap_stall : !llvm.ptr
      llvm.call @r0_panic(%m, %up) : (!llvm.ptr, i64) -> ()
    }
    %cc = llvm.mlir.addressof @cpu_count : !llvm.ptr
    llvm.store %online, %cc : i64, !llvm.ptr
    %t3 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t3, %t0 : i64
    %k1000 = arith.constant 1000 : i64
    %us = arith.divui %dt, %k1000 : i64
    %naps = arith.subi %online, %c1 : i64
    %mu = llvm.mlir.addressof @msg_up : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    llvm.call @putu64(%naps) : (i64) -> ()
    %mus = llvm.mlir.addressof @msg_up_us : !llvm.ptr
    llvm.call @puts(%mus) : (!llvm.ptr) -> ()
    llvm.call @putu64(%us) : (i64) -> ()
    llvm.call @putc(%nl) : (i8) -> ()
    return %online : i64
  }

  // First C-level code on an AP (called by the generated trampoline on the
  // stack the BSP left for its APIC id).
  func.func @ap_entry() {
    func.call @pat_cpu_init() : () -> ()
    func.call @enable_xapic() : () -> ()
    llvm.call @xstate_cpu_init() : () -> ()
    %id = llvm.call @lapic_id() : () -> i32
    %apic = arith.extui %id : i32 to i64
    %sp = func.call @ap_slot(%apic) : (i64) -> !llvm.ptr
    %kicked = layout.constant @AP_KICKED
    %arrived = layout.constant @AP_ARRIVED
    %pair = llvm.cmpxchg %sp, %kicked, %arrived acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
    %mine = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
    %true = arith.constant true
    %late = arith.xori %mine, %true : i1
    scf.if %late {
      // The BSP gave up on this AP: it never becomes a logical CPU.
      native.cli
      scf.while : () -> () {
        native.hlt
        scf.condition(%true)
      } do {
        scf.yield
      }
    }
    %one = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %ag = llvm.mlir.addressof @ap_arrived : !llvm.ptr
    %a0 = llvm.atomicrmw add %ag, %one release : !llvm.ptr, i64
    %rg = llvm.mlir.addressof @ap_release : !llvm.ptr
    scf.while : () -> () {
      %r = llvm.load %rg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %wait = arith.cmpi eq, %r, %c0 : i64
      scf.condition(%wait)
    } do {
      native.pause
      scf.yield
    }
    %lg = llvm.mlir.addressof @ap_logical_of : !llvm.ptr
    %lp = llvm.getelementptr %lg[%apic] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %logical = llvm.load %lp : !llvm.ptr -> i64
    llvm.call @percpu_ap_init(%logical) : (i64) -> ()
    llvm.call @gdt_cpu_init() : () -> ()
    llvm.call @idt_load() : () -> ()
    llvm.call @clock_cpu_init() : () -> ()
    %svr = arith.constant 255 : i32
    llvm.call @lapic_ap_init(%svr) : (i32) -> ()
    llvm.call @timer_cpu_start() : () -> ()
    %g = llvm.mlir.addressof @ap_started : !llvm.ptr
    %old = llvm.atomicrmw add %g, %one release : !llvm.ptr, i64
    %m = llvm.mlir.addressof @msg_ap_ready : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%apic) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    llvm.call @sched_idle() : () -> ()
    return
  }
}
