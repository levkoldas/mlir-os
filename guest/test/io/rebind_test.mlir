// Driver remove hooks on boot-attached devices (io/device.mlir
// device_remove, then device_probe on the same function): the driver
// releases the instance and binds it again, and the device works after.
// The hot-pluggable devices go through a real removal in verify.sh
// hotplug (hotplug_test.mlir); these run in the cases that have the
// device.  Each test skips when its device is absent.  Failures print
// "rebind: BAD step N got X" and return the first failing step.
//
// test_vcrypto_rebind (vcrypto): unbinding clears the services and the
//   queue set, a second remove is -ENODEV, the probe binds again and a
//   cipher session is created and destroyed on the new binding.
// test_viommu_rebind (viommu-rm: a virtio-iommu translating one
//   virtio-rng): the IOMMU refuses removal (-EBUSY) while the rng's
//   endpoint is attached and keeps working; once the rng is unbound
//   (its close detaches the endpoint) the IOMMU unbinds (features 0,
//   requests -ENODEV), binds again, and the rng binds behind it and
//   gives entropy.
// test_vmem_rebind (memio): with a block plugged the removal is refused
//   (-EBUSY); after unplugging it the device unbinds (-ENODEV
//   configuration), binds again (registering its region anew) and plugs
//   and unplugs a block.
// test_vsock_rebind (vsock): a listener open across the removal ends
//   CLOSED (its owner releases it), new sockets get -ENODEV, the probe
//   binds again with the same CID and a listener opens on the old port.
// test_balloon_bind_cycle (balloon, before the host-driven tests): with
//   the host's 1000 MiB target inflated, the removal joins the worker and
//   reporter, drops the shrinker and gives every held page back (the free
//   count grows by at least half of them); the probe binds again and the
//   new worker follows the target, which the host tests then move.
module {
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_virtio_type(!llvm.ptr) -> i64
  llvm.func @device_remove(!llvm.ptr) -> i64
  llvm.func @device_probe(!llvm.ptr) -> i64
  llvm.func @vcrypto_services() -> i64
  llvm.func @vcrypto_queues() -> !llvm.ptr
  llvm.func @vcrypto_cipher_session(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @vcrypto_session_destroy(i64, i64) -> i64
  llvm.func @viommu_features() -> i64
  llvm.func @viommu_domain_alloc() -> i64
  llvm.func @rng_dev_read(!llvm.ptr, i64) -> i64
  llvm.func @vmem_present() -> i1
  llvm.func @vmem_config(i64) -> i64
  llvm.func @vmem_plug(i64, i64) -> i64
  llvm.func @vmem_unplug(i64, i64) -> i64
  llvm.func @vmem_state(i64, i64) -> i64
  llvm.func @vsock_local_cid() -> i64
  llvm.func @vsock_listen(i64, i64) -> i64
  llvm.func @vsock_close(i64) -> i64
  llvm.func @vsock_conn_info(i64, !llvm.ptr) -> i64
  llvm.func @balloon_pages() -> i64
  llvm.func @balloon_target() -> i64
  llvm.func @balloon_features() -> i64
  llvm.func @phys_free_pages() -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @puthex(i64)
  llvm.func @putc(i8)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @m_step("rebind: BAD step \00")
  llvm.mlir.global internal constant @m_got(" got \00")
  llvm.mlir.global internal constant @m_novc("rebind: no virtio-crypto\00")
  llvm.mlir.global internal constant @m_novi("rebind: no virtio-iommu with a virtio-rng\00")
  llvm.mlir.global internal constant @m_novm("rebind: no virtio-mem\00")
  llvm.mlir.global internal constant @m_novs("rebind: no vsock\00")
  llvm.mlir.global internal constant @m_nobal("rebind: no virtio-balloon\00")

  // The first live function of virtio type t (null: none).
  func.func private @find(%t: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @pci_dev_count() : () -> i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %null) -> (!llvm.ptr) : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %ty = llvm.call @pci_virtio_type(%d) : (!llvm.ptr) -> i64
      %g = layout.load %d, @pci::@gone atomic acquire : !llvm.ptr -> i64
      %same = arith.cmpi eq, %ty, %t : i64
      %live = arith.cmpi eq, %g, %c0 : i64
      %none = llvm.icmp "eq" %acc, %null : !llvm.ptr
      %a = arith.andi %same, %live : i1
      %take = arith.andi %a, %none : i1
      %x = llvm.select %take, %d, %acc : i1, !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // First failing step wins (t_expect_eq); a new failure is printed.
  func.func private @eq(%acc: i64, %step: i64, %got: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %nl = arith.constant 10 : i8
    %r = func.call @t_expect_eq(%acc, %got, %want, %step) : (i64, i64, i64, i64) -> i64
    %clean = arith.cmpi eq, %acc, %c0 : i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    %fresh = arith.andi %clean, %bad : i1
    scf.if %fresh {
      %m = llvm.mlir.addressof @m_step : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%step) : (i64) -> ()
      %g = llvm.mlir.addressof @m_got : !llvm.ptr
      llvm.call @puts(%g) : (!llvm.ptr) -> ()
      llvm.call @puthex(%got) : (i64) -> ()
      llvm.call @putc(%nl) : (i8) -> ()
    }
    return %r : i64
  }

  func.func private @yes(%acc: i64, %step: i64, %ok: i1) -> i64 {
    %c1 = arith.constant 1 : i64
    %v = arith.extui %ok : i1 to i64
    %r = func.call @eq(%acc, %step, %v, %c1) : (i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // rng_dev_read of 32 bytes gave entropy.
  func.func private @entropy() -> i1 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %buf = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %n = llvm.call @rng_dev_read(%buf, %c32) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %n, %c0 : i64
    return %ok : i1
  }

  func.func @test_vcrypto_rebind() -> i64 attributes {test.cases = "vcrypto"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %enodev = arith.constant -19 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%c20) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_novc : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %s1 = arith.constant 1 : i64
      %rm = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
      %a1 = func.call @eq(%c0, %s1, %rm, %c0) : (i64, i64, i64, i64) -> i64
      %sv = llvm.call @vcrypto_services() : () -> i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @eq(%a1, %s2, %sv, %c0) : (i64, i64, i64, i64) -> i64
      %q = llvm.call @vcrypto_queues() : () -> !llvm.ptr
      %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
      %s3 = arith.constant 3 : i64
      %a3 = func.call @yes(%a2, %s3, %noq) : (i64, i64, i1) -> i64
      %rm2 = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @eq(%a3, %s4, %rm2, %enodev) : (i64, i64, i64, i64) -> i64
      %pr = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @eq(%a4, %s5, %pr, %c0) : (i64, i64, i64, i64) -> i64
      %sv2 = llvm.call @vcrypto_services() : () -> i64
      %has = arith.cmpi ne, %sv2, %c0 : i64
      %s6 = arith.constant 6 : i64
      %a6 = func.call @yes(%a5, %s6, %has) : (i64, i64, i1) -> i64
      // AES-128-CBC (VIRTIO_CRYPTO_CIPHER_AES_CBC 3), encrypt, zero key.
      %key = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
      %z = arith.constant 0 : i8
      "llvm.intr.memset"(%key, %z, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %cs = llvm.call @vcrypto_cipher_session(%c3, %key, %c16, %c1, %idp) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @eq(%a6, %s7, %cs, %c0) : (i64, i64, i64, i64) -> i64
      %made = arith.cmpi eq, %cs, %c0 : i64
      %a8 = scf.if %made -> (i64) {
        %id = llvm.load %idp : !llvm.ptr -> i64
        %d = llvm.call @vcrypto_session_destroy(%c0, %id) : (i64, i64) -> i64
        %s8 = arith.constant 8 : i64
        %x = func.call @eq(%a7, %s8, %d, %c0) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a7 : i64
      }
      scf.yield %a8 : i64
    }
    return %r : i64
  }

  func.func @test_viommu_rebind() -> i64 attributes {test.cases = "viommu-rm"} {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c23 = arith.constant 23 : i64
    %ebusy = arith.constant -16 : i64
    %enodev = arith.constant -19 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %vi = func.call @find(%c23) : (i64) -> !llvm.ptr
    %rng = func.call @find(%c4) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %vi, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %rng, %null : !llvm.ptr
    %none = arith.ori %n1, %n2 : i1
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_novi : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      // The rng's endpoint is attached: the IOMMU stays.
      %rm = llvm.call @device_remove(%vi) : (!llvm.ptr) -> i64
      %s1 = arith.constant 1 : i64
      %a1 = func.call @eq(%c0, %s1, %rm, %ebusy) : (i64, i64, i64, i64) -> i64
      %f = llvm.call @viommu_features() : () -> i64
      %fon = arith.cmpi ne, %f, %c0 : i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @yes(%a1, %s2, %fon) : (i64, i64, i1) -> i64
      %e1 = func.call @entropy() : () -> i1
      %s3 = arith.constant 3 : i64
      %a3 = func.call @yes(%a2, %s3, %e1) : (i64, i64, i1) -> i64
      %rr = llvm.call @device_remove(%rng) : (!llvm.ptr) -> i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @eq(%a3, %s4, %rr, %c0) : (i64, i64, i64, i64) -> i64
      // Nothing attached any more.
      %rm2 = llvm.call @device_remove(%vi) : (!llvm.ptr) -> i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @eq(%a4, %s5, %rm2, %c0) : (i64, i64, i64, i64) -> i64
      %f2 = llvm.call @viommu_features() : () -> i64
      %s6 = arith.constant 6 : i64
      %a6 = func.call @eq(%a5, %s6, %f2, %c0) : (i64, i64, i64, i64) -> i64
      %da = llvm.call @viommu_domain_alloc() : () -> i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @eq(%a6, %s7, %da, %enodev) : (i64, i64, i64, i64) -> i64
      %pv = llvm.call @device_probe(%vi) : (!llvm.ptr) -> i64
      %s8 = arith.constant 8 : i64
      %a8 = func.call @eq(%a7, %s8, %pv, %c0) : (i64, i64, i64, i64) -> i64
      %f3 = llvm.call @viommu_features() : () -> i64
      %fon3 = arith.cmpi ne, %f3, %c0 : i64
      %s9 = arith.constant 9 : i64
      %a9 = func.call @yes(%a8, %s9, %fon3) : (i64, i64, i1) -> i64
      %pr = llvm.call @device_probe(%rng) : (!llvm.ptr) -> i64
      %s10 = arith.constant 10 : i64
      %a10 = func.call @eq(%a9, %s10, %pr, %c0) : (i64, i64, i64, i64) -> i64
      %e2 = func.call @entropy() : () -> i1
      %s11 = arith.constant 11 : i64
      %a11 = func.call @yes(%a10, %s11, %e2) : (i64, i64, i1) -> i64
      scf.yield %a11 : i64
    }
    return %r : i64
  }

  func.func @test_vmem_rebind() -> i64 attributes {test.cases = "memio"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c24 = arith.constant 24 : i64
    %ebusy = arith.constant -16 : i64
    %enodev = arith.constant -19 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%c24) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_novm : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %addr = llvm.call @vmem_config(%c2) : (i64) -> i64
      %p1 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %s1 = arith.constant 1 : i64
      %a1 = func.call @eq(%c0, %s1, %p1, %c0) : (i64, i64, i64, i64) -> i64
      %rm = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @eq(%a1, %s2, %rm, %ebusy) : (i64, i64, i64, i64) -> i64
      %still = llvm.call @vmem_present() : () -> i1
      %s3 = arith.constant 3 : i64
      %a3 = func.call @yes(%a2, %s3, %still) : (i64, i64, i1) -> i64
      %u1 = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @eq(%a3, %s4, %u1, %c0) : (i64, i64, i64, i64) -> i64
      %rm2 = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @eq(%a4, %s5, %rm2, %c0) : (i64, i64, i64, i64) -> i64
      %pres = llvm.call @vmem_present() : () -> i1
      %gone = arith.xori %pres, %true : i1
      %s6 = arith.constant 6 : i64
      %a6 = func.call @yes(%a5, %s6, %gone) : (i64, i64, i1) -> i64
      %cf = llvm.call @vmem_config(%c0) : (i64) -> i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @eq(%a6, %s7, %cf, %enodev) : (i64, i64, i64, i64) -> i64
      %pr = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
      %s8 = arith.constant 8 : i64
      %a8 = func.call @eq(%a7, %s8, %pr, %c0) : (i64, i64, i64, i64) -> i64
      %back = llvm.call @vmem_present() : () -> i1
      %s9 = arith.constant 9 : i64
      %a9 = func.call @yes(%a8, %s9, %back) : (i64, i64, i1) -> i64
      %p2 = llvm.call @vmem_plug(%addr, %c1) : (i64, i64) -> i64
      %s10 = arith.constant 10 : i64
      %a10 = func.call @eq(%a9, %s10, %p2, %c0) : (i64, i64, i64, i64) -> i64
      %st = llvm.call @vmem_state(%addr, %c1) : (i64, i64) -> i64
      %s11 = arith.constant 11 : i64
      %a11 = func.call @eq(%a10, %s11, %st, %c0) : (i64, i64, i64, i64) -> i64
      %u2 = llvm.call @vmem_unplug(%addr, %c1) : (i64, i64) -> i64
      %s12 = arith.constant 12 : i64
      %a12 = func.call @eq(%a11, %s12, %u2, %c0) : (i64, i64, i64, i64) -> i64
      scf.yield %a12 : i64
    }
    return %r : i64
  }

  func.func @test_vsock_rebind() -> i64 attributes {test.cases = "vsock"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c11 = arith.constant 11 : i64
    %c19 = arith.constant 19 : i64
    %port = arith.constant 50123 : i64
    %port2 = arith.constant 50124 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%c19) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_novs : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      %cid = llvm.call @vsock_local_cid() : () -> i64
      %hascid = arith.cmpi sgt, %cid, %c0 : i64
      %s1 = arith.constant 1 : i64
      %a1 = func.call @yes(%c0, %s1, %hascid) : (i64, i64, i1) -> i64
      %h = llvm.call @vsock_listen(%port, %c1) : (i64, i64) -> i64
      %hok = arith.cmpi sge, %h, %c0 : i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @yes(%a1, %s2, %hok) : (i64, i64, i1) -> i64
      %rm = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
      %s3 = arith.constant 3 : i64
      %a3 = func.call @eq(%a2, %s3, %rm, %c0) : (i64, i64, i64, i64) -> i64
      %cid2 = llvm.call @vsock_local_cid() : () -> i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @eq(%a3, %s4, %cid2, %enodev) : (i64, i64, i64, i64) -> i64
      %l2 = llvm.call @vsock_listen(%port2, %c1) : (i64, i64) -> i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @eq(%a4, %s5, %l2, %enodev) : (i64, i64, i64, i64) -> i64
      // The listener is CLOSED (state, entry 6 of the info) until released.
      %info = llvm.alloca %c11 x i64 : (i64) -> !llvm.ptr
      %ci = llvm.call @vsock_conn_info(%h, %info) : (i64, !llvm.ptr) -> i64
      %s6 = arith.constant 6 : i64
      %a6 = func.call @eq(%a5, %s6, %ci, %c0) : (i64, i64, i64, i64) -> i64
      %stp = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %st = llvm.load %stp : !llvm.ptr -> i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @eq(%a6, %s7, %st, %c5) : (i64, i64, i64, i64) -> i64
      %cl = llvm.call @vsock_close(%h) : (i64) -> i64
      %s8 = arith.constant 8 : i64
      %a8 = func.call @eq(%a7, %s8, %cl, %c0) : (i64, i64, i64, i64) -> i64
      %pr = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
      %s9 = arith.constant 9 : i64
      %a9 = func.call @eq(%a8, %s9, %pr, %c0) : (i64, i64, i64, i64) -> i64
      %cid3 = llvm.call @vsock_local_cid() : () -> i64
      %s10 = arith.constant 10 : i64
      %a10 = func.call @eq(%a9, %s10, %cid3, %cid) : (i64, i64, i64, i64) -> i64
      %h2 = llvm.call @vsock_listen(%port, %c1) : (i64, i64) -> i64
      %h2ok = arith.cmpi sge, %h2, %c0 : i64
      %s11 = arith.constant 11 : i64
      %a11 = func.call @yes(%a10, %s11, %h2ok) : (i64, i64, i1) -> i64
      %a12 = scf.if %h2ok -> (i64) {
        %cl2 = llvm.call @vsock_close(%h2) : (i64) -> i64
        %s12 = arith.constant 12 : i64
        %x = func.call @eq(%a11, %s12, %cl2, %c0) : (i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a11 : i64
      }
      scf.yield %a12 : i64
    }
    return %r : i64
  }

  // balloon_pages() > 0, with `exact` also == balloon_target(), polled
  // every 10 ms for up to 30 s.
  func.func private @balloon_settled(%exact: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %step = arith.constant 10000000 : i64
    %limit = arith.constant 30000000000 : i64
    %true = arith.constant true
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %r = scf.while : () -> i1 {
      %p = llvm.call @balloon_pages() : () -> i64
      %t = llvm.call @balloon_target() : () -> i64
      %some = arith.cmpi sgt, %p, %c0 : i64
      %same = arith.cmpi eq, %p, %t : i64
      %both = arith.andi %some, %same : i1
      %ok = arith.select %exact, %both, %some : i1
      %now = llvm.call @monotonic_ns() : () -> i64
      %el = arith.subi %now, %t0 : i64
      %left = arith.cmpi ult, %el, %limit : i64
      %miss = arith.xori %ok, %true : i1
      %go = arith.andi %miss, %left : i1
      scf.condition(%go) %ok : i1
    } do {
    ^bb0(%x: i1):
      %s = llvm.call @sleep_ns(%step) : (i64) -> i1
      scf.yield
    }
    return %r : i1
  }

  func.func @test_balloon_bind_cycle() -> i64 attributes {test.cases = "balloon", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %enodev = arith.constant -19 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %pci = func.call @find(%c5) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %pci, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %m = llvm.mlir.addressof @m_nobal : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    } else {
      // The host's boot target (1000 MiB of 1 GiB) inflated the balloon.
      %inf = func.call @balloon_settled(%true) : (i1) -> i1
      %s1 = arith.constant 1 : i64
      %a1 = func.call @yes(%c0, %s1, %inf) : (i64, i64, i1) -> i64
      %held = llvm.call @balloon_pages() : () -> i64
      %free0 = llvm.call @phys_free_pages() : () -> i64
      %rm = llvm.call @device_remove(%pci) : (!llvm.ptr) -> i64
      %s2 = arith.constant 2 : i64
      %a2 = func.call @eq(%a1, %s2, %rm, %c0) : (i64, i64, i64, i64) -> i64
      %pg = llvm.call @balloon_pages() : () -> i64
      %s3 = arith.constant 3 : i64
      %a3 = func.call @eq(%a2, %s3, %pg, %enodev) : (i64, i64, i64, i64) -> i64
      %free1 = llvm.call @phys_free_pages() : () -> i64
      %gain = arith.subi %free1, %free0 : i64
      %half = arith.shrui %held, %c1 : i64
      %back = arith.cmpi sge, %gain, %half : i64
      %s4 = arith.constant 4 : i64
      %a4 = func.call @yes(%a3, %s4, %back) : (i64, i64, i1) -> i64
      %pr = llvm.call @device_probe(%pci) : (!llvm.ptr) -> i64
      %s5 = arith.constant 5 : i64
      %a5 = func.call @eq(%a4, %s5, %pr, %c0) : (i64, i64, i64, i64) -> i64
      %f = llvm.call @balloon_features() : () -> i64
      %fon = arith.cmpi sgt, %f, %c0 : i64
      %s6 = arith.constant 6 : i64
      %a6 = func.call @yes(%a5, %s6, %fon) : (i64, i64, i1) -> i64
      // The new worker follows the host's target when the device kept it.
      %t = llvm.call @balloon_target() : () -> i64
      %tok = arith.cmpi sge, %t, %c0 : i64
      %s7 = arith.constant 7 : i64
      %a7 = func.call @yes(%a6, %s7, %tok) : (i64, i64, i1) -> i64
      %want = arith.cmpi sgt, %t, %c0 : i64
      %a8 = scf.if %want -> (i64) {
        %again = func.call @balloon_settled(%true) : (i1) -> i1
        %s8 = arith.constant 8 : i64
        %x = func.call @yes(%a7, %s8, %again) : (i64, i64, i1) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %a7 : i64
      }
      scf.yield %a8 : i64
    }
    return %r : i64
  }
}
