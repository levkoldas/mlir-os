// ARP input policy (net/arp.mlir), case net (needs the DHCP address).
//
// test_arp_sender_unicast  ARP requests for our address from 10.0.2.77
//                          (TEST: an unused host on the slirp subnet):
//                          one with a multicast sender MAC
//                          01:00:5e:00:00:01 is not learned, one with a
//                          unicast MAC 52:54:00:aa:bb:cc is (and its MAC
//                          read back); a request from 224.0.0.9 is not
//                          learned; arp_output to next hop 0.0.0.0 fails
//                          with -EHOSTUNREACH instead of queueing on a free
//                          pending entry.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @arp_input(!llvm.ptr)
  llvm.func @arp_lookup(i64, !llvm.ptr) -> i64
  llvm.func @arp_output(!llvm.ptr, i64) -> i64
  llvm.func @dhcp_wait(i64) -> i64
  llvm.func @net_addr4() -> i64
  llvm.func @pkt_alloc() -> !llvm.ptr
  llvm.func @pkt_put(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @be16_st(!llvm.ptr, i64)
  llvm.func @be32_st(!llvm.ptr, i64)
  llvm.func @t_skip(!llvm.ptr) -> i64

  llvm.mlir.global internal constant @m_nodhcp("arp: no DHCP lease\00")

  // Feeds arp_input a request "who has tpa? tell spa" from MAC hi:lo
  // (hi = the first 2 bytes, lo = the last 4).
  func.func private @t_req(%spa: i64, %tpa: i64, %hi: i64, %lo: i64) {
    %c42 = arith.constant 42 : i64
    %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
    %f = llvm.call @pkt_put(%p, %c42) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = arith.constant 0 : i8
    %u = llvm.call @memset(%f, %z, %c42) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %f12 = llvm.getelementptr %f[12] : (!llvm.ptr) -> !llvm.ptr, i8
    %et = arith.constant 2054 : i64
    llvm.call @be16_st(%f12, %et) : (!llvm.ptr, i64) -> ()
    %a = llvm.getelementptr %f[14] : (!llvm.ptr) -> !llvm.ptr, i8
    %one = arith.constant 1 : i64
    llvm.call @be16_st(%a, %one) : (!llvm.ptr, i64) -> ()
    %a2 = llvm.getelementptr %a[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %ip = arith.constant 2048 : i64
    llvm.call @be16_st(%a2, %ip) : (!llvm.ptr, i64) -> ()
    %a4 = llvm.getelementptr %a[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %hlp = arith.constant 1540 : i64
    llvm.call @be16_st(%a4, %hlp) : (!llvm.ptr, i64) -> ()
    %a6 = llvm.getelementptr %a[6] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%a6, %one) : (!llvm.ptr, i64) -> ()
    %a8 = llvm.getelementptr %a[8] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be16_st(%a8, %hi) : (!llvm.ptr, i64) -> ()
    %a10 = llvm.getelementptr %a[10] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%a10, %lo) : (!llvm.ptr, i64) -> ()
    %a14 = llvm.getelementptr %a[14] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%a14, %spa) : (!llvm.ptr, i64) -> ()
    %a24 = llvm.getelementptr %a[24] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @be32_st(%a24, %tpa) : (!llvm.ptr, i64) -> ()
    llvm.call @arp_input(%p) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_arp_sender_unicast() -> i64 attributes {test.cases = "net", test.timeout_ms = 40000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %wait = arith.constant 30000000000 : i64
    %d = llvm.call @dhcp_wait(%wait) : (i64) -> i64
    %bound = arith.cmpi eq, %d, %c0 : i64
    %r = scf.if %bound -> (i64) {
      %me = llvm.call @net_addr4() : () -> i64
      %peer = arith.constant 167772749 : i64
      %mac = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      // Multicast sender MAC 01:00:5e:00:00:01: not learned.
      %mhi = arith.constant 256 : i64
      %mlo = arith.constant 1577058305 : i64
      func.call @t_req(%peer, %me, %mhi, %mlo) : (i64, i64, i64, i64) -> ()
      %k1 = llvm.call @arp_lookup(%peer, %mac) : (i64, !llvm.ptr) -> i64
      %r1 = func.call @t_expect_eq(%c0, %k1, %c0, %c1) : (i64, i64, i64, i64) -> i64
      // Multicast sender address: not learned.
      %grp = arith.constant 3758096393 : i64
      %uhi = arith.constant 21076 : i64
      %ulo = arith.constant 11189196 : i64
      func.call @t_req(%grp, %me, %uhi, %ulo) : (i64, i64, i64, i64) -> ()
      %k2 = llvm.call @arp_lookup(%grp, %mac) : (i64, !llvm.ptr) -> i64
      %c2 = arith.constant 2 : i64
      %r2 = func.call @t_expect_eq(%r1, %k2, %c0, %c2) : (i64, i64, i64, i64) -> i64
      // Unicast 52:54:00:aa:bb:cc: learned.
      func.call @t_req(%peer, %me, %uhi, %ulo) : (i64, i64, i64, i64) -> ()
      %k3 = llvm.call @arp_lookup(%peer, %mac) : (i64, !llvm.ptr) -> i64
      %c3 = arith.constant 3 : i64
      %r3 = func.call @t_expect_eq(%r2, %k3, %c1, %c3) : (i64, i64, i64, i64) -> i64
      %b0 = llvm.load %mac : !llvm.ptr -> i8
      %b0w = arith.extui %b0 : i8 to i64
      %w52 = arith.constant 82 : i64
      %c4 = arith.constant 4 : i64
      %r4 = func.call @t_expect_eq(%r3, %b0w, %w52, %c4) : (i64, i64, i64, i64) -> i64
      // Next hop 0.0.0.0.
      %p = llvm.call @pkt_alloc() : () -> !llvm.ptr
      %c20 = arith.constant 20 : i64
      %f = llvm.call @pkt_put(%p, %c20) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.call @arp_output(%p, %c0) : (!llvm.ptr, i64) -> i64
      %eh = arith.constant -113 : i64
      %c5 = arith.constant 5 : i64
      %r5 = func.call @t_expect_eq(%r4, %x, %eh, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %r5 : i64
    } else {
      %m = llvm.mlir.addressof @m_nodhcp : !llvm.ptr
      %s = llvm.call @t_skip(%m) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }
}
