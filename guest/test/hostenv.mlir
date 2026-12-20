// The verify case's host environment, for the tests that talk to host
// helpers (tools/verify.sh, tools/cases/*.sh).
//
// Design: nothing about the host is compiled into the tests.  The driver
// allocates the host's ports per case and passes them on the boot command
// line as "ports=<key>=<port>,..." (core/cmdline.mlir boot_arg); the host
// itself is the IPv4 default gateway (QEMU's user network maps the gateway
// address to the host's loopback, the namespace and socket-netdev peers
// answer as the gateway), taken from the route table.
//
//   t_port(key, keylen) -> port | -ENOENT    the value bound to key in the
//       ports= list.  O(command line length).
//   t_gateway4() -> v4 (host order) | 0      the next hop of the default
//       IPv4 route (route_lookup of 192.0.2.1, RFC 5737 TEST-NET-1)
//   t_gateway6(out16, timeout_ns) -> 0 | -ETIMEDOUT   the IPv6 default
//       router's global address (the host's, advertised with the PIO R
//       flag by the netns relay, tools/tap_relay.py ra), once we also hold
//       a global source address for it (SLAAC done).  Polls every 50 ms.
module {
  llvm.mlir.global internal constant @k_ports("ports")
  llvm.func @boot_arg(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @route_lookup(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @ipa_set4(!llvm.ptr, i64)
  llvm.func @ipa_get4(!llvm.ptr) -> i64
  llvm.func @ip6_router_global(!llvm.ptr) -> i64
  llvm.func @net_src_for(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @sleep_ns(i64) -> i1

  func.func @t_port(%key: !llvm.ptr, %keylen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %enoent = arith.constant -2 : i64
    %comma = arith.constant 44 : i8
    %eq = arith.constant 61 : i8
    %zero = arith.constant 48 : i8
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %kp = llvm.mlir.addressof @k_ports : !llvm.ptr
    %list = llvm.call @boot_arg(%kp, %c5, %lenp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
    %n = llvm.load %lenp : !llvm.ptr -> i64
    %null = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %list, %null : !llvm.ptr
    %n2 = arith.select %none, %c0, %n : i64
    // Entries "k=v" separated by ','; (position, result).
    %res:2 = scf.while (%i = %c0, %r = %enoent) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %n2 : i64
      %open = arith.cmpi eq, %r, %enoent : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %i, %r : i64, i64
    } do {
    ^bb0(%i: i64, %r0: i64):
      %end = scf.while (%j = %i) : (i64) -> i64 {
        %in = arith.cmpi ult, %j, %n2 : i64
        %c = scf.if %in -> (i1) {
          %p = llvm.getelementptr %list[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %nc = arith.cmpi ne, %b, %comma : i8
          scf.yield %nc : i1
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
      %wl = arith.subi %end, %i : i64
      %long = arith.cmpi ugt, %wl, %keylen : i64
      %hit = scf.if %long -> (i1) {
        %ep = arith.addi %i, %keylen : i64
        %epp = llvm.getelementptr %list[%ep] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %eb = llvm.load %epp : !llvm.ptr -> i8
        %iseq = arith.cmpi eq, %eb, %eq : i8
        %same = scf.for %k = %c0 to %keylen step %c1 iter_args(%acc = %iseq) -> (i1) : i64 {
          %ik = arith.addi %i, %k : i64
          %ap = llvm.getelementptr %list[%ik] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bp = llvm.getelementptr %key[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %a = llvm.load %ap : !llvm.ptr -> i8
          %b = llvm.load %bp : !llvm.ptr -> i8
          %e = arith.cmpi eq, %a, %b : i8
          %r2 = arith.andi %acc, %e : i1
          scf.yield %r2 : i1
        }
        scf.yield %same : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %r = scf.if %hit -> (i64) {
        %vs0 = arith.addi %i, %keylen : i64
        %vs = arith.addi %vs0, %c1 : i64
        %v = scf.for %k = %vs to %end step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %p = llvm.getelementptr %list[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %d8 = arith.subi %b, %zero : i8
          %d = arith.extui %d8 : i8 to i64
          %m = arith.muli %acc, %c10 : i64
          %s = arith.addi %m, %d : i64
          scf.yield %s : i64
        }
        scf.yield %v : i64
      } else {
        scf.yield %r0 : i64
      }
      %next = arith.addi %end, %c1 : i64
      scf.yield %next, %r : i64, i64
    }
    return %res#1 : i64
  }

  func.func @t_gateway4() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %dst = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nh = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %src = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %testnet = arith.constant 3221225985 : i64
    llvm.call @ipa_set4(%dst, %testnet) : (!llvm.ptr, i64) -> ()
    %r = llvm.call @route_lookup(%dst, %nh, %src) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %g = scf.if %ok -> (i64) {
      %v = llvm.call @ipa_get4(%nh) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %g : i64
  }

  func.func @t_gateway6(%out: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %fe = arith.constant -2 : i8
    %ms50 = arith.constant 50000000 : i64
    %etimedout = arith.constant -110 : i64
    %src = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %dl = arith.addi %t0, %timeout : i64
    %r = scf.while (%st = %etimedout) : (i64) -> i64 {
      %g = llvm.call @ip6_router_global(%out) : (!llvm.ptr) -> i64
      %hasg = arith.cmpi eq, %g, %c0 : i64
      %glob = scf.if %hasg -> (i1) {
        %e = llvm.call @net_src_for(%out, %src) : (!llvm.ptr, !llvm.ptr) -> i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %b0 = llvm.load %src : !llvm.ptr -> i8
        %nl = arith.cmpi ne, %b0, %fe : i8
        %x = arith.andi %ok, %nl : i1
        scf.yield %x : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %now = llvm.call @monotonic_ns() : () -> i64
      %late = arith.cmpi sge, %now, %dl : i64
      %stop = arith.ori %glob, %late : i1
      %true = arith.constant true
      %more = arith.xori %stop, %true : i1
      %res = arith.select %glob, %c0, %etimedout : i64
      scf.condition(%more) %res : i64
    } do {
    ^bb0(%st: i64):
      %s = llvm.call @sleep_ns(%ms50) : (i64) -> i1
      scf.yield %st : i64
    }
    return %r : i64
  }
}
