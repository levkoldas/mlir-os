// `net coal` (dispatched from apps/cmd_net.mlir): virtio-net notification
// coalescing (net/netcoal.mlir, virtio 1.3 §5.1.6.5.6), like ethtool -c/-C.
//   net coal                          one line per queue pair: "coal q<k>:
//                                     usecs=U packets=P adaptive=A
//                                     profile=I irqs=N", the receive
//                                     parameters read back from the device
//                                     (net_coal_get), the tuner state and
//                                     the receive queue's interrupts
//                                     (net_pair_stat kind 3); O(pairs)
//                                     control commands
//   net coal <pair> <usecs> <packets> explicit receive parameters, the
//                                     pair's tuner stops (net_coal_set)
//   net coal <pair> adaptive          the tuner again
module {
  llvm.mlir.global internal constant @t_q("coal q\00")
  llvm.mlir.global internal constant @n_coal(": usecs=\00 packets=\00 adaptive=\00 profile=\00")
  llvm.mlir.global internal constant @s_irqs(" irqs=\00")
  llvm.mlir.global internal constant @s_adaptive("adaptive\00")
  llvm.mlir.global internal constant @e_coal("net coal\00")
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @net_pairs() -> i64
  llvm.func @net_pair_stat(i64, i64) -> i64
  llvm.func @net_coal_get(i64, !llvm.ptr) -> i64
  llvm.func @net_coal_set(i64, i64, i64) -> i64


  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %nl = arith.constant 10 : i8
    %out = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %tq = llvm.mlir.addressof @t_q : !llvm.ptr
    %names = llvm.mlir.addressof @n_coal : !llvm.ptr
    %sirq = llvm.mlir.addressof @s_irqs : !llvm.ptr
    %np = llvm.call @net_pairs() : () -> i64
    %err = scf.for %k = %c0 to %np step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %e = llvm.call @net_coal_get(%k, %out) : (i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      scf.if %ok {
        %a = llvm.call @sh_puts(%ctx, %tq) : (!llvm.ptr, !llvm.ptr) -> i64
        %b = llvm.call @sh_putu(%ctx, %k) : (!llvm.ptr, i64) -> i64
        %end = scf.for %i = %c0 to %c4 step %c1 iter_args(%p = %names) -> (!llvm.ptr) : i64 {
          %w = llvm.call @sh_puts(%ctx, %p) : (!llvm.ptr, !llvm.ptr) -> i64
          %vp = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %vp : !llvm.ptr -> i64
          %u = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
          %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
          %l1 = arith.addi %l, %c1 : i64
          %q = llvm.getelementptr %p[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          scf.yield %q : !llvm.ptr
        }
        %c = llvm.call @sh_puts(%ctx, %sirq) : (!llvm.ptr, !llvm.ptr) -> i64
        %irq = llvm.call @net_pair_stat(%k, %c3) : (i64, i64) -> i64
        %d = llvm.call @sh_putu(%ctx, %irq) : (!llvm.ptr, i64) -> i64
        %f = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
      }
      %first = arith.cmpi eq, %acc, %c0 : i64
      %n = arith.select %first, %e, %acc : i64
      scf.yield %n : i64
    }
    return %err : i64
  }

  func.func private @set(%ctx: !llvm.ptr) -> i64 {
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %m1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %pair:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %pair_z = arith.constant 0 : i64
    %pair_ok = arith.cmpi eq, %pair#1, %pair_z : i64
    %sad = llvm.mlir.addressof @s_adaptive : !llvm.ptr
    %four = arith.cmpi eq, %argc, %c4 : i64
    %five = arith.cmpi eq, %argc, %c5 : i64
    %isad = llvm.call @sh_arg_is(%ctx, %c3, %sad) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %adok = arith.andi %four, %isad : i1
    %r = scf.if %adok -> (i64) {
      %x = scf.if %pair_ok -> (i64) {
        %y = llvm.call @net_coal_set(%pair#0, %m1, %m1) : (i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %x : i64
    } else {
      %us:2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      %us_z = arith.constant 0 : i64
      %us_ok = arith.cmpi eq, %us#1, %us_z : i64
      %pk:2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
      %pk_z = arith.constant 0 : i64
      %pk_ok = arith.cmpi eq, %pk#1, %pk_z : i64
      %o1 = arith.andi %pair_ok, %us_ok : i1
      %o2 = arith.andi %o1, %pk_ok : i1
      %ok = arith.andi %o2, %five : i1
      %x = scf.if %ok -> (i64) {
        %y = llvm.call @net_coal_set(%pair#0, %us#0, %pk#0) : (i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @net_cmd_coal(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %isshow = arith.cmpi eq, %argc, %c2 : i64
    %e = scf.if %isshow -> (i64) {
      %x = func.call @show(%ctx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = func.call @set(%ctx) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %bad = arith.cmpi ne, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %m = llvm.mlir.addressof @e_coal : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
