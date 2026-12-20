// `iommu`: DMA translation diagnostics.
//   iommu: units <n> domain-tables <pages> faults <f> viommu-faults <g>
//                                               (io/vtd_*.mlir, virtio/iommu)
//   unit <u>: mode <m> levels <l> rids <r> walks <w> lines <x> gsts 0x..
//       cap 0x.. ecap 0x..                     (vtd_unit_info keys 0..9)
//   <bdf> virtio <type>: direct                 (no IOMMU domain)
//   <bdf> virtio <type>: [vtd-domain <id>] [endpoint <id>] <key>=<value> ...
//                                               every dma_stat key 0..17
//   iova arenas live <n>                        (dma_stat key 18)
// O(units + devices * keys).
//   iommu translate <rid> <iova>  "dma: used|free" for the PCI function
//       with that requester id (dma_iova_used: allocated, cached or reserved
//       in its DMA address space), then "0x<iova> -> 0x<address> (<n>
//       bytes)": a software walk of rid's VT-d tables (vtd_translate,
//       vtd_page_size)
//   iommu irte <index>            the interrupt remapping entry's two words
module {
  // dma_stat key names, 16-byte slots, keys 0..17 (io/dma.mlir).
  llvm.mlir.global internal constant @dma_keys("maps\00\00\00\00\00\00\00\00\00\00\00\00unmaps\00\00\00\00\00\00\00\00\00\00flushes\00\00\00\00\00\00\00\00\00kind\00\00\00\00\00\00\00\00\00\00\00\00domain\00\00\00\00\00\00\00\00\00\00free_granules\00\00\00group\00\00\00\00\00\00\00\00\00\00\00granule_shift\00\00\00cache_hits\00\00\00\00\00\00cache_misses\00\00\00\00cached_blocks\00\00\00evictions\00\00\00\00\00\00\00bounce_chunks\00\00\00deferred_freed\00\00identity_end\00\00\00\00bounce_slots\00\00\00\00idle_cached\00\00\00\00\00free_segments\00\00\00")
  llvm.mlir.global internal constant @s_head("iommu: units \00")
  llvm.mlir.global internal constant @s_tables(" domain-tables \00")
  llvm.mlir.global internal constant @s_unit("unit \00")
  llvm.mlir.global internal constant @s_mode(": mode \00")
  llvm.mlir.global internal constant @s_levels(" levels \00")
  llvm.mlir.global internal constant @s_rids(" rids \00")
  llvm.mlir.global internal constant @s_walks(" walks \00")
  llvm.mlir.global internal constant @s_lines(" lines \00")
  llvm.mlir.global internal constant @s_gsts(" gsts 0x\00")
  llvm.mlir.global internal constant @s_cap(" cap 0x\00")
  llvm.mlir.global internal constant @s_ecap(" ecap 0x\00")
  llvm.mlir.global internal constant @s_virtio(" virtio \00")
  llvm.mlir.global internal constant @s_direct(": direct\0A\00")
  llvm.mlir.global internal constant @s_colon(":\00")
  llvm.mlir.global internal constant @s_dused("dma: used\0A\00")
  llvm.mlir.global internal constant @s_dfree("dma: free\0A\00")
  llvm.mlir.global internal constant @s_live("iova arenas live \00")
  llvm.mlir.global external constant @sh_usage_iommu() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_faults(" faults \00")
  llvm.mlir.global internal constant @s_vfaults(" viommu-faults \00")
  llvm.mlir.global internal constant @s_vdom(" vtd-domain \00")
  llvm.mlir.global internal constant @s_ep(" endpoint \00")
  llvm.mlir.global internal constant @s_translate("translate\00")
  llvm.mlir.global internal constant @s_irte("irte\00")
  llvm.mlir.global internal constant @e_translate("iommu translate\00")
  llvm.mlir.global internal constant @e_irte("iommu irte\00")
  llvm.mlir.global internal constant @s_arrow(" -> 0x\00")
  llvm.mlir.global internal constant @s_open(" (\00")
  llvm.mlir.global internal constant @s_bytes(" bytes)\0A\00")
  llvm.mlir.global internal constant @s_irteh("irte \00")
  llvm.mlir.global internal constant @s_c0x(": 0x\00")
  llvm.mlir.global internal constant @s_s0x(" 0x\00")
  llvm.mlir.global internal constant @s_0x("0x\00")

  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puti(!llvm.ptr, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @vtd_units() -> i64
  llvm.func @vtd_unit_info(i64, i64) -> i64
  llvm.func @vtd_domain_tables() -> i64
  llvm.func @pci_dev_count() -> i64
  llvm.func @pci_dev_at(i64) -> !llvm.ptr
  llvm.func @pci_virtio_type(!llvm.ptr) -> i64
  llvm.func @dma_stat(!llvm.ptr, i64) -> i64
  llvm.func @dma_iova_used(!llvm.ptr, i64) -> i1
  llvm.func @vtd_faults() -> i64
  llvm.func @vtd_rid_domain(i64) -> !llvm.ptr
  llvm.func @vtd_domain_id(!llvm.ptr) -> i64
  llvm.func @vtd_translate(i64, i64) -> i64
  llvm.func @vtd_page_size(i64, i64) -> i64
  llvm.func @vtd_irte_get(i64, !llvm.ptr) -> i64
  llvm.func @viommu_faults() -> i64
  llvm.func @viommu_endpoint(!llvm.ptr) -> i64
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64

  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @lab(%ctx: !llvm.ptr, %s: !llvm.ptr, %v: i64) {
    %a = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %b = llvm.call @sh_puti(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  func.func private @labx(%ctx: !llvm.ptr, %s: !llvm.ptr, %v: i64) {
    %a = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    %b = llvm.call @sh_puthex(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }

  func.func private @report(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %enodev = arith.constant -19 : i64
    %nl = arith.constant 10 : i8
    %sp = arith.constant 32 : i8
    %eq = arith.constant 61 : i8
    %units = llvm.call @vtd_units() : () -> i64
    %tables = llvm.call @vtd_domain_tables() : () -> i64
    %h = llvm.mlir.addressof @s_head : !llvm.ptr
    func.call @lab(%ctx, %h, %units) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t = llvm.mlir.addressof @s_tables : !llvm.ptr
    func.call @lab(%ctx, %t, %tables) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %vf = llvm.call @vtd_faults() : () -> i64
    %sf = llvm.mlir.addressof @s_faults : !llvm.ptr
    func.call @lab(%ctx, %sf, %vf) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %gf = llvm.call @viommu_faults() : () -> i64
    %sg = llvm.mlir.addressof @s_vfaults : !llvm.ptr
    func.call @lab(%ctx, %sg, %gf) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %x0 = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    scf.for %u = %c0 to %units step %c1 : i64 {
      %su = llvm.mlir.addressof @s_unit : !llvm.ptr
      %a = llvm.call @sh_puts(%ctx, %su) : (!llvm.ptr, !llvm.ptr) -> i64
      %b = llvm.call @sh_putu(%ctx, %u) : (!llvm.ptr, i64) -> i64
      %mode = llvm.call @vtd_unit_info(%u, %c3) : (i64, i64) -> i64
      %lev = llvm.call @vtd_unit_info(%u, %c4) : (i64, i64) -> i64
      %rids = llvm.call @vtd_unit_info(%u, %c5) : (i64, i64) -> i64
      %walks = llvm.call @vtd_unit_info(%u, %c8) : (i64, i64) -> i64
      %lines = llvm.call @vtd_unit_info(%u, %c9) : (i64, i64) -> i64
      %gsts = llvm.call @vtd_unit_info(%u, %c0) : (i64, i64) -> i64
      %cap = llvm.call @vtd_unit_info(%u, %c1) : (i64, i64) -> i64
      %ecap = llvm.call @vtd_unit_info(%u, %c2) : (i64, i64) -> i64
      %s0 = llvm.mlir.addressof @s_mode : !llvm.ptr
      func.call @lab(%ctx, %s0, %mode) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s1 = llvm.mlir.addressof @s_levels : !llvm.ptr
      func.call @lab(%ctx, %s1, %lev) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s2 = llvm.mlir.addressof @s_rids : !llvm.ptr
      func.call @lab(%ctx, %s2, %rids) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s3 = llvm.mlir.addressof @s_walks : !llvm.ptr
      func.call @lab(%ctx, %s3, %walks) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s4 = llvm.mlir.addressof @s_lines : !llvm.ptr
      func.call @lab(%ctx, %s4, %lines) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s5 = llvm.mlir.addressof @s_gsts : !llvm.ptr
      func.call @labx(%ctx, %s5, %gsts) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s6 = llvm.mlir.addressof @s_cap : !llvm.ptr
      func.call @labx(%ctx, %s6, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %s7 = llvm.mlir.addressof @s_ecap : !llvm.ptr
      func.call @labx(%ctx, %s7, %ecap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %e = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    }
    %ndev = llvm.call @pci_dev_count() : () -> i64
    %names = llvm.mlir.addressof @dma_keys : !llvm.ptr
    scf.for %i = %c0 to %ndev step %c1 : i64 {
      %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
      %bdf32 = layout.load %d, @pci::@bdf : !llvm.ptr -> i32
      %bdf = arith.extui %bdf32 : i32 to i64
      %c8s = arith.constant 8 : i64
      %rid = arith.shrui %bdf, %c8s : i64
      %a = llvm.call @sh_puthex(%ctx, %rid) : (!llvm.ptr, i64) -> i64
      %vt = llvm.call @pci_virtio_type(%d) : (!llvm.ptr) -> i64
      %sv = llvm.mlir.addressof @s_virtio : !llvm.ptr
      func.call @lab(%ctx, %sv, %vt) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %kind = llvm.call @dma_stat(%d, %c3) : (!llvm.ptr, i64) -> i64
      %direct = arith.cmpi eq, %kind, %enodev : i64
      scf.if %direct {
        %sd = llvm.mlir.addressof @s_direct : !llvm.ptr
        %x = llvm.call @sh_puts(%ctx, %sd) : (!llvm.ptr, !llvm.ptr) -> i64
      } else {
        %sc = llvm.mlir.addressof @s_colon : !llvm.ptr
        %x = llvm.call @sh_puts(%ctx, %sc) : (!llvm.ptr, !llvm.ptr) -> i64
        %dom = llvm.call @vtd_rid_domain(%rid) : (i64) -> !llvm.ptr
        %nulld = llvm.mlir.zero : !llvm.ptr
        %hasdom = llvm.icmp "ne" %dom, %nulld : !llvm.ptr
        scf.if %hasdom {
          %did = llvm.call @vtd_domain_id(%dom) : (!llvm.ptr) -> i64
          %sd = llvm.mlir.addressof @s_vdom : !llvm.ptr
          func.call @lab(%ctx, %sd, %did) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %isv = arith.cmpi eq, %kind, %c2 : i64
        scf.if %isv {
          %ep = llvm.call @viommu_endpoint(%d) : (!llvm.ptr) -> i64
          %se = llvm.mlir.addressof @s_ep : !llvm.ptr
          func.call @lab(%ctx, %se, %ep) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %nk = arith.subi %c18, %c0 : i64
        scf.for %k = %c0 to %nk step %c1 : i64 {
          %v = llvm.call @dma_stat(%d, %k) : (!llvm.ptr, i64) -> i64
          %y = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
          %o = arith.muli %k, %c16 : i64
          %np = llvm.getelementptr %names[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %z = llvm.call @sh_puts(%ctx, %np) : (!llvm.ptr, !llvm.ptr) -> i64
          %w = llvm.call @sh_putc(%ctx, %eq) : (!llvm.ptr, i8) -> i64
          %q = llvm.call @sh_puti(%ctx, %v) : (!llvm.ptr, i64) -> i64
        }
        %e = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
      }
    }
    %some = arith.cmpi ugt, %ndev, %c0 : i64
    scf.if %some {
      %d0 = llvm.call @pci_dev_at(%c0) : (i64) -> !llvm.ptr
      %live = llvm.call @dma_stat(%d0, %c18) : (!llvm.ptr, i64) -> i64
      %sl = llvm.mlir.addressof @s_live : !llvm.ptr
      func.call @lab(%ctx, %sl, %live) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %e = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    }
    return %c0 : i64
  }


  func.func private @translate(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ridp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %iovap = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ok1_v, %ok1_e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    llvm.store %ok1_v, %ridp : i64, !llvm.ptr
    %ok1_z = arith.constant 0 : i64
    %ok1 = arith.cmpi eq, %ok1_e, %ok1_z : i64
    %ok2_v, %ok2_e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    llvm.store %ok2_v, %iovap : i64, !llvm.ptr
    %ok2_z = arith.constant 0 : i64
    %ok2 = arith.cmpi eq, %ok2_e, %ok2_z : i64
    %ok = arith.andi %ok1, %ok2 : i1
    %r = scf.if %ok -> (i64) {
      %rid = llvm.load %ridp : !llvm.ptr -> i64
      %iova = llvm.load %iovap : !llvm.ptr -> i64
      // The PCI function with this requester id, if any: whether its DMA
      // layer has the IOVA allocated, cached or reserved.
      %ndev = llvm.call @pci_dev_count() : () -> i64
      %nullp = llvm.mlir.zero : !llvm.ptr
      %c8s = arith.constant 8 : i64
      %dev = scf.for %i = %c0 to %ndev step %c1 iter_args(%f = %nullp) -> (!llvm.ptr) : i64 {
        %d = llvm.call @pci_dev_at(%i) : (i64) -> !llvm.ptr
        %bdf32 = layout.load %d, @pci::@bdf : !llvm.ptr -> i32
        %bdf = arith.extui %bdf32 : i32 to i64
        %r0 = arith.shrui %bdf, %c8s : i64
        %hit = arith.cmpi eq, %r0, %rid : i64
        %g = arith.select %hit, %d, %f : !llvm.ptr
        scf.yield %g : !llvm.ptr
      }
      %found = llvm.icmp "ne" %dev, %nullp : !llvm.ptr
      scf.if %found {
        %used = llvm.call @dma_iova_used(%dev, %iova) : (!llvm.ptr, i64) -> i1
        %su = llvm.mlir.addressof @s_dused : !llvm.ptr
        %sf = llvm.mlir.addressof @s_dfree : !llvm.ptr
        %m = arith.select %used, %su, %sf : !llvm.ptr
        %x = llvm.call @sh_puts(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> i64
      }
      %pa = llvm.call @vtd_translate(%rid, %iova) : (i64, i64) -> i64
      %bad = arith.cmpi slt, %pa, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        %m = llvm.mlir.addressof @e_translate : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %m, %pa) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %sz = llvm.call @vtd_page_size(%rid, %iova) : (i64, i64) -> i64
        %s0 = llvm.mlir.addressof @s_0x : !llvm.ptr
        func.call @labx(%ctx, %s0, %iova) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %s1 = llvm.mlir.addressof @s_arrow : !llvm.ptr
        func.call @labx(%ctx, %s1, %pa) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %s2 = llvm.mlir.addressof @s_open : !llvm.ptr
        func.call @lab(%ctx, %s2, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %s3 = llvm.mlir.addressof @s_bytes : !llvm.ptr
        %x = llvm.call @sh_puts(%ctx, %s3) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_iommu : !llvm.ptr
      %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func private @irte(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %nl = arith.constant 10 : i8
    %ip = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ok_v, %ok_e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    llvm.store %ok_v, %ip : i64, !llvm.ptr
    %ok_z = arith.constant 0 : i64
    %ok = arith.cmpi eq, %ok_e, %ok_z : i64
    %r = scf.if %ok -> (i64) {
      %i = llvm.load %ip : !llvm.ptr -> i64
      %out = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %e = llvm.call @vtd_irte_get(%i, %out) : (i64, !llvm.ptr) -> i64
      %bad = arith.cmpi slt, %e, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        %m = llvm.mlir.addressof @e_irte : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %p1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %lo = llvm.load %out : !llvm.ptr -> i64
        %hi = llvm.load %p1 : !llvm.ptr -> i64
        %s0 = llvm.mlir.addressof @s_irteh : !llvm.ptr
        func.call @lab(%ctx, %s0, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %s1 = llvm.mlir.addressof @s_c0x : !llvm.ptr
        func.call @labx(%ctx, %s1, %lo) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %s2 = llvm.mlir.addressof @s_s0x : !llvm.ptr
        func.call @labx(%ctx, %s2, %hi) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %x = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_iommu : !llvm.ptr
      %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_iommu(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %plain = arith.cmpi eq, %argc, %c1 : i64
    %st = llvm.mlir.addressof @s_translate : !llvm.ptr
    %si = llvm.mlir.addressof @s_irte : !llvm.ptr
    %ist0 = llvm.call @sh_arg_is(%ctx, %c1, %st) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isi0 = llvm.call @sh_arg_is(%ctx, %c1, %si) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %four = arith.cmpi eq, %argc, %c4 : i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %ist = arith.andi %ist0, %four : i1
    %isi = arith.andi %isi0, %three : i1
    %r = scf.if %plain -> (i64) {
      %v = func.call @report(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %r2 = scf.if %ist -> (i64) {
        %v = func.call @translate(%ctx) : (!llvm.ptr) -> i64
        scf.yield %v : i64
      } else {
        %r3 = scf.if %isi -> (i64) {
          %v = func.call @irte(%ctx) : (!llvm.ptr) -> i64
          scf.yield %v : i64
        } else {
          %u = llvm.mlir.addressof @sh_usage_iommu : !llvm.ptr
          %v = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %v : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
