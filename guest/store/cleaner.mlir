// Segment cleaner (spec §14.4-14.5): reclaims log segments by relocating
// their live contents, with cost-benefit victim selection (Rosenblum and
// Ousterhout, "The Design and Implementation of a Log-Structured File
// System", ACM TOCS 10(1), 1992, §3.6): a sealed segment with live
// fraction u and age a (time since its newest write) scores
// benefit / cost = (1 - u) a / (1 + u).  A pass takes the @CLEAN_VICTIMS
// best-scoring segments of one scan and relocates them with one task per
// shard (each shard handles its part of every victim in turn), so the
// shards' relocations, commits and device queues run in parallel, as
// ScaleLFS shows a single cleaner and its shared metadata become the
// bottleneck ("ScaleLFS: A Log-Structured File System with Scalable
// Garbage Collection", FAST 2025, SPEC [D19]).  Relocated survivors go to
// the shard's cold placement stream (store/store_log.mlir), away from hot
// short-lived data.  At most st_compress_width (store/ctl.mlir) shard tasks
// run at once: relocation recompresses cold data, so the joint
// controller's compression parallelism bounds the pass under CPU
// pressure; that many workers claim the shards in order, each starting
// the next shard as soon as it finishes one (no barrier between groups
// of shards, so one slow shard delays only its own worker).
//
// What a victim S holds comes from its segment summary (store/store_log.mlir:
// every B+tree node and extent written to S, appended at write time,
// rebuilt at mount), as in LFS's segment summary blocks: the cleaner
// copies the summary once and checks each entry against the trees, so a
// pass costs O(entries of S x log n) tree steps plus the live bytes of S,
// independent of the size of the trees.  For every shard:
//   1. delta extents in S (descriptor owner != 0) whose owner's live chunk
//      version still uses them are folded into one plain extent
//      (obj_merge_chunk: spec §14.3 bounded deltas are folded by the
//      cleaner; a chunk version a snapshot still sees is left as it is and
//      only relocated).  The chunk is found by scanning the owner's chunk
//      entries;
//   2. the summary's extents still located in S are collected from the
//      extent table, and every summary node still in its tree is copied on
//      write (bpt_touch), so the next commit writes it elsewhere: the
//      summary nodes' images are read ahead in parallel windows without
//      the shard lock, the tree steps run under it and any other node read
//      happens with it dropped (store/store_log.mlir pager);
//   3. the collected extents are read (blkfair class 2, bulk: cleaning is
//      throttled behind interactive reads and synchronous writes, spec
//      §15.4) and verified; extents older than the cold age (1 hour by
//      default, store_set_cold_age) that were not recompressed for cold
//      data before (@EXT_COLD) are recompressed with Zstandard level 19
//      (spec §14.2: denser codec for cold data; kept only when smaller,
//      then flagged @EXT_COLD; typed column extents, @CODEC_TCOL of
//      store/tcol.mlir, keep their encoding); on an encrypted volume with
//      the key unlocked, extents written before encryption was enabled
//      are sealed on the way (store/crypt.mlir);
//   4. under the lock, each extent still at its old location is appended
//      to the shard's log (and to that segment's summary) and its
//      descriptor updated in place: the extent id is stable, so the live
//      and history chunk versions (objects, clones, snapshots) that share
//      it by reference count need no rewrite (spec §12.2, §14.4); the old
//      bytes are freed;
//   5. the shard commits; the old locations return to S after the commit
//      is durable and S becomes free when its live count reaches zero.
// Bytes still pinned in S (the current checkpoint block and commit records
// written after it) keep it allocated; it is marked residual and not
// chosen again (it frees itself when those references go).
//
// The maintenance task (store/store_sb.mlir) runs cleaner_pass when fewer
// than 10% of the segments are free (spec §14.5: clean before allocation
// fails), and only below 5% while the joint resource controller reports
// overload (core/resctl.mlir, spec §5.5); writers leave the relocation
// reserve (store/segalloc.mlir).  Overload also defers cold recompression
// (step 3) in automatic passes (cleaner_pass: the maintenance task's, and
// those of writers and commits out of segments): an extent moved meanwhile
// keeps its codec and is recompressed by a later pass, so background
// compression runs in batches when CPU time is spare.  The passes of
// store_clean, an explicit request, recompress whatever the load, so its
// result does not depend on the machine's load.  A pass bills the volume's maintenance job (spec 5.1;
// store/codec.mlir st_maint_enter), also when a writer runs it.
//
//   cleaner_pass(st) -> segments cleaned (1..@CLEAN_VICTIMS; 1 when it
//       waited for a concurrent pass) | 0 no victim | err.  Writers and
//       commits that run out of segments call it and retry (store_commit,
//       obj_write).
//   store_clean(st, max) -> segments cleaned by passes run until max is
//       reached or no victim is left (the last pass may pass max by less
//       than @CLEAN_VICTIMS) | err
// Victims come from the approximate cost-benefit bins of
// store/segacct.mlir (segments filed by free space, oldest first within a
// bin), so selection does not scan the segment table.
// Complexity: selection O(@SEG_BINS x @CLEAN_VICTIMS); cleaning O(summary entries of the
// victim) tree lookups (O(log n) node visits each), one node image read
// per summary node, a scan of the owner object's chunks per delta extent,
// plus the live bytes of the victim.
module {
  llvm.func @ext_composite(!llvm.ptr) -> i1
  llvm.func @resctl_level() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @st_mres_take(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_mres_bsize(!llvm.ptr) -> i64
  llvm.func @st_mres_free(!llvm.ptr, !llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_touch(!llvm.ptr, i64) -> i64
  llvm.func @st_pager_init(!llvm.ptr)
  llvm.func @st_pager_begin(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @st_pager_end(!llvm.ptr)
  llvm.func @st_pager_missed(!llvm.ptr) -> i1
  llvm.func @st_pager_fill(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_pager_add(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @st_pager_free(!llvm.ptr)
  llvm.func @st_meta_read(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @st_now(!llvm.ptr) -> i64
  llvm.func @st_cold_age(!llvm.ptr) -> i64
  llvm.func @st_seg_ent(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @st_seg_lock(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @st_seg_unlock(!llvm.ptr)
  llvm.func @st_seg_victims(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_seg_note(!llvm.ptr, i64, i1)
  llvm.func @st_seg_base(i64) -> i64
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_ext_put(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_sum_extent(!llvm.ptr, i64, i64) -> i64
  llvm.func @st_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_free(!llvm.ptr, i64, i64)
  llvm.func @st_read(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @st_commit(!llvm.ptr, i64) -> i64
  llvm.func @st_clean_begin(!llvm.ptr) -> i64
  llvm.func @st_clean_end(!llvm.ptr)
  llvm.func @extent_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @extent_incompressible(!llvm.ptr, i64) -> i1
  llvm.func @extent_unpack(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_crypt_on(!llvm.ptr) -> i1
  llvm.func @store_crypt_state(!llvm.ptr) -> i64
  llvm.func @st_seal(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_merge_chunk(!llvm.ptr, i64, i64) -> i64
  llvm.func @extent_read_stored(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @st_mirror_on(!llvm.ptr) -> i1
  llvm.func @store_dict_current(!llvm.ptr) -> i64
  llvm.func @st_maint_enter(!llvm.ptr) -> !llvm.ptr
  llvm.func @st_dict_pick(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @st_maint_exit(!llvm.ptr, !llvm.ptr)
  llvm.func @st_dict_get(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @st_compress_width(!llvm.ptr) -> i64
  llvm.func @st_reserve_ok(!llvm.ptr, i64)
  llvm.func @zstd_compress_dict(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64

  // Encodes decoded chunk bytes for relocation into dst (codec word in
  // *cout): a cold recompression uses Zstandard level 19 with the
  // dictionary most similar to the chunk (st_dict_pick: the current one
  // unless an older one shares more sketch features; codec 3, its id in
  // bits 16-31) when one exists and it saves a tenth, else Zstandard level
  // 19 alone (cold) or LZ4; bytes that look compressed already
  // (extent_incompressible) stay raw.
  func.func private @encode_cold(%s: !llvm.ptr, %src: !llvm.ptr, %len: i64, %cold: i1, %recomp: i1, %dst: !llvm.ptr, %cout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c19 = arith.constant 19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cur = scf.if %recomp -> (i64) {
      %x = llvm.call @store_dict_current(%s) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %has = arith.cmpi sgt, %cur, %c0 : i64
    // The dictionary most similar to the chunk (store/codec.mlir).
    %did = scf.if %has -> (i64) {
      %x = llvm.call @st_dict_pick(%s, %src, %len, %cur) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %lp : i64, !llvm.ptr
    %dict = scf.if %has -> (!llvm.ptr) {
      %x = llvm.call @st_dict_get(%s, %did, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %usable = llvm.icmp "ne" %dict, %null : !llvm.ptr
    %n9 = arith.muli %len, %c9 : i64
    %cap = arith.divui %n9, %c10 : i64
    %dn = scf.if %usable -> (i64) {
      %dl = llvm.load %lp : !llvm.ptr -> i64
      %x = llvm.call @zstd_compress_dict(%dst, %cap, %src, %len, %c19, %dict, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %cm1 = arith.constant -1 : i64
      scf.yield %cm1 : i64
    }
    %won = arith.cmpi sgt, %dn, %c0 : i64
    %r = scf.if %won -> (i64) {
      %kd = layout.constant @CODEC_ZSTD_DICT
      %ksh = layout.constant @DICT_SHIFT
      %hi = arith.shli %did, %ksh : i64
      %cw = arith.ori %kd, %hi : i64
      llvm.store %cw, %cout : i64, !llvm.ptr
      scf.yield %dn : i64
    } else {
      // Already compressed or encrypted bytes are stored raw untried.
      %inc = llvm.call @extent_incompressible(%src, %len) : (!llvm.ptr, i64) -> i1
      %kc = layout.constant @COPT_COLD
      %kl = layout.constant @COPT_LZ4
      %kr = layout.constant @COPT_RAW
      %o0 = arith.select %cold, %kc, %kl : i64
      %opt = arith.select %inc, %kr, %o0 : i64
      %x = llvm.call @extent_encode(%src, %len, %opt, %dst, %cout) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Step 4 for one extent (shard lock held): when its descriptor still names
  // the copies collected, the copies inside the victim [lo, hi) move (the
  // primary to the cold stream, the second copy to the mirror stream), and
  // so do both when the bytes were rewritten (recompressed or sealed); a
  // volume with @SB_MIRROR gives a single-copy extent its second copy.  Old
  // copies are freed with the next commit.  0 | err.
  func.func private @relocate_locked(%s: !llvm.ptr, %sh: !llvm.ptr, %eid: i64, %od: !llvm.ptr, %nd: !llvm.ptr, %buf: !llvm.ptr, %lo: i64, %hi: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m32 = arith.constant 4294967295 : i64
    %esz = layout.size @extent
    %cur = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %g = llvm.call @st_ext_get(%sh, %eid, %cur) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %there = arith.cmpi sgt, %g, %c0 : i64
    %olba = layout.load %od, @extent::@lba : !llvm.ptr -> i64
    %omir = layout.load %od, @extent::@mirror : !llvm.ptr -> i64
    %clba = layout.load %cur, @extent::@lba : !llvm.ptr -> i64
    %cmir = layout.load %cur, @extent::@mirror : !llvm.ptr -> i64
    %s1 = arith.cmpi eq, %clba, %olba : i64
    %s2 = arith.cmpi eq, %cmir, %omir : i64
    %s12 = arith.andi %s1, %s2 : i1
    %same = arith.andi %there, %s12 : i1
    %r = scf.if %same -> (i64) {
      %osl = layout.load %od, @extent::@sizes : !llvm.ptr -> i64
      %ostored = arith.andi %osl, %m32 : i64
      %occ = layout.load %od, @extent::@codec : !llvm.ptr -> i64
      %nsl = layout.load %nd, @extent::@sizes : !llvm.ptr -> i64
      %nstored = arith.andi %nsl, %m32 : i64
      %ncc = layout.load %nd, @extent::@codec : !llvm.ptr -> i64
      %d1 = arith.cmpi ne, %nsl, %osl : i64
      %d2 = arith.cmpi ne, %ncc, %occ : i64
      %rewritten = arith.ori %d1, %d2 : i1
      %l0 = arith.cmpi uge, %olba, %lo : i64
      %l1 = arith.cmpi ult, %olba, %hi : i64
      %inl = arith.andi %l0, %l1 : i1
      %hasm = arith.cmpi ne, %omir, %c0 : i64
      %m0 = arith.cmpi uge, %omir, %lo : i64
      %m1 = arith.cmpi ult, %omir, %hi : i64
      %inm0 = arith.andi %m0, %m1 : i1
      %inm = arith.andi %inm0, %hasm : i1
      %mon = llvm.call @st_mirror_on(%s) : (!llvm.ptr) -> i1
      %newprim = arith.ori %inl, %rewritten : i1
      %mm0 = arith.ori %inm, %rewritten : i1
      %mm1 = arith.andi %hasm, %mm0 : i1
      %tt = arith.constant true
      %nom = arith.xori %hasm, %tt : i1
      %mm2 = arith.andi %nom, %mon : i1
      %newmir = arith.ori %mm1, %mm2 : i1
      %kcold = layout.constant @PLACE_COLD
      %kmir = layout.constant @PLACE_MIRROR
      // Survivors of cleaning are long-lived: the cold stream.
      %a = scf.if %newprim -> (i64) {
        %x = llvm.call @st_append(%sh, %kcold, %buf, %nstored) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %olba : i64
      }
      %aok = arith.cmpi sgt, %a, %c0 : i64
      %m = scf.if %aok -> (i64) {
        %y = scf.if %newmir -> (i64) {
          %x = llvm.call @st_append(%sh, %kmir, %buf, %nstored) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %omir : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      %mok0 = arith.cmpi sge, %m, %c0 : i64
      %mok = arith.andi %aok, %mok0 : i1
      %e = scf.if %mok -> (i64) {
        %sa = scf.if %newprim -> (i64) {
          %x = llvm.call @st_sum_extent(%sh, %eid, %a) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %sb = scf.if %newmir -> (i64) {
          %x = llvm.call @st_sum_extent(%sh, %eid, %m) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %sab = arith.minsi %sa, %sb : i64
        %sok = arith.cmpi eq, %sab, %c0 : i64
        %p = scf.if %sok -> (i64) {
          // Location, stored length and codec change; references, birth,
          // fingerprint and owner stay.
          layout.store %a, %cur, @extent::@lba : i64, !llvm.ptr
          layout.store %m, %cur, @extent::@mirror : i64, !llvm.ptr
          layout.store %nsl, %cur, @extent::@sizes : i64, !llvm.ptr
          layout.store %ncc, %cur, @extent::@codec : i64, !llvm.ptr
          %x = llvm.call @st_ext_put(%sh, %eid, %cur) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %sab : i64
        }
        %pneg = arith.cmpi slt, %p, %c0 : i64
        // The copies that did not become the extent's locations are freed
        // with the next commit.
        scf.if %pneg {
          scf.if %newprim {
            llvm.call @st_free(%sh, %a, %nstored) : (!llvm.ptr, i64, i64) -> ()
          }
          scf.if %newmir {
            llvm.call @st_free(%sh, %m, %nstored) : (!llvm.ptr, i64, i64) -> ()
          }
        } else {
          scf.if %newprim {
            llvm.call @st_free(%sh, %olba, %ostored) : (!llvm.ptr, i64, i64) -> ()
          }
          %freem = arith.andi %newmir, %hasm : i1
          scf.if %freem {
            llvm.call @st_free(%sh, %omir, %ostored) : (!llvm.ptr, i64, i64) -> ()
          }
          %bp = arith.extui %newprim : i1 to i64
          %bm = arith.extui %newmir : i1 to i64
          %nc = arith.addi %bp, %bm : i64
          %nb = arith.muli %nc, %nstored : i64
          %sra = layout.addr %s, @store::@bytes_relocated : !llvm.ptr
          %so = llvm.atomicrmw add %sra, %nb seq_cst : !llvm.ptr, i64
          scf.if %mm2 {
            %rw = layout.addr %s, @store::@rewritten : !llvm.ptr
            %ro = llvm.atomicrmw add %rw, %c1 seq_cst : !llvm.ptr, i64
          }
        }
        %x = arith.select %pneg, %p, %c0 : i64
        scf.yield %x : i64
      } else {
        // An append failed: give back the one that succeeded.
        %fa = arith.andi %aok, %newprim : i1
        scf.if %fa {
          llvm.call @st_free(%sh, %a, %nstored) : (!llvm.ptr, i64, i64) -> ()
        }
        %err = arith.select %aok, %m, %a : i64
        scf.yield %err : i64
      }
      scf.yield %e : i64
    } else {
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %x = arith.select %gbad, %g, %c0 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @free_opt(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %p, %z : !llvm.ptr
    scf.if %n {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  // Scan context: @clean_cx.  Appends `esize` bytes from src; 0 or -ENOMEM.
  func.func private @vpush(%cx: !llvm.ptr, %src: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %zp = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %cx, @clean_cx::@n : !llvm.ptr -> i64
    %cap = layout.load %cx, @clean_cx::@cap : !llvm.ptr -> i64
    %sz = layout.load %cx, @clean_cx::@esize : !llvm.ptr -> i64
    %full = arith.cmpi eq, %n, %cap : i64
    %ok = scf.if %full -> (i1) {
      %dbl = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %dbl, %c64 : i64
      %bytes = arith.muli %ncap, %sz : i64
      %np = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %bad = llvm.icmp "eq" %np, %zp : !llvm.ptr
      %t = arith.constant true
      %good = arith.xori %bad, %t : i1
      scf.if %good {
        %old = layout.load %cx, @clean_cx::@vec : !llvm.ptr -> !llvm.ptr
        %none = llvm.icmp "eq" %old, %zp : !llvm.ptr
        scf.if %none {
        } else {
          %ob = arith.muli %n, %sz : i64
          %m = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%old) : (!llvm.ptr) -> ()
        }
        layout.store %np, %cx, @clean_cx::@vec : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %cx, @clean_cx::@cap : i64, !llvm.ptr
      }
      scf.yield %good : i1
    } else {
      %t2 = arith.constant true
      scf.yield %t2 : i1
    }
    %r = scf.if %ok -> (i64) {
      %p = layout.load %cx, @clean_cx::@vec : !llvm.ptr -> !llvm.ptr
      %eo = arith.muli %n, %sz : i64
      %dst = llvm.getelementptr %p[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%dst, %src, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %cx, @clean_cx::@n : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %enomem : i64
    }
    return %r : i64
  }
  func.func private @in_range(%cx: !llvm.ptr, %a: i64) -> i1 {
    %lo = layout.load %cx, @clean_cx::@lo : !llvm.ptr -> i64
    %hi = layout.load %cx, @clean_cx::@hi : !llvm.ptr -> i64
    %ge = arith.cmpi uge, %a, %lo : i64
    %lt = arith.cmpi ult, %a, %hi : i64
    %r = arith.andi %ge, %lt : i1
    return %r : i1
  }
  // Summary entry j of a copied summary: (kind, shard, tree, id).
  func.func private @sum_at(%sum: !llvm.ptr, %j: i64) -> (i64, i64, i64, i64) {
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %psz = layout.size @pair
    %o = arith.muli %j, %psz : i64
    %e = llvm.getelementptr %sum[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %a = layout.load %e, @pair::@a : !llvm.ptr -> i64
    %b = layout.load %e, @pair::@b : !llvm.ptr -> i64
    %kind = arith.andi %a, %c255 : i64
    %t8 = arith.shrui %a, %c8 : i64
    %tree = arith.andi %t8, %c255 : i64
    %s16 = arith.shrui %a, %c16 : i64
    %shard = arith.andi %s16, %c255 : i64
    return %kind, %shard, %tree, %b : i64, i64, i64, i64
  }
  // Object-tree entry of the delta owner's scan (ctx @owner_cx): the live
  // chunk version whose delta extent is the one sought stops the scan.
  // Heads (k1 0), history versions (death below 2^64 - 1) and snapshot
  // list entries (k1 >= 2^63) are not live chunks.
  func.func private @cb_owner_chunk(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %lk = arith.constant -9223372036854775808 : i64
    %k1 = layout.load %k, @okey::@k1 : !llvm.ptr -> i64
    %death = layout.load %k, @okey::@death : !llvm.ptr -> i64
    %delta = layout.load %v, @chunk_val::@delta : !llvm.ptr -> i64
    %want = layout.load %cx, @owner_cx::@eid : !llvm.ptr -> i64
    %chunk0 = arith.cmpi ne, %k1, %c0 : i64
    %below = arith.cmpi ult, %k1, %lk : i64
    %islive = arith.cmpi eq, %death, %live : i64
    %same = arith.cmpi eq, %delta, %want : i64
    %a1 = arith.andi %chunk0, %below : i1
    %a2 = arith.andi %a1, %islive : i1
    %hit = arith.andi %a2, %same : i1
    scf.if %hit {
      %c = arith.subi %k1, %c1 : i64
      layout.store %c, %cx, @owner_cx::@chunk : i64, !llvm.ptr
    }
    %r = arith.extui %hit : i1 to i64
    return %r : i64
  }
  func.func private @cx_init(%cx: !llvm.ptr, %sh: !llvm.ptr, %lo: i64, %hi: i64, %size: i64) {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    layout.store %sh, %cx, @clean_cx::@shard : !llvm.ptr, !llvm.ptr
    layout.store %lo, %cx, @clean_cx::@lo : i64, !llvm.ptr
    layout.store %hi, %cx, @clean_cx::@hi : i64, !llvm.ptr
    layout.store %z, %cx, @clean_cx::@vec : !llvm.ptr, !llvm.ptr
    layout.store %c0, %cx, @clean_cx::@n : i64, !llvm.ptr
    layout.store %c0, %cx, @clean_cx::@cap : i64, !llvm.ptr
    layout.store %size, %cx, @clean_cx::@esize : i64, !llvm.ptr
    return
  }

  // Relocation of one collected extent: reads (and possibly recompresses)
  // it into buf, a reserve buffer of the wave (store/mres.mlir) it owns
  // from here on; returns the new stored buffer (caller frees with
  // st_mres_free) via out, or an error (buf already returned).
  // e: @victim_ext; nd: @extent descriptor to install.
  func.func private @prepare_move(%s: !llvm.ptr, %e: !llvm.ptr, %nd: !llvm.ptr, %buf: !llvm.ptr, %out: !llvm.ptr, %now: i64, %cold: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %esz = layout.size @extent
    %chmax = layout.constant @CHUNK_MAX
    %m32 = arith.constant 4294967295 : i64
    %enomem = arith.constant -12 : i64
    %ebad = arith.constant -74 : i64
    %zp = llvm.mlir.zero : !llvm.ptr
    %d = layout.addr %e, @victim_ext::@desc : !llvm.ptr
    %m0 = llvm.call @memcpy(%nd, %d, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
    %sl = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
    %stored = arith.andi %sl, %m32 : i64
    %llen = arith.shrui %sl, %c32 : i64
    %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
    %codec = arith.andi %cc, %m32 : i64
    %want = arith.shrui %cc, %c32 : i64
    %birth = layout.load %d, @extent::@birth : !llvm.ptr -> i64
    // The stored bytes go to the wave's reserve buffer, which holds the
    // largest stored extent.
    %bsz = llvm.call @st_mres_bsize(%s) : (!llvm.ptr) -> i64
    %nb = arith.cmpi ugt, %stored, %bsz : i64
    %r = scf.if %nb -> (i64) {
      llvm.call @st_mres_free(%s, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %ebad : i64
    } else {
      // Either copy will do (the primary, else the second copy).
      %rd = llvm.call @extent_read_stored(%s, %d, %buf, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
      %rok = arith.cmpi eq, %rd, %c0 : i64
      %z32 = arith.constant 0 : i32
      %r2 = scf.if %rok -> (i64) {
        %age = arith.subi %now, %birth : i64
        %old = arith.cmpi sgt, %age, %cold : i64
        %ks = layout.constant @EXT_SEALED
        %sb = arith.andi %codec, %ks : i64
        %sealed = arith.cmpi ne, %sb, %c0 : i64
        // Recompressed for cold data once (@EXT_COLD) is enough; the write
        // path's Zstandard level 3 is densified like LZ4 or raw bytes.
        %kcold = layout.constant @EXT_COLD
        %cb = arith.andi %codec, %kcold : i64
        %notzstd = arith.cmpi eq, %cb, %c0 : i64
        %kzd = layout.constant @CODEC_ZSTD_DICT
        // A pinned extent (a dictionary) keeps its bytes.
        %kpin = layout.constant @EXT_PINNED
        %pb = arith.andi %codec, %kpin : i64
        %unpinned0 = arith.cmpi eq, %pb, %c0 : i64
        // A composite's list holds piece ids: moved as it is (store/cdc.mlir).
        %compx = llvm.call @ext_composite(%d) : (!llvm.ptr) -> i1
        %trx = arith.constant true
        %ncompx = arith.xori %compx, %trx : i1
        %unpinned = arith.andi %unpinned0, %ncompx : i1
        // A typed column extent (store/tcol.mlir) keeps its encoding: its
        // scans read the encoded form.
        %kmt = layout.constant @EXT_CODEC_MASK
        %cidt = arith.andi %codec, %kmt : i64
        %ktc = layout.constant @CODEC_TCOL
        %typed = arith.cmpi eq, %cidt, %ktc : i64
        %ntyped = arith.xori %typed, %trx : i1
        %wr0 = arith.andi %old, %notzstd : i1
        %wr1 = arith.andi %wr0, %unpinned : i1
        // A maintenance pass started while the system was overloaded
        // (core/resctl.mlir) defers background compression
        // (@store::@clean_defer): the extent moves as it is and is
        // recompressed with the rest by a later pass.
        %dfr = layout.load %s, @store::@clean_defer : !llvm.ptr -> i64
        %z64 = arith.constant 0 : i64
        %calm = arith.cmpi eq, %dfr, %z64 : i64
        %wr2 = arith.andi %wr1, %calm : i1
        %wantrecomp = arith.andi %wr2, %ntyped : i1
        // Encrypted volume: a plaintext extent is sealed on its way (needs
        // the key, like opening a sealed one).
        %con = llvm.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
        %cst = llvm.call @store_crypt_state(%s) : (!llvm.ptr) -> i64
        %unlocked = arith.cmpi eq, %cst, %c2 : i64
        %tt = arith.constant true
        %plain = arith.xori %sealed, %tt : i1
        %ws0 = arith.andi %con, %plain : i1
        %wantseal0 = arith.andi %ws0, %unlocked : i1
        %wantseal = arith.andi %wantseal0, %ncompx : i1
        %canopen = arith.ori %plain, %unlocked : i1
        %want0 = arith.ori %wantrecomp, %wantseal : i1
        %redo = arith.andi %want0, %canopen : i1
        %res = scf.if %redo -> (!llvm.ptr) {
          %ov = layout.constant @SEAL_OVERHEAD
          %nwsz = arith.addi %chmax, %ov : i64
          %lg = llvm.call @alloc(%chmax) : (i64) -> !llvm.ptr
          %enc = llvm.call @alloc(%chmax) : (i64) -> !llvm.ptr
          %nw = llvm.call @alloc(%nwsz) : (i64) -> !llvm.ptr
          %n1 = llvm.icmp "eq" %lg, %zp : !llvm.ptr
          %n2 = llvm.icmp "eq" %nw, %zp : !llvm.ptr
          %n3 = llvm.icmp "eq" %enc, %zp : !llvm.ptr
          %bad01 = arith.ori %n1, %n2 : i1
          %bad = arith.ori %bad01, %n3 : i1
          %pick = scf.if %bad -> (!llvm.ptr) {
            func.call @free_opt(%lg) : (!llvm.ptr) -> ()
            func.call @free_opt(%nw) : (!llvm.ptr) -> ()
            func.call @free_opt(%enc) : (!llvm.ptr) -> ()
            scf.yield %buf : !llvm.ptr
          } else {
            %dec = llvm.call @extent_unpack(%s, %codec, %buf, %stored, %lg, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %dok = arith.cmpi eq, %dec, %c0 : i64
            %cp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
            llvm.store %c0, %cp : i64, !llvm.ptr
            %el = scf.if %dok -> (i64) {
              // Sealing a typed extent seals its encoded bytes as they are.
              %x = scf.if %typed -> (i64) {
                %mt = llvm.call @memcpy(%enc, %buf, %stored) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                llvm.store %cidt, %cp : i64, !llvm.ptr
                scf.yield %stored : i64
              } else {
                %y = func.call @encode_cold(%s, %lg, %llen, %old, %wantrecomp, %enc, %cp) : (!llvm.ptr, !llvm.ptr, i64, i1, i1, !llvm.ptr, !llvm.ptr) -> i64
                scf.yield %y : i64
              }
              scf.yield %x : i64
            } else {
              scf.yield %stored : i64
            }
            %nc0x = llvm.load %cp : !llvm.ptr -> i64
            // Delta and pinned extents stay what they are.
            %kdel = layout.constant @EXT_DELTA
            %kpf = arith.ori %kdel, %kpin : i64
            %keepfl = arith.andi %codec, %kpf : i64
            %nc0 = arith.ori %nc0x, %keepfl : i64
            // Sealed when the volume is encrypted and unlocked.
            %sealnow = arith.andi %con, %unlocked : i1
            %sx:2 = scf.if %sealnow -> (i64, i64) {
              %x = llvm.call @st_seal(%s, %enc, %el, %nw) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
              %nc = arith.ori %nc0, %ks : i64
              scf.yield %x, %nc : i64, i64
            } else {
              %m = llvm.call @memcpy(%nw, %enc, %el) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              scf.yield %el, %nc0 : i64, i64
            }
            %nl = arith.addi %sx#0, %c0 : i64
            %nc = arith.addi %sx#1, %c0 : i64
            %sealok = arith.cmpi sgt, %nl, %c0 : i64
            %km8 = layout.constant @EXT_CODEC_MASK
            %ncid = arith.andi %nc0x, %km8 : i64
            %isz1 = arith.cmpi eq, %ncid, %c2 : i64
            %isz2 = arith.cmpi eq, %ncid, %kzd : i64
            %iszstd = arith.ori %isz1, %isz2 : i1
            %smaller = arith.cmpi ult, %nl, %stored : i64
            %w1 = arith.andi %iszstd, %smaller : i1
            %w2 = arith.ori %w1, %wantseal : i1
            %w3 = arith.andi %dok, %sealok : i1
            %win = arith.andi %w3, %w2 : i1
            llvm.call @free(%lg) : (!llvm.ptr) -> ()
            llvm.call @free(%enc) : (!llvm.ptr) -> ()
            %pk = scf.if %win -> (!llvm.ptr) {
              llvm.call @st_mres_free(%s, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
              %ncrc32 = algo.crc crc32c %z32, %nw, %nl
              %ncrc = arith.extui %ncrc32 : i32 to i64
              %hi = arith.shli %llen, %c32 : i64
              %nsl = arith.ori %nl, %hi : i64
              layout.store %nsl, %nd, @extent::@sizes : i64, !llvm.ptr
              %ch = arith.shli %ncrc, %c32 : i64
              %ncold = arith.ori %nc, %kcold : i64
              %ncf = arith.select %w1, %ncold, %nc : i64
              %ncc = arith.ori %ncf, %ch : i64
              layout.store %ncc, %nd, @extent::@codec : i64, !llvm.ptr
              scf.if %w1 {
                %sa = layout.addr %s, @store::@recompressed : !llvm.ptr
                %so = llvm.atomicrmw add %sa, %c1 seq_cst : !llvm.ptr, i64
              }
              scf.yield %nw : !llvm.ptr
            } else {
              llvm.call @free(%nw) : (!llvm.ptr) -> ()
              scf.yield %buf : !llvm.ptr
            }
            scf.yield %pk : !llvm.ptr
          }
          scf.yield %pick : !llvm.ptr
        } else {
          scf.yield %buf : !llvm.ptr
        }
        llvm.store %res, %out : !llvm.ptr, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        llvm.call @st_mres_free(%s, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
        %e2 = arith.select %rok, %ebad, %rd : i64
        scf.yield %e2 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Cleans shard i's part of the victim [lo, hi) from the copied summary
  // (n entries).  0 | err.
  // Step 2 for summary entry j of shard i (shard lock held): an extent
  // still located in the victim is collected (vpush), a node still in its
  // tree is shadowed (bpt_touch).  (error, nodes shadowed).  Nothing is
  // changed when a node read was deferred (the caller retries the entry).
  func.func private @step2_entry(%sh: !llvm.ptr, %i: i64, %cx: !llvm.ptr, %sum: !llvm.ptr, %j: i64, %d: !llvm.ptr, %ve: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %ksum_ext = layout.constant @SUM_EXTENT
    %ksum_node = layout.constant @SUM_NODE
    %esz = layout.size @extent
    %kind, %shard, %tree, %id = func.call @sum_at(%sum, %j) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
    %mine = arith.cmpi eq, %shard, %i : i64
    %isext = arith.cmpi eq, %kind, %ksum_ext : i64
    %isnode = arith.cmpi eq, %kind, %ksum_node : i64
    %goext = arith.andi %mine, %isext : i1
    %gonode = arith.andi %mine, %isnode : i1
    %r:2 = scf.if %goext -> (i64, i64) {
      %g = llvm.call @st_ext_get(%sh, %id, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi sgt, %g, %c0 : i64
      %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
      %mir = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
      %inr0 = func.call @in_range(%cx, %lba) : (!llvm.ptr, i64) -> i1
      %hasm = arith.cmpi ne, %mir, %c0 : i64
      %inm0 = func.call @in_range(%cx, %mir) : (!llvm.ptr, i64) -> i1
      %inm = arith.andi %hasm, %inm0 : i1
      %inr = arith.ori %inr0, %inm : i1
      %take = arith.andi %found, %inr : i1
      %e3 = scf.if %take -> (i64) {
        layout.store %id, %ve, @victim_ext::@eid : i64, !llvm.ptr
        %dst = layout.addr %ve, @victim_ext::@desc : !llvm.ptr
        %mm = llvm.call @memcpy(%dst, %d, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %p = func.call @vpush(%cx, %ve) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %p : i64
      } else {
        %gbad = arith.cmpi slt, %g, %c0 : i64
        %e4 = arith.select %gbad, %g, %c0 : i64
        scf.yield %e4 : i64
      }
      scf.yield %e3, %c0 : i64, i64
    } else {
      %r2:2 = scf.if %gonode -> (i64, i64) {
        %t = layout.addr %sh, @shard::@trees[%tree] : !llvm.ptr
        %k = llvm.call @bpt_touch(%t, %id) : (!llvm.ptr, i64) -> i64
        %kbad = arith.cmpi slt, %k, %c0 : i64
        %ke = arith.select %kbad, %k, %c0 : i64
        %kn = arith.select %kbad, %c0, %k : i64
        scf.yield %ke, %kn : i64, i64
      } else {
        scf.yield %c0, %c0 : i64, i64
      }
      scf.yield %r2#0, %r2#1 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }
  // Step 2 of clean_shard over summary entries [0, n) in windows: the
  // images of the window's (at most @PAGER_MAX) node entries of this shard
  // are read as a blocking parallel loop (device reads in flight at once,
  // sched/pfor.mlir) without the shard lock (the
  // reader epoch keeps the addresses valid) into a pager stash; then,
  // under the lock, each entry runs with node reads deferred, so the
  // summary nodes come from the stash and any other node a lookup needs
  // (an ancestor not resident) is read with the lock dropped and the entry
  // retried (st_pager_fill).  Entries are independent (step 4 re-checks
  // every collected extent under the lock), so the lock may be dropped
  // between them.  The shard lock is held only for tree steps, never for
  // a device read.  (error, nodes shadowed).
  func.func private @step2(%s: !llvm.ptr, %sh: !llvm.ptr, %i: i64, %cx: !llvm.ptr, %sum: !llvm.ptr, %n: i64, %d: !llvm.ptr, %ve: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4096 = arith.constant 4096 : i64
    %t = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %ksum_node = layout.constant @SUM_NODE
    %pmax = layout.constant @PAGER_MAX
    %pgsz = layout.size @st_pager
    %pg = llvm.alloca %pgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %addrs = llvm.alloca %pmax x i64 : (i64) -> !llvm.ptr
    %pages = llvm.alloca %pmax x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.call @st_pager_init(%pg) : (!llvm.ptr) -> ()
    %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    %w:3 = scf.while (%j = %c0, %err = %c0, %mv = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %j, %n : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %j, %err, %mv : i64, i64, i64
    } do {
    ^bb0(%j0: i64, %e0: i64, %m0: i64):
      // The window [j0, wend): up to @PAGER_MAX node entries of shard i.
      %win:2 = scf.while (%k = %j0, %cnt = %c0) : (i64, i64) -> (i64, i64) {
        %in = arith.cmpi ult, %k, %n : i64
        %room = arith.cmpi ult, %cnt, %pmax : i64
        %go = arith.andi %in, %room : i1
        scf.condition(%go) %k, %cnt : i64, i64
      } do {
      ^bb0(%k0: i64, %c00: i64):
        %kind, %shard, %tree, %id = func.call @sum_at(%sum, %k0) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
        %mine = arith.cmpi eq, %shard, %i : i64
        %isnode = arith.cmpi eq, %kind, %ksum_node : i64
        %take = arith.andi %mine, %isnode : i1
        scf.if %take {
          %ap = llvm.getelementptr %addrs[%c00] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %id, %ap : i64, !llvm.ptr
        }
        %inc = arith.extui %take : i1 to i64
        %c01 = arith.addi %c00, %inc : i64
        %k1 = arith.addi %k0, %c1 : i64
        scf.yield %k1, %c01 : i64, i64
      }
      %one = arith.constant 1 : i64
      work.parallel_for %c0 to %win#1 grain %one class io blocking {
      ^bb0(%q: i64):
        %ap = llvm.getelementptr %addrs[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %a = llvm.load %ap : !llvm.ptr -> i64
        %pp = llvm.getelementptr %pages[%q] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %page = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
        %got = llvm.icmp "ne" %page, %null : !llvm.ptr
        %pr = scf.if %got -> (!llvm.ptr) {
          %rr = llvm.call @st_meta_read(%s, %a, %page) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %rok = arith.cmpi eq, %rr, %c0 : i64
          %x = scf.if %rok -> (!llvm.ptr) {
            %ku = layout.constant @SHST_NODE_UNLOCKED
            %ka = layout.addr %sh, @shard::@stats[%ku] : !llvm.ptr
            %ko = llvm.atomicrmw add %ka, %c1 monotonic : !llvm.ptr, i64
            scf.yield %page : !llvm.ptr
          } else {
            // Read again under the pager (and fail there) if it matters.
            llvm.call @free(%page) : (!llvm.ptr) -> ()
            scf.yield %null : !llvm.ptr
          }
          scf.yield %x : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        llvm.store %pr, %pp : !llvm.ptr, !llvm.ptr
        work.parallel_yield
      }
      scf.for %q = %c0 to %win#1 step %c1 : i64 {
        %pp = llvm.getelementptr %pages[%q] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %page = llvm.load %pp : !llvm.ptr -> !llvm.ptr
        %has = llvm.icmp "ne" %page, %null : !llvm.ptr
        scf.if %has {
          %ap = llvm.getelementptr %addrs[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %a = llvm.load %ap : !llvm.ptr -> i64
          llvm.call @st_pager_add(%pg, %a, %page) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        }
      }
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      llvm.call @st_pager_begin(%sh, %pg, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %ent:3 = scf.while (%k = %j0, %e = %c0, %m = %m0) : (i64, i64, i64) -> (i64, i64, i64) {
        %in = arith.cmpi ult, %k, %win#0 : i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %go = arith.andi %in, %ok : i1
        scf.condition(%go) %k, %e, %m : i64, i64, i64
      } do {
      ^bb0(%k0: i64, %e1: i64, %m1: i64):
        %x:2 = func.call @step2_entry(%sh, %i, %cx, %sum, %k0, %d, %ve) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %miss = llvm.call @st_pager_missed(%pg) : (!llvm.ptr) -> i1
        %nx:3 = scf.if %miss -> (i64, i64, i64) {
          %f = llvm.call @st_pager_fill(%sh, %pg) : (!llvm.ptr, !llvm.ptr) -> i64
          scf.yield %k0, %f, %m1 : i64, i64, i64
        } else {
          %k1 = arith.addi %k0, %c1 : i64
          %m2 = arith.addi %m1, %x#1 : i64
          scf.yield %k1, %x#0, %m2 : i64, i64, i64
        }
        scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
      }
      llvm.call @st_pager_end(%sh) : (!llvm.ptr) -> ()
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      llvm.call @st_pager_free(%pg) : (!llvm.ptr) -> ()
      scf.yield %ent#0, %ent#1, %ent#2 : i64, i64, i64
    }
    llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    return %w#1, %w#2 : i64, i64
  }
  func.func private @clean_shard(%s: !llvm.ptr, %i: i64, %lo: i64, %hi: i64, %sum: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m32 = arith.constant 4294967295 : i64
    %cmax = arith.constant -1 : i64
    %maxk = arith.constant 9223372036854775807 : i64
    %ksum_ext = layout.constant @SUM_EXTENT
    %ksum_node = layout.constant @SUM_NODE
    %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    %cxsz = layout.size @clean_cx
    %cx = llvm.alloca %cxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %esz = layout.size @extent
    %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ocsz = layout.size @owner_cx
    %oc = llvm.alloca %ocsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %psz = layout.size @pair
    %pair = llvm.alloca %psz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vx = layout.size @victim_ext
    %ve = llvm.alloca %vx x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ko = layout.constant @TREE_OBJ
    %t0 = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
    %fop = work.fn_addr @cb_owner_chunk
    // 1. Delta extents in the victim: find the owner's chunk using each.
    func.call @cx_init(%cx, %sh, %lo, %hi, %psz) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %s1 = scf.for %j = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %kind, %shard, %tree, %eid = func.call @sum_at(%sum, %j) : (!llvm.ptr, i64) -> (i64, i64, i64, i64)
      %ok = arith.cmpi eq, %err, %c0 : i64
      %mine = arith.cmpi eq, %shard, %i : i64
      %isext = arith.cmpi eq, %kind, %ksum_ext : i64
      %m1 = arith.andi %ok, %mine : i1
      %go = arith.andi %m1, %isext : i1
      %e2 = scf.if %go -> (i64) {
        %g = llvm.call @st_ext_get(%sh, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %found = arith.cmpi sgt, %g, %c0 : i64
        %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
        %c1o = arith.constant 1 : i64
        %owner = layout.load %d, @extent::@fp[%c1o] : !llvm.ptr -> i64
        %dcc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
        %kdelta = layout.constant @EXT_DELTA
        %dfl = arith.andi %dcc, %kdelta : i64
        %inr = func.call @in_range(%cx, %lba) : (!llvm.ptr, i64) -> i1
        %isdelta = arith.cmpi ne, %dfl, %c0 : i64
        %f1 = arith.andi %found, %inr : i1
        %cand = arith.andi %f1, %isdelta : i1
        %e3 = scf.if %cand -> (i64) {
          layout.store %eid, %oc, @owner_cx::@eid : i64, !llvm.ptr
          %sc = llvm.call @bpt_scan(%t0, %owner, %c1, %c0, %owner, %maxk, %cmax, %fop, %oc) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          %hit = arith.cmpi sgt, %sc, %c0 : i64
          %e4 = scf.if %hit -> (i64) {
            %c = layout.load %oc, @owner_cx::@chunk : !llvm.ptr -> i64
            layout.store %owner, %pair, @pair::@a : i64, !llvm.ptr
            layout.store %c, %pair, @pair::@b : i64, !llvm.ptr
            %p = func.call @vpush(%cx, %pair) : (!llvm.ptr, !llvm.ptr) -> i64
            scf.yield %p : i64
          } else {
            scf.yield %sc : i64
          }
          scf.yield %e4 : i64
        } else {
          %gbad = arith.cmpi slt, %g, %c0 : i64
          %e5 = arith.select %gbad, %g, %c0 : i64
          scf.yield %e5 : i64
        }
        scf.yield %e3 : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %e2 : i64
    }
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %dv = layout.load %cx, @clean_cx::@vec : !llvm.ptr -> !llvm.ptr
    %dn = layout.load %cx, @clean_cx::@n : !llvm.ptr -> i64
    // The merges of different (object, chunk) pairs are independent
    // (each decodes, merges and re-encodes its chunk and installs it
    // optimistically, store/object.mlir obj_merge_chunk): one per parallel
    // loop iteration.
    %onep = arith.constant 1 : i64
    %mrg = work.parallel_reduce minsi %c0 to %dn grain %onep {
    ^bb0(%j: i64):
      %po = arith.muli %j, %psz : i64
      %pe = llvm.getelementptr %dv[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %oid = layout.load %pe, @pair::@a : !llvm.ptr -> i64
      %c = layout.load %pe, @pair::@b : !llvm.ptr -> i64
      %m = llvm.call @obj_merge_chunk(%s, %oid, %c) : (!llvm.ptr, i64, i64) -> i64
      %enoent = arith.constant -2 : i64
      %gone = arith.cmpi eq, %m, %enoent : i64
      %z = arith.constant 0 : i64
      %m2 = arith.select %gone, %z, %m : i64
      %m3 = arith.minsi %m2, %z : i64
      work.reduce_yield %m3
    }
    %mmn = arith.cmpi sgt, %dn, %c0 : i64
    %mmv = arith.select %mmn, %mrg, %c0 : i64
    %me = arith.minsi %s1, %mmv : i64
    func.call @free_opt(%dv) : (!llvm.ptr) -> ()
    // 2. Extents still in the victim; nodes still in their trees are
    // copied on write (step2: summary node images read ahead in parallel
    // without the lock, misses read with it dropped).
    func.call @cx_init(%cx, %sh, %lo, %hi, %vx) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    %s2:2 = func.call @step2(%s, %sh, %i, %cx, %sum, %n, %d, %ve) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
    %one = arith.constant 1 : i64
    llvm.call @st_reserve_ok(%sh, %one) : (!llvm.ptr, i64) -> ()
    %nma = layout.addr %s, @store::@nodes_moved : !llvm.ptr
    %nmo = llvm.atomicrmw add %nma, %s2#1 seq_cst : !llvm.ptr, i64
    %ev = layout.load %cx, @clean_cx::@vec : !llvm.ptr -> !llvm.ptr
    %en = layout.load %cx, @clean_cx::@n : !llvm.ptr -> i64
    // 3-4. Read, maybe recompress, re-append and update in place, in
    // waves: each wave takes up to the compress width of reserve buffers
    // at once (st_mres_take), prepares its extents as parallel loop
    // iterations (read, CRC check, Zstandard level 19 or sealing: the cost
    // of cleaning), then relocates them under the shard lock in collection
    // order.  So a shard's part of a pass is spread over idle CPUs while
    // the relocations (tree updates) stay serial; a wave never waits for
    // buffers while it holds some.
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %cold = llvm.call @st_cold_age(%s) : (!llvm.ptr) -> i64
    %wd0 = llvm.call @st_compress_width(%s) : (!llvm.ptr) -> i64
    %mx = layout.constant @MRES_MAX
    %wd = arith.minui %wd0, %mx : i64
    %c8 = arith.constant 8 : i64
    %wb = arith.muli %mx, %c8 : i64
    %bufs = llvm.alloca %wb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %outs = llvm.alloca %wb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sts = llvm.alloca %wb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ndb = arith.muli %mx, %esz : i64
    %nds = llvm.alloca %ndb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %enomem = arith.constant -12 : i64
    %wv:2 = scf.while (%j = %c0, %err = %s2#0) : (i64, i64) -> (i64, i64) {
      %ok = arith.cmpi sge, %err, %c0 : i64
      %left = arith.cmpi ult, %j, %en : i64
      %go = arith.andi %ok, %left : i1
      scf.condition(%go) %j, %err : i64, i64
    } do {
    ^bb0(%j0: i64, %err0: i64):
      %rest = arith.subi %en, %j0 : i64
      %want = arith.minui %wd, %rest : i64
      // 1 <= got <= want (store/mres.mlir: it waits while none is free).
      %got = llvm.call @st_mres_take(%s, %want, %bufs) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %one2 = arith.constant 1 : i64
      work.parallel_for %c0 to %got grain %one2 {
      ^bb0(%k: i64):
        %jk = arith.addi %j0, %k : i64
        %eo = arith.muli %jk, %vx : i64
        %e = llvm.getelementptr %ev[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %no = arith.muli %k, %esz : i64
        %nd = llvm.getelementptr %nds[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %bp = llvm.getelementptr %bufs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %b = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %op = llvm.getelementptr %outs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %pm = func.call @prepare_move(%s, %e, %nd, %b, %op, %now, %cold) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %sp = llvm.getelementptr %sts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %pm, %sp : i64, !llvm.ptr
        work.parallel_yield
      }
      %e5 = scf.for %k = %c0 to %got step %c1 iter_args(%err = %err0) -> (i64) : i64 {
        %sp = llvm.getelementptr %sts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pm = llvm.load %sp : !llvm.ptr -> i64
        %pok = arith.cmpi eq, %pm, %c0 : i64
        %e2 = scf.if %pok -> (i64) {
          %op = llvm.getelementptr %outs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %buf = llvm.load %op : !llvm.ptr -> !llvm.ptr
          %ok = arith.cmpi sge, %err, %c0 : i64
          %e3 = scf.if %ok -> (i64) {
            %jk = arith.addi %j0, %k : i64
            %eo = arith.muli %jk, %vx : i64
            %e = llvm.getelementptr %ev[%eo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %no = arith.muli %k, %esz : i64
            %nd = llvm.getelementptr %nds[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %eid = layout.load %e, @victim_ext::@eid : !llvm.ptr -> i64
            %od = layout.addr %e, @victim_ext::@desc : !llvm.ptr
            llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
            %e4 = func.call @relocate_locked(%s, %sh, %eid, %od, %nd, %buf, %lo, %hi) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
            llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
            scf.yield %e4 : i64
          } else {
            scf.yield %err : i64
          }
          llvm.call @st_mres_free(%s, %buf) : (!llvm.ptr, !llvm.ptr) -> ()
          scf.yield %e3 : i64
        } else {
          %ok = arith.cmpi sge, %err, %c0 : i64
          %e3 = arith.select %ok, %pm, %err : i64
          scf.yield %e3 : i64
        }
        scf.yield %e2 : i64
      }
      %j1 = arith.addi %j0, %got : i64
      scf.yield %j1, %e5 : i64, i64
    }
    func.call @free_opt(%ev) : (!llvm.ptr) -> ()
    // 5. Commit (writes the copied nodes and the moved descriptors).
    %cm = llvm.call @st_commit(%s, %i) : (!llvm.ptr, i64) -> i64
    %mone = arith.constant -1 : i64
    llvm.call @st_reserve_ok(%sh, %mone) : (!llvm.ptr, i64) -> ()
    %r1 = arith.minsi %me, %wv#1 : i64
    %r2 = arith.minsi %r1, %cm : i64
    %neg = arith.cmpi slt, %r2, %c0 : i64
    %r = arith.select %neg, %r2, %c0 : i64
    return %r : i64
  }

  // Copies the summary of segment seg (under its @sum_lock): (buffer, entries);
  // the buffer is null when the summary is empty or on -ENOMEM (n < 0).
  func.func private @sum_copy(%s: !llvm.ptr, %seg: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %psz = layout.size @pair
    %e = llvm.call @st_seg_ent(%s, %seg) : (!llvm.ptr, i64) -> !llvm.ptr
    %sum = layout.addr %e, @seg::@sum : !llvm.ptr
    %sl = layout.addr %e, @seg::@sum_lock : !llvm.ptr
    llvm.call @spin_lock(%sl) : (!llvm.ptr) -> ()
    %n = layout.load %sum, @pvec::@n : !llvm.ptr -> i64
    %some = arith.cmpi ne, %n, %c0 : i64
    %r:2 = scf.if %some -> (!llvm.ptr, i64) {
      %bytes = arith.muli %n, %psz : i64
      %buf = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %buf, %null : !llvm.ptr
      %rn = scf.if %ok -> (i64) {
        %src = layout.load %sum, @pvec::@buf : !llvm.ptr -> !llvm.ptr
        %m = llvm.call @memcpy(%buf, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %n : i64
      } else {
        scf.yield %enomem : i64
      }
      scf.yield %buf, %rn : !llvm.ptr, i64
    } else {
      scf.yield %null, %c0 : !llvm.ptr, i64
    }
    llvm.call @spin_unlock(%sl) : (!llvm.ptr) -> ()
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  // One pass at a time per store; a pass requested while another runs
  // waits for it and reports progress (the caller retries its allocation);
  // the cleaner's own allocations never recurse into cleaning.
  func.func @cleaner_pass(%s: !llvm.ptr) -> i64 {
    %t = arith.constant true
    %r = func.call @pass_run(%s, %t) : (!llvm.ptr, i1) -> i64
    return %r : i64
  }
  // A pass; bg: its cold recompression is deferred while the joint
  // resource controller reports overload (core/resctl.mlir resctl_level,
  // "batch background compression": the maintenance task's passes and
  // those of writers and commits out of segments, which then finish
  // sooner).  store_clean's passes recompress whatever the load.
  func.func private @pass_run(%s: !llvm.ptr, %bg: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    // The pass (and its per-shard tasks) bills the maintenance job.
    %pj = llvm.call @st_maint_enter(%s) : (!llvm.ptr) -> !llvm.ptr
    %b = llvm.call @st_clean_begin(%s) : (!llvm.ptr) -> i64
    %mine = arith.cmpi eq, %b, %c1 : i64
    %r = scf.if %mine -> (i64) {
      // The pass's deferral, fixed for its whole run (one pass at a time).
      %lvl = llvm.call @resctl_level() : () -> i64
      %busy = arith.cmpi ne, %lvl, %c0 : i64
      %dfr = arith.andi %busy, %bg : i1
      %dfr64 = arith.extui %dfr : i1 to i64
      layout.store %dfr64, %s, @store::@clean_defer : i64, !llvm.ptr
      %x = func.call @clean_once(%s) : (!llvm.ptr) -> i64
      llvm.call @st_clean_end(%s) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    } else {
      %waited = arith.cmpi ne, %b, %c0 : i64
      %y = arith.extui %waited : i1 to i64
      scf.yield %y : i64
    }
    llvm.call @st_maint_exit(%s, %pj) : (!llvm.ptr, !llvm.ptr) -> ()
    return %r : i64
  }
  // A shard's part of a pass: every victim in turn (task body).
  func.func private @clean_task(%job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = layout.load %job, @clean_job::@st : !llvm.ptr -> !llvm.ptr
    %i = layout.load %job, @clean_job::@shard : !llvm.ptr -> i64
    %vs = layout.load %job, @clean_job::@victims : !llvm.ptr -> !llvm.ptr
    %nv = layout.load %job, @clean_job::@nvict : !llvm.ptr -> i64
    %vsz = layout.size @clean_victim
    %e = scf.for %v = %c0 to %nv step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %err, %c0 : i64
      %vo = arith.muli %v, %vsz : i64
      %vp = llvm.getelementptr %vs[%vo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = layout.load %vp, @clean_victim::@n : !llvm.ptr -> i64
      %have = arith.cmpi sge, %n, %c0 : i64
      %go = arith.andi %ok, %have : i1
      %e2 = scf.if %go -> (i64) {
        %lo = layout.load %vp, @clean_victim::@lo : !llvm.ptr -> i64
        %hi = layout.load %vp, @clean_victim::@hi : !llvm.ptr -> i64
        %sum = layout.load %vp, @clean_victim::@sum : !llvm.ptr -> !llvm.ptr
        %y = func.call @clean_shard(%s, %i, %lo, %hi, %sum, %n) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %y : i64
      } else {
        %ne = arith.select %have, %err, %n : i64
        scf.yield %ne : i64
      }
      scf.yield %e2 : i64
    }
    layout.store %e, %job, @clean_job::@result : i64, !llvm.ptr
    return %e : i64
  }
  // Pool worker: runs the next unclaimed shard job until none is left (a
  // spawn that failed for memory leaves its share to the other workers).
  func.func private @clean_worker(%pool: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %jobs = layout.load %pool, @clean_pool::@jobs : !llvm.ptr -> !llvm.ptr
    %n = layout.load %pool, @clean_pool::@njobs : !llvm.ptr -> i64
    %jsz = layout.size @clean_job
    %na = layout.addr %pool, @clean_pool::@next : !llvm.ptr
    scf.while : () -> () {
      %i = llvm.atomicrmw add %na, %c1 monotonic : !llvm.ptr, i64
      %more = arith.cmpi ult, %i, %n : i64
      scf.if %more {
        %jo = arith.muli %i, %jsz : i64
        %jp = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %y = func.call @clean_task(%jp) : (!llvm.ptr) -> i64
      }
      scf.condition(%more)
    } do {
      scf.yield
    }
    return %c0 : i64
  }
  // One pass (spec §14.4): the @CLEAN_VICTIMS sealed segments with the best
  // cost-benefit scores among the roots of the victim bins
  // (store/segacct.mlir, O(bins x victims), within 2/3 of the exact best), are
  // cleaned together: one task per shard relocates that shard's part of
  // every victim, so shards (and their storage queues) relocate in
  // parallel while each shard's work stays ordered.  A single-shard store
  // runs inline.
  func.func private @clean_once(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %seg = layout.constant @STORE_SEG_BYTES
    %kv = layout.constant @CLEAN_VICTIMS
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    %r = scf.if %isf -> (i64) {
      scf.yield %failed : i64
    } else {
      // A checkpoint first frees the chain blocks it supersedes (and the
      // previous pass's residual pins); with nothing committed since the
      // last checkpoint there are none, and it is skipped (its block write
      // and two FLUSHes; a segment pinned only by the current checkpoint
      // block stays residual until the next checkpoint).
      %since = layout.load %s, @store::@since_ckpt atomic acquire : !llvm.ptr -> i64
      %stale = arith.cmpi ne, %since, %c0 : i64
      %k = scf.if %stale -> (i64) {
        %kp = data.publish %s
        scf.yield %kp : i64
      } else {
        scf.yield %c0 : i64
      }
      %kok = arith.cmpi eq, %k, %c0 : i64
      %r1 = scf.if %kok -> (i64) {
        %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
        // Top victims: (segment, score) pairs, best first.
        %top = llvm.alloca %kv x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
        // The best-scoring segments of the victim bins (store/segacct.mlir).
        llvm.call @st_seg_lock(%s) : (!llvm.ptr) -> ()
        %nv = llvm.call @st_seg_victims(%s, %now, %top, %kv) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        llvm.call @st_seg_unlock(%s) : (!llvm.ptr) -> ()
        %found = arith.cmpi sgt, %nv, %c0 : i64
        %r2 = scf.if %found -> (i64) {
          %vsz = layout.size @clean_victim
          %vb = arith.muli %kv, %vsz : i64
          %vs = llvm.alloca %vb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %ssa = layout.addr %s, @store::@summary_seen : !llvm.ptr
          scf.for %j = %c0 to %nv step %c1 : i64 {
            %tp = llvm.getelementptr %top[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
            %sg = layout.load %tp, @pair::@a : !llvm.ptr -> i64
            %vo = arith.muli %j, %vsz : i64
            %vp = llvm.getelementptr %vs[%vo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %lo = llvm.call @st_seg_base(%sg) : (i64) -> i64
            %hi = arith.addi %lo, %seg : i64
            %sum:2 = func.call @sum_copy(%s, %sg) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
            layout.store %sg, %vp, @clean_victim::@seg : i64, !llvm.ptr
            layout.store %lo, %vp, @clean_victim::@lo : i64, !llvm.ptr
            layout.store %hi, %vp, @clean_victim::@hi : i64, !llvm.ptr
            layout.store %sum#0, %vp, @clean_victim::@sum : !llvm.ptr, !llvm.ptr
            layout.store %sum#1, %vp, @clean_victim::@n : i64, !llvm.ptr
            %sumok = arith.cmpi sgt, %sum#1, %c0 : i64
            scf.if %sumok {
              %sso = llvm.atomicrmw add %ssa, %sum#1 seq_cst : !llvm.ptr, i64
            }
          }
          %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
          %jsz = layout.size @clean_job
          %jb = arith.muli %ns, %jsz : i64
          %jobs = llvm.alloca %jb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %tasks = llvm.alloca %ns x !llvm.ptr : (i64) -> !llvm.ptr
          scf.for %i = %c0 to %ns step %c1 : i64 {
            %jo = arith.muli %i, %jsz : i64
            %jp = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            layout.store %s, %jp, @clean_job::@st : !llvm.ptr, !llvm.ptr
            layout.store %i, %jp, @clean_job::@shard : i64, !llvm.ptr
            layout.store %vs, %jp, @clean_job::@victims : !llvm.ptr, !llvm.ptr
            layout.store %nv, %jp, @clean_job::@nvict : i64, !llvm.ptr
            layout.store %c0, %jp, @clean_job::@result : i64, !llvm.ptr
          }
          // At most st_compress_width shards at once (store/ctl.mlir:
          // relocation recompresses cold data, so the controller's
          // compression parallelism bounds it under CPU pressure): that
          // many workers (the caller one of them) claim the shard jobs in
          // order, each taking the next as soon as it finishes one, so a
          // slow shard holds up only its own worker (self-scheduling,
          // Polychronopoulos & Kuck, IEEE TC 36(12), 1987), and all are
          // joined once.  A single-shard store runs inline.
          %width = llvm.call @st_compress_width(%s) : (!llvm.ptr) -> i64
          %w0 = arith.minui %width, %ns : i64
          %nw = arith.maxui %w0, %c1 : i64
          %psz = layout.size @clean_pool
          %pool = llvm.alloca %psz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          layout.store %jobs, %pool, @clean_pool::@jobs : !llvm.ptr, !llvm.ptr
          layout.store %ns, %pool, @clean_pool::@njobs : i64, !llvm.ptr
          layout.store %c0, %pool, @clean_pool::@next : i64, !llvm.ptr
          scf.for %i = %c1 to %nw step %c1 : i64 {
            %t = work.spawn @clean_worker(%pool) batch
            %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
          }
          %own = func.call @clean_worker(%pool) : (!llvm.ptr) -> i64
          %nl = llvm.mlir.zero : !llvm.ptr
          scf.for %i = %c1 to %nw step %c1 : i64 {
            %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
            %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
            %got = llvm.icmp "ne" %t, %nl : !llvm.ptr
            scf.if %got {
              %x = work.join %t
            }
          }
          %ce = scf.for %i = %c0 to %ns step %c1 iter_args(%e = %c0) -> (i64) : i64 {
            %jo = arith.muli %i, %jsz : i64
            %jp = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %x = layout.load %jp, @clean_job::@result : !llvm.ptr -> i64
            %e2 = arith.minsi %e, %x : i64
            scf.yield %e2 : i64
          }
          %pa = layout.addr %s, @store::@cleaner_passes : !llvm.ptr
          %po = llvm.atomicrmw add %pa, %c1 seq_cst : !llvm.ptr, i64
          %cok = arith.cmpi eq, %ce, %c0 : i64
          // Pinned bytes left: mark residual so a segment is not chosen
          // again; it frees itself when they are released.
          scf.for %j = %c0 to %nv step %c1 : i64 {
            %vo = arith.muli %j, %vsz : i64
            %vp = llvm.getelementptr %vs[%vo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %sum = layout.load %vp, @clean_victim::@sum : !llvm.ptr -> !llvm.ptr
            func.call @free_opt(%sum) : (!llvm.ptr) -> ()
            // Every victim is filed again (it left its bin when chosen): a
            // failed pass leaves it a candidate, a residual one leaves it out.
            %sg = layout.load %vp, @clean_victim::@seg : !llvm.ptr -> i64
            %e = llvm.call @st_seg_ent(%s, %sg) : (!llvm.ptr, i64) -> !llvm.ptr
            llvm.call @st_seg_lock(%s) : (!llvm.ptr) -> ()
            scf.if %cok {
              %live = layout.load %e, @seg::@live atomic acquire : !llvm.ptr -> i64
              %state = layout.load %e, @seg::@state : !llvm.ptr -> i64
              %left = arith.cmpi ne, %live, %c0 : i64
              %sealed = arith.cmpi eq, %state, %c3 : i64
              %mark = arith.andi %left, %sealed : i1
              scf.if %mark {
                layout.store %c1, %e, @seg::@residual : i64, !llvm.ptr
              }
            }
            %fm = arith.constant false
            llvm.call @st_seg_note(%s, %sg, %fm) : (!llvm.ptr, i64, i1) -> ()
            llvm.call @st_seg_unlock(%s) : (!llvm.ptr) -> ()
          }
          %r3 = scf.if %cok -> (i64) {
            %ca = layout.addr %s, @store::@segs_cleaned : !llvm.ptr
            %co = llvm.atomicrmw add %ca, %nv seq_cst : !llvm.ptr, i64
            %pm = layout.addr %s, @store::@par_max : !llvm.ptr
            %pmo = llvm.atomicrmw umax %pm, %nv seq_cst : !llvm.ptr, i64
            scf.yield %nv : i64
          } else {
            scf.yield %ce : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }
  func.func @store_clean(%s: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %res:2 = scf.while (%n = %c0, %go = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %n, %max : i64
      %g = arith.cmpi eq, %go, %c1 : i64
      %c = arith.andi %more, %g : i1
      scf.condition(%c) %n, %go : i64, i64
    } do {
    ^bb0(%n2: i64, %g2: i64):
      %f = arith.constant false
      %p = func.call @pass_run(%s, %f) : (!llvm.ptr, i1) -> i64
      %cleaned = arith.cmpi sgt, %p, %c0 : i64
      %n3 = arith.addi %n2, %p : i64
      %n4 = arith.select %cleaned, %n3, %n2 : i64
      %err = arith.cmpi slt, %p, %c0 : i64
      %nn = arith.select %err, %p, %n4 : i64
      %go2 = arith.select %cleaned, %c1, %c0 : i64
      scf.yield %nn, %go2 : i64, i64
    }
    return %res#0 : i64
  }
}
