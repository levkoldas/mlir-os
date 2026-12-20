// Zstandard dictionaries (guest/lib/compress/zdict.mlir, zstd.mlir,
// zstdenc.mlir; RFC 8878 section 5).
//
// test_zdict_train_roundtrip: 64 JSON-like records of 200 bytes (one
//   template, digits and letters from an xorshift64 generator) train a
//   2048-byte formatted dictionary (zdict_train, Dictionary_ID 0x5A11D);
//   zdict_id and zstd_dict_parse read it back (content after the 148-byte
//   header, repeat offsets 1, 4, 8).  Every record compressed at level 3
//   with the dictionary decodes with it, fails with -9 without it, and the
//   64 dictionary frames are smaller in total than the 64 plain frames.
//   Record 0 round trips at every level 1..22 (every match finder reaches
//   into the dictionary content).  A raw-content dictionary (the first 1000
//   sample bytes) round trips record 10 and is needed to decode it; a frame
//   naming the trained dictionary is rejected (-9) with the raw one.
// test_zdict_reference_frames: interoperability with zstd v1.5.7.  @kd_dict
//   is `zstd --train --maxdict=1024 --dictID=305419896` over 64 records of
//   the same shape (Python random.seed(7): {"id":1000+i,"user":..., ...}),
//   @kd_frame1 is `zstd -19 -D kd_dict` of the 161-byte record @kd_plain1
//   (its sequences use Repeat mode for all three tables, so they decode only
//   from the dictionary's FSE tables) and @kd_frame2 the same of the
//   986-byte @kd_plain2 (Treeless literals: the dictionary's Huffman table).
//   Both decode exactly; without the dictionary they fail with -9; a
//   dictionary with a zero repeat offset or truncated inside its entropy
//   tables is rejected with -11 by decoder and encoder; @kd_plain2
//   compressed with @kd_dict decodes and is smaller than without it.
module {
  llvm.mlir.global internal constant @tmpl("{\22id\22:#####,\22user\22:\22@@@@@@##\22,\22email\22:\22@@@@@@##@example.org\22,\22role\22:\22member\22,\22active\22:true,\22score\22:####,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-#\22,\22note\22:\22@@@@@ @@@@ @@@@@@ @@@@@@@\22}")
  llvm.mlir.global internal constant @kd_dict("7\A40\ECxV4\12\1F\10\10;H:_UUUU\05\CCp$\0F{\B7IK\00\8AII\A6\94Rb\D8U\CA\04S\05\00\00&\0F@\02F\C3\00\00$@C\08\04\82\9B\1B\05\0C\89\08\0B\03\8F\07A \10\84\1C\04\81@ H<\0A\82 \08\85 \10B\A2\16\11\95$I\07T\AF\03\E96q5E\89\88\88\88\88\88\88\88H\92$\E9\01\00\00\00\04\00\00\00\08\00\00\00\22id\22:1029,\22user\22:\22carol549\22,\22email\22:\22carol103@example.org\22,\22role\22:\22guest\22,\22active\22:true,\22score\22:9216,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-1\22}{\22id\22:1037,\22user\22:\22dave837\22,\22email\22:\22dave410@example.org\22,\22role\22:\22member\22,\22active\22:true,\22score\22:67847,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-2\22}{\22id\22:1004,\22user\22:\22judy970\22,\22email\22:\22judy63@example.org\22,\22role\22:\22owner\22,\22active\22:true,\22score\22:28977,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-1\22}{\22id\22:1032,\22user\22:\22erin87\22,\22email\22:\22erin147@example.org\22,\22role\22:\22admin\22,\22active\22:false,\22score\22:97039,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-2\22}{\22id\22:1053,\22user\22:\22frank698\22,\22email\22:\22frank530@example.org\22,\22role\22:\22owner\22,\22active\22:true,\22score\22:73439,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-1\22}{\22id\22:1049,\22user\22:\22judy333\22,\22email\22:\22judy265@example.org\22,\22role\22:\22owner\22,\22active\22:true")
  llvm.mlir.global internal constant @kd_frame1("(\B5/\FD'xV4\12\A1=\01\00\98{5000bob7337472620,\07\FC\82\F4\ACB\5Cl\89\FC\08\03\8Dr\C9^\F13\08H\D6h\AB")
  llvm.mlir.global internal constant @kd_plain1("{\22id\22:5000,\22user\22:\22bob739\22,\22email\22:\22bob374@example.org\22,\22role\22:\22admin\22,\22active\22:false,\22score\22:72620,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-2\22}")
  llvm.mlir.global internal constant @kd_frame2("(\B5/\FDgxV4\12\DA\02M\04\00\83\85\0Dl\B1Nd\CCR\D2q;\11\F7\E2\EA3\FD\06E!\B7\8B\C9\96\19U\17\F3\C5\AF\0C5\D3\19C\EFe\9Cmj\B8@6\A7\EEJWI'\F2\02\8B\B5\163#&\FC\03\04\93\DA\DA\F4oB?\E0m\F1\0C\C6\80\1B\F2\BFh$Y\E8\5C\19\B8\07(\97\F7E\99\A3j\03\80\AE\94\AD=\15Db\F0\80\E4?\B8I\E2\9E\FB\05SlE\0Cx^*\AE\E7o+\E7\E9\F6l|\93aF\A3}\19\18~\CF\01\B9>*\05")
  llvm.mlir.global internal constant @kd_plain2("{\22id\22:7000,\22user\22:\22grace389\22,\22email\22:\22grace204@example.org\22,\22role\22:\22member\22,\22active\22:true,\22score\22:32562,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-1\22}\0A{\22id\22:7001,\22user\22:\22bob257\22,\22email\22:\22bob746@example.org\22,\22role\22:\22owner\22,\22active\22:true,\22score\22:81778,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-2\22}\0A{\22id\22:7002,\22user\22:\22dave431\22,\22email\22:\22dave739@example.org\22,\22role\22:\22member\22,\22active\22:false,\22score\22:50870,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-3\22}\0A{\22id\22:7003,\22user\22:\22dave155\22,\22email\22:\22dave472@example.org\22,\22role\22:\22member\22,\22active\22:false,\22score\22:10874,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-3\22}\0A{\22id\22:7004,\22user\22:\22ivan693\22,\22email\22:\22ivan793@example.org\22,\22role\22:\22admin\22,\22active\22:false,\22score\22:41468,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-2\22}\0A{\22id\22:7005,\22user\22:\22alice275\22,\22email\22:\22alice571@example.org\22,\22role\22:\22admin\22,\22active\22:false,\22score\22:26707,\22tags\22:[\22store\22,\22object\22,\22extent\22],\22region\22:\22ap-southeast-2\22}")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @zstd_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @zstd_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_compress_dict(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_decompress_dict(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @zstd_dict_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @zdict_train(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @zdict_id(!llvm.ptr, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  func.func private @xs(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // n records of 200 bytes at p: @tmpl with each '#' replaced by a digit
  // and each '@' by a lowercase letter.
  func.func private @gen_records(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c26 = arith.constant 26 : i64
    %c33 = arith.constant 33 : i64
    %c200 = arith.constant 200 : i64
    %hash = arith.constant 35 : i8
    %at = arith.constant 64 : i8
    %zero = arith.constant 48 : i64
    %a = arith.constant 97 : i64
    %t = llvm.mlir.addressof @tmpl : !llvm.ptr
    %s0 = arith.ori %seed, %c1 : i64
    %total = arith.muli %n, %c200 : i64
    %fin = scf.for %i = %c0 to %total step %c1 iter_args(%x = %s0) -> (i64) : i64 {
      %j = arith.remui %i, %c200 : i64
      %ta = llvm.getelementptr %t[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tc = llvm.load %ta : !llvm.ptr -> i8
      %isd = arith.cmpi eq, %tc, %hash : i8
      %isl = arith.cmpi eq, %tc, %at : i8
      %x2 = func.call @xs(%x) : (i64) -> i64
      %r = arith.shrui %x2, %c33 : i64
      %dg = arith.remui %r, %c10 : i64
      %dv = arith.addi %dg, %zero : i64
      %lt = arith.remui %r, %c26 : i64
      %lv = arith.addi %lt, %a : i64
      %d8 = arith.trunci %dv : i64 to i8
      %l8 = arith.trunci %lv : i64 to i8
      %v1 = arith.select %isl, %l8, %tc : i8
      %v = arith.select %isd, %d8, %v1 : i8
      %oa = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v, %oa : i8, !llvm.ptr
      scf.yield %x2 : i64
    }
    return
  }

  func.func private @ld64(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }

  // 1 unless dst holds exactly n bytes equal to want after decoding src
  // with dict.
  func.func private @dec_bad(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %sn: i64, %dict: !llvm.ptr, %dn: i64,
                             %want: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %got = llvm.call @zstd_decompress_dict(%dst, %cap, %src, %sn, %dict, %dn) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %len = arith.cmpi eq, %got, %n : i64
    %r = scf.if %len -> (i64) {
      %eq = func.call @t_memeq(%dst, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %v = arith.select %eq, %c0, %c1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func @test_zdict_train_roundtrip() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c64 = arith.constant 64 : i64
    %c148 = arith.constant 148 : i64
    %c200 = arith.constant 200 : i64
    %c512 = arith.constant 512 : i64
    %c1000 = arith.constant 1000 : i64
    %c1024 = arith.constant 1024 : i64
    %c2000 = arith.constant 2000 : i64
    %c2048 = arith.constant 2048 : i64
    %c12800 = arith.constant 12800 : i64
    %cm9 = arith.constant -9 : i64
    %id = arith.constant 369949 : i64
    %seed = arith.constant 81985529216486895 : i64
    %samples = llvm.call @alloc(%c12800) : (i64) -> !llvm.ptr
    %sizes = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %dict = llvm.call @alloc(%c2048) : (i64) -> !llvm.ptr
    %cbuf = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %cbuf2 = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %obuf = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %reps = llvm.call @alloc(%c24) : (i64) -> !llvm.ptr
    func.call @gen_records(%samples, %c64, %seed) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %c64 step %c1 : i64 {
      %a = llvm.getelementptr %sizes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c200, %a : i64, !llvm.ptr
    }
    %dl = llvm.call @zdict_train(%samples, %sizes, %c64, %dict, %c2048, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %big = arith.cmpi sgt, %dl, %c148 : i64
    %fits = arith.cmpi sle, %dl, %c2048 : i64
    %ok1 = arith.andi %big, %fits : i1
    %r1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %gid = llvm.call @zdict_id(%dict, %dl) : (!llvm.ptr, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %gid, %id, %c2) : (i64, i64, i64, i64) -> i64
    %co = llvm.call @zstd_dict_parse(%dict, %dl, %reps) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r3 = func.call @t_expect_eq(%r2, %co, %c148, %c3) : (i64, i64, i64, i64) -> i64
    %rp0 = func.call @ld64(%reps, %c0) : (!llvm.ptr, i64) -> i64
    %rp1 = func.call @ld64(%reps, %c1) : (!llvm.ptr, i64) -> i64
    %rp2 = func.call @ld64(%reps, %c2) : (!llvm.ptr, i64) -> i64
    %e0 = arith.cmpi eq, %rp0, %c1 : i64
    %e1 = arith.cmpi eq, %rp1, %c4 : i64
    %e2 = arith.cmpi eq, %rp2, %c8 : i64
    %e01 = arith.andi %e0, %e1 : i1
    %e012 = arith.andi %e01, %e2 : i1
    %r4 = func.call @t_expect(%r3, %e012, %c4) : (i64, i1, i64) -> i64
    // Every record at level 3, with and without the dictionary.
    %acc:3 = scf.for %i = %c0 to %c64 step %c1 iter_args(%plain = %c0, %withd = %c0, %bad = %c0) -> (i64, i64, i64) : i64 {
      %off = arith.muli %i, %c200 : i64
      %rec = llvm.getelementptr %samples[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %p = llvm.call @zstd_encode(%cbuf, %c1024, %rec, %c200, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %d = llvm.call @zstd_compress_dict(%cbuf, %c1024, %rec, %c200, %c3, %dict, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %b1 = func.call @dec_bad(%obuf, %c1024, %cbuf, %d, %dict, %dl, %rec, %c200)
          : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %m = llvm.call @zstd_decode(%obuf, %c1024, %cbuf, %d) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %mbad = arith.cmpi ne, %m, %cm9 : i64
      %pneg = arith.cmpi slt, %p, %c0 : i64
      %dneg = arith.cmpi slt, %d, %c0 : i64
      %n1 = arith.ori %mbad, %pneg : i1
      %n2 = arith.ori %n1, %dneg : i1
      %b2 = arith.extui %n2 : i1 to i64
      %bad1 = arith.addi %bad, %b1 : i64
      %bad2 = arith.addi %bad1, %b2 : i64
      %plain1 = arith.addi %plain, %p : i64
      %withd1 = arith.addi %withd, %d : i64
      scf.yield %plain1, %withd1, %bad2 : i64, i64, i64
    }
    %r5 = func.call @t_expect_eq(%r4, %acc#2, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %smaller = arith.cmpi slt, %acc#1, %acc#0 : i64
    %r6 = func.call @t_expect(%r5, %smaller, %c6) : (i64, i1, i64) -> i64
    // Record 0 at every level (every match finder and parser).
    %lbad = scf.for %lv = %c1 to %c23 step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %d = llvm.call @zstd_compress_dict(%cbuf, %c1024, %samples, %c200, %lv, %dict, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %b = func.call @dec_bad(%obuf, %c1024, %cbuf, %d, %dict, %dl, %samples, %c200)
          : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %bad1 = arith.addi %bad, %b : i64
      scf.yield %bad1 : i64
    }
    %r7 = func.call @t_expect_eq(%r6, %lbad, %c0, %c7) : (i64, i64, i64, i64) -> i64
    // Raw-content dictionary: records 0..4 as plain history for record 10.
    %off10 = arith.muli %c10, %c200 : i64
    %rec10 = llvm.getelementptr %samples[%off10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dr = llvm.call @zstd_compress_dict(%cbuf2, %c1024, %rec10, %c200, %c3, %samples, %c1000) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %b8 = func.call @dec_bad(%obuf, %c1024, %cbuf2, %dr, %samples, %c1000, %rec10, %c200)
        : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r8 = func.call @t_expect_eq(%r7, %b8, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %nr = llvm.call @zstd_decode(%obuf, %c1024, %cbuf2, %dr) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %nrneg = arith.cmpi slt, %nr, %c0 : i64
    %r9 = func.call @t_expect(%r8, %nrneg, %c9) : (i64, i1, i64) -> i64
    // A frame naming the trained dictionary: a raw-content
    // dictionary (Dictionary_ID 0) does not satisfy it.
    %dn = llvm.call @zstd_compress_dict(%cbuf, %c1024, %samples, %c200, %c3, %dict, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %wr = llvm.call @zstd_decompress_dict(%obuf, %c1024, %cbuf, %dn, %samples, %c2000) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r10 = func.call @t_expect_eq(%r9, %wr, %cm9, %c10) : (i64, i64, i64, i64) -> i64
    // Invalid training arguments: Dictionary_ID 0.
    %z = llvm.call @zdict_train(%samples, %sizes, %c64, %dict, %c2048, %c0) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %zneg = arith.cmpi slt, %z, %c0 : i64
    %r11 = func.call @t_expect(%r10, %zneg, %c11) : (i64, i1, i64) -> i64
    llvm.call @free(%samples) : (!llvm.ptr) -> ()
    llvm.call @free(%sizes) : (!llvm.ptr) -> ()
    llvm.call @free(%dict) : (!llvm.ptr) -> ()
    llvm.call @free(%cbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%cbuf2) : (!llvm.ptr) -> ()
    llvm.call @free(%obuf) : (!llvm.ptr) -> ()
    llvm.call @free(%reps) : (!llvm.ptr) -> ()
    return %r11 : i64
  }

  func.func @test_zdict_reference_frames() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c19 = arith.constant 19 : i64
    %c24 = arith.constant 24 : i64
    %c100 = arith.constant 100 : i64
    %c114 = arith.constant 114 : i64
    %c126 = arith.constant 126 : i64
    %c2048 = arith.constant 2048 : i64
    %cm9 = arith.constant -9 : i64
    %cm11 = arith.constant -11 : i64
    %zb = arith.constant 0 : i8
    %kid = arith.constant 305419896 : i64
    %kn = arith.constant 1024 : i64
    %f1n = arith.constant 56 : i64
    %p1n = arith.constant 161 : i64
    %f2n = arith.constant 155 : i64
    %p2n = arith.constant 986 : i64
    %kd = llvm.mlir.addressof @kd_dict : !llvm.ptr
    %f1 = llvm.mlir.addressof @kd_frame1 : !llvm.ptr
    %p1 = llvm.mlir.addressof @kd_plain1 : !llvm.ptr
    %f2 = llvm.mlir.addressof @kd_frame2 : !llvm.ptr
    %p2 = llvm.mlir.addressof @kd_plain2 : !llvm.ptr
    %obuf = llvm.call @alloc(%c2048) : (i64) -> !llvm.ptr
    %cbuf = llvm.call @alloc(%c2048) : (i64) -> !llvm.ptr
    %bad = llvm.call @alloc(%kn) : (i64) -> !llvm.ptr
    %reps = llvm.call @alloc(%c24) : (i64) -> !llvm.ptr
    %gid = llvm.call @zdict_id(%kd, %kn) : (!llvm.ptr, i64) -> i64
    %r1 = func.call @t_expect_eq(%c0, %gid, %kid, %c1) : (i64, i64, i64, i64) -> i64
    %co = llvm.call @zstd_dict_parse(%kd, %kn, %reps) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r2 = func.call @t_expect_eq(%r1, %co, %c126, %c2) : (i64, i64, i64, i64) -> i64
    %b3 = func.call @dec_bad(%obuf, %c2048, %f1, %f1n, %kd, %kn, %p1, %p1n)
        : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %b3, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %b4 = func.call @dec_bad(%obuf, %c2048, %f2, %f2n, %kd, %kn, %p2, %p2n)
        : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r4 = func.call @t_expect_eq(%r3, %b4, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = llvm.call @zstd_decode(%obuf, %c2048, %f1, %f1n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %e5, %cm9, %c5) : (i64, i64, i64, i64) -> i64
    // Repeat offset 1 of the copy set to 0.
    %u = llvm.call @memcpy(%bad, %kd, %kn) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ra = llvm.getelementptr %bad[%c114] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %zb, %ra : i8, !llvm.ptr
    %e6 = llvm.call @zstd_decompress_dict(%obuf, %c2048, %f1, %f1n, %bad, %kn) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e6c = llvm.call @zstd_compress_dict(%cbuf, %c2048, %p1, %p1n, %c3, %bad, %kn) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %r6a = func.call @t_expect_eq(%r5, %e6, %cm11, %c6) : (i64, i64, i64, i64) -> i64
    %r6 = func.call @t_expect_eq(%r6a, %e6c, %cm11, %c6) : (i64, i64, i64, i64) -> i64
    // Truncated inside the entropy tables.
    %e7 = llvm.call @zstd_decompress_dict(%obuf, %c2048, %f1, %f1n, %kd, %c100) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r7 = func.call @t_expect_eq(%r6, %e7, %cm11, %c7) : (i64, i64, i64, i64) -> i64
    // Our encoder with the reference dictionary (its repeat offsets and
    // content).
    %pl = llvm.call @zstd_encode(%cbuf, %c2048, %p2, %p2n, %c19) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %dz = llvm.call @zstd_compress_dict(%cbuf, %c2048, %p2, %p2n, %c19, %kd, %kn) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %b8 = func.call @dec_bad(%obuf, %c2048, %cbuf, %dz, %kd, %kn, %p2, %p2n)
        : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r8 = func.call @t_expect_eq(%r7, %b8, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %pos = arith.cmpi sgt, %dz, %c0 : i64
    %less = arith.cmpi slt, %dz, %pl : i64
    %ok9 = arith.andi %pos, %less : i1
    %r9 = func.call @t_expect(%r8, %ok9, %c9) : (i64, i1, i64) -> i64
    llvm.call @free(%obuf) : (!llvm.ptr) -> ()
    llvm.call @free(%cbuf) : (!llvm.ptr) -> ()
    llvm.call @free(%bad) : (!llvm.ptr) -> ()
    llvm.call @free(%reps) : (!llvm.ptr) -> ()
    return %r9 : i64
  }
}
