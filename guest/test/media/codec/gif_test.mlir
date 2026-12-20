// media/codec/gif: gif_info and gif_decode on GIFs written by Pillow
// (compressed LZW up to 12-bit codes, interlacing, transparency, two-image
// animation with a NETSCAPE loop) and a hand-built GIF87a whose image sits
// inside a larger screen with a local colour table.  Expected screens
// (0xAARRGGBB, transparent black outside the image and for the transparent
// index) are computed from the source indices; the check is FNV-1a 64 over
// the words' bytes.  Each test returns 0 or the number of the first failed
// check.
module {
  llvm.func @gif_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @gif_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // 8x6, 4 colours.
  llvm.mlir.global internal constant @gif_small("GIF87a\08\00\06\00\81\00\00\FF\00\00\00\FF\00\00\00\FF\FF\FF\FF,\00\00\00\00\08\00\06\00\00\08&\00\07\08\0C\10`@\00\00\03\04\1CDh\10\80C\00\04\11\0A0\18`\A2\C3\84\03\00\08P(\E0aF\8B\01\01\00;") : !llvm.array<77 x i8>
  // 48x40, 256 colours, interlaced (12-bit codes, table resets).
  llvm.mlir.global internal constant @gif_big("GIF87a0\00(\00\87\00\00\08\00mk\1A\F0\C0\CB\D6%e\8A\AC,\9F\AA\07\D1<D~3\05\1E\EE\F9Z`\E5aC\D6\C4;\CA\D7l\00\8A\9B\0Ak_\C93\15Jm\E2\84\04\A8\97\C5%&.j|\07\BC\BE\E8A\F7E\C5]N\9Ft\7FaQd\C6\F7(\D7\1857\13\82z\C8\83\D7\FB\96Y#@t\F5%\8Flh\08#\89\D2\E4\7F\1E\17Z\90\BCC/\B9F\E6\A9G\11\09\F3\B7\9F\11\0A&\F6\22\9F\A3E%&\E7\BC\16B\AE\B4+\F2'\D5\0F\FF\07\C3\C2\06$).;\83\D5\A9\C6\EA\E1\EC*\0F\9E,\F6\0Bu9\FE\F8\82\05\BC\9AIgV\AF\E2\FF{\A7\CF\80e\DCfm\C4p\A2kED\FE\B3\14 \8DV9\E6\F1\8Cm\D3\C3\FC\A1\E7\A4&\10\8E\15\8F\B5\9E\09E\CF\E8a\0C\88yH\18;\E47\BC'ef\F3\83[\05\F1\12[s\8B\B1Q\C9r,\D2\C6B\E6\E8d\03\C0\AF\ED\A7h2?m|\C7,\9E\A4\86\08\B2*\13\E1\AF\D7\8C\F9\0Eo \DB\11X\ABG\F0L\E1\FC,q\E0\94T\83\9F\C3j\9BH\8B\FEf\D2:\02\C1\0E\16\CD>\FB/U!\EA\D3\CE\89~\F2\FCA\AD\DE\F3\A27b\D6\0F\85B\0B\12cOt\06\91\A4\B5}\FF5\FF>\80e\DF\0B\C0\D3QhonEw\B1\5C\A1\A1coc1DzC-\84\C61\DE\D7@f\CE\091f\B7\B8;\AF`$\F66\0C\13\F6Ka^:hXP\900\1FD\EC'1\A7\C8\EF\DA\B5\DCk\BF\06\14f\5C\D0\E8\B8\BD\CFcT0\07\A5+\CFa\AE\84\8F;Q\CFD\A8\BD\DD\5C\CFi^$\AE\9A\F03\05\B6\19v\8B\99\ACn\CF]'\C7\FEm=\CA\0B:7y\83\E3\CD\19d\C0\052\84\80\8D\AE\D43\E3'\17\C5Q\C5\F1V\FD\1D\DB\FD\D7\91\CC\9F\BB\92\F7\8A\91\97\0D\07}\15P\D1\C7\1B\A1\CB\19\A3%r\DB\F4\80|\172\EFI}:\19\D5\E9<h\1A\B6O?\BA\E2G\D5\E9\86\D6\BAF\94Az\F6:\9E\B7\8C\8Ba\8Eza\7Fd\14\1F\04\8A\84\D9\0D\134q\8E%,Rx\BF\F7\F5\B5k\AD\AF\FDD&=\E5m\E3\D9\84\C7M\BCN\A6\94^\DA\BD1\EC\A5(*\DD\F8\ED\99\04&\9Em)\9B\FD\A7\90Ip\B7\A7\BB<\A5\E1\8E\E0\9C\EA\A2q\CC\7F+\B9\BB\0C\BA\CA\C6c\BC\C7OZZ-\E8\90\0Bq\1DQ\97\0B\D8 \9C+\AB)\8C5\A0+\0DI1\D8}p\FA\AD\EB\C9\B3\AC\AAE\FC\F9%\17\D2\B2\01\C1-\ED\0C\B9\058\D7\D7J}S\C0U\A4h\C7\D9\95\8C\1E\F1\9D:\9BO[\1F\EA\08\F6\12\A07e^\B7ox\F1r\E2^\8F\CEX\9F\F5\85\F8\CE\AF/\F7q\CC\19oD\C5\8C\1Dy\05\F1\BE\E6~\D7P\D4P\A4J\84C,\00\00\00\000\00(\00@\08\FF\00\0F\1C\D8\B0\85\C9\01E\07\EA\1D\D8\04\C6\C5\81\09\FD>=\E3$\D0\C4\81d\02\0F\8C\0Bv\C0\92\BA\8C\02\81\81da\06\07\A3T\C3\F6\1D\A0\F6\EF\CF\16\90\02\CF\D9\9Bv \102@\A7\D0\08\BCv \D1\01\91^\0E\10Q\B4\EC\08\8F\03\B6\04\A2\CA(\22\12\B4\03_\0EpbBK_\93\A4O\CC\08\9Cr\80\D7\01J\19o\05:0\C4D$\81\C7\86\1C\98RH\DB\81;\BD\DC\1C\90u\00\07\89\00=x!\09\A3\CF\C1\81T\B9\0E\BC\11\08I\A0\9C\03\AE\04v\11X\EB\C0\A8\03\BA\F8\1D\00\91\B1\14\AD\03\C5hh\B1 \F0\DD\01\05\B8*\1D\F0$p\D5\81`l\10eD\85\A6\82;#\FA\DA\1C\88\12\AE\DF\81\1E\DA\1C\069pV`\BA^\07N\094\06!\DB\81Y\A2t\18\19\E6\E5B$l\BC\0Flq\D0\E4\00\BB\03\01\0Ep\C1u\EF@\16*\DF\C2\0D\FF\12\A8\EF\DF\19\0D\5C\12\084t@\C7\81<\07\B2\81\02y\E5\0F\BA\11\02I\938\10\8D\08\8Cj<Hr\00:\F4\D0\04\82*\E1\1C`\C0\01\D2\00\E2H\0D2\AC\A1\CB\03\02-p@\09\ED(\04R\1D0\1D\E0\0F;\A3\D8\93\C4\01\E2<r\003\07\D0\D0\C1\01\F6\84r\C0+\19a\D2\E1\01\F3\F0a\E1\89\02E1\09T\02\01\01\923.|\F0\C81\E5\08\F4E\18\86\B4\82\9D@\0D\DCq@;\02\89\B2G;\D5\09$\C5\01]\8Cq\CB\012\1C0\9E/\0740\C3\95\07h0\A3@\BB\08p\80J\11\08\B4\CCq\CA\84 \95@\D8\5C@\86&\07Ts\80>\19A\D3\9B@\9F\1C D\00\BA\04v\823\CBe$M\12<`1\84*\13\08\E4\0F\83\02=\05\E5\01\DE\B8\D7\0D\03\1Bt3\E7\01\E4\BCY\83\1E\CA\1C\80\0B.{\08D\CA\01\C3p\A0\07\18A|\FFRO\11\85\9Cs\80N\E6\14cK%n0p@\01\02\89p\C0e\02\11\A2\0D?\C4\1C\F0\883U\E8\01\E3\01\E68B\CA!\5C\08\91\86\0D\BEp\C3\8C3hdq\03)p\BCt\0C\96\BFr\04KF:\A0\F3\0E1\22Ap\CE\05\A6\BC3\1E<\07\F8x@!\D6\E8cD\0C\99\10\B2\02=\DC\EC\F0\C10(\0A\84K\1D\F9\1CPCR^q\E0\0F,/ $P\0B1\CCq\80(O\08\B4\8F\0A\89\B1!@ q\BC'\90 \0B\D8\B1T\9B(\90H\8D\11\B6\94p@\11w\A4!\89\B0\10\84\10E\1A\92\BD\FCX\11\03\F6p\C0~\AA\FA\E0X\05\07xZ\D3\CFP\EE\D6\87\1E\02\05!\0F1\C8\08\D4\C7\01.\1E\B0\804\02\B5y\C0.\98.\B0\C9\01\F2\FCt@3\07\CCp\00\18\19i}f{\02m\12\88\17\128\A2UT>\0B4\8A\07\C4\04\E2\80/\C7p\FFQ\80\1E\F8\1C\10\011\91\92}\C0\05\07\F4SM\09P\08\A4\E7\01zD\22\CA\01\EC\F14\19\0C|\1C\80\0F/\16\17\FD\8B@\80\D0\E2\93@\16\84\82\C5\01H\94)P\06CP\B1g'\07\A0\C2\D1\01)\5CwB=W\0C\03*\0E\C4\C8C\84zR\DB\D3Q\02k\80tT\8A\8E\DC\91\80\03\D7\80\02\06\0DI\D5{\C6\13\93\AA~\C0\15\154V\F4\1C\98\88c\C8\0F\18\01S\E4\01e@\D2\02,\19\98)\10\1E\E6\A0.]3\ED\B8\00\C1\0F%\B8\95\86@\A9\804\F5_\B0\07\A3J\8C\97)\C3\01\C8\D0\80\03\A8\80\1E\AA\C0\C5\0F\8A\00\82C\98\06$\D7\A0\C25H \04td\0E\0B\EDK\0A'@\F1\8Fx\1C\C0\03\8D9\03\1E2p\80\F9\F0d\1CV\E8\04\19\F0p\89\03\EC\80C\07\98\83\0BNP\02i\C8E(\E9\A0@4.\12\8F\13\C0\84\07{`\C1\01\FFXa\A5\15i\01#\1C\89\C5\14\98\E1\19>\09\84\18\188\00#(\F7\86\F1X\882\C1\C8\84)\0E \81_\B0G \89\B9\E1J\84\85\19\9E\F5C\01b \C4\01\00 \90\9C\A9\A2\06\07P\03L\DC\B0\04\1B\00\E2\00MH@\12\98A\073\10\A2\09\A4a\C5\19\0E\00\01e\B8!\10`9\00\06\0Ah\02_\B9CB\87\C8\88\D9\A2\C1\00$\18\E3\00\8D\E0\11H\0A\11)\BA(\EB\006PI\F5\E4\B4\0BU\C4\E2\00\93X\8C;\0E\90\86\AAqCI\19YC\10\DC\E1\88s\91\E1:\02YC\12bp\80*t\A8\07O\E0\DAqpp\80\1F\E4\A1\05\9D\E8\C34\DEp\85u\C0qDO\11H\01\88y\00\07\F0\E3\02\998\C0\03\0Dx\84\F1\01-\07l\A3\C6\11\A4\08\01\81\F4\C3\18\F6\F0\E5Z\0E`\0Cv,A\19\FA(\844\C6s\80\CC\85\80&\F9\10\C14N\E0\FF\05\ED\1D\E0\08)kA&\E00#'\BA\A8q9\C0\13\04\A2\A2\02a\95j\15\C8\D8C/VA\0B<\1C\C0\0C\E28\C0\0B\E4@\1A\FC\1D\A0;{\0A\03\BD\9A\01\09,\B0!>\93\E9B\15*\00\1CQ\8C\A8\1A\EB\D8\C7\14vt\00g\B4\82\97\F5\A8\DE\01\A2y\00\C9$K\0Au8J(\BE\A0\9A\81,D \8F\C8\07/\C36\09]\9C\A2\15\B5\A0\86E\0F\B0\0Dj\1C\00\10\D68\DB\8A\16A\07t`b\05\AE@F5\B4!\8Ce\90\E1\00\FF\90\8B\92\00\01\0D\06lq\01\AF\E8\87mx\82\81pPB\03\99\B0\82@\18\C1\807\05\8AI+8\00\16r\10\830\8C\E3\0049\84\1C.Q\CEt\84\01\97\CB\A0\03H\FC\B0\0AOP\C2\049XBF\BC\C1\01,d\8E\1C0\91\CD'\BE\01\12\11p\85U\17xV\0E\B8\90\03\97\E9\F541\90\87\03L\83\0C\01\FF%K \14\C0D\97.r\D5\BA9b.\E7\02S\AA\04\22\A0\02\18\02\0A\1E\C0\05H\D2\A1,\90\1E\80\07\CCh\0268t\89d\15\C0\0ACp\CF\01\9E@\0E\0D` \09&\98\9D\01\F5!\82\B0e\A4\1E\A60\80\0F\DF1\8Ak\A8\F1\07.\88\C1\16\A0 \0AKdd>4\81\89\12@r\04\13\D9A\05\C1p\C89Z\C0\1E\19)E\0Ex\1A\85U3 \9A\13P\A3\0F\AE\F8\87\06\14\81\22^\5C@%\1A\C0D\1E\EC\E1\80qLa\06\FC(FFfq\10\90\8C\C7b\91\CA\88E\04\92\8C|\80vr\C2zF\1A2z\837\ADD(\82\15\88\926\C0K\81\DC@ \A0HD8\F0\03\03Mh\A3x\07\B8\85\09\80\C0\C6I\15IM\07\D0B\BD2y\80\C0\86\E1\00\0E9\C0\07H8.\01\C4c\1EB\11DF6\C1\0C\BF\F0)g\B08l\11\B8!\101\08\84\122\07PB\08R\10G\81$h\A7\19I\99\0D\02\02\00;") : !llvm.array<2605 x i8>
  // 5x5, two images, transparent index 2, loop forever.
  llvm.mlir.global internal constant @gif_anim("GIF89a\05\00\05\00\81\00\00\FF\00\00\00\FF\00\00\00\FF\FF\FF\FF!\FF\0BNETSCAPE2.0\03\01\00\00\00!\F9\04\05\0A\00\02\00,\00\00\00\00\05\00\05\00\00\08\17\00\01\00\18\10@\80\C0\82\03\00\04\00 `!\C2\00\04\17\0E\08\08\00!\F9\04\05\0A\00\02\00,\00\00\00\00\05\00\05\00\81\FF\00\00\00\FF\00\00\00\FF\FF\FF\FF\08\17\00\03\04\00 `\80\C0\82\00\02\08\080`!B\01\04\17\02\08\08\00;") : !llvm.array<145 x i8>
  // 6x4 screen, no global table; a 3x2 image at (2, 1) with a local table.
  llvm.mlir.global internal constant @gif_offset("GIF87a\06\00\04\00\00\00\00,\02\00\01\00\03\00\02\00\80\09\08\07\01\02\03\02\06\04C0\0C\C1\02\00;") : !llvm.array<39 x i8>
  llvm.mlir.global internal constant @gif_badsig("GIF88a\06\00\04\00\00\00\00,\02\00\01\00\03\00\02\00\80\09\08\07\01\02\03\02\06\04C0\0C\C1\02\00;") : !llvm.array<39 x i8>
  llvm.mlir.global internal constant @gif_trunc("GIF87a\06\00\04\00\00\00\00,\02\00\01\00\03\00") : !llvm.array<20 x i8>

  func.func private @info_at(%info: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %info[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // gif_info fields (codes 1-4), then the decoded screen's hash (5, 6).
  func.func private @check(%buf: !llvm.ptr, %len: i64, %w: i64, %h: i64, %images: i64, %loops: i64,
                           %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %info = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ri = llvm.call @gif_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %ri, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %iw = func.call @info_at(%info, %c0) : (!llvm.ptr, i64) -> i64
    %ih = func.call @info_at(%info, %c1) : (!llvm.ptr, i64) -> i64
    %in = func.call @info_at(%info, %c2) : (!llvm.ptr, i64) -> i64
    %il = func.call @info_at(%info, %c3) : (!llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %iw, %w, %c2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %ih, %h, %c2) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %in, %images, %c3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %il, %loops, %c4) : (i64, i64, i64, i64) -> i64
    %n = arith.muli %w, %h : i64
    %bytes = arith.muli %n, %c4 : i64
    %out = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %rd = llvm.call @gif_decode(%buf, %len, %out, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a6 = func.call @t_expect_eq(%a5, %rd, %n, %c5) : (i64, i64, i64, i64) -> i64
    %hv = llvm.call @fnv1a64(%out, %bytes) : (!llvm.ptr, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %hv, %want, %c6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a7 : i64
  }

  func.func @test_gif_small() -> i64 attributes {test.pure} {
    %buf = llvm.mlir.addressof @gif_small : !llvm.ptr
    %len = arith.constant 77 : i64
    %w = arith.constant 8 : i64
    %h = arith.constant 6 : i64
    %images = arith.constant 1 : i64
    %loops = arith.constant -1 : i64
    %want = arith.constant 7537806138205849293 : i64
    %r = func.call @check(%buf, %len, %w, %h, %images, %loops, %want) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_gif_big() -> i64 attributes {test.pure} {
    %buf = llvm.mlir.addressof @gif_big : !llvm.ptr
    %len = arith.constant 2605 : i64
    %w = arith.constant 48 : i64
    %h = arith.constant 40 : i64
    %images = arith.constant 1 : i64
    %loops = arith.constant -1 : i64
    %want = arith.constant 6974416984709680947 : i64
    %r = func.call @check(%buf, %len, %w, %h, %images, %loops, %want) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_gif_anim() -> i64 attributes {test.pure} {
    %buf = llvm.mlir.addressof @gif_anim : !llvm.ptr
    %len = arith.constant 145 : i64
    %w = arith.constant 5 : i64
    %h = arith.constant 5 : i64
    %images = arith.constant 2 : i64
    %loops = arith.constant 0 : i64
    %want = arith.constant 5158499747585857393 : i64
    %r = func.call @check(%buf, %len, %w, %h, %images, %loops, %want) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  func.func @test_gif_offset() -> i64 attributes {test.pure} {
    %buf = llvm.mlir.addressof @gif_offset : !llvm.ptr
    %len = arith.constant 39 : i64
    %w = arith.constant 6 : i64
    %h = arith.constant 4 : i64
    %images = arith.constant 1 : i64
    %loops = arith.constant -1 : i64
    %want = arith.constant -5678418818828136669 : i64
    %r = func.call @check(%buf, %len, %w, %h, %images, %loops, %want) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // Unknown signature, a stream cut inside the image, too little room.
  func.func @test_gif_reject() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c23 = arith.constant 23 : i64
    %einval = arith.constant -22 : i64
    %out = llvm.alloca %c1 x !llvm.array<24 x i32> : (i64) -> !llvm.ptr
    %c24 = arith.constant 24 : i64
    %bs = llvm.mlir.addressof @gif_badsig : !llvm.ptr
    %bsl = arith.constant 39 : i64
    %r1 = llvm.call @gif_decode(%bs, %bsl, %out, %c24) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %tr = llvm.mlir.addressof @gif_trunc : !llvm.ptr
    %trl = arith.constant 20 : i64
    %r2 = llvm.call @gif_decode(%tr, %trl, %out, %c24) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %ok = llvm.mlir.addressof @gif_offset : !llvm.ptr
    %okl = arith.constant 39 : i64
    %r3 = llvm.call @gif_decode(%ok, %okl, %out, %c23) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %einval, %c3) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }
}
