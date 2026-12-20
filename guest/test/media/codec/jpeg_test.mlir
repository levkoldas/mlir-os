// media/codec/jpeg: jpeg_info and jpeg_decode on JPEG files written by
// Pillow 13 (libjpeg-turbo) and ImageMagick: baseline and progressive,
// 4:4:4, 4:2:2, 4:2:0 and grayscale, odd sizes, restart intervals.  The
// expected value is FNV-1a 64 over the decoded words' bytes (B, G, R, 0xFF
// per pixel) of Pillow's own decode of the same file, so a match means the
// pixels equal libjpeg's exactly.  @jpeg_fixture_test is public: the view
// test (media/view_test.mlir) presents it.  test_jpeg_ycbcr_planes checks
// the planar path (jpeg_ycbcr_info, jpeg_decode_ycbcr into a planar scene
// image) against jpeg_decode through ycbcr_to_argb.  Each test returns 0
// or the number of the first failed check.
module {
  // tools/fixtures/test.jpg: 64x48 progressive 4:2:0 (the splash case's view fixture).
  llvm.mlir.global constant @jpeg_fixture_test("\FF\D8\FF\E0\00\10JFIF\00\01\01\00\00\01\00\01\00\00\FF\DB\00C\00\05\03\04\04\04\03\05\04\04\04\05\05\05\06\07\0C\08\07\07\07\07\0F\0B\0B\09\0C\11\0F\12\12\11\0F\11\11\13\16\1C\17\13\14\1A\15\11\11\18!\18\1A\1D\1D\1F\1F\1F\13\17\22$\22\1E$\1C\1E\1F\1E\FF\DB\00C\01\05\05\05\07\06\07\0E\08\08\0E\1E\14\11\14\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\1E\FF\C2\00\11\08\000\00@\03\01\22\00\02\11\01\03\11\01\FF\C4\00\1B\00\00\03\01\01\00\03\00\00\00\00\00\00\00\00\00\00\02\04\05\03\06\00\01\07\FF\C4\00\1A\01\00\02\03\01\01\00\00\00\00\00\00\00\00\00\00\00\03\05\02\06\07\00\01\FF\DA\00\0C\03\01\00\02\10\03\10\00\00\01\F9\D6\B5q0\91u\DD\9F<@h\BA\85\E4\E7]#0\82\E3\A6\C3\12\9F\A1\0D\13w\F0\84\B8\D7}7L\F5^t]\A3<RR\FD)\F9j\E4\EE\D5$\0FE\D7\0E\C1/\FF\C4\00\1D\10\00\03\01\00\02\03\01\00\00\00\00\00\00\00\00\00\00\01\02\03\04\13\10\11\12\05\FF\DA\00\08\01\01\00\01\05\02\E1\FE~\BBO#\8C\B1s\02\81G`\A0P(8\DB\F5g\BD-\09\CC\9C\85\97\A1G\D8\A0P(\14\11*W\89~\9C\C7h\A0P()z~&]Tg\F2\94v\0A;\05\03\C6iW\02\C9\E0\D9\87\1A2\14\13\02\81G`\A0P(&\05\02\83\FF\C4\00%\11\00\00\04\04\05\05\00\00\00\00\00\00\00\00\00\00\00\02\03\04\01\11\12!\05\06\1312\223AQq\FF\DA\00\08\01\03\01\01?\01A\C4\C3\12.\E3\B6Y\82\C1V\FC\E1`\83\89\84\1CL5\D3\D1.\97\19X\1E\9Az\B6\08\B8\81#m\82\0E)\F80\BC\C0\ED\A4)H\F6\F5\E0\1F\1Dr\EE\129\AC\10q1\FF\C4\00'\11\00\01\03\02\04\05\05\00\00\00\00\00\00\00\00\00\01\00\02\031\F0\04\11\14\B1\05\12\15s\D1!23\C1\F1\FF\DA\00\08\01\02\01\01?\01t\DAu>>,\17\A3\9C\8E$q\1A|\BB\F8\00^i\D3i\EE\89\D3i\EE\88\A0\E2\D3\98O\9B\A8ww\FA\00\0B\CD:n\A1\DD\DF\C0\02\F3SrG\EE\FCSb\DD\15S\A6\D3\DD\17\FF\C4\00(\10\00\02\00\04\04\04\07\00\00\00\00\00\00\00\00\00\01\02\00\03\11a\10\12 !\13\221\C10QRbq\81\A1\FF\DA\00\08\01\01\00\06?\02\136YU`Z\BE\91S\B7\C4!F\CE\93\172\92)n\D8\DBD\A4\E1\D4#9;\F5\0C\A0\11\F9\08\152\A4\B5\CA\A0\9A\DF\BE=b\DE\05D{tS\1C\AA*`\08\B4[\0A\11\1C\8C>\E3\99\80\8EQ\BF\9E\8Bk\FF\C4\00 \10\00\03\00\02\01\05\01\01\00\00\00\00\00\00\00\00\00\01\11!A1\10Qaq\A1\81\B1\FF\DA\00\08\01\01\00\01?!\CE\BE\C2\95p\F5\5C\C8l\9C\AFR\B6\AA\B9\96\D9\12g\AC\BFI\93&7\B6\A6\BDVa\B3\E4z\EB;\C2U\B5q\5C\B6\8F\01\1EX\9E\14_8Bz'\A2z'\A2E,\EF\ABHR&\B1\FD\13\D1=\13\D0\D7\B2\EA\AC\C38D\D3J\1D\B4_\A7\AC\BFI\E8\FC\D2}\8B2\97\E6\0E\BC7\8C\9C\F8\DB\96\E4\9E\88\E8\99\DBE\FAL\9E\89\E8\892g\FF\DA\00\0C\03\01\00\02\00\03\00\00\00\10\D7\8D\F5f\81\03H\F9I\FF\C4\00\22\11\00\02\02\01\03\04\03\00\00\00\00\00\00\00\00\00\01\11\00!1AQ\81aq\91\F0\A1\C1\D1\FF\DA\00\08\01\03\01\01?\10\02\A3\06\B2\00\D7O%\08\9D\E3\E09\0E\CC\AFr\BD\C1\1A\F4Qaf\B7\D7\AC\02 \94\B7\85\D6X\1E\FE\CC\AF~\BF`\BFq#\C0\1CoI\9C\CE-\80 {\AC\F2\E5{\9F\FF\C4\00$\11\00\02\00\03\08\03\01\00\00\00\00\00\00\00\00\00\01\11A\81\B1!1Qaq\91\A1\F0\00\D1\E1\C1\FF\DA\00\08\01\02\01\01?\10<_=\BE(E&a\11 \C9nT\02\C9~\BB\01Y\DF\13\B7\1E\DFX\B6\E5M{\EB\16\DC\A8\04\12\0F\82\06Dx\12(\A0\9D\BD\82\B3\BE'n\98'o`+;\E2v\C2\1B\97\D3\E2\97\A5\B9/o\8Ak\DFX\B6\E5O\FF\C4\00$\10\01\00\01\04\02\01\04\03\01\00\00\00\00\00\00\00\01\11\00!1Q\E1\F0\B1Aa\A1\C1\10q\91\81\FF\DA\00\08\01\01\00\01?\10r)O\C2ZN\84\02\19\89/\047$\1E8 \82\D9\16\99\BDh\F1Z\BCV\A7\F6]\E1#\E7Y\B5\B7\15\AB\C5j\F1Q\B51\B52]\B8\F6\DA\E5\7F7\8E\E0\82[`^\22\D4\C2\02~\A8\8C\90\E8&\80\B1\FB\11A0/S3>\12:g\B5\8A\EDb\BBX\AE\D6(Teu\B7\F2\1D.z8}\9A\22\AC\08\E6\0F\84\FB\D6mz+\BD\8A\EDb\9B\11\A9\F57\F9A\07\01\EB@\09B\0B\9B\11V\DER\EF\09\1F:o\AD\FD\97xH\F9\D3~\D6(\DC\AC\C0\C2\BD\AA5|\B2\05\0FK\93?\15\07\82\D9+\9F\D3\14j\99B\E5\131\A3\FC\8C\15\DE\C5Y\F4V\BF\15\CEK\BC$|\E9\BE\BC\FDW{\15o\D1V6\E2\B5x\AD~+\FF\D9") : !llvm.array<1449 x i8>
  // 24x16 baseline 4:2:2, restart interval 1.
  llvm.mlir.global internal constant @j_b422r("\FF\D8\FF\E0\00\10JFIF\00\01\01\00\00\01\00\01\00\00\FF\DB\00C\00\03\02\02\03\02\02\03\03\03\03\04\03\03\04\05\08\05\05\04\04\05\0A\07\07\06\08\0C\0A\0C\0C\0B\0A\0B\0B\0D\0E\12\10\0D\0E\11\0E\0B\0B\10\16\10\11\13\14\15\15\15\0C\0F\17\18\16\14\18\12\14\15\14\FF\DB\00C\01\03\04\04\05\04\05\09\05\05\09\14\0D\0B\0D\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\FF\C0\00\11\08\00\10\00\18\03\01!\00\02\11\01\03\11\01\FF\C4\00\17\00\00\03\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\06\08\05\FF\C4\00&\10\00\02\01\03\03\04\02\03\01\00\00\00\00\00\00\00\01\02\03\04\05!\00\06\11\07\12\13A\08\22\1512a\FF\C4\00\16\01\01\01\01\00\00\00\00\00\00\00\00\00\00\00\00\00\05\07\08\FF\C4\00*\11\00\01\02\04\04\06\01\05\00\00\00\00\00\00\00\00\01\02\11\03\04\05!\00\121A\06\07\22Qaq\132\81\91\A1\D1\FF\DD\00\04\00\01\FF\DA\00\0C\03\01\00\02\11\03\11\00?\00\98:[\F1R\EB\BA)\E9.L\B0\D0Xd\9Ex%\B8I,e\93\C1\08\A8\9F\B6\12\E1\DC\ACD6\07\07\909\19!\F6\E9\D1\0B^\D3\92\81\E9.\0Fq\A0\AE\A6\15T\B3\C9L!r\BD\EE\8C\19\03\B0R\1A6\5C1\18\E7\9C\E8S]\5C\93\9037\9D\BF}\C5\B7\D7\15>Z\CB\CC\D6P\22\85\E4N\80\EA\EAl\C03\D80%\F6\B5\8E\DF\FF\D0T\DA=4\A7\AD\A6I\A9\94J\84\F0x\19R=\1F\F7F\93\1CR\10\94\FCk`C\FE\7F\9Acp\C9UW/\0C\C1\8F\F5$\B6?\FF\D1y\D9[a\EC\D6\ABe\BF\F1\E2h)\A7\AE\92_\BFo\96:\A8\22\82X\C6>\A7\B23\F6\CF\F5\FA\C6s\AF\DD\12\BC\EE;\85\BE\1A\0F\05\15\9A\8A\04\A4\A7I\E5igX\FB\9D\DD\98\84P\CC^Glv\8C\81\8DD+\5CI/+\D1\15$\D9\9C\1FVo{\BE\DA\1C\05\C9\CEi\CA\D1P\B83\D0\CA\90YI\CA\CF\9C'-\DC\8E\92\1D\CD\C8-c\8F\FF\D2\AA\FAi\F1\FE\1D\9Fg\8A\8A0\F52\13\E4\9Aw\1C\17r\00'\8FC\00\01\E8\0Fg\93\A3@\C2\AD\22\9F\092\C86H\C5\16\1F\16.\A6\A8\93\8A\B6u\12\DD\BC}\B1\FF\D9") : !llvm.array<672 x i8>
  // 21x11 baseline 4:4:4.
  llvm.mlir.global internal constant @j_b444("\FF\D8\FF\E0\00\10JFIF\00\01\01\00\00\01\00\01\00\00\FF\DB\00C\00\03\02\02\03\02\02\03\03\03\03\04\03\03\04\05\08\05\05\04\04\05\0A\07\07\06\08\0C\0A\0C\0C\0B\0A\0B\0B\0D\0E\12\10\0D\0E\11\0E\0B\0B\10\16\10\11\13\14\15\15\15\0C\0F\17\18\16\14\18\12\14\15\14\FF\DB\00C\01\03\04\04\05\04\05\09\05\05\09\14\0D\0B\0D\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\14\FF\C0\00\11\08\00\0B\00\15\03\01\11\00\02\11\01\03\11\01\FF\C4\00\1F\00\00\01\05\01\01\01\01\01\01\00\00\00\00\00\00\00\00\01\02\03\04\05\06\07\08\09\0A\0B\FF\C4\00\B5\10\00\02\01\03\03\02\04\03\05\05\04\04\00\00\01}\01\02\03\00\04\11\05\12!1A\06\13Qa\07\22q\142\81\91\A1\08#B\B1\C1\15R\D1\F0$3br\82\09\0A\16\17\18\19\1A%&'()*456789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz\83\84\85\86\87\88\89\8A\92\93\94\95\96\97\98\99\9A\A2\A3\A4\A5\A6\A7\A8\A9\AA\B2\B3\B4\B5\B6\B7\B8\B9\BA\C2\C3\C4\C5\C6\C7\C8\C9\CA\D2\D3\D4\D5\D6\D7\D8\D9\DA\E1\E2\E3\E4\E5\E6\E7\E8\E9\EA\F1\F2\F3\F4\F5\F6\F7\F8\F9\FA\FF\C4\00\1F\01\00\03\01\01\01\01\01\01\01\01\01\00\00\00\00\00\00\01\02\03\04\05\06\07\08\09\0A\0B\FF\C4\00\B5\11\00\02\01\02\04\04\03\04\07\05\04\04\00\01\02w\00\01\02\03\11\04\05!1\06\12AQ\07aq\13\222\81\08\14B\91\A1\B1\C1\09#3R\F0\15br\D1\0A\16$4\E1%\F1\17\18\19\1A&'()*56789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz\82\83\84\85\86\87\88\89\8A\92\93\94\95\96\97\98\99\9A\A2\A3\A4\A5\A6\A7\A8\A9\AA\B2\B3\B4\B5\B6\B7\B8\B9\BA\C2\C3\C4\C5\C6\C7\C8\C9\CA\D2\D3\D4\D5\D6\D7\D8\D9\DA\E2\E3\E4\E5\E6\E7\E8\E9\EA\F2\F3\F4\F5\F6\F7\F8\F9\FA\FF\DA\00\0C\03\01\00\02\11\03\11\00?\00\F0\BF\85\FF\00\B1\CC\FA\CD\BC\1A\9D\ECic\A0o\B8Iow\C6]<\88D\D3m\8C\B6\E6\DB\19\0D\C0\C1\E9\91\C9\1F\1D\FD\AD_\FE]\C9Y\DFW\D3\95]\E9{\BD5\F2\FC\BA<9\CC\E8\E7\B8\A5K\13U\C6-5\14\9AN\A4\EF\14\A0\9B\BD\BE.f\F9e\EE\A7\A7U\D8\EB_\084/\0E]i?\D905\F5\9E\A9l\B7VRyE%\91L\8F\11V\8Fs\E1\84\91\BA\E0\13\9C\02\0F5\C9\FE\B0\E6\18I)\BA\BC\D1j\FA\A4\B4\BE\BBl\F4kv\BF\03\FB[\0B\97\E0\9D\0A\ADG\D8N\8BjO\9D\CA*\D1R\BD\E5k\C7\96JOH\BE\97G\B0\E9_\B3\B7\95m\FF\00\1E\9B\B3\DBoJ\FB\8A\DCK\F5I[\E2\BFM\AD\F9\DE\E7\CF\E5\BCc\CDG\E2=\FB\E1\AE\91f\BA&\87\18\B7@\86\F3RB\BE\CFk\02\B8\FCG\15\F9\1E\06\AC\DD(k\F6\A6\BF\F2H\7F\9B?\C8\BE\15\C4U\96\13\08\9C\B7\9Dt\FD=\95?\F36t\FF\00\07\E8\96cE0iV\90\984\E4\8A6\8E \A5Q\A4y\19A\1D\8B\B36=M~\17\9B\E3\B1N\9D\08:\8D\A5N\0FV\DE\AD\C9\B7\AF]Y\FD\0DG\883|tiC\17\8B\A9QI)5)\CAW\95\AD\CC\EE\DD\E5m/\BD\B4\D8\F6\FD\13@\D3\CD\B9\1Fd\8F\8Cv\AF\E9\1A5\EA9\CE<\DA+\1Fg\97\E2\EB\FB\15\EF3\FF\D9") : !llvm.array<1014 x i8>
  // 17x13 progressive grayscale.
  llvm.mlir.global internal constant @j_gp("\FF\D8\FF\E0\00\10JFIF\00\01\01\00\00\01\00\01\00\00\FF\DB\00C\00\03\02\02\03\02\02\03\03\03\03\04\03\03\04\05\08\05\05\04\04\05\0A\07\07\06\08\0C\0A\0C\0C\0B\0A\0B\0B\0D\0E\12\10\0D\0E\11\0E\0B\0B\10\16\10\11\13\14\15\15\15\0C\0F\17\18\16\14\18\12\14\15\14\FF\C2\00\0B\08\00\0D\00\11\01\01\11\00\FF\C4\00\14\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\06\FF\DA\00\08\01\01\00\00\00\01\00\A1\02\E4\0C\FF\00\FF\C4\00\1B\10\00\01\05\01\01\00\00\00\00\00\00\00\00\00\00\00\03\00\01\02\04\05\15\06\FF\DA\00\08\01\01\00\01\05\02\C8\F2R<a\86!\97\82\A9W\1CC[<\0C\DC\D1/\FF\C4\00\22\10\00\02\02\01\02\07\01\00\00\00\00\00\00\00\00\00\01\02\03\11\00\12!\102Aaq\A2\B1\C1\FF\DA\00\08\01\01\00\06?\02Y^\A3\82\D8\17\B1{\0B;x\C8\C4D\C8\8E\9A\D4\91F\AE\BE\8C\E5\C8\E3+j\0B\FB\00\0EF\A8\BAUF\91\D7\BF\E9\E1\FF\C4\00\1C\10\00\02\02\03\01\01\00\00\00\00\00\00\00\00\00\00\01\11\00!Aa\81\F01\FF\DA\00\08\01\01\00\01?!\E6\81\00\F6eZf\00\7F\810\CA\B0}\9E\14g\DB\1BL\05j\81\BD\CAQ\FAK\00\CD\8El\9D\9E\14\FF\DA\00\08\01\01\00\00\00\10\FB\FF\C4\00\1B\10\01\01\01\00\02\03\00\00\00\00\00\00\00\00\00\00\01\11!\00\10Aa\A1\FF\DA\00\08\01\01\00\01?\102\12\82\09\DB\D0\18#B\9A\86\1CE\18\0C`\8C$e\BB\D0,\A4w\0Fy\AAh~60W|\BA\BB^0+\9E\AE?\FF\D9") : !llvm.array<455 x i8>
  // 37x23 progressive 4:2:0, restart interval 2.
  llvm.mlir.global internal constant @j_o420r("\FF\D8\FF\E0\00\10JFIF\00\01\01\00\00\01\00\01\00\00\FF\DB\00C\00\06\04\05\06\05\04\06\06\05\06\07\07\06\08\0A\10\0A\0A\09\09\0A\14\0E\0F\0C\10\17\14\18\18\17\14\16\16\1A\1D%\1F\1A\1B#\1C\16\16 , #&')*)\19\1F-0-(0%()(\FF\DB\00C\01\07\07\07\0A\08\0A\13\0A\0A\13(\1A\16\1A((((((((((((((((((((((((((((((((((((((((((((((((((\FF\C2\00\11\08\00\17\00%\03\01\22\00\02\11\01\03\11\01\FF\C4\00\19\00\00\03\01\01\01\00\00\00\00\00\00\00\00\00\00\00\00\04\05\01\02\06\FF\C4\00\18\01\01\00\03\01\00\00\00\00\00\00\00\00\00\00\00\00\03\04\05\06\07\FF\DD\00\04\00\02\FF\DA\00\0C\03\01\00\02\10\03\10\00\00\01\F1\CE[\C1ioee\D2\FF\00\FF\D0T\BAD\D6r\E8?$\FF\D1\B1\5C2Q\DC\01l\7F\FF\C4\00\1C\10\00\02\03\00\03\01\00\00\00\00\00\00\00\00\00\00\01\03\00\02\04\10\12\13\11\FF\DA\00\08\01\01\00\01\05\02\CD\82\EC\16\C9\D0\FF\00\FF\D0\09\F9*\A9\FF\D1\09\EF\12|\EB\FF\D2i\E3\FF\D3\C8\B2j\13?\FF\D4\AA\A7\80\B0\FF\D5\A65\83UO\FF\D6\0A\9F\FF\C4\00\1D\11\00\02\02\03\00\03\00\00\00\00\00\00\00\00\00\00\01\03\00\02\04\11\12\05!1\FF\DA\00\08\01\03\01\01?\01\F1\04e3\9D\C7.\A8\AFU3\FF\D0\19^\BE\CCG\5C\10A\9F\FF\D1^KY\A3{n\06[S\FF\C4\00\1D\11\00\02\02\01\05\00\00\00\00\00\00\00\00\00\00\00\01\02\00!\03\04\05\11\152\FF\DA\00\08\01\02\01\01?\01mA\C7\E6`\DC\9CSO\FF\D0\EDy\B7\17\01\A3?\FF\D1\5C\ACI\85\8C\FF\C4\00 \10\00\02\02\03\00\01\05\00\00\00\00\00\00\00\00\00\01\02\00\11\10\12!\03\2212q\A1\FF\DA\00\08\01\01\00\06?\02\0D\C1\E3\EF\AB\E8Y\8B\A9\D9\18X$T\FF\D0\C7\FF\D1\E7\22.\B7E\BFEO\FF\D2P\06\AA\A2\80\C7\FF\D3$\FBc\FF\D4\94\C2\E7\FF\D5\F8\E3\FF\D6\9F\FF\C4\00\1F\10\01\00\03\00\01\04\03\00\00\00\00\00\00\00\00\00\01\00\11!1AQaq\10\91\A1\FF\DA\00\08\01\01\00\01?!\DD\A9\0AL\E8\1C\B9/-\D0\F0\B4\D3\D8\CF\FF\D0\F1\A7n\7F\FF\D1A\A4\1D\A3b\0Ew\90\91\F4~\CF\FF\D2\06\DE\C76\D5\AF>\D7\E3\FF\D36\B4\E4\CF\89\FF\D42^\00O\FF\D5\00\D1|\B7+\9F\FF\D6\CE\7F\FF\DA\00\0C\03\01\00\02\00\03\00\00\00\10\ED\9F\FF\D0\F7\CF\FF\D1|/\FF\C4\00\1A\11\01\01\01\00\03\01\00\00\00\00\00\00\00\00\00\00\01\11\00!QqA\FF\DA\00\08\01\03\01\01?\10\BE\C8\15\ED\F3q\A9!\1F\BB\FF\D0(\98\F9\87\B3\7F\FF\D1A\0FM\D29\DF\FF\C4\00\1D\11\01\00\02\02\02\03\00\00\00\00\00\00\00\00\00\00\01\00\11!1\A1\C1AQq\FF\DA\00\08\01\02\01\01?\10&\96^#\A8Y\EFU?\FF\D0K\CA\F2n\B8\08\F4\FC\EE\7F\FF\D1\BA]WpMO\FF\C4\00\1E\10\01\00\02\02\03\01\01\01\00\00\00\00\00\00\00\00\01\00\11!1AaqQ\81\91\FF\DA\00\08\01\01\00\01?\10e\8By:U\C4\18\E0\AE\FE\18p.\8C\89cH\0A\17W?\FF\D0>k\C8t G\92\7F\FF\D1\B8h\E5\EE\FE\F6B9\B6\F4\E3\FB\19s\9E\98\CF\FF\D2\A5\D3l0-\0BTh\DC\F2\7F\FF\D3\D5\82\5C\DDm\F3G\E3(\E4\9F\FF\D4P\D4/V\D5<vw\9D\CF\FF\D5\A8\91\C2\0F\E2\D4\1A`\9F\FF\D6\13\83?\FF\D9") : !llvm.array<1026 x i8>
  // 8x8 baseline, three components sampled 4x4 in one interleaved scan:
  // 48 blocks per MCU, over B.2.3's limit of 10.
  llvm.mlir.global internal constant @j_mcu48("\FF\D8\FF\DB\00\43\00\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\FF\C0\00\11\08\00\08\00\08\03\01\44\00\02\44\00\03\44\00\FF\C4\00\14\00\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\FF\C4\00\14\10\01\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\FF\DA\00\0C\03\01\00\02\00\03\00\00\3F\00\00\00\00\00\00\00\00\00\00\00\00\00\FF\D9")
  llvm.mlir.global internal constant @j_trunc("\FF\D8\FF\C0\00\11\08")
  llvm.mlir.global internal constant @j_notjpeg("GIF89a\00")
  llvm.func @jpeg_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @jpeg_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @jpeg_ycbcr_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @jpeg_decode_ycbcr(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scene_ycbcr_new(i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @ycbcr_to_argb(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  func.func private @info_at(%info: !llvm.ptr, %k: i64) -> i64 {
    %p = llvm.getelementptr %info[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Checks jpeg_info's size, component count and progressive flag, then the
  // decoded pixels' hash; check codes base + 1 .. base + 6.
  func.func private @check(%acc: i64, %buf: !llvm.ptr, %len: i64, %w: i64, %h: i64, %nc: i64, %prog: i64,
                           %want: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %info = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %ri = llvm.call @jpeg_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect_eq(%acc, %ri, %c0, %k1) : (i64, i64, i64, i64) -> i64
    %iw = func.call @info_at(%info, %c0) : (!llvm.ptr, i64) -> i64
    %ih = func.call @info_at(%info, %c1) : (!llvm.ptr, i64) -> i64
    %inc = func.call @info_at(%info, %c2) : (!llvm.ptr, i64) -> i64
    %ipg = func.call @info_at(%info, %c3) : (!llvm.ptr, i64) -> i64
    %k2 = arith.addi %base, %c2 : i64
    %a2 = func.call @t_expect_eq(%a1, %iw, %w, %k2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %ih, %h, %k2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.addi %base, %c3 : i64
    %a4 = func.call @t_expect_eq(%a3, %inc, %nc, %k3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %ipg, %prog, %k3) : (i64, i64, i64, i64) -> i64
    %n = arith.muli %w, %h : i64
    %bytes = arith.muli %n, %c4 : i64
    %out = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %rd = llvm.call @jpeg_decode(%buf, %len, %out, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k4 = arith.addi %base, %c4 : i64
    %a6 = func.call @t_expect_eq(%a5, %rd, %n, %k4) : (i64, i64, i64, i64) -> i64
    %hv = llvm.call @fnv1a64(%out, %bytes) : (!llvm.ptr, i64) -> i64
    %k5 = arith.addi %base, %c5 : i64
    %a7 = func.call @t_expect_eq(%a6, %hv, %want, %k5) : (i64, i64, i64, i64) -> i64
    // One pixel too little room is refused.
    %n1 = arith.subi %n, %c1 : i64
    %rs = llvm.call @jpeg_decode(%buf, %len, %out, %n1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %einval = arith.constant -22 : i64
    %k6 = arith.addi %base, %c6 : i64
    %a8 = func.call @t_expect_eq(%a7, %rs, %einval, %k6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %a8 : i64
  }

  // tools/fixtures/test.jpg: 64x48 progressive 4:2:0 (the splash case's view fixture).
  func.func @test_jpeg_fixture() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @jpeg_fixture_test : !llvm.ptr
    %len = arith.constant 1449 : i64
    %w = arith.constant 64 : i64
    %h = arith.constant 48 : i64
    %nc = arith.constant 3 : i64
    %prog = arith.constant 1 : i64
    %want = arith.constant -371324170780196574 : i64
    %r = func.call @check(%c0, %buf, %len, %w, %h, %nc, %prog, %want, %c0)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // 24x16 baseline 4:2:2, restart interval 1.
  func.func @test_jpeg_b422r() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @j_b422r : !llvm.ptr
    %len = arith.constant 672 : i64
    %w = arith.constant 24 : i64
    %h = arith.constant 16 : i64
    %nc = arith.constant 3 : i64
    %prog = arith.constant 0 : i64
    %want = arith.constant -6660563678368975606 : i64
    %r = func.call @check(%c0, %buf, %len, %w, %h, %nc, %prog, %want, %c0)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // 21x11 baseline 4:4:4.
  func.func @test_jpeg_b444() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @j_b444 : !llvm.ptr
    %len = arith.constant 1014 : i64
    %w = arith.constant 21 : i64
    %h = arith.constant 11 : i64
    %nc = arith.constant 3 : i64
    %prog = arith.constant 0 : i64
    %want = arith.constant -790077204744825821 : i64
    %r = func.call @check(%c0, %buf, %len, %w, %h, %nc, %prog, %want, %c0)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // 17x13 progressive grayscale.
  func.func @test_jpeg_gp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @j_gp : !llvm.ptr
    %len = arith.constant 455 : i64
    %w = arith.constant 17 : i64
    %h = arith.constant 13 : i64
    %nc = arith.constant 1 : i64
    %prog = arith.constant 1 : i64
    %want = arith.constant 1125863408140547890 : i64
    %r = func.call @check(%c0, %buf, %len, %w, %h, %nc, %prog, %want, %c0)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // 37x23 progressive 4:2:0, restart interval 2.
  func.func @test_jpeg_o420r() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @j_o420r : !llvm.ptr
    %len = arith.constant 1026 : i64
    %w = arith.constant 37 : i64
    %h = arith.constant 23 : i64
    %nc = arith.constant 3 : i64
    %prog = arith.constant 1 : i64
    %want = arith.constant -3289538210469458068 : i64
    %r = func.call @check(%c0, %buf, %len, %w, %h, %nc, %prog, %want, %c0)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // A frame header cut short, a non-JPEG buffer and an oversized MCU are
  // rejected.
  func.func @test_jpeg_malformed() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %info = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    %t = llvm.mlir.addressof @j_trunc : !llvm.ptr
    %r1 = llvm.call @jpeg_info(%t, %c7, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %g = llvm.mlir.addressof @j_notjpeg : !llvm.ptr
    %r2 = llvm.call @jpeg_info(%g, %c7, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %einval, %c2) : (i64, i64, i64, i64) -> i64
    // An MCU of more than 10 blocks is refused (the decoders' per-MCU block
    // lists hold 16).
    %m = llvm.mlir.addressof @j_mcu48 : !llvm.ptr
    %lm = arith.constant 162 : i64
    %c64 = arith.constant 64 : i64
    %c3 = arith.constant 3 : i64
    %c256 = arith.constant 256 : i64
    %px = llvm.call @alloc(%c256) : (i64) -> !llvm.ptr
    %r3 = llvm.call @jpeg_decode(%m, %lm, %px, %c64) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    %a3 = func.call @t_expect_eq(%a2, %r3, %einval, %c3) : (i64, i64, i64, i64) -> i64
    return %a3 : i64
  }

  // The planar path of a Y'CbCr frame: jpeg_ycbcr_info gives w x h and
  // sampling sx x sy; its planes decoded into a planar scene image and
  // converted by ycbcr_to_argb equal jpeg_decode's words exactly; a frame
  // descriptor of another size is refused.  Check codes base + 1 .. 8.
  func.func private @planes_match(%acc: i64, %buf: !llvm.ptr, %len: i64, %w: i64, %h: i64,
                                  %sx: i64, %sy: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %yi = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ri = llvm.call @jpeg_ycbcr_info(%buf, %len, %yi) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect_eq(%acc, %ri, %c0, %k1) : (i64, i64, i64, i64) -> i64
    %iw = func.call @info_at(%yi, %c0) : (!llvm.ptr, i64) -> i64
    %ih = func.call @info_at(%yi, %c1) : (!llvm.ptr, i64) -> i64
    %isx = func.call @info_at(%yi, %c2) : (!llvm.ptr, i64) -> i64
    %isy = func.call @info_at(%yi, %c3) : (!llvm.ptr, i64) -> i64
    %k2 = arith.addi %base, %c2 : i64
    %a2 = func.call @t_expect_eq(%a1, %iw, %w, %k2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %ih, %h, %k2) : (i64, i64, i64, i64) -> i64
    %k3 = arith.addi %base, %c3 : i64
    %a4 = func.call @t_expect_eq(%a3, %isx, %sx, %k3) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %isy, %sy, %k3) : (i64, i64, i64, i64) -> i64
    %fsz = layout.size @ycbcr
    %frame = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %full = layout.constant @YCBCR_FULL
    %img = llvm.call @scene_ycbcr_new(%w, %h, %sx, %sy, %full, %frame) : (i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %has = llvm.icmp "ne" %img, %null : !llvm.ptr
    %k4 = arith.addi %base, %c4 : i64
    %a6 = func.call @t_expect(%a5, %has, %k4) : (i64, i1, i64) -> i64
    cf.cond_br %has, ^decode, ^ret(%a6 : i64)
  ^decode:
    %rd = llvm.call @jpeg_decode_ycbcr(%buf, %len, %frame, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k5 = arith.addi %base, %c5 : i64
    %a7 = func.call @t_expect_eq(%a6, %rd, %c0, %k5) : (i64, i64, i64, i64) -> i64
    %n = arith.muli %w, %h : i64
    %bytes = arith.muli %n, %c4 : i64
    %want = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %got = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %rw = llvm.call @jpeg_decode(%buf, %len, %want, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rc = llvm.call @ycbcr_to_argb(%frame, %got) : (!llvm.ptr, !llvm.ptr) -> i64
    %k6 = arith.addi %base, %c6 : i64
    %a8 = func.call @t_expect_eq(%a7, %rw, %n, %k6) : (i64, i64, i64, i64) -> i64
    %a9 = func.call @t_expect_eq(%a8, %rc, %c0, %k6) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%got, %want, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %k7 = arith.addi %base, %c7 : i64
    %a10 = func.call @t_expect(%a9, %same, %k7) : (i64, i1, i64) -> i64
    // A frame descriptor one column wider does not match the stream.
    %w1 = arith.addi %w, %c1 : i64
    layout.store %w1, %frame, @ycbcr::@w : i64, !llvm.ptr
    %rm = llvm.call @jpeg_decode_ycbcr(%buf, %len, %frame, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %k8 = arith.addi %base, %c8 : i64
    %a11 = func.call @t_expect_eq(%a10, %rm, %einval, %k8) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%want) : (!llvm.ptr) -> ()
    llvm.call @free(%got) : (!llvm.ptr) -> ()
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    cf.br ^ret(%a11 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Planar decode of 4:2:0 (progressive 64x48; progressive with restart
  // intervals at the odd size 37x23), 4:2:2 (baseline with restart
  // intervals: the fused band path) and 4:4:4 equals jpeg_decode through
  // ycbcr_to_argb; grayscale has no planar form (-ENOTSUP).
  func.func @test_jpeg_ycbcr_planes() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c41 = arith.constant 41 : i64
    %fx = llvm.mlir.addressof @jpeg_fixture_test : !llvm.ptr
    %lfx = arith.constant 1449 : i64
    %w64 = arith.constant 64 : i64
    %h48 = arith.constant 48 : i64
    %a1 = func.call @planes_match(%c0, %fx, %lfx, %w64, %h48, %c2, %c2, %c0)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %o = llvm.mlir.addressof @j_o420r : !llvm.ptr
    %lo = arith.constant 1026 : i64
    %w37 = arith.constant 37 : i64
    %h23 = arith.constant 23 : i64
    %a2 = func.call @planes_match(%a1, %o, %lo, %w37, %h23, %c2, %c2, %c10)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %b2 = llvm.mlir.addressof @j_b422r : !llvm.ptr
    %lb2 = arith.constant 672 : i64
    %w24 = arith.constant 24 : i64
    %h16 = arith.constant 16 : i64
    %a3 = func.call @planes_match(%a2, %b2, %lb2, %w24, %h16, %c2, %c1, %c20)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %b4 = llvm.mlir.addressof @j_b444 : !llvm.ptr
    %lb4 = arith.constant 1014 : i64
    %w21 = arith.constant 21 : i64
    %h11 = arith.constant 11 : i64
    %a4 = func.call @planes_match(%a3, %b4, %lb4, %w21, %h11, %c1, %c1, %c30)
        : (i64, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
    %g = llvm.mlir.addressof @j_gp : !llvm.ptr
    %lg = arith.constant 455 : i64
    %yi = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %rg = llvm.call @jpeg_ycbcr_info(%g, %lg, %yi) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %enotsup = arith.constant -95 : i64
    %a5 = func.call @t_expect_eq(%a4, %rg, %enotsup, %c41) : (i64, i64, i64, i64) -> i64
    return %a5 : i64
  }
}
