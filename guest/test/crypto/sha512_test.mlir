// Known-answer tests for crypto/sha512: NIST CAVP SHA byte-oriented
// vectors (shabytetestvectors.zip, csrc.nist.gov) and the FIPS 180-2
// million-"a" examples.  Each test returns the 1-based index of the first
// failing check, 0 when all pass.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @sha512_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha512_init(!llvm.ptr)
  func.func private @sha512_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha512_final(!llvm.ptr, !llvm.ptr)
  func.func private @sha384_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @sha384_init(!llvm.ptr)
  func.func private @sha384_final(!llvm.ptr, !llvm.ptr)
  llvm.mlir.global internal constant @sha512_msg0("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_md0("\CF\83\E1\35\7E\EF\B8\BD\F1\54\28\50\D6\6D\80\07\D6\20\E4\05\0B\57\15\DC\83\F4\A9\21\D3\6C\E9\CE\47\D0\D1\3C\5D\85\F2\B0\FF\83\18\D2\87\7E\EC\2F\63\B9\31\BD\47\41\7A\81\A5\38\32\7A\F9\27\DA\3E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_msg1("\0A\55\DB") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_md1("\79\52\58\5E\53\30\CB\24\7D\72\BA\E6\96\FC\8A\6B\0F\7D\08\04\57\7E\34\7D\99\BC\1B\11\E5\2F\38\49\85\A4\28\44\93\82\30\6A\89\26\1A\E1\43\C2\F3\FB\61\38\04\AB\20\B4\2D\C0\97\E5\BF\4A\96\EF\91\9B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_msg2("\32\45\33\E6\85\F1\85\2E\35\8E\EA\8E\A8\B8\1C\28\8B\3F\3B\EB\1F\2B\C2\B8\D3\FD\BA\C3\18\38\2E\3D\71\20\DE\30\C9\C2\37\AA\0A\34\83\1D\EB\1E\5E\06\0A\79\69\CD\3A\97\42\EC\1E\64\B3\54\F7\EB\29\0C\BA\1C\68\1C\66\CC\7E\A9\94\FD\F5\61\4F\60\4D\1A\27\18\AA\B5\81\C1\C9\49\31\B1\38\7E\4B\7D\C7\36\35\BF\3A\73\01\17\40\75\FA\70\A9\22\7D\85\D3") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_md2("\3B\26\C5\17\07\29\D0\81\41\53\BE\CB\95\F1\B6\5C\D4\2F\9A\6D\06\49\D9\14\E4\F6\9D\93\8B\5E\9D\C0\41\CD\0F\5C\8D\A0\B4\84\D7\C7\BC\7B\1B\DE\FB\08\FE\8B\1B\FE\DC\81\10\93\45\BC\9E\9A\39\9F\EE\DF") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_msg3("\51\89\85\97\7E\E2\1D\2B\F6\22\A2\05\67\12\4F\CB\F1\1C\72\DF\80\53\65\83\5A\B3\C0\41\F4\A9\CD\8A\0A\D6\3C\9D\EE\10\18\AA\21\A9\FA\37\20\F4\7D\C4\80\06\F1\AA\3D\BA\54\49\50\F8\7E\62\7F\36\9B\C2\79\3E\DE\21\22\32\74\49\2C\CE\B7\7B\E7\EE\A5\0E\5A\50\90\59\92\9A\16\D3\3A\9F\54\79\6C\DE\57\70\C7\4B\D3\EC\C2\53\18\50\3F\1A\41\97\64\07\AF\F2") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_md3("\C0\09\26\A3\74\CD\E5\5B\8F\BD\77\F5\0D\A1\36\3D\A1\97\44\D3\F4\64\E0\7C\E3\17\94\C5\A6\1B\6F\9C\85\68\9F\A1\CF\E1\36\55\35\27\FD\87\6B\E9\16\73\C2\CA\C2\DD\15\7B\2D\EF\EA\36\08\51\B6\D9\2C\F4") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_msg4("\C1\3E\6C\A3\AB\B8\93\AA\5F\82\C4\A8\EF\75\44\60\62\8A\F6\B7\5A\F0\21\68\F4\5B\72\F8\F0\9E\45\ED\12\7C\20\3B\C7\BB\80\FF\0C\7B\D9\6F\8C\C6\D8\11\08\68\EB\2C\FC\01\03\7D\80\58\99\2A\6C\F2\EF\FC\BF\E4\98\C8\42\E5\3A\2E\68\A7\93\86\79\68\BA\18\EF\C4\A7\8B\21\CD\F6\A1\1E\5D\E8\21\DC\AB\AB\14\92\1D\DB\33\62\5D\48\A1\3B\AF\FA\D6\FE\82\72\DB\DF\44\33\BD\0F\7B\81\3C\98\12\69\C3\88\F0\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_md4("\6E\56\F7\7F\68\83\D0\BD\4F\AC\E8\B8\D5\57\F1\44\66\19\89\F6\6D\51\B1\FE\4B\8F\C7\12\4D\66\D9\D2\02\18\61\6F\EA\1B\CF\86\C0\8D\63\BF\8F\2F\21\84\5A\3E\51\90\83\B9\37\E7\0A\A7\C3\58\31\0B\5A\7C") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_msg5("\FD\22\03\E4\67\57\4E\83\4A\B0\7C\90\97\AE\16\45\32\F2\4B\E1\EB\5D\88\F1\AF\77\48\CE\FF\0D\2C\67\A2\1F\4E\40\97\F9\D3\BB\4E\9F\BF\97\18\6E\0D\B6\DB\01\00\23\0A\52\B4\53\D4\21\F8\AB\9C\9A\60\43\AA\32\95\EA\20\D2\F0\6A\2F\37\47\0D\8A\99\07\5F\1B\8A\83\36\F6\22\8C\F0\8B\59\42\FC\1F\B4\29\9C\7D\24\80\E8\E8\2B\CE\17\55\40\BD\FA\D7\75\2B\C9\5B\57\7F\22\95\15\39\4F\3A\E5\CE\C8\70\A4\B2\F8") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_md5("\A2\1B\10\77\D5\2B\27\AC\54\5A\F6\3B\32\74\6C\6E\3C\51\CB\0C\B9\F2\81\EB\9F\35\80\A6\D4\99\6D\5C\99\17\D2\A6\E4\84\62\7A\9D\5A\06\FA\1B\25\32\7A\9D\71\0E\02\73\87\FC\3E\07\D7\C4\D1\4C\60\86\CC") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_msg6("\4F\05\60\09\50\66\4D\51\90\A2\EB\C2\9C\9E\DB\89\C2\00\79\A4\D3\E6\BC\3B\27\D7\5E\34\E2\FA\3D\02\76\85\02\BD\69\79\00\78\59\8D\5F\CF\3D\67\79\BF\ED\12\84\BB\E5\AD\72\FB\45\60\15\18\1D\95\87\D6\E8\64\C9\40\56\4E\AA\FB\4F\2F\EA\D4\34\6E\A0\9B\68\77\D9\34\0F\6B\82\EB\15\15\88\08\72\21\3D\A3\AD\88\FE\BA\9F\4F\13\81\7A\71\D6\F9\0A\1A\17\C4\3A\15\C0\38\D9\88\B5\B2\9E\DF\FE\2D\6A\06\28\13\CE\DB\E8\52\CD\E3\02\B3\E3\3B\69\68\46\D2\A8\E3\6B\D6\80\EF\CC\6C\D3\F9\E9\A4\C1\AE\8C\AC\10\CC\52\44\D1\31\67\71\40\39\91\76\ED\46\70\00\19\A0\04\A1\63\80\6F\7F\A4\67\FC\4E\17\B4\61\7B\BD\76\41\AA\FF\7F\F5\63\96\BA\8C\08\A8\BE\10\0B\33\A2\0B\5D\AF\13\4A\2A\EF\A5\E1\C3\49\67\70\DC\F6\BA\A4\F7\BB") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_md6("\A9\DB\49\0C\70\8C\C7\25\48\D7\86\35\AA\7D\A7\9B\B2\53\F9\45\D7\10\E5\CB\67\7A\47\4E\FC\7C\65\A2\AA\B4\5B\C7\CA\11\13\C8\CE\0F\3C\32\E1\39\9D\E9\C4\59\53\5E\88\16\52\1A\B7\14\B2\A6\CD\20\05\25") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_msg7("\AF\DC\CC\84\F2\57\CB\76\8B\7A\D7\35\ED\BD\19\90\B6\11\4B\AD\87\69\28\AB\12\79\20\85\74\BD\51\3A\C6\BE\B3\2B\EE\91\92\C4\BB\A0\42\5E\32\AD\0E\64\22\13\71\B5\FF\4F\89\4A\EC\C0\C8\19\1A\AB\ED\39\51\82\32\46\CC\66\C7\07\4A\EA\80\4E\62\1A\CB\20\17\BC\E4\16\AC\D5\4C\03\BA\6F\77\D7\7F\9A\C4\C4\79\B1\B3\9F\33\DE\53\88\60\E0\F9\CD\26\0C\37\0C\BC\92\0C\98\37\02\59\1E\A1\0F\94\89\4C\92\C0\22\65\D2\9D\FC\CC\02\1C\8F\23\0B\15\A3\26\8C\3C\70\3A\1F\52\03\48\DF\98\E3\CB\27\89\F5\28\9C\C8\9D\3F\6D\58\26\3F\D9\0B\64\BE\F2\3D\97\09\A1\C1\93\B8\EB\1C\1E\86\72\F1\9A\60\3F\BD\E4\BC\BE\C5\7B\2C\0A\4C\E5\33\6B\08\4E\57\1E\D7\73\77\54\AF\BE\5F\7C\D3\B2\9A\C5\4D\8A\87\DF\98\1D\B0\02\9D\05\56\32\E1\00\51\C1\FC\96\17\15\4D\FD\1A\AC\EC\39\57\5C\E0\87\2B\E0\92\FC\69\90\82\6A\AB\70\39\83\E5\6C\7F\41\40\E2\CD\85\25\61\05\FE\97\B1\61\4C\C7\13\A9\65\E2\C9\AA\38\2E\D9\E3\91\55\0F\81\3D\01\41\8E\6E\A8\D6\65\61\AA\89\69\3D\99\6B\F6\3F\D7\27\98\14\67\8A\7B\86\FD\43\23\5B\57\E7\5D\7A\D0\38\76\50\33\A6\AA\72\CD\16\DF\84\C6\E3\94\59\B1\22\14\5B\61\2B\EF\2E\FE\55\AA\90\59\00\B6\84\7D\D9\9F\AF\87\59\86\02\B7\8F\D1\99\C6\20\21\E3\7A\8C\84\04\79\B2\ED\77\5B\97\E1\F8\02\63\72\A1\2E\AC\71\53\4C\F7\E0\57\8F\7C\A6\45\42\2A\86\25\5D\EB\52\D5\56\29\5C\AB\39\91\2E\5A\FB\17\7B\1A\0C\3A\55\03\2B\89\9F\BA\7E\66\C6\50\E2\0A\AC\67\80\C9\E5\97\A1\97\26\10\C3\CC\FA\80\EB\24\B7\37\3E\0A\B1\89\CB\16\AD\73\AC\D4\99\82\4D\C7\7A\F1\0B\AD\A5\11\01\05\32\EE\1E\CF\AE\30\7B\93\10\3F\EC\A4\EE\AB\D6\A6\F1\CA\40\4E\87\A3\2C\69\D7\0A\27\20\FA\0D\1F\7A\68\8F\75\22\B0\33\53\6B\6D\7C\40\91\75\32\F1\42\53\07\62\5C\F8\7A\26\F9\AD\FC\FC\A9\4C\51\A2\FE\B0\3A\EE\4E\6A\51\1A\B4\B5\34\60\58\AD\E5\C6\F0\BB\71\3C\87\54\D0\E4\7D\E3\0D\B1\D0\03\A7\33\99\F2\36\B1\DA\42\51\79\76\D2\B0\74\81\FD\8E\FD\BA\11\51\F3\56\03\6D\0D\00\61\86\6E\1D\87\D5\7A\54\16\CC\E7\4E\A2\FD\17\BA\AB\38\A5\95\CF\F3\3E\A8\3D\EF\B2\52\6D\19\4A\87\0F\AF\5D\19\41\A3\1E\36\04\44\B8\33\F1\1B\9D\87\28\13\1A\1B\8A\DE\30\C1\28\93\9F\01\FA\9C\43\1C\D5\CF\A3\4B\97\DB\C8\48\A5\E6\4B\0F\97\74\B2\E6\31\8B\FD\9B\95\15\7B\0D\B8\85\E2\ED\13\BD\9F\C6\9B\2F\6B\3B\F2\43\1F\91\DF\F9\C9\6D\FC\D0\FF\DE\AE\E6\73\9D\5A\60\C8\94\D6\0C\A4\9E\1E\45\07\8E\49\18\DB\72\BB\A5\CC\19\9B\C7\59\D2\88\F7\2B\77\87\6D\A6\AA\40\89\BF\5F\6B\72\0D\9B\85\FD\22\7A\C7\D0\1B\77\58\C7\76\E8\C2\96\24\C8\A3\B0\DF\B9\A5\68\BE\49\AF\56\07\75\5D\FD\44\6C\AE\AA\99\95\FD\9F\54\D2\33\71\C6\07\3A\AF\52\D6\B5\C4\C3\AD\EE\1F\E2\03\0F\91\49\DE\96\F6\72\99\03\17\13\E4\D3\CF\AE\0C\B2\6D\63\7D\ED\5A\0A\85\26\FC\7E\5A\4B\D9\3B\5F\C9\00\2C\A3\FC\A5\BE\AA\EA\0B\39\71\32\A7\50\AC\3F\82\F7\52\C1\DF\74\5B\5E\1E\B9\C9\A4\E0\F1\E5\43\6C\59\CB\79\51\51\28\CD\4D\B3\43\00\6E\63\3A\41\77\27\8E\A0\85\B9\E2\C5\F2\1B\00\E2\7A\2B\1D\E6\9C\77\5E\F4\43\52\9B\13\A6\28\62\27\6D\0E\3F\20\15\9D\3A\71\95\01\A2\C3\42\4D\09\EB\F0\11\90\1A\5A\2F\65\54\C4\EA\89\24\DE\40\D7\8D\EC\7A\42\43\24\01\5E\1C\57\73\22\C1\D4\F6\EC\A9\8A\CD\C5\48\6C\29\E6\83\1A\41\7C\68\BD\A4\A9\1C\32\CE\CB\14\6C\FA\00\88\13\38\EA\25\71\BF\AF\03\8F\84\44\D6\9B\0C\EC\68\8D\7E\FB\47\0B\FC\E0\BA\89\33\62\FA\B4\31\2A\9F\11\77\82\59") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_md7("\01\4F\D2\FA\6B\05\C4\FC\A1\A5\C0\75\3F\15\C9\40\B5\F9\76\B4\1A\40\BF\6B\B1\4A\FE\83\9D\83\A4\67\61\73\94\07\17\BB\7E\74\6A\2A\C7\7F\57\3E\67\44\CF\00\02\B7\8B\5B\7F\66\4E\22\43\4E\22\D0\CC\D0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha512_million_a("\E7\18\48\3D\0C\E7\69\64\4E\2E\42\C7\BC\15\B4\63\8E\1F\98\B1\3B\20\44\28\56\32\A8\03\AF\A9\73\EB\DE\0F\F2\44\87\7E\A6\0A\4C\B0\43\2C\E5\77\C3\1B\EB\00\9C\5C\2C\49\AA\2E\4E\AD\B2\17\AD\8C\C0\9B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_msg0("\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_md0("\38\B0\60\A7\51\AC\96\38\4C\D9\32\7E\B1\B1\E3\6A\21\FD\B7\11\14\BE\07\43\4C\0C\C7\BF\63\F6\E1\DA\27\4E\DE\BF\E7\6F\65\FB\D5\1A\D2\F1\48\98\B9\5B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_msg1("\1F\A4\D5") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_md1("\E4\CA\46\63\DF\F1\89\54\1C\D0\26\DC\C0\56\62\64\19\02\87\74\66\6F\5B\37\9B\99\F4\88\7C\72\37\BD\BD\3B\EA\46\D5\38\8B\E0\EF\C2\D4\B7\98\9A\B2\C4") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_msg2("\A0\4F\39\0A\9C\C2\EF\FA\D0\5D\B8\0D\90\76\A8\D4\B6\CC\8B\BA\97\B2\7B\42\36\70\B2\90\B8\E6\9C\2B\18\72\30\01\1C\14\81\AC\88\D0\90\F3\91\54\65\94\94\DB\5E\41\08\51\C6\E8\B2\B8\A9\37\17\CA\E7\60\37\E0\88\19\78\12\4F\E7\E1\A0\92\9D\88\91\49\1F\4E\99\64\6C\C9\40\62\DC\82\41\1F\A6\61\30\ED\A4\65\60\E7\5B\98\04\82\36\43\94\65\12\5E\73\7B") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_md2("\E7\08\9D\72\94\5C\EF\85\1E\68\9B\44\09\CF\B6\3D\13\5F\0B\5C\DF\B0\DA\C6\C3\A2\92\DD\70\37\1A\B4\B7\9D\A1\99\7D\79\92\90\6A\C7\21\35\02\66\29\20") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_msg3("\F4\19\49\4C\3C\6D\07\27\B3\39\5A\48\3A\21\67\18\2A\72\52\F4\FD\09\9C\2D\4B\71\B0\53\F9\4B\B8\B3\AD\F3\B5\1E\84\60\CF\EC\08\4C\E9\41\5C\95\79\8F\BA\E4\97\5C\20\8C\54\46\45\B5\4C\44\D2\B9\7F\2E\CF\CE\5C\80\5B\E6\1F\5B\A1\D3\5D\CC\07\AF\DD\51\A8\7B\AA\99\05\06\66\8C\F7\10\E1\8B\E9\B0\EB\F9\43\F3\66\FA\29\C6\9F\7A\66\16\DE\72\A3\35\3B\66") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_md3("\AE\AD\86\88\C5\8C\6B\A4\E9\CA\DB\47\56\B4\65\DC\E0\FB\06\F1\CF\AA\47\81\97\F2\EA\89\41\4E\47\E9\57\20\34\AD\FE\D1\60\70\3C\79\B8\2B\3F\D7\AB\78") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_msg4("\DB\ED\76\12\44\8D\46\CB\E0\A3\84\D1\C9\32\33\F0\2F\FD\1C\98\4B\A7\65\29\95\18\65\6D\37\23\B7\66\C1\65\8D\4B\1E\70\47\CD\C7\29\45\9E\36\6E\F9\34\9E\FC\40\CB\D9\90\F2\A9\A2\4D\B7\A5\04\5E\1D\EA\12\DC\E8\F9\D9\F2\AA\ED\93\3F\93\03\1E\7B\89\59\AC\5E\7B\F6\BB\BD\F3\0B\48\F7\EB\78\3F\8F\E2\92\37\1A\2F\24\5C\5C\94\B4\AC\AE\16\07\67\A2\0C\E7\C0\EA\77\23\D9\76\91\D8\EE\DD\A9\EF\D1\FE\2D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_md4("\FB\53\1A\1E\D1\81\C7\32\31\1E\56\F4\B5\6E\D9\1D\CA\CC\0D\D6\BF\1E\B4\A4\4B\E6\F8\7D\D7\CB\1E\F9\DF\B0\31\0F\4A\79\EA\AA\3F\32\BF\39\14\D8\62\4E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_msg5("\3B\F5\2C\C5\EE\86\B9\A0\19\0F\39\0A\5C\03\66\A5\60\B5\57\00\0D\BE\51\15\FD\9E\E1\16\30\A6\27\69\01\15\75\F1\58\81\19\8F\22\78\76\E8\FE\68\5A\69\39\BC\8B\89\FD\48\A3\4E\C5\E7\1E\13\14\62\B2\88\67\94\DF\FA\68\CC\C6\D5\64\73\3E\67\FF\EF\25\E6\27\C6\F4\B5\46\07\96\E3\BC\E6\7B\F5\8C\A6\E8\E5\55\BC\91\6A\85\31\69\7A\C9\48\B9\0D\C8\61\6F\25\10\1D\B9\0B\50\C3\D3\DB\C9\E2\1E\42\FF\38\71\87") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_md5("\12\B6\CB\35\ED\A9\2E\E3\73\56\DD\EE\77\78\1A\17\B3\D9\0E\56\38\24\A9\84\FA\FF\C6\FD\D1\69\3B\D7\62\60\39\63\55\63\CF\C3\B9\A2\B0\0F\9C\65\EE\FD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_msg6("\62\C6\A1\69\B9\BE\02\B3\D7\B4\71\A9\64\FC\0B\CC\72\B4\80\D2\6A\EC\B2\ED\46\0B\7F\50\01\6D\DA\F0\4C\51\21\87\83\F3\AA\DF\DF\F5\A0\4D\ED\03\0D\7B\3F\B7\37\6B\61\BA\30\B9\0E\2D\A9\21\A4\47\07\40\D6\3F\B9\9F\A1\6C\C8\ED\81\AB\AF\8C\E4\01\6E\50\DF\81\DA\83\20\70\37\2C\24\A8\08\90\AA\3A\26\FA\67\57\10\B8\FB\71\82\66\24\9D\49\6F\31\3C\55\D0\BA\DA\10\1F\8F\56\EE\CC\EE\43\45\A8\F9\8F\60\A3\66\62\CF\DA\79\49\00\D1\2F\94\14\FC\BD\FD\EB\85\38\8A\81\49\96\B4\7E\24\D5\C8\08\6E\7A\8E\DC\C5\3D\29\9D\0D\03\3E\6B\B6\0C\58\B8\3D\6E\8B\57\F6\C2\58\D6\08\1D\D1\0E\B9\42\FD\F8\EC\15\7E\C3\E7\53\71\23\5A\81\96\EB\9D\22\B1\DE\3A\2D\30\C2\AB\BE\0D\B7\65\0C\F6\C7\15\9B\AC\BE\29\B3\A9\3C\92\10\05\08") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_md6("\07\30\E1\84\E7\79\55\75\56\9F\87\03\02\60\BB\8E\54\49\8E\0E\5D\09\6B\18\28\5E\98\8D\24\5B\6F\34\86\D1\F2\44\7D\5F\85\BC\BE\59\D5\68\9F\C4\94\25") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_msg7("\F6\B1\CF\75\B5\CF\A4\AB\32\3C\F0\4F\F1\3B\7A\59\1B\23\D0\6E\D2\5F\3C\04\C1\BA\F4\C8\F7\DA\91\3C\F5\09\C2\A5\05\3C\42\24\CE\4D\07\23\26\8C\BD\F2\27\76\72\B2\85\C4\93\73\1E\A8\17\99\D3\53\FA\84\97\BA\ED\70\C5\9A\4C\99\B7\B9\50\A3\94\70\86\3A\69\66\7F\F6\7C\9E\C9\81\DD\B4\1F\FB\3D\63\DD\9D\03\4B\B7\9D\9D\F1\A9\52\14\08\31\99\E4\EF\BD\77\0A\7A\5F\00\5E\F5\C8\77\23\66\74\B6\DD\13\22\D0\62\44\87\F6\34\4A\43\97\0E\C0\14\CB\BD\11\4A\F2\31\3B\7B\98\D4\D2\77\9D\1B\47\7E\92\5A\6A\B1\65\DC\2E\C7\41\33\AC\01\B0\CD\6B\60\03\C8\DF\15\F3\07\2F\39\88\86\3C\BE\3A\EA\DE\A6\57\5D\70\72\A4\98\90\DE\47\41\20\CB\E4\78\90\7D\07\AD\60\06\C2\B4\E0\02\97\1B\3B\85\97\BB\B3\52\CC\8D\2E\4E\D5\BF\F2\34\D0\07\AD\89\7D\38\B8\D3\9F\13\9C\06\A6\5F\D6\3F\8C\3C\D7\B4\FD\B4\4F\EB\BA\93\AB\2B\3F\78\DC\31\A4\2D\5B\23\C1\34\6A\CA\95\A2\9C\FB\E9\31\97\56\30\90\19\34\B2\FD\39\DA\E9\16\F0\F3\2B\EC\D7\3D\8A\5A\32\82\F9\95\2E\CA\B0\03\67\CF\D1\51\AD\B1\4B\C0\08\EB\FE\BF\F9\86\21\BF\03\8C\E1\43\6A\C0\4B\36\3B\8C\6C\82\8C\3B\B7\DE\05\68\A7\E7\A0\B6\A5\73\AC\C2\2B\22\18\56\2A\36\EE\E0\A9\A4\1E\22\AF\6A\7D\2A\64\24\0D\85\73\DA\7F\B0\B2\1D\F6\CF\05\52\0E\A1\80\4D\1D\B4\CB\22\B9\D5\CB\37\7A\CB\7E\9E\00\45\27\A2\38\10\AC\A0\DC\8D\3C\19\39\63\34\04\35\71\44\69\90\07\CE\2B\6A\55\8E\26\06\23\80\79\CD\C3\FE\25\96\44\29\D8\24\E9\8B\03\F0\D9\FB\32\29\18\C0\9D\FA\B6\F9\FA\0B\47\3C\96\4A\93\7D\A4\EB\8E\31\D5\AD\8A\B4\29\60\AB\E8\04\A4\9B\20\84\F3\80\3C\12\E2\2B\15\37\A3\92\1B\B1\CF\81\3C\C7\62\8C\08\D9\08\48\13\3B\97\BB\9B\44\DC\10\6B\A1\9A\8F\FF\EF\D0\CD\E9\8A\3B\20\74\9F\1C\56\86\89\3B\A7\CB\5A\2C\E7\0F\B7\D1\01\EC\EA\20\A0\A6\32\26\2F\53\5D\4C\04\3F\99\DA\D8\8E\88\B9\7B\23\92\7D\C5\C1\7F\A3\D0\70\45\16\64\23\1E\F8\B3\97\DE\A0\47\7E\84\DF\38\DD\0F\88\A2\B3\93\2F\56\DB\8B\30\D0\33\71\F4\6A\FE\8C\6F\CF\87\0A\ED\B1\08\4E\0F\BF\C9\8B\10\D1\8C\92\4D\66\29\E8\05\51\76\1C\5D\AF\69\57\A7\1C\81\35\E3\27\61\D3\86\03\BF\2A\7B\7F\7C\9B\68\37\14\CA\32\0C\39\B0\C3\D3\BB\EC\0B\4A\AB\5A\44\50\C0\E7\7B\55\F9\A4\4C\0F\84\19\ED\6E\DF\DB\6E\D3\3D\61\3E\7D\2B\13\F2\43\73\A4\42\89\41\A2\54\6D\84\4B\3E\41\97\A3\C6\3E\21\C3\6B\76\3A\74\AA\0B\CF\FC\7A\9F\47\38\19\0B\66\EB\0A\54\72\56\5F\DB\95\09\34\D3\83\F8\7C\F8\5C\D1\00\7E\D4\8D\A4\48\91\46\EC\5B\D5\48\C0\92\5C\6A\6C\93\88\9F\EB\01\BB\C8\65\F4\04\CC\F6\A6\FF\EB\B1\6F\F6\4F\E5\F3\4C\E4\9E\9A\1C\6A\6F\40\1D\C9\6F\2E\C9\A4\82\49\BE\30\DA\8A\64\47\BD\AE\D0\B8\88\2F\E8\E2\F4\72\C8\81\98\42\65\C7\AF\7D\70\AF\1C\0D\7E\8E\AB\1A\65\EA\9A\7E\E9\90\58\7A\98\E1\8C\A7\F2\6D\59\2F\CD\C3\E0\3C\F8\86\07\B1\1F\C4\79\19\EE\84\EF\DC\79\9E\AD\B9\DC\D0\4F\70\1E\0D\C5\BF\5C\18\9D\90\23\52\80\71\1D\D1\00\44\F0\B1\91\38\63\AF\D4\F8\C3\F3\1C\22\85\2E\2B\FA\2C\E5\3C\60\6D\0D\47\FF\91\D7\80\C8\1C\CD\20\9F\AC\1E\69\53\23\36\E4\D4\08\92\EE\A0\2B\D3\72\7F\88\11\F8\70\6E\71\DF\E3\E1\FA\E6\28\3C\A4\F2\28\1B\B2\0B\53\77\42\A7\D9\13\23\2B\1D\17\E6\AF\67\FB\38\01\D8\A7\6F\ED\A4\D9\62\BC\7B\C6\7E\FB\48\04\16\7E\1E\A7\FB\A4\6F\AB\4D\DB\80\92\90\67\19\4D\02\60\81\60\2C\FA\AA\42\B8\0A\A8\02\82\C5\67\30\F2\CA\9E\FB\88\63\FF\97\B8\07\B1\E2\F9\24\FF\46\19\1C\52\E1\D3\8D\5C") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_md7("\70\A5\97\D1\F4\70\D6\9D\7B\7D\49\55\31\C3\18\27\04\DD\60\DB\5C\73\42\9F\D7\10\8C\8E\E2\2D\86\ED\58\22\AD\FE\63\52\F2\8F\93\02\3F\46\CC\8D\60\BB") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @sha384_million_a("\9D\0E\18\09\71\64\74\CB\08\6E\83\4E\31\0A\4A\1C\ED\14\9E\9C\00\F2\48\52\79\72\CE\C5\70\4C\2A\5B\07\B8\B3\DC\38\EC\C4\EB\AE\97\DD\D8\7F\3D\89\85") {addr_space = 0 : i32}

  // NIST CAVP SHABYTE SHA512ShortMsg/LongMsg.rsp, message lengths 0, 3, 111, 112, 127, 128, 227, 1019 bytes.
  func.func @test_sha512_cavp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2k = arith.constant 64 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t3a = llvm.mlir.addressof @sha512_msg0 : !llvm.ptr
    %t4a = llvm.mlir.addressof @sha512_md0 : !llvm.ptr
    %t5k = arith.constant 0 : i64
    func.call @sha512_digest(%t1out, %t3a, %t5k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t6n = arith.constant 64 : i64
    %t7r = llvm.call @memcmp(%t1out, %t4a, %t6n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t8c = arith.cmpi eq, %t7r, %z32 : i32
    %t9idx = arith.constant 1 : i64
    %t10z = arith.cmpi eq, %fail0, %c0 : i64
    %t11nok = arith.xori %t8c, %true : i1
    %t12b = arith.andi %t10z, %t11nok : i1
    %t13fail = arith.select %t12b, %t9idx, %fail0 : i64
    %t14a = llvm.mlir.addressof @sha512_msg1 : !llvm.ptr
    %t15a = llvm.mlir.addressof @sha512_md1 : !llvm.ptr
    %t16k = arith.constant 3 : i64
    func.call @sha512_digest(%t1out, %t14a, %t16k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t17n = arith.constant 64 : i64
    %t18r = llvm.call @memcmp(%t1out, %t15a, %t17n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t19c = arith.cmpi eq, %t18r, %z32 : i32
    %t20idx = arith.constant 2 : i64
    %t21z = arith.cmpi eq, %t13fail, %c0 : i64
    %t22nok = arith.xori %t19c, %true : i1
    %t23b = arith.andi %t21z, %t22nok : i1
    %t24fail = arith.select %t23b, %t20idx, %t13fail : i64
    %t25a = llvm.mlir.addressof @sha512_msg2 : !llvm.ptr
    %t26a = llvm.mlir.addressof @sha512_md2 : !llvm.ptr
    %t27k = arith.constant 111 : i64
    func.call @sha512_digest(%t1out, %t25a, %t27k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t28n = arith.constant 64 : i64
    %t29r = llvm.call @memcmp(%t1out, %t26a, %t28n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t30c = arith.cmpi eq, %t29r, %z32 : i32
    %t31idx = arith.constant 3 : i64
    %t32z = arith.cmpi eq, %t24fail, %c0 : i64
    %t33nok = arith.xori %t30c, %true : i1
    %t34b = arith.andi %t32z, %t33nok : i1
    %t35fail = arith.select %t34b, %t31idx, %t24fail : i64
    %t36a = llvm.mlir.addressof @sha512_msg3 : !llvm.ptr
    %t37a = llvm.mlir.addressof @sha512_md3 : !llvm.ptr
    %t38k = arith.constant 112 : i64
    func.call @sha512_digest(%t1out, %t36a, %t38k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t39n = arith.constant 64 : i64
    %t40r = llvm.call @memcmp(%t1out, %t37a, %t39n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t41c = arith.cmpi eq, %t40r, %z32 : i32
    %t42idx = arith.constant 4 : i64
    %t43z = arith.cmpi eq, %t35fail, %c0 : i64
    %t44nok = arith.xori %t41c, %true : i1
    %t45b = arith.andi %t43z, %t44nok : i1
    %t46fail = arith.select %t45b, %t42idx, %t35fail : i64
    %t47a = llvm.mlir.addressof @sha512_msg4 : !llvm.ptr
    %t48a = llvm.mlir.addressof @sha512_md4 : !llvm.ptr
    %t49k = arith.constant 127 : i64
    func.call @sha512_digest(%t1out, %t47a, %t49k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t50n = arith.constant 64 : i64
    %t51r = llvm.call @memcmp(%t1out, %t48a, %t50n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t52c = arith.cmpi eq, %t51r, %z32 : i32
    %t53idx = arith.constant 5 : i64
    %t54z = arith.cmpi eq, %t46fail, %c0 : i64
    %t55nok = arith.xori %t52c, %true : i1
    %t56b = arith.andi %t54z, %t55nok : i1
    %t57fail = arith.select %t56b, %t53idx, %t46fail : i64
    %t58a = llvm.mlir.addressof @sha512_msg5 : !llvm.ptr
    %t59a = llvm.mlir.addressof @sha512_md5 : !llvm.ptr
    %t60k = arith.constant 128 : i64
    func.call @sha512_digest(%t1out, %t58a, %t60k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t61n = arith.constant 64 : i64
    %t62r = llvm.call @memcmp(%t1out, %t59a, %t61n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t63c = arith.cmpi eq, %t62r, %z32 : i32
    %t64idx = arith.constant 6 : i64
    %t65z = arith.cmpi eq, %t57fail, %c0 : i64
    %t66nok = arith.xori %t63c, %true : i1
    %t67b = arith.andi %t65z, %t66nok : i1
    %t68fail = arith.select %t67b, %t64idx, %t57fail : i64
    %t69a = llvm.mlir.addressof @sha512_msg6 : !llvm.ptr
    %t70a = llvm.mlir.addressof @sha512_md6 : !llvm.ptr
    %t71k = arith.constant 227 : i64
    func.call @sha512_digest(%t1out, %t69a, %t71k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t72n = arith.constant 64 : i64
    %t73r = llvm.call @memcmp(%t1out, %t70a, %t72n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t74c = arith.cmpi eq, %t73r, %z32 : i32
    %t75idx = arith.constant 7 : i64
    %t76z = arith.cmpi eq, %t68fail, %c0 : i64
    %t77nok = arith.xori %t74c, %true : i1
    %t78b = arith.andi %t76z, %t77nok : i1
    %t79fail = arith.select %t78b, %t75idx, %t68fail : i64
    %t80a = llvm.mlir.addressof @sha512_msg7 : !llvm.ptr
    %t81a = llvm.mlir.addressof @sha512_md7 : !llvm.ptr
    %t82k = arith.constant 1019 : i64
    func.call @sha512_digest(%t1out, %t80a, %t82k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t83n = arith.constant 64 : i64
    %t84r = llvm.call @memcmp(%t1out, %t81a, %t83n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t85c = arith.cmpi eq, %t84r, %z32 : i32
    %t86idx = arith.constant 8 : i64
    %t87z = arith.cmpi eq, %t79fail, %c0 : i64
    %t88nok = arith.xori %t85c, %true : i1
    %t89b = arith.andi %t87z, %t88nok : i1
    %t90fail = arith.select %t89b, %t86idx, %t79fail : i64
    return %t90fail : i64
  }

  // FIPS 180-2 appendix B.3/C.3/D.3: one million repetitions of "a", one-shot and streamed in chunks of 1..200 bytes.
  func.func @test_sha512_million_a() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %big = arith.constant 1000000 : i64
    %buf = func.call @alloc(%big) : (i64) -> !llvm.ptr
    %ach = arith.constant 97 : i8
    %m0 = llvm.call @memset(%buf, %ach, %big) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t2k = arith.constant 64 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha512_digest(%t1out, %buf, %big) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t3a = llvm.mlir.addressof @sha512_million_a : !llvm.ptr
    %t4n = arith.constant 64 : i64
    %t5r = llvm.call @memcmp(%t1out, %t3a, %t4n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t6c = arith.cmpi eq, %t5r, %z32 : i32
    %t7idx = arith.constant 1 : i64
    %t8z = arith.cmpi eq, %fail0, %c0 : i64
    %t9nok = arith.xori %t6c, %true : i1
    %t10b = arith.andi %t8z, %t9nok : i1
    %t11fail = arith.select %t10b, %t7idx, %fail0 : i64
    %t13k = arith.constant 208 : i64
    %t12ctx = llvm.alloca %t13k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha512_init(%t12ctx) : (!llvm.ptr) -> ()
    %c1 = arith.constant 1 : i64
    %c200 = arith.constant 200 : i64
    %fed:2 = scf.while (%off = %c0, %step = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %off, %big : i64
      scf.condition(%more) %off, %step : i64, i64
    } do {
    ^bb0(%off: i64, %step: i64):
      %left = arith.subi %big, %off : i64
      %n = arith.minui %step, %left : i64
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @sha512_update(%t12ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %off2 = arith.addi %off, %n : i64
      %s1 = arith.remui %step, %c200 : i64
      %step2 = arith.addi %s1, %c1 : i64
      scf.yield %off2, %step2 : i64, i64
    }
    %t15k = arith.constant 64 : i64
    %t14out = llvm.alloca %t15k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha512_final(%t12ctx, %t14out) : (!llvm.ptr, !llvm.ptr) -> ()
    %t16n = arith.constant 64 : i64
    %t17r = llvm.call @memcmp(%t14out, %t3a, %t16n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t18c = arith.cmpi eq, %t17r, %z32 : i32
    %t19idx = arith.constant 2 : i64
    %t20z = arith.cmpi eq, %t11fail, %c0 : i64
    %t21nok = arith.xori %t18c, %true : i1
    %t22b = arith.andi %t20z, %t21nok : i1
    %t23fail = arith.select %t22b, %t19idx, %t11fail : i64
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %t23fail : i64
  }

  // NIST CAVP SHABYTE SHA384ShortMsg/LongMsg.rsp, message lengths 0, 3, 111, 112, 127, 128, 227, 1019 bytes.
  func.func @test_sha512_sha384_cavp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %t2k = arith.constant 64 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t3a = llvm.mlir.addressof @sha384_msg0 : !llvm.ptr
    %t4a = llvm.mlir.addressof @sha384_md0 : !llvm.ptr
    %t5k = arith.constant 0 : i64
    func.call @sha384_digest(%t1out, %t3a, %t5k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t6n = arith.constant 48 : i64
    %t7r = llvm.call @memcmp(%t1out, %t4a, %t6n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t8c = arith.cmpi eq, %t7r, %z32 : i32
    %t9idx = arith.constant 1 : i64
    %t10z = arith.cmpi eq, %fail0, %c0 : i64
    %t11nok = arith.xori %t8c, %true : i1
    %t12b = arith.andi %t10z, %t11nok : i1
    %t13fail = arith.select %t12b, %t9idx, %fail0 : i64
    %t14a = llvm.mlir.addressof @sha384_msg1 : !llvm.ptr
    %t15a = llvm.mlir.addressof @sha384_md1 : !llvm.ptr
    %t16k = arith.constant 3 : i64
    func.call @sha384_digest(%t1out, %t14a, %t16k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t17n = arith.constant 48 : i64
    %t18r = llvm.call @memcmp(%t1out, %t15a, %t17n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t19c = arith.cmpi eq, %t18r, %z32 : i32
    %t20idx = arith.constant 2 : i64
    %t21z = arith.cmpi eq, %t13fail, %c0 : i64
    %t22nok = arith.xori %t19c, %true : i1
    %t23b = arith.andi %t21z, %t22nok : i1
    %t24fail = arith.select %t23b, %t20idx, %t13fail : i64
    %t25a = llvm.mlir.addressof @sha384_msg2 : !llvm.ptr
    %t26a = llvm.mlir.addressof @sha384_md2 : !llvm.ptr
    %t27k = arith.constant 111 : i64
    func.call @sha384_digest(%t1out, %t25a, %t27k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t28n = arith.constant 48 : i64
    %t29r = llvm.call @memcmp(%t1out, %t26a, %t28n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t30c = arith.cmpi eq, %t29r, %z32 : i32
    %t31idx = arith.constant 3 : i64
    %t32z = arith.cmpi eq, %t24fail, %c0 : i64
    %t33nok = arith.xori %t30c, %true : i1
    %t34b = arith.andi %t32z, %t33nok : i1
    %t35fail = arith.select %t34b, %t31idx, %t24fail : i64
    %t36a = llvm.mlir.addressof @sha384_msg3 : !llvm.ptr
    %t37a = llvm.mlir.addressof @sha384_md3 : !llvm.ptr
    %t38k = arith.constant 112 : i64
    func.call @sha384_digest(%t1out, %t36a, %t38k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t39n = arith.constant 48 : i64
    %t40r = llvm.call @memcmp(%t1out, %t37a, %t39n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t41c = arith.cmpi eq, %t40r, %z32 : i32
    %t42idx = arith.constant 4 : i64
    %t43z = arith.cmpi eq, %t35fail, %c0 : i64
    %t44nok = arith.xori %t41c, %true : i1
    %t45b = arith.andi %t43z, %t44nok : i1
    %t46fail = arith.select %t45b, %t42idx, %t35fail : i64
    %t47a = llvm.mlir.addressof @sha384_msg4 : !llvm.ptr
    %t48a = llvm.mlir.addressof @sha384_md4 : !llvm.ptr
    %t49k = arith.constant 127 : i64
    func.call @sha384_digest(%t1out, %t47a, %t49k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t50n = arith.constant 48 : i64
    %t51r = llvm.call @memcmp(%t1out, %t48a, %t50n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t52c = arith.cmpi eq, %t51r, %z32 : i32
    %t53idx = arith.constant 5 : i64
    %t54z = arith.cmpi eq, %t46fail, %c0 : i64
    %t55nok = arith.xori %t52c, %true : i1
    %t56b = arith.andi %t54z, %t55nok : i1
    %t57fail = arith.select %t56b, %t53idx, %t46fail : i64
    %t58a = llvm.mlir.addressof @sha384_msg5 : !llvm.ptr
    %t59a = llvm.mlir.addressof @sha384_md5 : !llvm.ptr
    %t60k = arith.constant 128 : i64
    func.call @sha384_digest(%t1out, %t58a, %t60k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t61n = arith.constant 48 : i64
    %t62r = llvm.call @memcmp(%t1out, %t59a, %t61n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t63c = arith.cmpi eq, %t62r, %z32 : i32
    %t64idx = arith.constant 6 : i64
    %t65z = arith.cmpi eq, %t57fail, %c0 : i64
    %t66nok = arith.xori %t63c, %true : i1
    %t67b = arith.andi %t65z, %t66nok : i1
    %t68fail = arith.select %t67b, %t64idx, %t57fail : i64
    %t69a = llvm.mlir.addressof @sha384_msg6 : !llvm.ptr
    %t70a = llvm.mlir.addressof @sha384_md6 : !llvm.ptr
    %t71k = arith.constant 227 : i64
    func.call @sha384_digest(%t1out, %t69a, %t71k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t72n = arith.constant 48 : i64
    %t73r = llvm.call @memcmp(%t1out, %t70a, %t72n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t74c = arith.cmpi eq, %t73r, %z32 : i32
    %t75idx = arith.constant 7 : i64
    %t76z = arith.cmpi eq, %t68fail, %c0 : i64
    %t77nok = arith.xori %t74c, %true : i1
    %t78b = arith.andi %t76z, %t77nok : i1
    %t79fail = arith.select %t78b, %t75idx, %t68fail : i64
    %t80a = llvm.mlir.addressof @sha384_msg7 : !llvm.ptr
    %t81a = llvm.mlir.addressof @sha384_md7 : !llvm.ptr
    %t82k = arith.constant 1019 : i64
    func.call @sha384_digest(%t1out, %t80a, %t82k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t83n = arith.constant 48 : i64
    %t84r = llvm.call @memcmp(%t1out, %t81a, %t83n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t85c = arith.cmpi eq, %t84r, %z32 : i32
    %t86idx = arith.constant 8 : i64
    %t87z = arith.cmpi eq, %t79fail, %c0 : i64
    %t88nok = arith.xori %t85c, %true : i1
    %t89b = arith.andi %t87z, %t88nok : i1
    %t90fail = arith.select %t89b, %t86idx, %t79fail : i64
    return %t90fail : i64
  }

  // FIPS 180-2 appendix B.3/C.3/D.3: one million repetitions of "a", one-shot and streamed in chunks of 1..200 bytes.
  func.func @test_sha512_sha384_million_a() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %big = arith.constant 1000000 : i64
    %buf = func.call @alloc(%big) : (i64) -> !llvm.ptr
    %ach = arith.constant 97 : i8
    %m0 = llvm.call @memset(%buf, %ach, %big) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %t2k = arith.constant 64 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha384_digest(%t1out, %buf, %big) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t3a = llvm.mlir.addressof @sha384_million_a : !llvm.ptr
    %t4n = arith.constant 48 : i64
    %t5r = llvm.call @memcmp(%t1out, %t3a, %t4n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t6c = arith.cmpi eq, %t5r, %z32 : i32
    %t7idx = arith.constant 1 : i64
    %t8z = arith.cmpi eq, %fail0, %c0 : i64
    %t9nok = arith.xori %t6c, %true : i1
    %t10b = arith.andi %t8z, %t9nok : i1
    %t11fail = arith.select %t10b, %t7idx, %fail0 : i64
    %t13k = arith.constant 208 : i64
    %t12ctx = llvm.alloca %t13k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha384_init(%t12ctx) : (!llvm.ptr) -> ()
    %c1 = arith.constant 1 : i64
    %c200 = arith.constant 200 : i64
    %fed:2 = scf.while (%off = %c0, %step = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %off, %big : i64
      scf.condition(%more) %off, %step : i64, i64
    } do {
    ^bb0(%off: i64, %step: i64):
      %left = arith.subi %big, %off : i64
      %n = arith.minui %step, %left : i64
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @sha512_update(%t12ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %off2 = arith.addi %off, %n : i64
      %s1 = arith.remui %step, %c200 : i64
      %step2 = arith.addi %s1, %c1 : i64
      scf.yield %off2, %step2 : i64, i64
    }
    %t15k = arith.constant 64 : i64
    %t14out = llvm.alloca %t15k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @sha384_final(%t12ctx, %t14out) : (!llvm.ptr, !llvm.ptr) -> ()
    %t16n = arith.constant 48 : i64
    %t17r = llvm.call @memcmp(%t14out, %t3a, %t16n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t18c = arith.cmpi eq, %t17r, %z32 : i32
    %t19idx = arith.constant 2 : i64
    %t20z = arith.cmpi eq, %t11fail, %c0 : i64
    %t21nok = arith.xori %t18c, %true : i1
    %t22b = arith.andi %t20z, %t21nok : i1
    %t23fail = arith.select %t22b, %t19idx, %t11fail : i64
    func.call @free(%buf) : (!llvm.ptr) -> ()
    return %t23fail : i64
  }
}
