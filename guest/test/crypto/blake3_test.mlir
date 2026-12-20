// Known-answer tests for crypto/blake3 from the official test vectors
// (github.com/BLAKE3-team/BLAKE3 test_vectors/test_vectors.json): input is
// the repeating byte sequence 0..250, context "BLAKE3 2019-12-27 16:29:52 test vectors context".  Each
// test returns the 1-based index of the first failing check, 0 on success.
// The one-shot 8193- and 102400-byte vectors run through the subtree path
// (SIMD lanes); test_blake3_tree compares a 1 MiB + 777-byte one-shot hash
// (subtrees of 512 chunks split into stealable tasks) and a 300000-byte
// derive_key with the same input streamed in 1000-byte pieces, which never
// reaches a chunk boundary with a subtree's worth of input.
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @alloc(i64) -> !llvm.ptr
  func.func private @free(!llvm.ptr)
  func.func private @blake3_init(!llvm.ptr)
  func.func private @blake3_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake3_finalize(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake3_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake3_derive_key(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @blake3_init_derive_key(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake3_init_keyed(!llvm.ptr, !llvm.ptr)
  func.func private @blake3_keyed_hash(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.mlir.global internal constant @b3_context("\42\4C\41\4B\45\33\20\32\30\31\39\2D\31\32\2D\32\37\20\31\36\3A\32\39\3A\35\32\20\74\65\73\74\20\76\65\63\74\6F\72\73\20\63\6F\6E\74\65\78\74") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_hash_0("\AF\13\49\B9\F5\F9\A1\A6\A0\40\4D\EA\36\DC\C9\49\9B\CB\25\C9\AD\C1\12\B7\CC\9A\93\CA\E4\1F\32\62\E0\0F\03\E7\B6\9A\F2\6B\7F\AA\F0\9F\CD\33\30\50\33\8D\DF\E0\85\B8\CC\86\9C\A9\8B\20\6C\08\24\3A\26\F5\48\77\89\E8\F6\60\AF\E6\C9\9E\F9\E0\C5\2B\92\E7\39\30\24\A8\04\59\CF\91\F4\76\F9\FF\DB\DA\70\01\C2\2E\15\9B\40\26\31\F2\77\CA\96\F2\DE\FD\F1\07\82\82\31\4E\76\36\99\A3\1C\53\63\16\54\21\CC\E1\4D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_hash_1("\2D\3A\DE\DF\F1\1B\61\F1\4C\88\6E\35\AF\A0\36\73\6D\CD\87\A7\4D\27\B5\C1\51\02\25\D0\F5\92\E2\13\C3\A6\CB\8B\F6\23\E2\0C\DB\53\5F\8D\1A\5F\FB\86\34\2D\9C\0B\64\AC\A3\BC\E1\D3\1F\60\AD\FA\13\7B\35\8A\D4\D7\9F\97\B4\7C\3D\5E\79\F1\79\DF\87\A3\B9\77\6E\F8\32\5F\83\29\88\6B\A4\2F\07\FB\13\8B\B5\02\F4\08\1C\BC\EC\31\95\C5\87\1E\6C\23\E2\CC\97\D3\C6\9A\61\3E\BA\13\1E\5F\13\51\F3\F1\DA\78\65\45\E5") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_hash_1023("\10\10\89\70\EE\DA\3E\B9\32\BA\AC\14\28\C7\A2\16\3B\0E\92\4C\9A\9E\25\B3\5B\BA\72\B2\8F\70\BD\11\A1\82\D2\7A\59\1B\05\59\2B\15\60\75\00\E1\E8\DD\56\BC\6C\7F\C0\63\71\5B\7A\1D\73\7D\F5\BA\D3\33\9C\56\77\89\57\D8\70\EB\97\17\B5\7E\A3\D9\FB\68\D1\B5\51\27\BB\A6\A9\06\A4\A2\4B\BD\5A\CB\2D\12\3A\37\B2\8F\9E\9A\81\BB\AA\E3\60\D5\8F\85\E5\FC\9D\75\F7\C3\70\A0\CC\09\B6\52\2D\9C\8D\82\2F\2F\28\F4\85") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_hash_1024("\42\21\47\39\F0\95\A4\06\F3\FC\83\DE\B8\89\74\4A\C0\0D\F8\31\C1\0D\AA\55\18\9B\5D\12\1C\85\5A\F7\1C\F8\10\72\65\EC\DA\F8\50\5B\95\D8\FC\EC\83\A9\8A\6A\96\EA\51\09\D2\C1\79\C4\7A\38\7F\FB\B4\04\75\6F\6E\EA\E7\88\3B\44\6B\70\EB\B1\44\52\7C\20\75\AB\8A\B2\04\C0\08\6B\B2\2B\7C\93\D4\65\EF\C5\7F\8D\91\7F\0B\38\5C\6D\F2\65\E7\70\03\B8\51\02\96\74\86\ED\57\DB\5C\5C\A1\70\BA\44\14\27\ED\9A\FA\68\4E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_hash_1025("\D0\02\78\AE\47\EB\27\B3\4F\AE\CF\67\B4\FE\26\3F\82\D5\41\29\16\C1\FF\D9\7C\8C\B7\FB\81\4B\84\44\F4\C4\A2\2B\4B\39\91\55\35\8A\99\4E\52\BF\25\5D\E6\00\35\74\2E\C7\1B\D0\8A\C2\75\A1\B5\1C\C6\BF\E3\32\B0\EF\84\B4\09\10\8C\DA\08\0E\62\69\ED\4B\3E\2C\3F\7D\72\2A\A4\CD\C9\8D\16\DE\B5\54\E5\62\7B\E8\F9\55\C9\8E\1D\5F\95\65\A9\19\4C\AD\0C\42\85\F9\37\00\06\2D\95\95\AD\B9\92\AE\68\FF\12\80\0A\B6\7A") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_hash_2048("\E7\76\B6\02\8C\7C\D2\2A\4D\0B\A1\82\A8\BF\62\20\5D\2E\F5\76\46\7E\83\8E\D6\F2\52\9B\85\FB\A2\4A\9A\60\BF\80\00\14\10\EC\9E\EA\66\98\CD\53\79\39\FA\D4\74\9E\DD\48\4C\B5\41\AC\ED\55\CD\9B\F5\47\64\D0\63\F2\3F\6F\1E\32\E1\29\58\BA\5C\FE\B1\BF\61\8A\D0\94\26\6D\4F\C3\C9\68\C2\08\8F\67\74\54\C2\88\C6\7B\A0\DB\A3\37\B9\D9\1C\7E\1B\A5\86\DC\9A\5B\C2\D5\E9\0C\14\F5\3A\88\63\AC\75\65\54\61\CE\A8\F9") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_hash_8193("\BA\B6\C0\9C\B8\CE\8C\F4\59\26\13\98\D2\E7\AE\F3\57\00\BF\48\81\16\CE\B9\4A\36\D0\F5\F1\B7\BC\3B\B2\28\2A\A6\9B\E0\89\35\9E\A1\15\4B\9A\92\86\C4\A5\6A\F4\DE\97\5A\9A\A4\A5\C4\97\65\49\14\D2\79\BE\A6\0B\B6\D2\CF\72\25\A2\FA\0F\F5\EF\56\BB\E4\B1\49\F3\ED\15\86\0F\78\B4\E2\AD\04\E1\58\E3\75\C1\E0\C0\B5\51\CD\7D\FC\82\F1\B1\55\C1\1B\6B\3E\D5\1E\C9\ED\B3\0D\13\36\53\BB\57\09\D1\DB\D5\5F\4E\1F\F6") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_hash_102400("\BC\3E\3D\41\A1\14\6B\06\9A\BF\FA\D3\C0\D4\48\60\CF\66\43\90\AF\CE\4D\96\61\F7\90\2E\79\43\E0\85\E0\1C\59\DA\B9\08\C0\4C\33\42\B8\16\94\1A\26\D6\9C\26\05\EB\EE\5E\C5\29\1C\C5\5E\15\B7\61\46\E6\74\5F\06\01\15\6C\35\96\CB\75\06\5A\9C\57\F3\55\85\A5\2E\1A\C7\0F\69\13\1C\23\D6\11\CE\11\EE\4A\B1\EC\2C\00\90\12\D2\36\64\8E\77\BE\92\95\DD\04\26\F2\9B\76\4D\65\DE\58\EB\7D\01\DD\42\24\82\04\F4\5F\8E") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_derive_key_0("\2C\C3\97\83\C2\23\15\4F\EA\8D\FB\7C\1B\16\60\F2\AC\2D\CB\D1\C1\DE\82\77\B0\B0\DD\39\B7\E5\0D\7D\90\56\30\C8\BE\29\0D\FC\F3\E6\84\2F\13\BD\DD\57\3C\09\8C\3F\17\36\1F\1F\20\6B\8C\AD\9D\08\8A\A4\A3\F7\46\75\2C\6B\0C\E6\A8\3B\0D\A8\1D\59\64\92\57\CD\F8\EB\3E\9F\7D\49\98\E4\10\21\FA\C1\19\DE\EF\B8\96\22\4A\C9\9F\86\00\11\F7\36\09\E6\E0\E4\54\0F\93\B2\73\E5\65\47\DF\D3\AA\1A\03\5B\A6\68\9D\89\A0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_derive_key_1("\B3\E2\E3\40\A1\17\A4\99\C6\CF\23\98\A1\9E\E0\D2\9C\CA\2B\B7\40\4C\73\06\33\82\69\3B\F6\6C\B0\6C\58\27\B9\1B\F8\89\B6\B9\7C\54\77\F5\35\36\1C\AE\FC\A0\B5\D8\C4\74\64\41\C5\76\17\11\19\33\15\89\50\67\0F\9A\A8\A0\5D\79\1D\AA\E1\0A\C6\83\CB\EF\8F\AF\89\7C\84\E6\11\4A\59\D2\17\3C\3F\41\70\23\A3\5D\69\83\F2\C7\DF\A5\7E\7F\C5\59\AD\75\1D\BF\B9\FF\AB\39\C2\EF\8C\4A\AF\EB\C9\AE\97\3A\64\F0\C7\65\51") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_derive_key_1023("\74\A1\6C\1C\3D\44\36\8A\86\E1\CA\6D\F6\4B\E6\A2\F6\4C\CE\8F\09\22\07\87\45\07\22\D8\57\25\DE\A5\9C\41\32\64\40\46\61\E9\E4\D9\55\40\9D\FE\4A\D3\AA\48\78\71\BC\D4\54\ED\12\AB\FE\2C\2B\1E\B7\75\75\88\CF\6C\B1\8D\2E\CC\AD\49\E0\18\C0\D0\FE\C3\23\BE\C8\2B\F1\64\4C\63\25\71\7D\13\EA\71\2E\68\40\D3\E6\E7\30\D3\55\53\F5\9E\FF\53\77\A9\C3\50\BC\C1\55\66\94\B9\24\B8\58\F3\29\C4\4E\E6\4B\88\4E\F0\0D") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_derive_key_1024("\73\56\CD\77\20\D5\B6\6B\6D\06\97\EB\31\77\D9\F8\D7\3A\4A\5C\5E\96\88\96\EB\6A\68\96\84\30\27\06\6C\23\B6\01\D3\DD\FB\39\1E\90\D5\C8\EC\CD\EF\4A\E2\A2\64\BC\E9\E6\12\BA\15\E2\BC\9D\65\4A\F1\48\1B\2E\75\DB\AB\E6\15\97\4F\10\70\BB\A8\4D\56\85\32\65\A3\43\30\B4\76\6F\8E\75\ED\D1\F4\A1\65\04\76\C1\08\02\F2\2B\64\BD\39\19\D2\46\BA\20\A1\75\58\BC\51\C1\99\EF\DE\C6\7E\80\A2\27\25\18\08\D8\CE\5B\AD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_derive_key_1025("\EF\FA\A2\45\F0\65\FB\F8\2A\C1\86\83\9A\24\97\07\C3\BD\DF\6D\3F\DD\A2\2D\1B\95\A3\C9\70\37\9B\CB\5D\31\01\3A\16\75\09\E9\06\62\73\AB\6E\21\23\BC\83\5B\40\8B\06\7D\88\F9\6A\DD\B5\50\D9\6B\68\52\DA\D3\8E\32\0B\9D\94\0F\86\DB\74\D3\98\C7\70\F4\62\11\8B\35\D2\72\4E\FA\13\DA\97\19\44\91\D9\6D\D3\7C\3C\09\CB\EF\66\59\53\F2\EE\85\EC\83\D8\8B\88\D1\15\47\A6\F9\11\C8\21\7C\CA\46\DE\FA\27\51\E7\F3\AD") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_derive_key_2048("\7B\29\45\CB\4F\EF\70\88\5C\C5\D7\8A\87\BF\6F\62\07\DD\90\1F\F2\39\20\13\51\FF\AC\04\E1\08\8A\23\E2\C1\1A\1E\BF\FC\EA\4D\80\44\78\67\B6\1B\AD\B1\38\3D\84\2D\4E\79\64\5D\48\DD\82\CC\BA\29\07\69\CA\A7\AF\8E\AA\1B\D7\8A\2A\5E\6E\94\FB\DA\B7\8D\9C\7B\74\E8\94\87\9F\6A\51\52\57\CC\F6\F9\50\56\F4\E2\53\90\F2\4F\6B\35\FF\BB\74\B7\66\20\25\69\B1\D7\97\F2\D4\BD\9D\17\52\4C\72\01\07\F9\85\F4\DD\C5\83") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_derive_key_8193("\AF\1E\03\46\E3\89\B1\7C\23\20\02\70\A6\4A\A4\E1\EA\D9\8C\61\69\5D\91\7D\E7\D5\B0\04\91\C9\B0\F1\2F\20\A0\1D\6D\62\2E\DF\3D\E0\26\A4\DB\4E\45\26\22\5D\EB\B9\3C\12\37\93\4D\71\C7\34\0B\B5\91\61\58\CB\DA\FE\9A\C3\22\54\76\B6\AB\57\A1\23\57\DB\3A\BB\AD\7A\26\C6\E6\62\90\E4\40\34\FB\08\A2\0A\8D\0E\C2\64\F3\09\99\4D\28\10\C4\9C\FB\A6\98\9D\7A\BB\09\58\97\45\9F\54\25\AD\B4\8A\BA\07\C5\FB\3C\83\C0") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3_derive_key_102400("\46\52\CF\F7\A3\F3\85\A6\10\3B\5C\26\0F\C1\59\3E\13\C7\78\DB\E6\08\EF\B0\92\FE\7E\E6\9D\F6\E9\C6\D8\3A\3E\04\1B\C3\A4\8D\F2\87\9F\4A\0A\3E\D4\0E\7C\96\1C\73\EF\F7\40\F3\11\7A\05\04\C2\DF\F4\78\6D\44\FB\17\F1\54\9E\B0\BA\58\5E\40\EC\29\BF\77\32\F0\B7\E2\86\FF\8A\CD\DC\4C\B1\E2\3B\87\FF\5D\82\4A\98\64\58\DC\C6\A0\4A\C8\39\69\B8\06\37\56\29\53\DF\51\ED\1A\7E\90\A7\92\69\24\D2\76\37\78\BE\85\60") {addr_space = 0 : i32}

  // Official BLAKE3 test_vectors.json (hash, 131-byte extended output), input lengths 0, 1, 1023, 1024, 1025, 2048, 8193, 102400.
  func.func @test_blake3_hash() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %c251 = arith.constant 251 : i64
    %maxlen = arith.constant 102400 : i64
    %in = func.call @alloc(%maxlen) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %maxlen step %c1 : i64 {
      %v = arith.remui %i, %c251 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %t2k = arith.constant 131 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t4k = arith.constant 1896 : i64
    %t3h = llvm.alloca %t4k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t5k = arith.constant 0 : i64
    %t6k = arith.constant 131 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    func.call @blake3_update(%t3h, %in, %t5k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%t3h, %t1out, %t6k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t7a = llvm.mlir.addressof @b3_hash_0 : !llvm.ptr
    %t8n = arith.constant 131 : i64
    %t9r = llvm.call @memcmp(%t1out, %t7a, %t8n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t10c = arith.cmpi eq, %t9r, %z32 : i32
    %t11idx = arith.constant 1 : i64
    %t12z = arith.cmpi eq, %fail0, %c0 : i64
    %t13nok = arith.xori %t10c, %true : i1
    %t14b = arith.andi %t12z, %t13nok : i1
    %t15fail = arith.select %t14b, %t11idx, %fail0 : i64
    %t16k = arith.constant 1 : i64
    %t17k = arith.constant 131 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    func.call @blake3_update(%t3h, %in, %t16k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%t3h, %t1out, %t17k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t18a = llvm.mlir.addressof @b3_hash_1 : !llvm.ptr
    %t19n = arith.constant 131 : i64
    %t20r = llvm.call @memcmp(%t1out, %t18a, %t19n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t21c = arith.cmpi eq, %t20r, %z32 : i32
    %t22idx = arith.constant 2 : i64
    %t23z = arith.cmpi eq, %t15fail, %c0 : i64
    %t24nok = arith.xori %t21c, %true : i1
    %t25b = arith.andi %t23z, %t24nok : i1
    %t26fail = arith.select %t25b, %t22idx, %t15fail : i64
    %t27k = arith.constant 1023 : i64
    %t28k = arith.constant 131 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    func.call @blake3_update(%t3h, %in, %t27k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%t3h, %t1out, %t28k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t29a = llvm.mlir.addressof @b3_hash_1023 : !llvm.ptr
    %t30n = arith.constant 131 : i64
    %t31r = llvm.call @memcmp(%t1out, %t29a, %t30n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t32c = arith.cmpi eq, %t31r, %z32 : i32
    %t33idx = arith.constant 3 : i64
    %t34z = arith.cmpi eq, %t26fail, %c0 : i64
    %t35nok = arith.xori %t32c, %true : i1
    %t36b = arith.andi %t34z, %t35nok : i1
    %t37fail = arith.select %t36b, %t33idx, %t26fail : i64
    %t38k = arith.constant 1024 : i64
    %t39k = arith.constant 131 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    func.call @blake3_update(%t3h, %in, %t38k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%t3h, %t1out, %t39k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t40a = llvm.mlir.addressof @b3_hash_1024 : !llvm.ptr
    %t41n = arith.constant 131 : i64
    %t42r = llvm.call @memcmp(%t1out, %t40a, %t41n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t43c = arith.cmpi eq, %t42r, %z32 : i32
    %t44idx = arith.constant 4 : i64
    %t45z = arith.cmpi eq, %t37fail, %c0 : i64
    %t46nok = arith.xori %t43c, %true : i1
    %t47b = arith.andi %t45z, %t46nok : i1
    %t48fail = arith.select %t47b, %t44idx, %t37fail : i64
    %t49k = arith.constant 1025 : i64
    %t50k = arith.constant 131 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    func.call @blake3_update(%t3h, %in, %t49k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%t3h, %t1out, %t50k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t51a = llvm.mlir.addressof @b3_hash_1025 : !llvm.ptr
    %t52n = arith.constant 131 : i64
    %t53r = llvm.call @memcmp(%t1out, %t51a, %t52n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t54c = arith.cmpi eq, %t53r, %z32 : i32
    %t55idx = arith.constant 5 : i64
    %t56z = arith.cmpi eq, %t48fail, %c0 : i64
    %t57nok = arith.xori %t54c, %true : i1
    %t58b = arith.andi %t56z, %t57nok : i1
    %t59fail = arith.select %t58b, %t55idx, %t48fail : i64
    %t60k = arith.constant 2048 : i64
    %t61k = arith.constant 131 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    func.call @blake3_update(%t3h, %in, %t60k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%t3h, %t1out, %t61k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t62a = llvm.mlir.addressof @b3_hash_2048 : !llvm.ptr
    %t63n = arith.constant 131 : i64
    %t64r = llvm.call @memcmp(%t1out, %t62a, %t63n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t65c = arith.cmpi eq, %t64r, %z32 : i32
    %t66idx = arith.constant 6 : i64
    %t67z = arith.cmpi eq, %t59fail, %c0 : i64
    %t68nok = arith.xori %t65c, %true : i1
    %t69b = arith.andi %t67z, %t68nok : i1
    %t70fail = arith.select %t69b, %t66idx, %t59fail : i64
    %t71k = arith.constant 8193 : i64
    %t72k = arith.constant 131 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    func.call @blake3_update(%t3h, %in, %t71k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%t3h, %t1out, %t72k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t73a = llvm.mlir.addressof @b3_hash_8193 : !llvm.ptr
    %t74n = arith.constant 131 : i64
    %t75r = llvm.call @memcmp(%t1out, %t73a, %t74n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t76c = arith.cmpi eq, %t75r, %z32 : i32
    %t77idx = arith.constant 7 : i64
    %t78z = arith.cmpi eq, %t70fail, %c0 : i64
    %t79nok = arith.xori %t76c, %true : i1
    %t80b = arith.andi %t78z, %t79nok : i1
    %t81fail = arith.select %t80b, %t77idx, %t70fail : i64
    %t82k = arith.constant 102400 : i64
    %t83k = arith.constant 131 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    func.call @blake3_update(%t3h, %in, %t82k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_finalize(%t3h, %t1out, %t83k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t84a = llvm.mlir.addressof @b3_hash_102400 : !llvm.ptr
    %t85n = arith.constant 131 : i64
    %t86r = llvm.call @memcmp(%t1out, %t84a, %t85n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t87c = arith.cmpi eq, %t86r, %z32 : i32
    %t88idx = arith.constant 8 : i64
    %t89z = arith.cmpi eq, %t81fail, %c0 : i64
    %t90nok = arith.xori %t87c, %true : i1
    %t91b = arith.andi %t89z, %t90nok : i1
    %t92fail = arith.select %t91b, %t88idx, %t81fail : i64
    func.call @free(%in) : (!llvm.ptr) -> ()
    return %t92fail : i64
  }

  // Official BLAKE3 test_vectors.json (derive_key, 131-byte extended output), input lengths 0, 1, 1023, 1024, 1025, 2048, 8193, 102400.
  func.func @test_blake3_derive_key() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %c251 = arith.constant 251 : i64
    %maxlen = arith.constant 102400 : i64
    %in = func.call @alloc(%maxlen) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %maxlen step %c1 : i64 {
      %v = arith.remui %i, %c251 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %t2k = arith.constant 131 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t3k = arith.constant 0 : i64
    %t4k = arith.constant 131 : i64
    %t5a = llvm.mlir.addressof @b3_context : !llvm.ptr
    %t6k = arith.constant 47 : i64
    func.call @blake3_derive_key(%t5a, %t6k, %in, %t3k, %t1out, %t4k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t7a = llvm.mlir.addressof @b3_derive_key_0 : !llvm.ptr
    %t8n = arith.constant 131 : i64
    %t9r = llvm.call @memcmp(%t1out, %t7a, %t8n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t10c = arith.cmpi eq, %t9r, %z32 : i32
    %t11idx = arith.constant 1 : i64
    %t12z = arith.cmpi eq, %fail0, %c0 : i64
    %t13nok = arith.xori %t10c, %true : i1
    %t14b = arith.andi %t12z, %t13nok : i1
    %t15fail = arith.select %t14b, %t11idx, %fail0 : i64
    %t16k = arith.constant 1 : i64
    %t17k = arith.constant 131 : i64
    %t18a = llvm.mlir.addressof @b3_context : !llvm.ptr
    %t19k = arith.constant 47 : i64
    func.call @blake3_derive_key(%t18a, %t19k, %in, %t16k, %t1out, %t17k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t20a = llvm.mlir.addressof @b3_derive_key_1 : !llvm.ptr
    %t21n = arith.constant 131 : i64
    %t22r = llvm.call @memcmp(%t1out, %t20a, %t21n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t23c = arith.cmpi eq, %t22r, %z32 : i32
    %t24idx = arith.constant 2 : i64
    %t25z = arith.cmpi eq, %t15fail, %c0 : i64
    %t26nok = arith.xori %t23c, %true : i1
    %t27b = arith.andi %t25z, %t26nok : i1
    %t28fail = arith.select %t27b, %t24idx, %t15fail : i64
    %t29k = arith.constant 1023 : i64
    %t30k = arith.constant 131 : i64
    %t31a = llvm.mlir.addressof @b3_context : !llvm.ptr
    %t32k = arith.constant 47 : i64
    func.call @blake3_derive_key(%t31a, %t32k, %in, %t29k, %t1out, %t30k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t33a = llvm.mlir.addressof @b3_derive_key_1023 : !llvm.ptr
    %t34n = arith.constant 131 : i64
    %t35r = llvm.call @memcmp(%t1out, %t33a, %t34n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t36c = arith.cmpi eq, %t35r, %z32 : i32
    %t37idx = arith.constant 3 : i64
    %t38z = arith.cmpi eq, %t28fail, %c0 : i64
    %t39nok = arith.xori %t36c, %true : i1
    %t40b = arith.andi %t38z, %t39nok : i1
    %t41fail = arith.select %t40b, %t37idx, %t28fail : i64
    %t42k = arith.constant 1024 : i64
    %t43k = arith.constant 131 : i64
    %t44a = llvm.mlir.addressof @b3_context : !llvm.ptr
    %t45k = arith.constant 47 : i64
    func.call @blake3_derive_key(%t44a, %t45k, %in, %t42k, %t1out, %t43k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t46a = llvm.mlir.addressof @b3_derive_key_1024 : !llvm.ptr
    %t47n = arith.constant 131 : i64
    %t48r = llvm.call @memcmp(%t1out, %t46a, %t47n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t49c = arith.cmpi eq, %t48r, %z32 : i32
    %t50idx = arith.constant 4 : i64
    %t51z = arith.cmpi eq, %t41fail, %c0 : i64
    %t52nok = arith.xori %t49c, %true : i1
    %t53b = arith.andi %t51z, %t52nok : i1
    %t54fail = arith.select %t53b, %t50idx, %t41fail : i64
    %t55k = arith.constant 1025 : i64
    %t56k = arith.constant 131 : i64
    %t57a = llvm.mlir.addressof @b3_context : !llvm.ptr
    %t58k = arith.constant 47 : i64
    func.call @blake3_derive_key(%t57a, %t58k, %in, %t55k, %t1out, %t56k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t59a = llvm.mlir.addressof @b3_derive_key_1025 : !llvm.ptr
    %t60n = arith.constant 131 : i64
    %t61r = llvm.call @memcmp(%t1out, %t59a, %t60n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t62c = arith.cmpi eq, %t61r, %z32 : i32
    %t63idx = arith.constant 5 : i64
    %t64z = arith.cmpi eq, %t54fail, %c0 : i64
    %t65nok = arith.xori %t62c, %true : i1
    %t66b = arith.andi %t64z, %t65nok : i1
    %t67fail = arith.select %t66b, %t63idx, %t54fail : i64
    %t68k = arith.constant 2048 : i64
    %t69k = arith.constant 131 : i64
    %t70a = llvm.mlir.addressof @b3_context : !llvm.ptr
    %t71k = arith.constant 47 : i64
    func.call @blake3_derive_key(%t70a, %t71k, %in, %t68k, %t1out, %t69k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t72a = llvm.mlir.addressof @b3_derive_key_2048 : !llvm.ptr
    %t73n = arith.constant 131 : i64
    %t74r = llvm.call @memcmp(%t1out, %t72a, %t73n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t75c = arith.cmpi eq, %t74r, %z32 : i32
    %t76idx = arith.constant 6 : i64
    %t77z = arith.cmpi eq, %t67fail, %c0 : i64
    %t78nok = arith.xori %t75c, %true : i1
    %t79b = arith.andi %t77z, %t78nok : i1
    %t80fail = arith.select %t79b, %t76idx, %t67fail : i64
    %t81k = arith.constant 8193 : i64
    %t82k = arith.constant 131 : i64
    %t83a = llvm.mlir.addressof @b3_context : !llvm.ptr
    %t84k = arith.constant 47 : i64
    func.call @blake3_derive_key(%t83a, %t84k, %in, %t81k, %t1out, %t82k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t85a = llvm.mlir.addressof @b3_derive_key_8193 : !llvm.ptr
    %t86n = arith.constant 131 : i64
    %t87r = llvm.call @memcmp(%t1out, %t85a, %t86n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t88c = arith.cmpi eq, %t87r, %z32 : i32
    %t89idx = arith.constant 7 : i64
    %t90z = arith.cmpi eq, %t80fail, %c0 : i64
    %t91nok = arith.xori %t88c, %true : i1
    %t92b = arith.andi %t90z, %t91nok : i1
    %t93fail = arith.select %t92b, %t89idx, %t80fail : i64
    %t94k = arith.constant 102400 : i64
    %t95k = arith.constant 131 : i64
    %t96a = llvm.mlir.addressof @b3_context : !llvm.ptr
    %t97k = arith.constant 47 : i64
    func.call @blake3_derive_key(%t96a, %t97k, %in, %t94k, %t1out, %t95k) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %t98a = llvm.mlir.addressof @b3_derive_key_102400 : !llvm.ptr
    %t99n = arith.constant 131 : i64
    %t100r = llvm.call @memcmp(%t1out, %t98a, %t99n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t101c = arith.cmpi eq, %t100r, %z32 : i32
    %t102idx = arith.constant 8 : i64
    %t103z = arith.cmpi eq, %t93fail, %c0 : i64
    %t104nok = arith.xori %t101c, %true : i1
    %t105b = arith.andi %t103z, %t104nok : i1
    %t106fail = arith.select %t105b, %t102idx, %t93fail : i64
    func.call @free(%in) : (!llvm.ptr) -> ()
    return %t106fail : i64
  }

  // Official vectors (hash) for 8193 and 102400 bytes fed in irregular chunks (sizes 1, 251, ... mod 997), and the 32-byte one-shot digest.
  func.func @test_blake3_streaming() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %fail0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %c251 = arith.constant 251 : i64
    %maxlen = arith.constant 102400 : i64
    %in = func.call @alloc(%maxlen) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %maxlen step %c1 : i64 {
      %v = arith.remui %i, %c251 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %t2k = arith.constant 131 : i64
    %t1out = llvm.alloca %t2k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %t4k = arith.constant 1896 : i64
    %t3h = llvm.alloca %t4k x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %c997 = arith.constant 997 : i64
    %t5k = arith.constant 8193 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    %t6w:2 = scf.while (%off = %c0, %step = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %off, %t5k : i64
      scf.condition(%more) %off, %step : i64, i64
    } do {
    ^bb0(%off: i64, %step: i64):
      %left = arith.subi %t5k, %off : i64
      %n = arith.minui %step, %left : i64
      %p = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @blake3_update(%t3h, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %off2 = arith.addi %off, %n : i64
      %s1 = arith.muli %step, %c251 : i64
      %step2 = arith.remui %s1, %c997 : i64
      scf.yield %off2, %step2 : i64, i64
    }
    %t7k = arith.constant 131 : i64
    func.call @blake3_finalize(%t3h, %t1out, %t7k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t8a = llvm.mlir.addressof @b3_hash_8193 : !llvm.ptr
    %t9n = arith.constant 131 : i64
    %t10r = llvm.call @memcmp(%t1out, %t8a, %t9n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t11c = arith.cmpi eq, %t10r, %z32 : i32
    %t12idx = arith.constant 1 : i64
    %t13z = arith.cmpi eq, %fail0, %c0 : i64
    %t14nok = arith.xori %t11c, %true : i1
    %t15b = arith.andi %t13z, %t14nok : i1
    %t16fail = arith.select %t15b, %t12idx, %fail0 : i64
    func.call @blake3_digest(%t1out, %in, %t5k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t17a = llvm.mlir.addressof @b3_hash_8193 : !llvm.ptr
    %t18n = arith.constant 32 : i64
    %t19r = llvm.call @memcmp(%t1out, %t17a, %t18n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t20c = arith.cmpi eq, %t19r, %z32 : i32
    %t21idx = arith.constant 2 : i64
    %t22z = arith.cmpi eq, %t16fail, %c0 : i64
    %t23nok = arith.xori %t20c, %true : i1
    %t24b = arith.andi %t22z, %t23nok : i1
    %t25fail = arith.select %t24b, %t21idx, %t16fail : i64
    %t26k = arith.constant 102400 : i64
    func.call @blake3_init(%t3h) : (!llvm.ptr) -> ()
    %t27w:2 = scf.while (%off = %c0, %step = %c1) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %off, %t26k : i64
      scf.condition(%more) %off, %step : i64, i64
    } do {
    ^bb0(%off: i64, %step: i64):
      %left = arith.subi %t26k, %off : i64
      %n = arith.minui %step, %left : i64
      %p = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @blake3_update(%t3h, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %off2 = arith.addi %off, %n : i64
      %s1 = arith.muli %step, %c251 : i64
      %step2 = arith.remui %s1, %c997 : i64
      scf.yield %off2, %step2 : i64, i64
    }
    %t28k = arith.constant 131 : i64
    func.call @blake3_finalize(%t3h, %t1out, %t28k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t29a = llvm.mlir.addressof @b3_hash_102400 : !llvm.ptr
    %t30n = arith.constant 131 : i64
    %t31r = llvm.call @memcmp(%t1out, %t29a, %t30n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t32c = arith.cmpi eq, %t31r, %z32 : i32
    %t33idx = arith.constant 3 : i64
    %t34z = arith.cmpi eq, %t25fail, %c0 : i64
    %t35nok = arith.xori %t32c, %true : i1
    %t36b = arith.andi %t34z, %t35nok : i1
    %t37fail = arith.select %t36b, %t33idx, %t25fail : i64
    func.call @blake3_digest(%t1out, %in, %t26k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %t38a = llvm.mlir.addressof @b3_hash_102400 : !llvm.ptr
    %t39n = arith.constant 32 : i64
    %t40r = llvm.call @memcmp(%t1out, %t38a, %t39n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %t41c = arith.cmpi eq, %t40r, %z32 : i32
    %t42idx = arith.constant 4 : i64
    %t43z = arith.cmpi eq, %t37fail, %c0 : i64
    %t44nok = arith.xori %t41c, %true : i1
    %t45b = arith.andi %t43z, %t44nok : i1
    %t46fail = arith.select %t45b, %t42idx, %t37fail : i64
    func.call @free(%in) : (!llvm.ptr) -> ()
    return %t46fail : i64
  }

  func.func @test_blake3_tree() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %c251 = arith.constant 251 : i64
    %c1000 = arith.constant 1000 : i64
    %c1896 = arith.constant 1896 : i64
    %n = arith.constant 1049353 : i64
    %buf = func.call @alloc(%n) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = arith.remui %i, %c251 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %one = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %str = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %h = llvm.alloca %c1896 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blake3_digest(%one, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake3_init(%h) : (!llvm.ptr) -> ()
    scf.for %off = %c0 to %n step %c1000 : i64 {
      %left = arith.subi %n, %off : i64
      %k = arith.minui %left, %c1000 : i64
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @blake3_update(%h, %p, %k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @blake3_finalize(%h, %str, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d1 = llvm.call @memcmp(%one, %str, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    // derive_key over 300000 bytes: one-shot against streamed.
    %ctx = llvm.mlir.addressof @b3_context : !llvm.ptr
    %clen = arith.constant 47 : i64
    %m = arith.constant 300000 : i64
    func.call @blake3_derive_key(%ctx, %clen, %buf, %m, %one, %c32) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> ()
    func.call @blake3_init_derive_key(%h, %ctx, %clen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    scf.for %off = %c0 to %m step %c1000 : i64 {
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @blake3_update(%h, %p, %c1000) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @blake3_finalize(%h, %str, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d2 = llvm.call @memcmp(%one, %str, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    func.call @free(%buf) : (!llvm.ptr) -> ()
    %z = arith.constant 0 : i32
    %e1 = arith.cmpi ne, %d1, %z : i32
    %e2 = arith.cmpi ne, %d2, %z : i32
    %c2 = arith.constant 2 : i64
    %r1 = arith.select %e2, %c2, %c0 : i64
    %r = arith.select %e1, %c1, %r1 : i64
    return %r : i64
  }

  // Official test_vectors.json keyed_hash (key "whats the Elvish word for
  // friend", first 32 output bytes) for the eight lengths above through
  // blake3_keyed_hash (1..8), then the 102400-byte input streamed in
  // 1000-byte pieces through blake3_init_keyed (9).
  llvm.mlir.global internal constant @b3k_key("\77\68\61\74\73\20\74\68\65\20\45\6C\76\69\73\68\20\77\6F\72\64\20\66\6F\72\20\66\72\69\65\6E\64") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b3k_len(dense<[0, 1, 1023, 1024, 1025, 2048, 8193, 102400]> : tensor<8xi64>) : !llvm.array<8 x i64>
  llvm.mlir.global internal constant @b3k_out("\92\B2\B7\56\04\ED\3C\76\1F\9D\6F\62\39\2C\8A\92\27\AD\0E\A3\F0\95\73\E7\83\F1\49\8A\4E\D6\0D\26\6D\78\78\DF\FF\2F\48\56\35\D3\90\13\27\8A\E1\4F\14\54\B8\C0\A3\A2\D3\4B\C1\AB\38\22\8A\80\C9\5B\C9\51\EC\DF\03\28\8D\0F\CC\96\EE\34\13\56\3D\8A\6D\35\89\54\7F\2C\2F\B3\6D\97\86\47\0F\1B\9D\6E\75\C4\6F\6F\3D\9E\B4\F5\5E\CA\AE\E4\80\DB\73\2E\6C\21\05\54\6F\1E\67\50\03\68\7C\31\71\9C\7B\A4\35\7D\C5\5D\E0\C7\E3\82\C9\00\FD\6E\32\0A\CC\04\14\6B\E0\1D\B6\A8\CE\72\10\B7\18\9B\D6\64\EA\69\87\9C\F1\FA\2E\A0\E7\91\26\CB\10\63\61\7A\05\B6\AD\9D\0B\69\6D\0D\75\7C\F0\53\43\9F\60\A9\9D\D1\95\4A\2A\75\42\0C\8D\65\47\E3\BA\5B\98\D9\63\E6\FA\64\91\AD\DC\8C\02\31\89\CC\51\98\21\B4\A1\F5\1C\35\D1\A5\81\10\83\FD\71\19\F5\D5\D1\BA\02\7B\4D\01\C0\C6\C4\9F\B6\FF\2C\F7\53\93\EA\5D\B4\A7") {addr_space = 0 : i32}

  func.func @test_blake3_keyed_hash() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c251 = arith.constant 251 : i64
    %c1000 = arith.constant 1000 : i64
    %c1896 = arith.constant 1896 : i64
    %max = arith.constant 102400 : i64
    %z = arith.constant 0 : i32
    %key = llvm.mlir.addressof @b3k_key : !llvm.ptr
    %lens = llvm.mlir.addressof @b3k_len : !llvm.ptr
    %want = llvm.mlir.addressof @b3k_out : !llvm.ptr
    %in = func.call @alloc(%max) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %max step %c1 : i64 {
      %v = arith.remui %i, %c251 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %out = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %f1 = scf.for %i = %c0 to %c8 step %c1 iter_args(%f = %c0) -> (i64) : i64 {
      %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %lp : !llvm.ptr -> i64
      func.call @blake3_keyed_hash(%out, %key, %in, %n) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      %off = arith.muli %i, %c32 : i64
      %wp = llvm.getelementptr %want[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d = llvm.call @memcmp(%out, %wp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %bad = arith.cmpi ne, %d, %z : i32
      %first = arith.cmpi eq, %f, %c0 : i64
      %set = arith.andi %bad, %first : i1
      %idx = arith.addi %i, %c1 : i64
      %nf = arith.select %set, %idx, %f : i64
      scf.yield %nf : i64
    }
    %h = llvm.alloca %c1896 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blake3_init_keyed(%h, %key) : (!llvm.ptr, !llvm.ptr) -> ()
    scf.for %off = %c0 to %max step %c1000 : i64 {
      %p = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %left = arith.subi %max, %off : i64
      %short = arith.cmpi ult, %left, %c1000 : i64
      %n = arith.select %short, %left, %c1000 : i64
      func.call @blake3_update(%h, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @blake3_finalize(%h, %out, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %w8 = arith.constant 224 : i64
    %wp8 = llvm.getelementptr %want[%w8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d9 = llvm.call @memcmp(%out, %wp8, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    func.call @free(%in) : (!llvm.ptr) -> ()
    %bad9 = arith.cmpi ne, %d9, %z : i32
    %ok1 = arith.cmpi eq, %f1, %c0 : i64
    %set9 = arith.andi %bad9, %ok1 : i1
    %c9 = arith.constant 9 : i64
    %r = arith.select %set9, %c9, %f1 : i64
    return %r : i64
  }
}
