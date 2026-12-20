// The LZ4 frame form of lz4_encode / lz4_decode (guest/lib/compress/lz4.mlir:
// independent @LZ4_BLOCK-byte blocks, one task each, from @LZ4_FRAME_MIN
// bytes on; frames decoded block-parallel) and its timings.
//
// test_lz4_frame: 2-bit text and random bytes, at level 1 of
//   max(3 MiB, @LZ4_DEC_PAR_MIN) + 4321 bytes, at level 9 of 3 MiB +
//   4321: a frame (magic 0x184D2204, FLG 0x68, BD of the block size,
//   Content_Size, header checksum) that is byte-identical when encoded
//   with preemption disabled (the blocks in a loop), random input in raw
//   blocks (size word bit 31), decoding to the input both in parallel
//   and with preemption disabled.  An input one byte below @LZ4_FRAME_MIN
//   stays a bare block.  Errors (-1): a too small output,
//   a truncated frame, a bad header checksum, a block size word above the
//   block maximum, a Content_Size that disagrees (header checksum fixed).
// test_lz4_frame_reference: frames of the reference lz4 v1.11.1 over
//   ((i mod 251) xor (i >> 18)) bytes: @f_linked = `lz4 -9 -B4 -BD -BX
//   --content-size` of 200000 bytes (linked 64 KiB blocks, block and
//   content checksums), @f_indep = `lz4 -1 -B5 -BX --no-frame-crc` of
//   1200000 bytes (independent 256 KiB blocks with block checksums).  Both
//   decode exactly in parallel and serially; the linked frame twice with a
//   skippable frame between them decodes to the content twice; a flipped
//   block checksum byte, content checksum byte or block data byte fails.
// test_lz4_par_bench: 64 KiB .. 16 MiB of 2-bit text at level 1,
//   encode and decode, serial (preemption disabled: the same blocks in a
//   loop, below @LZ4_FRAME_MIN the single block) against parallel.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @lz4_encode(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @lz4_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @xxh32(!llvm.ptr, i64, i32) -> i32
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_best3_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_best3_serial_ns(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @t_bench_line(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  llvm.mlir.global internal constant @n_enc("lz4_encode\00")
  llvm.mlir.global internal constant @n_dec("lz4_decode\00")
  llvm.mlir.global internal constant @f_linked("\04\22M\18\5C@@\0D\03\00\00\00\00\00\DC\05\02\00\00\FF\EC\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F !\22#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\5C]^_`abcdefghijklmnopqrstuvwxyz{|}~\7F\80\81\82\83\84\85\86\87\88\89\8A\8B\8C\8D\8E\8F\90\91\92\93\94\95\96\97\98\99\9A\9B\9C\9D\9E\9F\A0\A1\A2\A3\A4\A5\A6\A7\A8\A9\AA\AB\AC\AD\AE\AF\B0\B1\B2\B3\B4\B5\B6\B7\B8\B9\BA\BB\BC\BD\BE\BF\C0\C1\C2\C3\C4\C5\C6\C7\C8\C9\CA\CB\CC\CD\CE\CF\D0\D1\D2\D3\D4\D5\D6\D7\D8\D9\DA\DB\DC\DD\DE\DF\E0\E1\E2\E3\E4\E5\E6\E7\E8\E9\EA\EB\EC\ED\EE\EF\F0\F1\F2\F3\F4\F5\F6\F7\F8\F9\FA\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\ECP\14\15\16\17\18\8C+\AF-\0A\01\00\00\0F\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\E8P-./01H\B9\E2k\0A\01\00\00\0F\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\E8PFGHIJ\8A\E49p\17\00\00\00\0F\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF5P\C7\C8\C9\CA\CB\CA\B5\0A\AF\00\00\00\00\09):\A7")
  llvm.mlir.global internal constant @f_indep("\04\22M\18pP\84\08\05\00\00\FF\EC\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F\10\11\12\13\14\15\16\17\18\19\1A\1B\1C\1D\1E\1F !\22#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\5C]^_`abcdefghijklmnopqrstuvwxyz{|}~\7F\80\81\82\83\84\85\86\87\88\89\8A\8B\8C\8D\8E\8F\90\91\92\93\94\95\96\97\98\99\9A\9B\9C\9D\9E\9F\A0\A1\A2\A3\A4\A5\A6\A7\A8\A9\AA\AB\AC\AD\AE\AF\B0\B1\B2\B3\B4\B5\B6\B7\B8\B9\BA\BB\BC\BD\BE\BF\C0\C1\C2\C3\C4\C5\C6\C7\C8\C9\CA\CB\CC\CD\CE\CF\D0\D1\D2\D3\D4\D5\D6\D7\D8\D9\DA\DB\DC\DD\DE\DF\E0\E1\E2\E3\E4\E5\E6\E7\E8\E9\EA\EB\EC\ED\EE\EF\F0\F1\F2\F3\F4\F5\F6\F7\F8\F9\FA\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\EFP_`abcg\E9\9AO\08\05\00\00\FF\ECedgfihkjmlonqpsrutwvyx{z}|\7F~\81\80\83\82\85\84\87\86\89\88\8B\8A\8D\8C\8F\8E\91\90\93\92\95\94\97\96\99\98\9B\9A\9D\9C\9F\9E\A1\A0\A3\A2\A5\A4\A7\A6\A9\A8\AB\AA\AD\AC\AF\AE\B1\B0\B3\B2\B5\B4\B7\B6\B9\B8\BB\BA\BD\BC\BF\BE\C1\C0\C3\C2\C5\C4\C7\C6\C9\C8\CB\CA\CD\CC\CF\CE\D1\D0\D3\D2\D5\D4\D7\D6\D9\D8\DB\DA\DD\DC\DF\DE\E1\E0\E3\E2\E5\E4\E7\E6\E9\E8\EB\EA\ED\EC\EF\EE\F1\F0\F3\F2\F5\F4\F7\F6\F9\F8\FB\01\00\03\02\05\04\07\06\09\08\0B\0A\0D\0C\0F\0E\11\10\13\12\15\14\17\16\19\18\1B\1A\1D\1C\1F\1E! #\22%$'&)(+*-,/.1032547698;:=<?>A@CBEDGFIHKJMLONQPSRUTWVYX[Z]\5C_^a`cb\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\EFP\C2\C5\C4\C7\C6\BA\F5\CA\D3\08\05\00\00\FF\EC\CA\CB\C8\C9\CE\CF\CC\CD\D2\D3\D0\D1\D6\D7\D4\D5\DA\DB\D8\D9\DE\DF\DC\DD\E2\E3\E0\E1\E6\E7\E4\E5\EA\EB\E8\E9\EE\EF\EC\ED\F2\F3\F0\F1\F6\F7\F4\F5\FA\FB\F8\02\03\00\01\06\07\04\05\0A\0B\08\09\0E\0F\0C\0D\12\13\10\11\16\17\14\15\1A\1B\18\19\1E\1F\1C\1D\22# !&'$%*+()./,-23016745:;89>?<=BC@AFGDEJKHINOLMRSPQVWTUZ[XY^_\5C]bc`afgdejkhinolmrspqvwtuz{xy~\7F|}\82\83\80\81\86\87\84\85\8A\8B\88\89\8E\8F\8C\8D\92\93\90\91\96\97\94\95\9A\9B\98\99\9E\9F\9C\9D\A2\A3\A0\A1\A6\A7\A4\A5\AA\AB\A8\A9\AE\AF\AC\AD\B2\B3\B0\B1\B6\B7\B4\B5\BA\BB\B8\B9\BE\BF\BC\BD\C2\C3\C0\C1\C6\C7\C4\C5\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\EFP./,-2D\B7\AB\E8\08\05\00\00\FF\EC2107654;:98?>=<CBA@GFEDKJIHONMLSRQPWVUT[ZYX_^]\5Ccba`gfedkjihonmlsrqpwvut{zyx\7F~}|\83\82\81\80\87\86\85\84\8B\8A\89\88\8F\8E\8D\8C\93\92\91\90\97\96\95\94\9B\9A\99\98\9F\9E\9D\9C\A3\A2\A1\A0\A7\A6\A5\A4\AB\AA\A9\A8\AF\AE\AD\AC\B3\B2\B1\B0\B7\B6\B5\B4\BB\BA\B9\B8\BF\BE\BD\BC\C3\C2\C1\C0\C7\C6\C5\C4\CB\CA\C9\C8\CF\CE\CD\CC\D3\D2\D1\D0\D7\D6\D5\D4\DB\DA\D9\D8\DF\DE\DD\DC\E3\E2\E1\E0\E7\E6\E5\E4\EB\EA\E9\E8\EF\EE\ED\EC\F3\F2\F1\F0\F7\F6\F5\F4\FB\FA\F9\03\02\01\00\07\06\05\04\0B\0A\09\08\0F\0E\0D\0C\13\12\11\10\17\16\15\14\1B\1A\19\18\1F\1E\1D\1C#\22! '&%$+*)(/.-,3\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\EFP\93\92\91\90\97\FD\F2o\B7V\03\00\00\FF\EC\91\92\93\9C\9D\9E\9F\98\99\9A\9B\A4\A5\A6\A7\A0\A1\A2\A3\AC\AD\AE\AF\A8\A9\AA\AB\B4\B5\B6\B7\B0\B1\B2\B3\BC\BD\BE\BF\B8\B9\BA\BB\C4\C5\C6\C7\C0\C1\C2\C3\CC\CD\CE\CF\C8\C9\CA\CB\D4\D5\D6\D7\D0\D1\D2\D3\DC\DD\DE\DF\D8\D9\DA\DB\E4\E5\E6\E7\E0\E1\E2\E3\EC\ED\EE\EF\E8\E9\EA\EB\F4\F5\F6\F7\F0\F1\F2\F3\FC\FD\FE\04\05\06\07\00\01\02\03\0C\0D\0E\0F\08\09\0A\0B\14\15\16\17\10\11\12\13\1C\1D\1E\1F\18\19\1A\1B$%&' !\22#,-./()*+45670123<=>?89:;DEFG@ABCLMNOHIJKTUVWPQRS\5C]^_XYZ[defg`abclmnohijktuvwpqrs|}~\7Fxyz{\84\85\86\87\80\81\82\83\8C\8D\8E\8F\88\89\8A\8B\94\95\96\97\90\FB\00\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\BDP\D3\DC\DD\DE\DF\FE\1DSn\00\00\00\00")

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @st8(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %a : i8, !llvm.ptr
    return
  }
  func.func private @rd32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a {alignment = 1 : i64} : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }
  func.func private @wr32(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i32
    llvm.store %t, %a {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }
  func.func private @flip(%p: !llvm.ptr, %i: i64) {
    %c1 = arith.constant 1 : i64
    %v = func.call @ld8(%p, %i) : (!llvm.ptr, i64) -> i64
    %x = arith.xori %v, %c1 : i64
    func.call @st8(%p, %i, %x) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  // ((i mod 251) xor (i >> 18)) & 255, the reference frames' content.
  func.func private @pat(%p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c18 = arith.constant 18 : i64
    %c251 = arith.constant 251 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %m = arith.remui %i, %c251 : i64
      %h = arith.shrui %i, %c18 : i64
      %v = arith.xori %m, %h : i64
      func.call @st8(%p, %i, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // n bytes 'a'..'d' (2 bits of entropy each: compressible text).
  func.func private @text4(%p: !llvm.ptr, %n: i64, %seed: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c97 = arith.constant 97 : i64
    func.call @t_fill_bytes(%p, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c0 to %n step %c1 : i64 {
      %v = func.call @ld8(%p, %i) : (!llvm.ptr, i64) -> i64
      %b = arith.andi %v, %c3 : i64
      %t = arith.addi %b, %c97 : i64
      func.call @st8(%p, %i, %t) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func private @enc_serial(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64, %lv: i64) -> i64 {
    llvm.call @preempt_disable() : () -> ()
    %r = llvm.call @lz4_encode(%dst, %cap, %src, %n, %lv) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    return %r : i64
  }
  func.func private @dec_serial(%dst: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %n: i64) -> i64 {
    llvm.call @preempt_disable() : () -> ()
    %r = llvm.call @lz4_decode(%dst, %cap, %src, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @preempt_enable() : () -> ()
    return %r : i64
  }

  // lz4_decode of src[0, len) into back (cap bytes) both in parallel and
  // serially: 0 when both give want bytes equal to ref, else code.
  func.func private @dec_both(%back: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %ref: !llvm.ptr, %want: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d1 = llvm.call @lz4_decode(%back, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x1 = func.call @t_expect_eq(%c0, %d1, %want, %code) : (i64, i64, i64, i64) -> i64
    %ok1 = func.call @t_memeq(%back, %ref, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x2 = func.call @t_expect(%x1, %ok1, %code) : (i64, i1, i64) -> i64
    %d2 = func.call @dec_serial(%back, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %code1 = arith.addi %code, %c1 : i64
    %x3 = func.call @t_expect_eq(%x2, %d2, %want, %code1) : (i64, i64, i64, i64) -> i64
    %ok2 = func.call @t_memeq(%back, %ref, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x4 = func.call @t_expect(%x3, %ok2, %code1) : (i64, i1, i64) -> i64
    return %x4 : i64
  }

  // Both decoders fail (-1) on src[0, len): 0, else code.
  func.func private @dec_fails(%back: !llvm.ptr, %cap: i64, %src: !llvm.ptr, %len: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %d1 = llvm.call @lz4_decode(%back, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %d2 = func.call @dec_serial(%back, %cap, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %x1 = func.call @t_expect_eq(%c0, %d1, %cm1, %code) : (i64, i64, i64, i64) -> i64
    %x2 = func.call @t_expect_eq(%x1, %d2, %cm1, %code) : (i64, i64, i64, i64) -> i64
    return %x2 : i64
  }

  // The frame checks of test_lz4_frame for one input and level; codes
  // from base.
  func.func private @frame_case(%src: !llvm.ptr, %n: i64, %lv: i64, %random: i1, %base: i64) -> i64 {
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
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c31 = arith.constant 31 : i64
    %c255 = arith.constant 255 : i64
    %cm1 = arith.constant -1 : i64
    %cmagic = arith.constant 407708164 : i64
    %cflg = arith.constant 104 : i64
    %cbig = arith.constant 2147483647 : i64
    %z32 = arith.constant 0 : i32
    %blk = layout.constant @LZ4_BLOCK
    %n64 = arith.shrui %n, %c6 : i64
    %cap0 = arith.addi %n, %n64 : i64
    %cap = arith.addi %cap0, %blk : i64
    %a = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %b = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %la = llvm.call @lz4_encode(%a, %cap, %src, %n, %lv) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %lb = func.call @enc_serial(%b, %cap, %src, %n, %lv) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %pos = arith.cmpi sgt, %la, %c15 : i64
    %e1 = arith.addi %base, %c1 : i64
    %x1 = func.call @t_expect(%c0, %pos, %e1) : (i64, i1, i64) -> i64
    %e2 = arith.addi %base, %c2 : i64
    %x2 = func.call @t_expect_eq(%x1, %lb, %la, %e2) : (i64, i64, i64, i64) -> i64
    %same = func.call @t_memeq(%a, %b, %la) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %x3 = func.call @t_expect(%x2, %same, %e2) : (i64, i1, i64) -> i64
    // Header: magic, FLG, BD, Content_Size, HC.
    %e3 = arith.addi %base, %c3 : i64
    %mg = func.call @rd32(%a, %c0) : (!llvm.ptr, i64) -> i64
    %x4 = func.call @t_expect_eq(%x3, %mg, %cmagic, %e3) : (i64, i64, i64, i64) -> i64
    %flg = func.call @ld8(%a, %c4) : (!llvm.ptr, i64) -> i64
    %x5 = func.call @t_expect_eq(%x4, %flg, %cflg, %e3) : (i64, i64, i64, i64) -> i64
    %lg = math.cttz %blk : i64
    %lg8 = arith.subi %lg, %c8 : i64
    %bid = arith.shrui %lg8, %c1 : i64
    %bdw = arith.shli %bid, %c4 : i64
    %bd = func.call @ld8(%a, %c5) : (!llvm.ptr, i64) -> i64
    %x6 = func.call @t_expect_eq(%x5, %bd, %bdw, %e3) : (i64, i64, i64, i64) -> i64
    %pcs = llvm.getelementptr %a[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cs = llvm.load %pcs {alignment = 1 : i64} : !llvm.ptr -> i64
    %x7 = func.call @t_expect_eq(%x6, %cs, %n, %e3) : (i64, i64, i64, i64) -> i64
    %pfl = llvm.getelementptr %a[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h = llvm.call @xxh32(%pfl, %c10, %z32) : (!llvm.ptr, i64, i32) -> i32
    %h64 = arith.extui %h : i32 to i64
    %h8 = arith.shrui %h64, %c8 : i64
    %hc = arith.andi %h8, %c255 : i64
    %hgot = func.call @ld8(%a, %c14) : (!llvm.ptr, i64) -> i64
    %x8 = func.call @t_expect_eq(%x7, %hgot, %hc, %e3) : (i64, i64, i64, i64) -> i64
    // Random input: the first block is stored raw.
    %w0 = func.call @rd32(%a, %c15) : (!llvm.ptr, i64) -> i64
    %rawbit = arith.shrui %w0, %c31 : i64
    %rb = arith.extui %random : i1 to i64
    %e4 = arith.addi %base, %c4 : i64
    %x9 = func.call @t_expect_eq(%x8, %rawbit, %rb, %e4) : (i64, i64, i64, i64) -> i64
    // Round trip, parallel and serial.
    %e5 = arith.addi %base, %c5 : i64
    %y0 = func.call @dec_both(%back, %cap, %a, %la, %src, %n, %e5) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %okrt = arith.cmpi eq, %y0, %c0 : i64
    %x10 = func.call @t_expect(%x9, %okrt, %y0) : (i64, i1, i64) -> i64
    // Errors: output one byte short, truncated input, bad HC.
    %e7 = arith.addi %base, %c7 : i64
    %short = arith.subi %n, %c1 : i64
    %y1 = func.call @dec_fails(%back, %short, %a, %la, %e7) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ok1 = arith.cmpi eq, %y1, %c0 : i64
    %x11 = func.call @t_expect(%x10, %ok1, %y1) : (i64, i1, i64) -> i64
    %e8 = arith.addi %base, %c8 : i64
    %lt = arith.subi %la, %c1 : i64
    %y2 = func.call @dec_fails(%back, %cap, %a, %lt, %e8) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ok2 = arith.cmpi eq, %y2, %c0 : i64
    %x12 = func.call @t_expect(%x11, %ok2, %y2) : (i64, i1, i64) -> i64
    %u0 = llvm.call @memcpy(%b, %a, %la) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @flip(%b, %c14) : (!llvm.ptr, i64) -> ()
    %e9 = arith.addi %base, %c9 : i64
    %y3 = func.call @dec_fails(%back, %cap, %b, %la, %e9) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ok3 = arith.cmpi eq, %y3, %c0 : i64
    %x13 = func.call @t_expect(%x12, %ok3, %y3) : (i64, i1, i64) -> i64
    // A block size word above the block maximum.
    %u1 = llvm.call @memcpy(%b, %a, %la) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %bb = arith.addi %blk, %c1 : i64
    %rbit = arith.andi %w0, %cbig : i64
    %rflag = arith.subi %w0, %rbit : i64
    %bw = arith.ori %bb, %rflag : i64
    func.call @wr32(%b, %c15, %bw) : (!llvm.ptr, i64, i64) -> ()
    %e10 = arith.addi %base, %c10 : i64
    %y4 = func.call @dec_fails(%back, %cap, %b, %la, %e10) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ok4 = arith.cmpi eq, %y4, %c0 : i64
    %x14 = func.call @t_expect(%x13, %ok4, %y4) : (i64, i1, i64) -> i64
    // Content_Size + 1 with a recomputed HC.
    %u2 = llvm.call @memcpy(%b, %a, %la) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %pbs = llvm.getelementptr %b[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %pbs {alignment = 1 : i64} : i64, !llvm.ptr
    %pbf = llvm.getelementptr %b[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %hb = llvm.call @xxh32(%pbf, %c10, %z32) : (!llvm.ptr, i64, i32) -> i32
    %hb64 = arith.extui %hb : i32 to i64
    %hb8 = arith.shrui %hb64, %c8 : i64
    %hbc = arith.andi %hb8, %c255 : i64
    func.call @st8(%b, %c14, %hbc) : (!llvm.ptr, i64, i64) -> ()
    %e11 = arith.addi %e10, %c1 : i64
    %y5 = func.call @dec_fails(%back, %cap, %b, %la, %e11) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ok5 = arith.cmpi eq, %y5, %c0 : i64
    %x15 = func.call @t_expect(%x14, %ok5, %y5) : (i64, i1, i64) -> i64
    llvm.call @free(%a) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    return %x15 : i64
  }

  func.func @test_lz4_frame() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c300 = arith.constant 300 : i64
    %c400 = arith.constant 400 : i64
    %c500 = arith.constant 500 : i64
    %cmagic = arith.constant 407708164 : i64
    %n = arith.constant 3150049 : i64
    %seed = arith.constant 88172645463325252 : i64
    %true = arith.constant true
    %false = arith.constant false
    // Level 1 also at @LZ4_DEC_PAR_MIN + 4321 bytes (parallel decoding).
    %dmin = layout.constant @LZ4_DEC_PAR_MIN
    %c4321 = arith.constant 4321 : i64
    %nb0 = arith.addi %dmin, %c4321 : i64
    %nb = arith.maxui %nb0, %n : i64
    %txt = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %rnd = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    func.call @text4(%txt, %nb, %seed) : (!llvm.ptr, i64, i64) -> ()
    func.call @t_fill_bytes(%rnd, %nb, %seed) : (!llvm.ptr, i64, i64) -> ()
    %r1 = func.call @frame_case(%txt, %nb, %c1, %false, %c100) : (!llvm.ptr, i64, i64, i1, i64) -> i64
    %r2 = func.call @frame_case(%txt, %n, %c9, %false, %c200) : (!llvm.ptr, i64, i64, i1, i64) -> i64
    %r3 = func.call @frame_case(%rnd, %nb, %c1, %true, %c300) : (!llvm.ptr, i64, i64, i1, i64) -> i64
    %r4 = func.call @frame_case(%rnd, %n, %c9, %true, %c400) : (!llvm.ptr, i64, i64, i1, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %r1, %c0, %r1) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %c0, %r2) : (i64, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %c0, %r3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %r4, %c0, %r4) : (i64, i64, i64, i64) -> i64
    // One byte below the cutoff: a bare block that round trips.
    %min = layout.constant @LZ4_FRAME_MIN
    %m1 = arith.subi %min, %c1 : i64
    %m64 = arith.shrui %m1, %c1 : i64
    %cap = arith.addi %m1, %m64 : i64
    %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %l = llvm.call @lz4_encode(%enc, %cap, %txt, %m1, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %pos = arith.cmpi sgt, %l, %c0 : i64
    %e1 = arith.addi %c500, %c1 : i64
    %a5 = func.call @t_expect(%a4, %pos, %e1) : (i64, i1, i64) -> i64
    %mg = func.call @rd32(%enc, %c0) : (!llvm.ptr, i64) -> i64
    %bare = arith.cmpi ne, %mg, %cmagic : i64
    %e2 = arith.addi %e1, %c1 : i64
    %a6 = func.call @t_expect(%a5, %bare, %e2) : (i64, i1, i64) -> i64
    %e3 = arith.addi %e2, %c1 : i64
    %y = func.call @dec_both(%back, %cap, %enc, %l, %txt, %m1, %e3) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %y, %c0, %y) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    llvm.call @free(%txt) : (!llvm.ptr) -> ()
    llvm.call @free(%rnd) : (!llvm.ptr) -> ()
    return %a7 : i64
  }

  func.func @test_lz4_frame_reference() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %c50 = arith.constant 50 : i64
    %c60 = arith.constant 60 : i64
    %c70 = arith.constant 70 : i64
    %c3000 = arith.constant 3000 : i64
    %cskip = arith.constant 407710291 : i64
    %n1 = arith.constant 200000 : i64
    %n2 = arith.constant 1200000 : i64
    %l1 = arith.constant 1127 : i64
    %l2 = arith.constant 6057 : i64
    %cap = arith.constant 1310720 : i64
    %ref = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %ref2 = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%c3000) : (i64) -> !llvm.ptr
    %fb2 = llvm.call @alloc(%l2) : (i64) -> !llvm.ptr
    func.call @pat(%ref, %n2) : (!llvm.ptr, i64) -> ()
    %f1 = llvm.mlir.addressof @f_linked : !llvm.ptr
    %f2 = llvm.mlir.addressof @f_indep : !llvm.ptr
    %x1 = func.call @dec_both(%back, %cap, %f1, %l1, %ref, %n1, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %x2 = func.call @dec_both(%back, %cap, %f2, %l2, %ref, %n2, %c20) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%x1, %x2, %c0, %x2) : (i64, i64, i64, i64) -> i64
    // The linked frame, a skippable frame (magic 0x184D2A53, 2 payload
    // bytes), the linked frame again.
    %c4 = arith.constant 4 : i64
    %u0 = llvm.call @memcpy(%buf, %f1, %l1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    func.call @wr32(%buf, %l1, %cskip) : (!llvm.ptr, i64, i64) -> ()
    %l1p = arith.addi %l1, %c4 : i64
    func.call @wr32(%buf, %l1p, %c2) : (!llvm.ptr, i64, i64) -> ()
    %l18 = arith.addi %l1, %c8 : i64
    %mid = arith.addi %l18, %c2 : i64
    %bm = llvm.getelementptr %buf[%mid] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u1 = llvm.call @memcpy(%bm, %f1, %l1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %tot = arith.addi %mid, %l1 : i64
    %u2 = llvm.call @memcpy(%ref2, %ref, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r2b = llvm.getelementptr %ref2[%n1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u3 = llvm.call @memcpy(%r2b, %ref, %n1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %nn = arith.addi %n1, %n1 : i64
    %x3 = func.call @dec_both(%back, %cap, %buf, %tot, %ref2, %nn, %c30) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %x3, %c0, %x3) : (i64, i64, i64, i64) -> i64
    // The independent frame's first block checksum (after block 0's data).
    %u4 = llvm.call @memcpy(%fb2, %f2, %l2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %hdr = arith.constant 7 : i64
    %w0 = func.call @rd32(%fb2, %hdr) : (!llvm.ptr, i64) -> i64
    %mask = arith.constant 2147483647 : i64
    %cs0 = arith.andi %w0, %mask : i64
    %ck0 = arith.addi %hdr, %c4 : i64
    %ckp = arith.addi %ck0, %cs0 : i64
    func.call @flip(%fb2, %ckp) : (!llvm.ptr, i64) -> ()
    %x4 = func.call @dec_fails(%back, %cap, %fb2, %l2, %c40) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %x4, %c0, %x4) : (i64, i64, i64, i64) -> i64
    // The linked frame's content checksum (its last 4 bytes) and a data
    // byte of its first block (block checksum then fails).
    %u5 = llvm.call @memcpy(%buf, %f1, %l1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %lc = arith.subi %l1, %c1 : i64
    func.call @flip(%buf, %lc) : (!llvm.ptr, i64) -> ()
    %x5 = func.call @dec_fails(%back, %cap, %buf, %l1, %c50) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %x5, %c0, %x5) : (i64, i64, i64, i64) -> i64
    %u6 = llvm.call @memcpy(%buf, %f1, %l1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %c40b = arith.constant 40 : i64
    func.call @flip(%buf, %c40b) : (!llvm.ptr, i64) -> ()
    %x6 = func.call @dec_fails(%back, %cap, %buf, %l1, %c60) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %x6, %c0, %x6) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%ref) : (!llvm.ptr) -> ()
    llvm.call @free(%ref2) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%fb2) : (!llvm.ptr) -> ()
    return %a5 : i64
  }

  // ctx = {src, n, enc, cap, encoded length}
  func.func private @b_enc(%ctx: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %src = llvm.load %ctx : !llvm.ptr -> !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %ep = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %enc = llvm.load %ep : !llvm.ptr -> !llvm.ptr
    %cp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %cap = llvm.load %cp : !llvm.ptr -> i64
    %l = llvm.call @lz4_encode(%enc, %cap, %src, %n, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %lp = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %l, %lp : i64, !llvm.ptr
    return
  }
  // ctx as above plus {back}: decodes enc into back.
  func.func private @b_dec(%ctx: !llvm.ptr) {
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %n = llvm.load %np : !llvm.ptr -> i64
    %ep = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %enc = llvm.load %ep : !llvm.ptr -> !llvm.ptr
    %lp = llvm.getelementptr %ctx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %l = llvm.load %lp : !llvm.ptr -> i64
    %bp = llvm.getelementptr %ctx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    %back = llvm.load %bp : !llvm.ptr -> !llvm.ptr
    %d = llvm.call @lz4_decode(%back, %n, %enc, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return
  }

  func.func @test_lz4_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %lo = arith.constant 65536 : i64
    %top = arith.constant 16777216 : i64
    %seed = arith.constant 2463534242 : i64
    %t64 = arith.shrui %top, %c6 : i64
    %cap0 = arith.addi %top, %t64 : i64
    %cap = arith.addi %cap0, %lo : i64
    %src = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    %enc = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %back = llvm.call @alloc(%top) : (i64) -> !llvm.ptr
    func.call @text4(%src, %top, %seed) : (!llvm.ptr, i64, i64) -> ()
    %c6n = arith.constant 6 : i64
    %ctx = llvm.alloca %c6n x i64 : (i64) -> !llvm.ptr
    llvm.store %src, %ctx : !llvm.ptr, !llvm.ptr
    %np = llvm.getelementptr %ctx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ep = llvm.getelementptr %ctx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %enc, %ep : !llvm.ptr, !llvm.ptr
    %cp = llvm.getelementptr %ctx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cap, %cp : i64, !llvm.ptr
    %bp = llvm.getelementptr %ctx[5] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %back, %bp : !llvm.ptr, !llvm.ptr
    %fe = work.fn_addr @b_enc
    %fd = work.fn_addr @b_dec
    %ne = llvm.mlir.addressof @n_enc : !llvm.ptr
    %nd = llvm.mlir.addressof @n_dec : !llvm.ptr
    %fin = scf.while (%n = %lo) : (i64) -> i64 {
      %go = arith.cmpi ule, %n, %top : i64
      scf.condition(%go) %n : i64
    } do {
    ^bb0(%n: i64):
      llvm.store %n, %np : i64, !llvm.ptr
      %t1 = func.call @t_best3_serial_ns(%fe, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t2 = func.call @t_best3_ns(%fe, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%ne, %n, %t1, %t2) : (!llvm.ptr, i64, i64, i64) -> ()
      %t3 = func.call @t_best3_serial_ns(%fd, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      %t4 = func.call @t_best3_ns(%fd, %ctx) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @t_bench_line(%nd, %n, %t3, %t4) : (!llvm.ptr, i64, i64, i64) -> ()
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %n2 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%enc) : (!llvm.ptr) -> ()
    llvm.call @free(%back) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
}
