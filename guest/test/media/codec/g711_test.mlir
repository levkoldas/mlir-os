// media/codec/g711: mu-law and A-law decoding of five code words
// (test_g711); encoding (test_g711_encode): the extremes, zero, +-1, +-4,
// +-33 and +-1000 against the ITU-T G.191 reference quantiser's line bytes,
// and the first 512 samples of tools/audenc_check.py's "voice" signal
// (@g711_src): g711_encode must give the reference model's bytes
// (@g711_ulaw_line / @g711_alaw_line, `python3 tools/audenc_check.py
// --fixtures`), and decoding them with g711_ulaw / g711_alaw must hash
// (SHA-256 of the s16le output) to ffmpeg's decode of the same bytes
// (`ffmpeg -f mulaw|alaw -ar 8000 -i - -f s16le -`).  Each test returns 0
// or the number of the first failed check.
module {
  llvm.func @g711_ulaw(i64) -> i64
  llvm.func @g711_alaw(i64) -> i64
  llvm.func @g711_encode(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @codes("\FF\7F\00\80\D5")
  llvm.mlir.global internal constant @ulaw_out(dense<[-32124, 32124, 0, 0, -5372]> : tensor<5xi16>) : !llvm.array<5 x i16>
  llvm.mlir.global internal constant @alaw_out(dense<[32256, -32256, -8, 8, 5504]> : tensor<5xi16>) : !llvm.array<5 x i16>

  // The five codes decode (A-law when alaw) to the i16 samples at want.
  func.func private @decodes_to(%want: !llvm.ptr, %alaw: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %one = arith.constant 1 : i32
    %in = llvm.mlir.addressof @codes : !llvm.ptr
    %out = llvm.alloca %one x !llvm.array<5 x i16> : (i32) -> !llvm.ptr
    scf.for %i = %c0 to %c5 step %c1 : i64 {
      %bp = llvm.getelementptr %in[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %u = llvm.call @g711_ulaw(%b) : (i64) -> i64
      %a = llvm.call @g711_alaw(%b) : (i64) -> i64
      %v = arith.select %alaw, %a, %u : i64
      %v16 = arith.trunci %v : i64 to i16
      %op = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %v16, %op : i16, !llvm.ptr
    }
    %r = func.call @t_memeq(%want, %out, %c10) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    return %r : i1
  }

  func.func @test_g711() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %false = arith.constant false
    %uo = llvm.mlir.addressof @ulaw_out : !llvm.ptr
    %ao = llvm.mlir.addressof @alaw_out : !llvm.ptr
    %ud = func.call @decodes_to(%uo, %false) : (!llvm.ptr, i1) -> i1
    %r1 = func.call @t_expect(%c0, %ud, %c1) : (i64, i1, i64) -> i64
    %ad = func.call @decodes_to(%ao, %true) : (!llvm.ptr, i1) -> i1
    %r2 = func.call @t_expect(%r1, %ad, %c2) : (i64, i1, i64) -> i64
    return %r2 : i64
  }

  llvm.mlir.global internal constant @g711_ulaw_line("\AF\A5\A7\AD\AD\A8\9E\9B\9E\A9\C4fi\D5s8\23\1C\1C\20\2B\2F\2A\25\286\C5\AA\A6\A9\AE\AB\A4\9D\9B\9F\AF\CF\5D\EA\DDP\2E\1F\1B\1C\23\2D\2D\29\25\2AG\B9\A7\A7\AA\AE\AB\A0\9C\9C\A5\B7\E6U\F4\DCA\29\1D\1B\1E\26\2E\2D\26\26\2Eo\AE\A5\A8\AD\AF\A6\9D\9B\9D\A8\C1\5E\5D\DFf9\24\1B\1B\21\2B\2F\2B\26\266\C6\AB\A6\A8\AD\AC\A4\9C\9B\9F\AE\D0Vk\D3V\2E\1F\1B\1D\24\2C\2D\29\25\2AA\B8\A8\A5\AC\AE\AB\A0\9C\9B\A4\B7\FDW\DF\E1D\2A\1D\1B\1E\26\2F\2D\26\26\2Ez\AE\A6\A8\AC\AE\A6\9D\9B\9D\A9\C5Yn\D4f8\23\1C\1C\20\2B\2D\2A\25\267\C5\AB\A4\AA\AF\AD\A3\9C\9B\9F\AE\CEY\FC\D4X\2F\1F\1B\1D\24\2C\2D\28\26\29C\B9\A8\A6\AC\AD\A9\A0\9C\9C\A3\B5o\5F\D9\D9D\28\1D\1B\1D\26\2E\2C\28\26\2Ee\AE\A6\A7\AD\AD\A7\9E\9B\9E\A9\BFkl\DBz9\24\1B\1B\21\29\2D\2B\26\264\C8\AA\A5\A8\AE\AD\A4\9C\9B\9F\AF\CDVo\D4\5C\2F\1F\1B\1D\23\2C\2E\29\24\2AE\B8\A8\A6\AB\AF\A9\A0\9C\9B\A3\B9\ECh\DC\DD\3F\29\1E\1B\1E\26\2E\2B\26\26\2E\7E\AF\A6\A8\AC\AF\A7\9E\9B\9D\A8\C0jd\D4z8\23\1C\1B\1F\2A\2E\2B\25\277\C9\AB\A5\A9\AF\AD\A3\9D\9B\9F\AD\CFg\F6\DEO\2E\1F\1B\1C\24\2B\2E\29\26\2AD\B9\A8\A6\AC\AE\AB\A0\9B\9C\A4\B6\E8\5C\D8\DFF\28\1D\1B\1E\28\2E\2B\26\25\2E\FD\AF\A6\A7\AD\AE\A7\9E\9B\9D\A9\C3uk\DA\E69\24\1C\1C\20\2A\2F\2A\25\274\CB\AB\A5\A9\AE\AD\A3\9D\9B\9F\AF\D3Z\F6\D9T\2F\20\1B\1C\24\2D\2E\28\24\29A\B7\A8\A7\AC\AE\AB\A0\9B\9B\A4\B9\ECk\D8\D7C\2A\1D\1B\1D\28\2D\2B\26\26\2Di\AF\A6\A7\AC\AE\A6\9D\9B\9D\A8\BEjt\DDv7\24\1C\1B\20\2A\2E\2B\24\277\C5\AA\A7\AA\AE\AD")
  llvm.mlir.global internal constant @g711_ulaw_ffdec_sha("\89\28n\DA\11\C5\0C\A0\CE\AFL\BE\A5U\B4\BF\F0\04\9C\E9\8F\BE\90\E6\EFU\92\F1\07r\0F\1F")
  llvm.mlir.global internal constant @g711_alaw_line("\85\8C\82\87\84\82\B4\B1\B4\83\ECDX\F0S\13\0E66\0B\06\05\01\0F\02\1D\ED\81\8D\80\85\86\8E\B7\B1\8A\9A\F8H\D8\C9\7E\05516\0E\07\04\03\0F\01c\90\82\8D\80\85\81\8B\B6\B6\8F\92\C5s\D0\CBi\03714\0D\04\04\0D\0D\04\5D\84\8F\82\84\85\8D\B4\B1\B4\83\E9NI\CCE\10\0F66\0B\01\1A\01\0D\0D\1D\E2\81\8D\83\84\86\8F\B6\B1\B5\84\FEpY\FDp\04\0A17\0F\07\07\00\0C\00i\93\82\8F\86\85\81\8B\B6\B6\8F\92\D5q\CD\C3m\00414\0D\05\04\0D\0C\05W\85\8C\83\87\85\8D\B4\B1\B4\83\EDw\5C\F2E\13\0E66\0B\01\04\00\0F\0D\12\ED\81\8F\80\85\87\89\B6\B1\B5\85\FBw\D4\F2v\1A\0A67\0E\06\07\03\0C\03o\90\83\8C\86\84\80\8A\B6\B6\8E\9C\5DL\F7\F4l\03714\0D\04\06\02\0D\05G\84\8D\8D\87\84\8D\B5\B1\B4\83\EBY\5E\F5W\10\0E66\0B\00\04\06\0D\0D\1F\E0\80\8F\83\84\87\8E\B7\B6\B5\9A\E5pR\F2K\05517\09\06\05\03\0F\00m\93\83\8C\81\9A\80\8B\B6\B6\8E\90\DFZ\CA\C8k\00414\0C\05\06\0C\0D\05U\85\8D\82\87\85\8D\B4\B1\B7\83\E8XF\F2W\13\0E615\01\05\01\0C\0D\12\E1\81\8C\80\85\87\89\B7\B6\B5\84\FEE\D1\CFy\04566\0F\06\04\03\0C\01l\90\82\8C\87\85\81\8B\B1\B6\8E\9D\DAJ\F7\C2b\03414\02\04\06\0D\0C\04\D5\85\8C\8D\84\85\82\B4\B1\B7\80\ECPY\F4\C4\10\0F66\0B\00\05\00\0C\0D\1F\E7\86\8C\83\84\87\8E\B7\B1\B5\85\FDt\D1\F7r\05\0A16\0E\07\04\02\0F\03i\93\83\8D\87\84\81\8B\B1\B1\8E\90\DFY\F6\F6o\01414\02\07\06\0C\0C\04\5B\9A\8C\82\87\84\8D\B4\B1\B7\83\95XP\CEQ\12\0E66\0B\00\04\01\0F\02\12\ED\81\8D\80\84\84")
  llvm.mlir.global internal constant @g711_alaw_ffdec_sha("\E1\02d\166\EAM\CAI\5E\CC\E4\60Fgb\B1\F1e\A6\F1r\E6\FA\F6\89\0A\5F\A9\19\15\C5")
  llvm.mlir.global internal constant @g711_src(dense<[4125, 6526, 6111, 4689, 4553, 5923, 8803, 10280, 9070, 5703, 1620, -275, -223, 700, -99, -2915, -7113, -10054, -10034, -7846, -5118, -4153, -5290, -6725, -5972, -3142, 1578, 5363, 6352, 5617, 4311, 5000, 6951, 9554, 10359, 8075, 4041, 944, -470, 219, 458, -888, -4306, -8249, -10424, -9832, -7149, -4709, -4592, -5717, -6744, -5372, -1419, 2754, 6060, 6262, 5394, 4221, 5142, 7902, 9970, 9793, 6762, 3035, 269, -714, 86, 492, -1835, -5718, -9260, -10353, -8737, -6319, -4474, -4573, -6373, -6372, -4357, -129, 4471, 6687, 6004, 4559, 4121, 6338, 9143, 10519, 9207, 5784, 1801, -438, -459, 409, -269, -2798, -6795, -10168, -10147, -7794, -5121, -4096, -5226, -6368, -6322, -3162, 1514, 5183, 6357, 5770, 4584, 4953, 6808, 9853, 10514, 8461, 4448, 875, -679, -195, 786, -681, -4367, -8131, -10288, -9513, -6891, -4814, -4675, -5516, -6637, -5462, -1795, 2881, 5950, 6658, 4930, 4339, 5235, 7917, 10097, 10211, 6877, 3025, 12, -665, 398, 358, -1597, -5398, -9099, -10608, -8998, -6350, -4199, -4538, -6300, -6450, -4325, -40, 4239, 6473, 5863, 4766, 4227, 6351, 9114, 10391, 9097, 5710, 1555, -586, -147, 753, -272, -2888, -7093, -10026, -10082, -7875, -5211, -4523, -5394, -6754, -6308, -3027, 1576, 5189, 6801, 5483, 4166, 4661, 7175, 9890, 10286, 8525, 4236, 960, -599, 22, 738, -612, -4037, -8075, -10235, -9436, -7001, -4983, -4699, -5801, -6513, -5639, -1672, 2807, 5879, 6411, 4944, 4483, 5555, 7998, 9979, 10056, 7119, 3202, -133, -401, 577, 572, -1622, -5796, -9417, -10354, -9168, -6307, -4383, -4932, -5970, -6355, -4340, -289, 4402, 6309, 6212, 4668, 4485, 6211, 8662, 10424, 9055, 5701, 1939, -195, -178, 523, -37, -2745, -6968, -10154, -10122, -7787, -5536, -4576, -5083, -6389, -6290, -3348, 1368, 5384, 6739, 5832, 4355, 4681, 6964, 9665, 10216, 8474, 4074, 1027, -679, -127, 761, -489, -4101, -8330, -10379, -9592, -7250, -4905, -4224, -5643, -6819, -5460, -1588, 2830, 5834, 6454, 5156, 4066, 5525, 7838, 10050, 10108, 7108, 2801, 172, -243, 503, 465, -1929, -5603, -9057, -10556, -8810, -6429, -4303, -5034, -6406, -6362, -4334, -6, 4165, 6331, 5919, 4844, 4121, 6144, 9040, 10526, 9280, 5775, 1858, -220, -307, 761, -44, -2833, -7063, -10070, -10433, -8264, -5364, -4259, -5122, -6619, -6225, -3055, 1337, 5129, 6600, 5627, 4159, 4677, 7210, 9543, 10208, 8457, 4563, 893, -259, 73, 423, -918, -4388, -8348, -10221, -9818, -6890, -4997, -4459, -5707, -6515, -5312, -1627, 2769, 5921, 6421, 4833, 4329, 5243, 7807, 10417, 10042, 7004, 3094, 240, -497, 605, 383, -1522, -5819, -9093, -10279, -8782, -5985, -4390, -4995, -6336, -6611, -4377, 13, 4193, 6481, 6163, 4553, 4303, 6062, 8936, 10330, 9486, 5601, 1662, -81, -200, 546, 274, -2811, -6830, -9940, -10000, -7822, -5483, -4173, -5418, -6604, -6171, -3419, 1189, 5008, 6651, 5652, 4383, 4608, 7145, 9484, 10280, 8508, 4194, 770, -563, 72, 590, -745, -4175, -7992, -10347, -9873, -7006, -4717, -4440, -5927, -6836, -5637, -1824, 2941, 5829, 6228, 4863, 4422, 5158, 7810, 10388, 10252, 6967, 2809, 174, -201, 620, 637, -1702, -5368, -9187, -10579, -9117, -5999, -4636, -5014, -6493, -6505, -4547, -226, 3981, 6412, 6027, 4761, 4396, 6335, 9096, 10524, 9442, 5871, 2071, -212, -85, 444, -72, -2982, -6968, -10027, -10115, -7814, -5482, -4423, -5223, -6804, -6088, -2975, 1536, 5251, 6247, 5442, 4369, 4540]> : tensor<512xi16>) : !llvm.array<512 x i16>
  llvm.mlir.global internal constant @g711_x(dense<[-32768, 32767, 0, -1, 1, -4, 4, -33, 33, 1000, -1000]> : tensor<11xi16>) : !llvm.array<11 x i16>
  llvm.mlir.global internal constant @g711_x_ulaw("\00\80\FF\7F\FF\7F\FE\7B\FB\CE\4E")
  llvm.mlir.global internal constant @g711_x_alaw("\2A\AA\D5\55\D5\55\D5\57\D7\FA\7A")

  // Encodes n samples at src with law, compares with line, decodes the
  // line bytes and compares the SHA-256 of the result with sha (when not
  // null).  Returns (bytes equal, decode hash equal).
  func.func private @law_check(%src: !llvm.ptr, %n: i64, %law: i64, %line: !llvm.ptr, %sha: !llvm.ptr) -> (i1, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c85 = arith.constant 85 : i64
    %c255 = arith.constant 255 : i64
    %c512 = arith.constant 512 : i64
    %enc = llvm.alloca %c512 x i8 : (i64) -> !llvm.ptr
    %dec = llvm.alloca %c512 x i16 : (i64) -> !llvm.ptr
    %dg = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %k = llvm.call @g711_encode(%src, %n, %law, %enc) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %eq = func.call @t_memeq(%enc, %line, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %kn = arith.cmpi eq, %k, %n : i64
    %same = arith.andi %eq, %kn : i1
    %isa = arith.cmpi ne, %law, %c0 : i64
    %flip = arith.select %isa, %c85, %c255 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %bp = llvm.getelementptr %line[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %code = arith.xori %b, %flip : i64
      %v = scf.if %isa -> (i64) {
        %a = llvm.call @g711_alaw(%code) : (i64) -> i64
        scf.yield %a : i64
      } else {
        %u = llvm.call @g711_ulaw(%code) : (i64) -> i64
        scf.yield %u : i64
      }
      %v16 = arith.trunci %v : i64 to i16
      %dp = llvm.getelementptr %dec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %v16, %dp : i16, !llvm.ptr
    }
    %nb = arith.muli %n, %c2 : i64
    llvm.call @sha256_digest(%dg, %dec, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %sha, %null : !llvm.ptr
    %h = scf.if %has -> (i1) {
      %m = func.call @t_memeq(%dg, %sha, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      scf.yield %m : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    return %same, %h : i1, i1
  }

  func.func @test_g711_encode() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %c512 = arith.constant 512 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %x = llvm.mlir.addressof @g711_x : !llvm.ptr
    %xu = llvm.mlir.addressof @g711_x_ulaw : !llvm.ptr
    %xa = llvm.mlir.addressof @g711_x_alaw : !llvm.ptr
    %src = llvm.mlir.addressof @g711_src : !llvm.ptr
    %ul = llvm.mlir.addressof @g711_ulaw_line : !llvm.ptr
    %us = llvm.mlir.addressof @g711_ulaw_ffdec_sha : !llvm.ptr
    %al = llvm.mlir.addressof @g711_alaw_line : !llvm.ptr
    %as = llvm.mlir.addressof @g711_alaw_ffdec_sha : !llvm.ptr
    %e1:2 = func.call @law_check(%x, %c11, %c0, %xu, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> (i1, i1)
    %r1 = func.call @t_expect(%c0, %e1#0, %c1) : (i64, i1, i64) -> i64
    %e2:2 = func.call @law_check(%x, %c11, %c1, %xa, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> (i1, i1)
    %r2 = func.call @t_expect(%r1, %e2#0, %c2) : (i64, i1, i64) -> i64
    %e3:2 = func.call @law_check(%src, %c512, %c0, %ul, %us) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> (i1, i1)
    %r3 = func.call @t_expect(%r2, %e3#0, %c3) : (i64, i1, i64) -> i64
    %r4 = func.call @t_expect(%r3, %e3#1, %c4) : (i64, i1, i64) -> i64
    %e4:2 = func.call @law_check(%src, %c512, %c1, %al, %as) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> (i1, i1)
    %r5 = func.call @t_expect(%r4, %e4#0, %c5) : (i64, i1, i64) -> i64
    %r6 = func.call @t_expect(%r5, %e4#1, %c6) : (i64, i1, i64) -> i64
    return %r6 : i64
  }
}
