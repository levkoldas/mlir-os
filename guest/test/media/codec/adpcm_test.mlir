// media/codec/adpcm: IMA ADPCM decode of four bytes from predictor 0 /
// index 0 (expected samples and final state from a Python model of the IMA
// algorithm), then the same bytes decoded in two halves with stride 2 into
// every other slot, the state carrying across the calls (test_adpcm).
// test_adpcm_encode: adpcm_encode of 16 samples tracks exactly the decoder:
// decoding its bytes from the same start state ends in the same state, with
// the last decoded sample equal to the encoder's predictor; wav_encode_ima of
// the first 800 frames of tools/audenc_check.py's stereo "music" signal
// (@ima_src) with the default 512-byte block align is a 1084-byte file
// (60-byte header, two blocks of 505 frames, the second padded) that
// wav_parse accepts, whose data equals the IMA reference encoder's blocks
// (@ima_blocks, `python3 tools/audenc_check.py --fixtures`), and decoding
// those blocks with adpcm_decode hashes (SHA-256 of the first 800 frames as
// s16le) to ffmpeg's adpcm_ima_wav decode of them (@ima_ffdec_sha).
// Each test returns 0 or the number of the first failed check.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @adpcm_decode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @adpcm_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @wav_encode_ima(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @input("\07\7FU*")
  llvm.mlir.global internal constant @pcm(dense<[11, 13, -12, 44, 134, 267, 179, 260]> : tensor<8xi16>) : !llvm.array<8 x i16>
  llvm.mlir.global internal constant @pcm_odd(dense<[11, 0, 13, 0, -12, 0, 44, 0, 134, 0, 267, 0, 179, 0, 260, 0]> : tensor<16xi16>) : !llvm.array<16 x i16>

  func.func @test_adpcm() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c29 = arith.constant 29 : i64
    %c32 = arith.constant 32 : i64
    %c260 = arith.constant 260 : i64
    %z16 = arith.constant 0 : i16
    %in = llvm.mlir.addressof @input : !llvm.ptr
    %pcm = llvm.mlir.addressof @pcm : !llvm.ptr
    %out = llvm.alloca %c8 x i16 : (i64) -> !llvm.ptr
    %st = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %sti = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %st : i64, !llvm.ptr
    llvm.store %c0, %sti : i64, !llvm.ptr
    %nd = llvm.call @adpcm_decode(%in, %c4, %out, %c1, %st) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %nd, %c8, %c1) : (i64, i64, i64, i64) -> i64
    %dok = func.call @t_memeq(%out, %pcm, %c16) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = func.call @t_expect(%r1, %dok, %c2) : (i64, i1, i64) -> i64
    %pred = llvm.load %st : !llvm.ptr -> i64
    %idx = llvm.load %sti : !llvm.ptr -> i64
    %r3 = func.call @t_expect_eq(%r2, %pred, %c260, %c3) : (i64, i64, i64, i64) -> i64
    %r4 = func.call @t_expect_eq(%r3, %idx, %c29, %c4) : (i64, i64, i64, i64) -> i64
    // Two calls of 2 bytes, stride 2, continuing through the state.
    %wide = llvm.alloca %c16 x i16 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %p = llvm.getelementptr %wide[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %z16, %p : i16, !llvm.ptr
    }
    llvm.store %c0, %st : i64, !llvm.ptr
    llvm.store %c0, %sti : i64, !llvm.ptr
    %n1 = llvm.call @adpcm_decode(%in, %c2, %wide, %c2, %st) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %in2 = llvm.getelementptr %in[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %w2 = llvm.getelementptr %wide[8] : (!llvm.ptr) -> !llvm.ptr, i16
    %n2 = llvm.call @adpcm_decode(%in2, %c2, %w2, %c2, %st) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %nn = arith.addi %n1, %n2 : i64
    %r5 = func.call @t_expect_eq(%r4, %nn, %c8, %c5) : (i64, i64, i64, i64) -> i64
    %odd = llvm.mlir.addressof @pcm_odd : !llvm.ptr
    %wok = func.call @t_memeq(%wide, %odd, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r6 = func.call @t_expect(%r5, %wok, %c6) : (i64, i1, i64) -> i64
    return %r6 : i64
  }

  llvm.mlir.global internal constant @ima_src(dense<[2800, 1435, 4950, 2785, 5865, 3997, 5479, 5223, 4761, 6415, 4506, 7360, 5324, 8135, 7032, 8589, 9303, 8861, 11442, 9073, 12423, 8934, 11819, 8399, 10417, 7906, 8517, 7235, 6992, 6261, 6697, 5308, 7285, 3909, 8318, 2566, 8790, 1341, 8407, -50, 6473, -1625, 3765, -2951, 923, -4330, -1231, -5415, -2222, -6527, -2091, -7423, -1445, -8245, -1420, -8733, -2237, -8966, -4505, -9070, -7172, -8972, -9615, -8470, -10830, -8047, -11131, -7115, -10053, -6251, -8618, -5061, -7568, -3967, -7716, -2478, -8808, -1099, -10140, 201, -11029, 1778, -11071, 2965, -9698, 4430, -7012, 5541, -4530, 6617, -2498, 7406, -1718, 8085, -1865, 8704, -2168, 8824, -2315, 9089, -1233, 8917, 780, 8495, 3551, 7784, 6400, 6998, 8107, 6156, 8836, 5076, 8040, 3824, 7238, 2500, 6710, 1036, 6997, -529, 8610, -1791, 10343, -3148, 11964, -4399, 12407, -5670, 11233, -6597, 9365, -7598, 6995, -8276, 5345, -8597, 4622, -8929, 4990, -9049, 5679, -8720, 5897, -8397, 5074, -7907, 3048, -7035, 186, -5907, -2679, -4970, -4828, -3741, -5471, -2201, -5381, -865, -4640, 519, -4423, 1935, -5310, 3317, -7093, 4659, -9254, 5668, -11459, 6740, -12432, 7458, -11830, 8347, -10508, 8718, -8608, 8924, -7168, 9043, -6837, 8665, -7671, 8230, -8700, 7741, -9134, 6854, -8493, 5831, -6856, 4716, -3947, 3602, -1255, 2276, 852, 813, 1747, -687, 1736, -2012, 1270, -3357, 1192, -4577, 2141, -5943, 4070, -6897, 6962, -7815, 9296, -8409, 10685, -8778, 10740, -8881, 9929, -9000, 8337, -8750, 7600, -8222, 7547, -7654, 8855, -6771, 10255, -5916, 11135, -4628, 10978, -3484, 9662, -2144, 7316, -558, 4622, 652, 2754, 2104, 1906, 3505, 2054, 4801, 2390, 5870, 2451, 6890, 1597, 7772, -643, 8315, -3570, 8838, -6284, 8870, -8045, 9058, -8657, 8576, -7936, 8316, -7134, 7448, -6623, 6787, -6982, 5811, -8590, 4502, -10569, 3245, -12156, 1991, -12579, 578, -11578, -1029, -9422, -2207, -7193, -3725, -5604, -4872, -5097, -6087, -5263, -6969, -6162, -7841, -6300, -8473, -5509, -8795, -3281, -9093, -304, -9044, 2376, -8651, 4497, -8320, 5260, -7436, 5032, -6650, 4209, -5617, 4227, -4496, 5044, -3284, 6945, -1919, 9149, -276, 11304, 1081, 12192, 2389, 11704, 3844, 10162, 4995, 8557, 6113, 7221, 7079, 7006, 7876, 7660, 8512, 8738, 8829, 9287, 8912, 8645, 8788, 6899, 8665, 4194, 8096, 1309, 7459, -756, 6489, -1524, 5506, -1511, 4272, -840, 2932, -1022, 1709, -1848, 231, -3994, -1207, -6925, -2692, -9348, -3982, -10592, -5201, -10640, -6319, -9732, -7147, -8312, -7871, -7558, -8572, -7777, -8847, -9023, -8961, -10444, -9030, -11340, -8628, -11344, -8084, -9791, -7443, -7307, -6542, -4768, -5543, -2891, -4147, -2102, -2829, -2333, -1648, -2947, -139, -2899, 1351, -1839, 2717, 455, 3934, 3271, 5162, 6035, 6193, 7889, 7137, 8183, 8052, 7697, 8473, 6907, 8877, 6415, 8979, 7035, 8975, 8464, 8645, 10403, 8011, 12036, 7152, 12308, 6274, 11529, 5335, 9499, 4024, 7323, 2662, 5592, 1478, 5053, -99, 5493, -1481, 6248, -2870, 6520, -4050, 5609, -5451, 3487, -6368, 560, -7408, -2354, -8148, -4346, -8564, -5070, -8980, -4832, -8919, -4194, -9001, -3908, -8462, -4956, -8134, -6837, -7175, -9150, -6264, -11306, -5136, -12203, -4089, -11864, -2604, -10363, -1405, -8647, 177, -7374, 1495, -7237, 2940, -7916, 4279, -8992, 5511, -9509, 6469, -8951, 7412, -7025, 8084, -4345, 8481, -1676, 8815, 369, 8924, 1245, 8939, 1004, 8453, 581, 7816, 640, 7251, 1745, 6248, 3753, 5053, 6632, 3786, 8996, 2488, 10526, 1116, 10601, -221, 9427, -1730, 8231, -3096, 7327, -4467, 7763, -5502, 8933, -6673, 10321, -7584, 11508, -8275, 11314, -8711, 9800, -8926, 7419, -9144, 4981, -8831, 3041, -8370, 2455, -7821, 2497, -6993, 3145, -6040, 3052, -5122, 1967, -3774, -337, -2581, -3196, -1154, -5949, 308, -7646, 1789, -8000, 3189, -7514, 4546, -6524, 5551, -6357, 6569, -6807, 7430, -8658, 8299, -10526, 8796, -11969, 9014, -12607, 9039, -11462, 8906, -9452, 8377, -7466, 7868, -5836, 7054, -5485, 5918, -5969, 5008, -6737, 3523, -6769, 2327, -5884, 930, -3605, -456, -897, -1865, 1928, -3186, 3928, -4587, 4717, -5738, 4309, -6890, 3734, -7603, 3675, -8258, 4741, -8772, 6649, -9127, 9000, -8913, 11167, -8740, 11955, -8516, 11558, -7708, 10151, -7019, 8383, -5904, 7278, -4806, 7213, -3481, 8017, -2205, 9135, -868, 9742, 622, 9085, 1882, 7190, 3415, 4338, 4664, 1818, 5806, -293, 6885, -919, 7661, -945, 8201, -269, 8676, -363, 8953, -1476, 8899, -3702, 8728, -6548, 8233, -8914, 7642, -10410, 6966, -10350, 5708, -9476, 4579, -8090, 3466, -7422, 2089, -7733, 704, -9078, -676, -10601, -2136, -11610, -3526, -11551, -4678, -10016, -5978, -7735, -6849, -5092, -7643, -3299, -8362, -2558, -8785, -2941, -9077, -3566, -8905, -3329, -8832, -2396, -8324, -51, -7760, 2861, -6923, 5570, -5820, 7297, -4621, 7871, -3269, 7266, -1899, 6513, -503, 5968, 888, 6801, 2181, 8467, 3669, 10524, 4724, 12109, 6097, 12431, 6959, 11423, 7740, 9629, 8273, 7474, 8921, 5854, 9032, 5583, 9046, 5995, 8784, 6722, 8206, 6986, 7592, 6081, 6725, 3755, 5608, 1006, 4556, -1952, 3293, -3754, 1839, -4475, 313, -4165, -933, -3573, -2307, -3514, -3749, -4704, -5089, -6602, -6083, -9092, -7057, -11081, -7948, -11936, -8559, -11536, -8858, -10079, -9074, -8450, -9073, -7308, -8819, -7299, -8092, -8227, -7555, -9450, -6625, -10097, -5564, -9397, -4434, -7319, -3161, -4749, -1730, -1956, -279, -154, 1044, 741, 2376, 338, 3950, -82, 5028, 87, 6291, 1140, 7114, 3641, 7964, 6198, 8445, 8863, 8827, 10038, 9000, 10243, 9038, 9196, 8649, 7888, 8139, 7389, 7378, 7651, 6469, 9066, 5461, 10603, 4152, 11740, 3029, 11619, 1511, 10025, 165, 7548, -1380, 5258, -2656, 3565, -3968, 2933, -5167, 3259, -6371, 3741, -7117, 3688, -8081, 2535, -8647, 126, -8819, -2801, -9007, -5514, -8911, -7230, -8616, -7650, -8127, -7165, -7258, -6190, -6358, -6072, -5397, -6723, -4083, -8390, -2791, -10718, -1544, -12054, -132, -12587, 1352, -11608, 2638, -9570, 4176, -7510, 5322, -6227, 6306, -5721, 7403, -6228, 7918, -7154, 8636, -7298, 8823, -6362, 8910, -4025, 8938, -1081, 8661, 1759, 8015, 3417, 7172, 4220, 6418, 3752, 5339, 3203, 4037, 3256, 2598, 4409, 1323, 6346, -51, 8975, -1458, 11102, -2905, 11922, -4214, 11382, -5527, 10089, -6515, 8443, -7292, 7252, -8132, 7474, -8589, 8277, -9059, 9587, -9138, 10074, -8981, 9310, -8675, 7538, -7981, 4795, -7213, 2004, -6231, 218, -5219, -524, -4007, -118, -2650, 331, -1184, 222, 51, -1131, 1612, -3460, 3007, -6177, 4383, -8656, 5366, -10039, 6599, -10088, 7453, -9215, 8148, -7961, 8557, -7224, 8843, -7842, 9089, -9042, 8965, -10723, 8375, -11904, 7955, -11777, 7173, -10142, 6210, -7658, 4964, -5247, 3770, -3665, 2593, -3240, 1022, -3432, -253, -4116, -1646, -3947, -3056, -2678, -4461, -419, -5613, 2524, -6671, 5329, -7613, 7041, -8226, 7327, -8595, 6846, -8999, 6029, -9137, 5696, -8934, 6513, -8516, 8495, -7988, 10432, -6952, 11962, -6042, 12387, -4959, 11377, -3695, 9500, -2478, 7367, -964, 6057, 527, 5748, 1854, 6394, 3201, 7156, 4587, 7477, 5617, 6402, 6629, 4086, 7583, 1159, 8312, -1599, 8804, -3236, 8855, -3905, 9014, -3524, 8743, -2980, 8457, -3137, 7655, -4198, 6941, -6349, 5952, -8924, 4865, -10924, 3590, -11935, 2173, -11383, 960, -9950, -551, -8420, -2027, -7431, -3314, -7630, -4645, -8559, -5714, -9656, -6700, -10246, -7543, -9620, -8245, -7819, -8878, -5078, -9074, -2347, -8947, -439, -8918, 129, -8361, -241, -7625, -689, -7024, -343, -5923, 851, -4659, 3283, -3556, 5957, -2054, 8592, -717, 9813, 670, 9720, 2012, 8775, 3459, 7707, 4691, 7177, 5809, 7676, 6764, 9150, 7805, 10902, 8386, 11983, 8677, 11670, 9015, 10249, 8993, 7834, 8697, 5558, 8183, 3782, 7608, 3422, 6718, 3694, 5896, 4356, 4549, 4280, 3350, 2921, 1883, 408, 563, -2432, -884, -5158, -2202, -6879, -3652, -7230, -4793, -6688, -6059, -5804, -6905, -5608, -7827, -6647, -8398, -8398, -8889, -10611, -9137, -12276, -8978, -12479, -8734, -11502, -8396, -9637, -7619, -7543, -6704, -6448, -5624, -6087, -4627, -6685, -3332, -7579, -1909, -7743, -591, -6754, 982, -4460, 2394, -1401, 3772, 1166, 4957, 3088, 5917, 3487, 6889, 3214, 7740, 2671, 8544, 2740, 8839, 4016, 8953, 6223, 8838, 8817, 8709, 10744, 8117, 11711, 7529, 11250, 6642, 9980, 5632, 8240, 4260, 7435, 2978, 7680, 1764, 8716, 370, 9759, -995, 10420, -2581, 9657, -3956, 7916, -5190, 5179, -6303, 2568, -7155, 771, -7937, -41, -8417, 289, -8778, 824, -8949, 724, -8905, -622, -8680, -3022, -8250, -5931, -7501, -8430, -6521, -9622, -5468, -9819, -4209, -8905, -3030, -7609, -1594, -7158, -281, -7795, 1310, -9380, 2558, -10879, 4030, -12068, 5131, -11890, 6210, -10334, 7089, -7901, 7875, -5727, 8466, -4003, 8830, -3759, 8877, -4027, 8984, -4662, 8522, -4493, 8018, -3322, 7340, -905, 6471, 2305, 5394, 4985, 4096, 6539, 2827, 6785, 1490, 6339, 154, 5496, -1461, 5583, -2711, 6542, -3985, 8337, -5352, 10548, -6345, 11993, -7416, 12414, -8121, 11461, -8477, 9463, -9035, 7728, -9133, 6317, -8891, 6171, -8616, 6858, -8105, 7717, -7393, 7891, -6388, 6764, -5189, 4573, -4034, 1690, -2803, -938, -1415, -2783, 55, -3494, 1471, -2899, 2916, -2638, 4201, -2780, 5417, -3988, 6347, -6053, 7400, -8833, 8010, -10874, 8441, -11554, 8794, -11288, 8903, -9714, 8729, -8416, 8388, -7503, 7911, -7737, 7248, -8846, 6238, -10007, 5019, -10612, 3920, -10060, 2675, -8061, 1245, -5353, -167, -2635, -1606, -1070, -3009, -566, -4398, -660, -5521, -1106, -6580, -977, -7462, 267, -8240, 2717, -8558, 5817, -8903, 8116, -8900, 9470, -8734, 9303, -8382, 8442, -7903, 7497, -7088, 6948, -6118, 7620, -5188, 9361, -3788, 11019, -2584, 11960, -1157, 11891, 272, 10263, 1764, 8009, 3142, 5645, 4349, 4127, 5422, 3876, 6528, 4254, 7412, 4708, 8188, 4812, 8732, 3337, 8858, 1006, 8904, -2020, 8758, -4840, 8314, -6340, 7903, -6699, 6983, -6032, 5917, -5474, 4884, -5414, 3633, -6332, 2368, -8251, 863, -10508, -446, -12173, -1848, -12493, -3126, -11433, -4496, -9534, -5734, -7752, -6800, -6474, -7645, -6516, -8220, -7170, -8774, -8141, -8897, -8312, -8872, -7045, -8814, -4829, -8271, -1882, -7864, 764, -7069, 2428, -6090, 3049, -4819, 2798, -3508, 2293, -2379, 2434, -815, 3583, 647, 5832, 1976, 8612, 3317, 10571, 4468, 11555, 5618, 11051, 6822, 9629, 7506, 8212, 8259, 7434, 8639, 7869, 8851, 8841, 8931, 10295, 8668, 10802, 8278, 9982, 7586, 7959, 6876, 5298, 5880, 2897, 4797, 1184, 3420, 661, 2232, 865, 608, 1360, -764, 1085, -2119, -208, -3437, -2806, -4632, -5674, -5774, -8106, -6909, -9251, -7579, -9397, -8330, -8404, -8877, -7498, -8881, -7013, -9057, -7686, -8680, -9347, -8309, -11213, -7708, -12171, -6912, -11930, -5841, -10344, -4743, -8241, -3483, -5974, -2117, -4574, -624, -4043, 914, -4610, 2083, -5114, 3442, -5118, 4791]> : tensor<1600xi16>) : !llvm.array<1600 x i16>
  llvm.mlir.global internal constant @ima_blocks("\F0\0A\00\00\9B\05\00\00wwwwwwww\13\A8\AB\18\82\88\99\AA\02\E8\BD\9B\BB\CC\BA\BA\00\90\BE\9C\AA\8A\08\22\28\12\A8\AB6454\407\12\88B\22\22\82\28E\24\90\81\BA\BD\CC\980\24\A1\BC\BC\BB\BB\BD\9B\10\A0\AB\99\292\DE\BB\88\01VB43\CA\BC\1AC422\01\03\AA\29V\A1\BA\CE\CB\24\00\88A\BC\AC\BB\AC\25\01\A9\89\AA\88\08\233\82\EC\AC5\264B\09\00\D9\BC32\22\82\9A\11\80\EB\A1\DA\DA\BC\8AQ2\80\DB\BB\CB\AA\89a4\13\9B\99\20Q\98\28D\23C4D3\B9\AC\18\133\24\22\00\EA\CD\8A\18\88\CA\CC\BC\98\DC\AA\10\DB\BB\CB\AA\12\B8\AB\40\9A\89\28B7\12\98\2046CCU\13\80\8922\22\01\21\25\90\CC\98\BC\BD\BD\8A\10\A0\DD\BC\AC\BB\BB\9C\09\81\B9\AA\098q\CC\08\22\833TB2\A9\19G332\22\10\81\08R5\A8\BC\DD\BB\01\A9\1AB\AD\AC\AB\AB\82\DC\BB\09\9A\89\21b\81\EB\BD\893\264C\10\80\BC\9B\23\22\13\00b2\80\0A\B8\DA\AD\ADbD\02\88\CB\AB\AC\9B\28c\12\A8\9A\19\004\AB\28\22\FA55CC\CC\8A\00\982\22\21\00\DC\AA\10\02\A9\CB\BE\BC\A8\AC\40D\BC\AC\BB\BA\12\98\20U\9A\090c\13\91\98ADC343\A0\DC\8AC\21\21\00\10\A1\CE\9C\B9\DA\BC\BD\88\81\B9\BD\AC\CB\AB\AA\082\02\CA\8A\09\40B\29F3\8145\24C\09r3\822\22\11\00\A9\094\82\B9\CC\CC\DA\EC\AB\19\80\BA\BB\AC\AA\EA\BC\9A\11\8A\080D\90\CC\9ABD35C\14\91\89b\22\22\11\804\12\98\20\B9\CC\CC\CBT\13\A9\AB\BB\BC\9C\AA\20\23\FB\BD\99\180D\9A\01\B8\CDSS23\AB\28\12\B9C\12\11\80\AD\40D\02\AA\CC\BD\DB\980U\13\CA\BA\BA\AA\9F\1C\3E\00m\DE4\00\98\184\02\89\20b3\D9\AB\18\115D2\23\FB\AD\8A\00\23\13\00\99\A0\CC\AA\21\BD\CC\BC\BC\23\B8\AAr\AC\BB\AB\AA5\12\890\198\25EU\22\98\8AR23\240\15\B8\BD2\02\01\B9\8B\20\C8\CD\DB\FB\BA\BC\AB\08\01\CA\CA\BA\AA\9A\AC\18D\01\09\21D4\A8\28V\22DC3\23\80\88B43\03\80\B8\91\BA\092\DC\CC\BB\BD\B2\EE\AB\09\BB\AC\AA\99\81\DB\AD\0A\88\21DD\11\91\CB\0ACC23D\24\80\092\12\00\BAb4\01\98\CD\CC\CB\CB\10D\02\BA\BA\BB\AB\A9\AC\18\02\FB\08\22UC\BC\9A\00\B04C\24\22\EC\8A\20\21\13\11\90\A9\A8\9Ba5\FB\BB\BD\AC\02\88\20F\AC\BA\9A\99\22\98\99A\00\215T\13\B8\BE\8B34\242\01\B0\CF\9B2\01\80\AA\08\81\C9\AC\CE\CA\CB\CB\18\24\02\A9\BA\BB\9B\8A8G\23\81\08\2366\09b3\81R23C\BB\19R\A1\21\01\90\C9\DD\AB\08\80\DA\DB\DA\AA\EA\AC\89\11\AB\BB\BA\89\91\BC\1Ac\18BD4\23\80\89\00D3C\08\88\00\88\00\08\08\08\08\08\88\00\88\08\08\08\08\00\88\00\88\80\80\08\80\00\88\00\88\08\80\08\80\00\88\00\88\08\80\08\80\80\80\80\00\08\08\08\08\08\08\08\00\80\80\80\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00")
  llvm.mlir.global internal constant @ima_ffdec_sha("\136\27\9AI\C6\28\8C\2C\A9\D8\00\F9\B1\AA\5C\D1\28\9F\7F\DE\5D\C7\C2\A7\F8\FDo\9E\CB\E3\2C")
  llvm.mlir.global internal constant @ima_info(dense<[17, 2, 22050, 4, 4, 0, 60, 1024, 512]> : tensor<9xi64>) : !llvm.array<9 x i64>

  func.func @test_adpcm_encode() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c60 = arith.constant 60 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %c72 = arith.constant 72 : i64
    %c505 = arith.constant 505 : i64
    %c512 = arith.constant 512 : i64
    %c800 = arith.constant 800 : i64
    %c1024 = arith.constant 1024 : i64
    %c1084 = arith.constant 1084 : i64
    %c2020 = arith.constant 2020 : i64
    %c3200 = arith.constant 3200 : i64
    %c4096 = arith.constant 4096 : i64
    %c22050 = arith.constant 22050 : i64
    %src = llvm.mlir.addressof @ima_src : !llvm.ptr
    %blocks = llvm.mlir.addressof @ima_blocks : !llvm.ptr
    %sha = llvm.mlir.addressof @ima_ffdec_sha : !llvm.ptr
    %want = llvm.mlir.addressof @ima_info : !llvm.ptr
    // Encoder and decoder track the same predictor.
    %se = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %sd = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %sd1 = llvm.getelementptr %sd[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %se1 = llvm.getelementptr %se[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %se : i64, !llvm.ptr
    llvm.store %c0, %se1 : i64, !llvm.ptr
    llvm.store %c0, %sd : i64, !llvm.ptr
    llvm.store %c0, %sd1 : i64, !llvm.ptr
    %nib = llvm.alloca %c8 x i8 : (i64) -> !llvm.ptr
    %pcm = llvm.alloca %c16 x i16 : (i64) -> !llvm.ptr
    %nb = llvm.call @adpcm_encode(%src, %c16, %c2, %nib, %se) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %r1 = func.call @t_expect_eq(%c0, %nb, %c8, %c1) : (i64, i64, i64, i64) -> i64
    %ns = llvm.call @adpcm_decode(%nib, %c8, %pcm, %c1, %sd) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ep = llvm.load %se : !llvm.ptr -> i64
    %ei = llvm.load %se1 : !llvm.ptr -> i64
    %dp = llvm.load %sd : !llvm.ptr -> i64
    %di = llvm.load %sd1 : !llvm.ptr -> i64
    %r2 = func.call @t_expect_eq(%r1, %dp, %ep, %c2) : (i64, i64, i64, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %di, %ei, %c3) : (i64, i64, i64, i64) -> i64
    %lp = llvm.getelementptr %pcm[15] : (!llvm.ptr) -> !llvm.ptr, i16
    %l16 = llvm.load %lp : !llvm.ptr -> i16
    %last = arith.extsi %l16 : i16 to i64
    %r4 = func.call @t_expect_eq(%r3, %last, %ep, %c4) : (i64, i64, i64, i64) -> i64
    // The WAVE IMA ADPCM writer against the reference blocks.
    // The two buffers (8 KiB) would fill the frame budget; they are heap.
    %wav = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %len = llvm.call @wav_encode_ima(%src, %c800, %c2, %c22050, %c0, %wav, %c4096) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %len, %c1084, %c5) : (i64, i64, i64, i64) -> i64
    %info = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %pr = llvm.call @wav_parse(%wav, %c1084, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r6 = func.call @t_expect_eq(%r5, %pr, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %ieq = func.call @t_memeq(%info, %want, %c72) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r7 = func.call @t_expect(%r6, %ieq, %c7) : (i64, i1, i64) -> i64
    %data = llvm.getelementptr %wav[60] : (!llvm.ptr) -> !llvm.ptr, i8
    %deq = func.call @t_memeq(%data, %blocks, %c1024) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r8 = func.call @t_expect(%r7, %deq, %c8) : (i64, i1, i64) -> i64
    // Decode the reference blocks: per block and channel the header
    // sample, then 63 groups of 4 bytes per channel.
    %outb = arith.muli %c2020, %c2 : i64
    %out = llvm.call @alloc(%outb) : (i64) -> !llvm.ptr
    %st = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %st1 = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    scf.for %b = %c0 to %c2 step %c1 : i64 {
      %bo = arith.muli %b, %c512 : i64
      %fo = arith.muli %b, %c505 : i64
      scf.for %c = %c0 to %c2 step %c1 : i64 {
        %ho0 = arith.muli %c, %c4 : i64
        %ho = arith.addi %bo, %ho0 : i64
        %hp = llvm.getelementptr %blocks[%ho] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p16 = llvm.load %hp {alignment = 1 : i64} : !llvm.ptr -> i16
        %pred = arith.extsi %p16 : i16 to i64
        %ip = llvm.getelementptr %hp[2] : (!llvm.ptr) -> !llvm.ptr, i8
        %i8 = llvm.load %ip : !llvm.ptr -> i8
        %idx = arith.extui %i8 : i8 to i64
        llvm.store %pred, %st : i64, !llvm.ptr
        llvm.store %idx, %st1 : i64, !llvm.ptr
        %f0 = arith.muli %fo, %c2 : i64
        %s0 = arith.addi %f0, %c : i64
        %s0p = llvm.getelementptr %out[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %p16, %s0p : i16, !llvm.ptr
        scf.for %g = %c0 to %c63 step %c1 : i64 {
          %g8 = arith.muli %g, %c8 : i64
          %go0 = arith.addi %bo, %c8 : i64
          %go1 = arith.addi %go0, %g8 : i64
          %go = arith.addi %go1, %ho0 : i64
          %gp = llvm.getelementptr %blocks[%go] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %fr0 = arith.addi %fo, %c1 : i64
          %fr = arith.addi %fr0, %g8 : i64
          %so0 = arith.muli %fr, %c2 : i64
          %so = arith.addi %so0, %c : i64
          %dst = llvm.getelementptr %out[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %k = llvm.call @adpcm_decode(%gp, %c4, %dst, %c2, %st) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        }
      }
    }
    %dg = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    llvm.call @sha256_digest(%dg, %out, %c3200) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %heq = func.call @t_memeq(%dg, %sha, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c9 = arith.constant 9 : i64
    %r9 = func.call @t_expect(%r8, %heq, %c9) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%wav) : (!llvm.ptr) -> ()
    return %r9 : i64
  }
}
