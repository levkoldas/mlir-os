// FastCDC content-defined chunking (Wen Xia, Yukun Zhou, Hong Jiang, Dan
// Feng, Yu Hua, Yuchong Hu, Qing Liu, Yucheng Zhang, "The Design of Fast
// Content-Defined Chunking for Data Deduplication Based Storage Systems",
// IEEE TPDS 31(9), 2020: FastCDC2020, Algorithm 2; first described at
// USENIX ATC 2016).
//
// Gear rolling hash: fp = (fp << 1) + Gear[byte] over a fixed table of 256
// u64 values, so a byte stops influencing fp 64 bytes after it was hashed
// and every cut point depends only on the bytes just before it.  The table
// here is Gear[i] = splitmix64(i) (Steele, Lea, Flood, OOPSLA 2014: z = i +
// 0x9E3779B97F4A7C15; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9; z = (z ^ z >>
// 27) * 0x94D049BB133111EB; z ^ z >> 31), a constant global: chunk
// boundaries decide which pieces deduplicate (store/cdc.mlir), so the
// table and masks are fixed.
//
// Cut-point skipping: the first `min` bytes of a chunk are not hashed.
// Normalized chunking: with bits = floor(log2(normal)), positions below
// `normal` test the stricter MaskS (bits + 2 one-bits, capped at 48) and
// positions from `normal` on test the looser MaskL (max(1, bits - 2)
// one-bits), concentrating chunk sizes around `normal`.  As in the paper's
// padded masks the one-bits are spread out (zeros interleaved) over the
// hash's high 48 bits, which depend on the most bytes: a mask of k bits
// has bit 63 - floor(j * 48 / k) set for j in [0, k).  A position i
// (offset from the chunk start) is a cut when fp & mask == 0 after hashing
// byte i; the chunk then ends after that byte.
//
// Two bytes per loop iteration (FastCDC2020's "rolling two bytes each
// time"), both states computed: fp_a = (fp << 1) + Gear[a] tested, then
// fp = (fp_a << 1) + Gear[b] tested, so the cut points are exactly the
// byte-at-a-time ones.  The paper's cheaper form, (fp << 2) + (Gear[a] <<
// 1) tested against mask << 1, needs masks clear of bit 63; moving the
// masks off bit 63 would move every boundary, and the store's dedup pieces
// (store/cdc.mlir) are found again only under the same boundaries, so the
// mask layout stays as it is.
//
// API:
//   fastcdc_cut(src, len, min, normal, max) -> i64
//     src: bytes to chunk; len: bytes available at src; min <= normal <=
//     max: chunk size bounds (bytes, min >= 0, normal >= 1).  Returns the
//     length of the first chunk: len when len <= min, otherwise a value in
//     [min + 1, min(len, max)] (min(len, max) when no cut point is found).
//     Chunking a stream calls it repeatedly on the remaining bytes.
//
// Complexity: O(min(len, max)) time, O(1) space.
module {
  llvm.mlir.global internal constant @fastcdc_gear(dense<[-2152535657050944081, -7995527694508729151, -7541218347953203506, 2092789425003139053, 7958955049054603978, 7134611160154358618, -4799528948525441024, 7191089600892374487, -7037347547344193994, -5859373336115519388, 614480483733483466, 5833679380957638813, -7764212369254871293, -4266536433689457921, 7685909621375755838, -8693192994549575675, 6764836397866521095, -9186087665489710237, 1234184003990712370, -4881772309812929980, 3900778703475868044, 489215147674969543, -4031318727804449270, -1668625442929540650, -6140446985676120508, -6770949640989198583, -4343734038048715302, -7544033835432737142, -8044424495745788820, -4937271565411561616, -6273981045315334706, -2929144642507117846, -1518980640785161215, 3174492301114349736, -8564670916400471027, 5574532911583637595, -1606916276571817445, -4059056057579886329, -1512699648912621904, -3572946980067025172, 3935774486848180498, 1265094156158224713, -4767286540954276203, -5014216602933006456, -340821038812474285, -582666427928917290, -4976944935746785273, 8913683988413733765, 291080821224767267, 2038608524547893592, -4969719147650657077, 6762955539682377832, -453651019953061814, -4008620433193537674, -4880012962450640011, 7931773194558452508, -7126771794132131513, 3892645080117226033, 9056593541966880722, -7597076093810329540, -4968894309939447961, 4719769192585930289, 3616225228971510762, -8326010472259879371, -2984072045296972605, 3965022595533706929, 3178540356880283481, -1896390971614198588, 368342364169337290, 6003839248161056871, 7424157817344609039, -3408748666638837073, -8186207492830622566, -3418513350286140853, 5329533497540776603, -8412065011434420316, -1876585591560152142, 7086638178683056257, 6271748679462446236, -8676804462035448029, -4783243616791654021, -7957279602082591499, 1002036849063315980, 685060799451887893, -3502566552263851198, 7932416640711727352, -3222587535588144715, -809356907263006270, 4439252105671733795, -3388917876749333114, -1182511411641069882, -552526745116739118, -7108773605410801809, -341177895293932105, -732091456477728473, -327054986932344948, 7075883509774426401, 5718913436695043505, -1085744880512107243, 4824385676517010403, 2532601429470541124, -3386062195037776105, 1243045329627533100, 1866550240620900528, 5149949291087212246, -4926187683138981485, 2475505609494469522, 2522708310006964940, -3667634786339592428, -5535188619465339682, -8031624166412584729, -489119811194387639, 8322708147046919738, -5863492831055086740, 7402764794868543633, 5692280587187851116, -2684695330129445007, 5412126991504962750, 8288105064287199793, 3066530030326113719, 213235391877949750, 2936217767587523410, 1766186853405588596, -5414281315512073941, -3334741836031563783, -3852887585483466878, -5468195238730629261, 4588524522137214616, -6056168542916579906, -7620021774673260523, 8361847590266283331, -8194114408064951856, -5598848385696792957, 283545940951472360, -1703351338945219170, -8242758528125192206, 4413419251928811825, 7641485672361121627, -5958422727165163842, 3628886295211392483, -1835365245043679583, -5267539713925328420, -6126193421176672175, -6145473925646490569, 7518142022867140872, 6443721252915813847, 3884191051923679857, 4434623615375371796, 2567215163496524159, 3082911595961197696, -520672635019369304, -5560504317249701527, -863959066109089230, 5556391513672054180, -8003022280744327193, -314756056074615680, -7592287900735085567, 8389253293679179366, 4348727781342549896, 7294718685450441387, -7990674053568626944, -7434734287664030746, 1439860313952550465, -4222968885928414220, -4567912237072604624, -295913599409265081, -4197011831856794345, -5725697138240386695, 6613474315883560813, -1468346652140066323, 5709529872722685114, -3880991441964128766, 6324342846970663236, 333013510707886610, 7514200000578077153, -4969341721976607280, 7544784243361311007, 8346100818921284029, -7537498815658448396, 489503802456916415, -5877460503429337564, 2935772237847478965, 9191661375739200469, 4285767305400068431, 2422743717134523638, 3638928751631197414, 206112525064394600, -9149052283996086309, -8104734280440531354, -3437060615143473871, 1434110149463548485, -177994426712367595, -595835081787399208, 2914380442709976269, -5265010612470694988, 6616389739668441417, 78350552875603143, -4321310636730373639, -7881292256444264378, 1678227255434177717, 4545245708110107337, -6366168261267318804, -1830181887393535848, -5398585510163528090, 1669485836469994413, -6256257950811802548, 7764880849542401124, -9045750091598147861, 5621867568970652368, -6433225110189069184, -1672072434760044279, -1351595116780207573, 2349795952729772421, -7615131944596147026, 4100462258288108073, -1846749364394700423, -3917490720198440088, -3195074978590225617, 3911689957754131815, -2475585954788393007, 594492520465601300, 7255830705509247015, -8726085376929659373, -1535921284375811950, 2570829354940271745, -8165036894529059081, -7182498224650992819, 8136366241869743180, -8873004102322799530, 5041728370232640815, -5823135017198171577, 7580044024164808114, 7761314653172008095, 3366007655283134767, -6632053633274115695, 6891898409403446906, 1105320251969121883, -1103481871488989168, -4944977776997215977, -5231943102631402987, -4707649977528165154, -1614981338676382116, 8210609491974554501, 4382590103070185798, 7464496237744838505, 4863137989774621669, 6153227672419271684, 7757563950941602299, -5289356609239176204, -2166249331562157590, -3290087768555782580, 9102940088911286829, 5302934877338729550, 3591310641178525461, -2725136384062415871, 3714432240112385972]> : tensor<256xi64>) {addr_space = 0 : i32} : !llvm.array<256 x i64>

  // Mask with k one-bits spread over bits 63..16 (1 <= k <= 48).
  func.func private @fastcdc_mask(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c48 = arith.constant 48 : i64
    %c63 = arith.constant 63 : i64
    %m = scf.for %j = %c0 to %k step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %t = arith.muli %j, %c48 : i64
      %q = arith.divui %t, %k : i64
      %pos = arith.subi %c63, %q : i64
      %bit = arith.shli %c1, %pos : i64
      %n = arith.ori %acc, %bit : i64
      scf.yield %n : i64
    }
    return %m : i64
  }

  // Hashes bytes [from, to) of src into fp until fp & mask == 0, two bytes
  // per step; returns (cut position + 1, or to when none, fp, 1 when a cut
  // was found).
  func.func private @fastcdc_scan(%src: !llvm.ptr, %from: i64, %to: i64, %fp0: i64, %mask: i64) -> (i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %true = arith.constant true
    %gear = llvm.mlir.addressof @fastcdc_gear : !llvm.ptr
    %span = arith.subi %to, %from : i64
    %odd = arith.andi %span, %c1 : i64
    %to2 = arith.subi %to, %odd : i64
    %r:3 = scf.while (%i = %from, %fp = %fp0, %hit = %false) : (i64, i64, i1) -> (i64, i64, i1) {
      %more = arith.cmpi ult, %i, %to2 : i64
      %nohit = arith.xori %hit, %true : i1
      %go = arith.andi %more, %nohit : i1
      scf.condition(%go) %i, %fp, %hit : i64, i64, i1
    } do {
    ^bb0(%ii: i64, %f: i64, %h: i1):
      %ga = func.call @fastcdc_g(%src, %gear, %ii) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ij = arith.addi %ii, %c1 : i64
      %gb = func.call @fastcdc_g(%src, %gear, %ij) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %f1 = arith.shli %f, %c1 : i64
      %fa = arith.addi %f1, %ga : i64
      %ta = arith.andi %fa, %mask : i64
      %cuta = arith.cmpi eq, %ta, %c0 : i64
      %fa1 = arith.shli %fa, %c1 : i64
      %fb = arith.addi %fa1, %gb : i64
      %tb = arith.andi %fb, %mask : i64
      %cutb = arith.cmpi eq, %tb, %c0 : i64
      %i1 = arith.addi %ii, %c1 : i64
      %i2 = arith.addi %ii, %c2 : i64
      %in = arith.select %cuta, %i1, %i2 : i64
      %cut = arith.ori %cuta, %cutb : i1
      scf.yield %in, %fb, %cut : i64, i64, i1
    }
    // The odd last byte, one step.
    %tail = arith.cmpi ne, %odd, %c0 : i64
    %nohit = arith.xori %r#2, %true : i1
    %step = arith.andi %tail, %nohit : i1
    %o:3 = scf.if %step -> (i64, i64, i1) {
      %g = func.call @fastcdc_g(%src, %gear, %to2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %sh = arith.shli %r#1, %c1 : i64
      %nf = arith.addi %sh, %g : i64
      %t = arith.andi %nf, %mask : i64
      %cut = arith.cmpi eq, %t, %c0 : i64
      scf.yield %to, %nf, %cut : i64, i64, i1
    } else {
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i1
    }
    return %o#0, %o#1, %o#2 : i64, i64, i1
  }

  // Gear[src[i]].
  func.func private @fastcdc_g(%src: !llvm.ptr, %gear: !llvm.ptr, %i: i64) -> i64 {
    %bp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b8 = llvm.load %bp : !llvm.ptr -> i8
    %b = arith.extui %b8 : i8 to i64
    %gp = llvm.getelementptr %gear[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %g = llvm.load %gp : !llvm.ptr -> i64
    return %g : i64
  }

  func.func @fastcdc_cut(%src: !llvm.ptr, %len: i64, %min: i64, %normal: i64, %max: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c48 = arith.constant 48 : i64
    %c63 = arith.constant 63 : i64
    %c0 = arith.constant 0 : i64
    %short = arith.cmpi ule, %len, %min : i64
    %res = scf.if %short -> (i64) {
      scf.yield %len : i64
    } else {
      %n = arith.minui %len, %max : i64
      %nz = arith.maxui %normal, %c1 : i64
      %lz = math.ctlz %nz : i64
      %bits = arith.subi %c63, %lz : i64
      %ks0 = arith.addi %bits, %c2 : i64
      %ks = arith.minui %ks0, %c48 : i64
      %big = arith.cmpi ugt, %bits, %c2 : i64
      %kl0 = arith.subi %bits, %c2 : i64
      %kl = arith.select %big, %kl0, %c1 : i64
      %ms = func.call @fastcdc_mask(%ks) : (i64) -> i64
      %ml = func.call @fastcdc_mask(%kl) : (i64) -> i64
      %nrm0 = arith.minui %normal, %n : i64
      %nrm = arith.maxui %nrm0, %min : i64
      %a:3 = func.call @fastcdc_scan(%src, %min, %nrm, %c0, %ms) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i1)
      %r = scf.if %a#2 -> (i64) {
        scf.yield %a#0 : i64
      } else {
        %b:3 = func.call @fastcdc_scan(%src, %nrm, %n, %a#1, %ml) : (!llvm.ptr, i64, i64, i64, i64) -> (i64, i64, i1)
        scf.yield %b#0 : i64
      }
      scf.yield %r : i64
    }
    return %res : i64
  }
}
