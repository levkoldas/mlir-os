// Ogg page container (RFC 3533 sections 6-7): page header parsing and the
// page checksum.
//
// ogg_parse_page(page, len, out[5]) -> 5 | -1
//   Checks len >= 27, the "OggS" capture pattern, stream structure version
//   0 and that the segment table fits in len; stores {header_type,
//   bitstream serial, page sequence number, header length = 27 +
//   page_segments, page size = header length + the sum of the lacing
//   values}.  The page body may run past len (a truncated stream): the
//   caller compares the page size with what it holds.
// ogg_verify_crc(page, len) -> 0 | -1
//   0 when the page ogg_parse_page reads at `page` lies inside len and its
//   checksum field (bytes 22..25) matches the CRC of the page with that
//   field taken as zero; -1 otherwise.  The Ogg CRC is CRC-32 with
//   polynomial 0x04C11DB7, initial value 0, no reflection and no final xor;
//   it differs from CRC-32/IEEE and is used only by Ogg.  The page is read
//   in place: the CRC runs over [0, 22), four zero bytes and [26, size).
// Parsing is O(page_segments); the CRC is table-driven (a 1 KiB table, one
// lookup per byte), O(page size) time and O(1) extra space.
module {
  llvm.mlir.global internal constant @ogp_magic("OggS")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @le32_ld(!llvm.ptr) -> i64

  // ogg_crc32 byte table: T[i] = the CRC register after shifting i << 24
  // through 8 rounds of the polynomial (MSB first).
  llvm.mlir.global internal constant @ogg_crc_t(dense<[0, 79764919, 159529838, 222504665, 319059676, 398814059, 445009330, 507990021, 638119352, 583659535, 797628118, 726387553, 890018660, 835552979, 1015980042, 944750013, 1276238704, 1221641927, 1167319070, 1095957929, 1595256236, 1540665371, 1452775106, 1381403509, 1780037320, 1859660671, 1671105958, 1733955601, 2031960084, 2111593891, 1889500026, 1952343757, -1742489888, -1662866601, -1851683442, -1788833735, -1960329156, -1880695413, -2103051438, -2040207643, -1104454824, -1159051537, -1213636554, -1284997759, -1389417084, -1444007885, -1532160278, -1603531939, -734892656, -789352409, -575645954, -646886583, -952755380, -1007220997, -827056094, -898286187, -231047128, -151282273, -71779514, -8804623, -515967244, -436212925, -390279782, -327299027, 881225847, 809987520, 1023691545, 969234094, 662832811, 591600412, 771767749, 717299826, 311336399, 374308984, 453813921, 533576470, 25881363, 88864420, 134795389, 214552010, 2023205639, 2086057648, 1897238633, 1976864222, 1804852699, 1867694188, 1645340341, 1724971778, 1587496639, 1516133128, 1461550545, 1406951526, 1302016099, 1230646740, 1142491917, 1087903418, -1398421865, -1469785312, -1524105735, -1578704818, -1079922613, -1151291908, -1239184603, -1293773166, -1968362705, -1905510760, -2094067647, -2014441994, -1716953613, -1654112188, -1876203875, -1796572374, -525066777, -462094256, -382327159, -302564546, -206542021, -143559028, -97365931, -17609246, -960696225, -1031934488, -817968335, -872425850, -709327229, -780559564, -600130067, -654598054, 1762451694, 1842216281, 1619975040, 1682949687, 2047383090, 2127137669, 1938468188, 2001449195, 1325665622, 1271206113, 1183200824, 1111960463, 1543535498, 1489069629, 1434599652, 1363369299, 622672798, 568075817, 748617968, 677256519, 907627842, 853037301, 1067152940, 995781531, 51762726, 131386257, 177728840, 240578815, 269590778, 349224269, 429104020, 491947555, -248556018, -168932423, -122852000, -60002089, -500490030, -420856475, -341238852, -278395381, -685261898, -739858943, -559578920, -630940305, -1004286614, -1058877219, -845023740, -916395085, -1119974018, -1174433591, -1262701040, -1333941337, -1371866206, -1426332139, -1481064244, -1552294533, -1690935098, -1611170447, -1833673816, -1770699233, -2009983462, -1930228819, -2119160460, -2056179517, 1569362073, 1498123566, 1409854455, 1355396672, 1317987909, 1246755826, 1192025387, 1137557660, 2072149281, 2135122070, 1912620623, 1992383480, 1753615357, 1816598090, 1627664531, 1707420964, 295390185, 358241886, 404320391, 483945776, 43990325, 106832002, 186451547, 266083308, 932423249, 861060070, 1041341759, 986742920, 613929101, 542559546, 756411363, 701822548, -978770311, -1050133554, -869589737, -924188512, -693284699, -764654318, -550540341, -605129092, -475935807, -413084042, -366743377, -287118056, -257573603, -194731862, -114850189, -35218492, -1984365303, -1921392450, -2143631769, -2063868976, -1698919467, -1635936670, -1824608069, -1744851700, -1347415887, -1418654458, -1506661409, -1561119128, -1129027987, -1200260134, -1254728445, -1309196108]> : tensor<256xi32>) : !llvm.array<256 x i32>

  // MSB-first CRC-32, polynomial 0x04C11DB7, no final xor, continued from
  // crc over n bytes: one table lookup per byte (Sarwate, "Computation of
  // Cyclic Redundancy Checks via Table Look-Up", CACM 31(8), 1988).
  func.func private @ogg_crc32(%crc0: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c24 = arith.constant 24 : i64
    %c255 = arith.constant 255 : i64
    %mask = arith.constant 4294967295 : i64
    %t = llvm.mlir.addressof @ogg_crc_t : !llvm.ptr
    %crc = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %crc0) -> (i64) : i64 {
      %pb = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %pb : !llvm.ptr -> i8
      %b = arith.extui %v : i8 to i64
      %top = arith.shrui %acc, %c24 : i64
      %ix0 = arith.xori %top, %b : i64
      %ix = arith.andi %ix0, %c255 : i64
      %tp = llvm.getelementptr %t[%ix] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %tv32 = llvm.load %tp : !llvm.ptr -> i32
      %tv = arith.extui %tv32 : i32 to i64
      %sh = arith.shli %acc, %c8 : i64
      %shm = arith.andi %sh, %mask : i64
      %nx = arith.xori %shm, %tv : i64
      scf.yield %nx : i64
    }
    return %crc : i64
  }

  func.func @ogg_verify_crc(%page: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c22 = arith.constant 22 : i64
    %c26 = arith.constant 26 : i64
    %cm1 = arith.constant -1 : i64
    %zero = arith.constant 0 : i32
    %out = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    %rp = func.call @ogg_parse_page(%page, %len, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %parsed = arith.cmpi eq, %rp, %c5 : i64
    %r = scf.if %parsed -> (i64) {
      %szp = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
      %size = llvm.load %szp : !llvm.ptr -> i64
      %fits = arith.cmpi ule, %size, %len : i64
      %v = scf.if %fits -> (i64) {
        // The checksum field counts as four zero bytes.
        %zf = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
        llvm.store %zero, %zf {alignment = 1 : i64} : i32, !llvm.ptr
        %a = func.call @ogg_crc32(%c0, %page, %c22) : (i64, !llvm.ptr, i64) -> i64
        %b = func.call @ogg_crc32(%a, %zf, %c4) : (i64, !llvm.ptr, i64) -> i64
        %tail = llvm.getelementptr %page[%c26] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %rest = arith.subi %size, %c26 : i64
        %crc = func.call @ogg_crc32(%b, %tail, %rest) : (i64, !llvm.ptr, i64) -> i64
        %stored_p = llvm.getelementptr %page[%c22] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %stored = func.call @le32_ld(%stored_p) : (!llvm.ptr) -> i64
        %match = arith.cmpi eq, %crc, %stored : i64
        %m = arith.select %match, %c0, %cm1 : i64
        scf.yield %m : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @ogg_parse_page(%page: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c14 = arith.constant 14 : i64
    %c18 = arith.constant 18 : i64
    %c26 = arith.constant 26 : i64
    %c27 = arith.constant 27 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %z32 = arith.constant 0 : i32
    %big = arith.cmpi uge, %len, %c27 : i64
    %r = scf.if %big -> (i64) {
      %magic = llvm.mlir.addressof @ogp_magic : !llvm.ptr
      %d = llvm.call @memcmp(%page, %magic, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %is_ogg = arith.cmpi eq, %d, %z32 : i32
      %pver = llvm.getelementptr %page[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ver = llvm.load %pver : !llvm.ptr -> i8
      %v0 = arith.cmpi eq, %ver, %z8 : i8
      %pnseg = llvm.getelementptr %page[%c26] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nv = llvm.load %pnseg : !llvm.ptr -> i8
      %nseg = arith.extui %nv : i8 to i64
      %hlen = arith.addi %nseg, %c27 : i64
      %fits = arith.cmpi ule, %hlen, %len : i64
      %ok0 = arith.andi %is_ogg, %v0 : i1
      %ok = arith.andi %ok0, %fits : i1
      %r2 = scf.if %ok -> (i64) {
        %ptype = llvm.getelementptr %page[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tv = llvm.load %ptype : !llvm.ptr -> i8
        %htype = arith.extui %tv : i8 to i64
        %pser = llvm.getelementptr %page[%c14] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %serial = func.call @le32_ld(%pser) : (!llvm.ptr) -> i64
        %pseq = llvm.getelementptr %page[%c18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %seq = func.call @le32_ld(%pseq) : (!llvm.ptr) -> i64
        // Body: the sum of the lacing values.
        %lace = llvm.getelementptr %page[%c27] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %body = scf.for %i = %c0 to %nseg step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %lp = llvm.getelementptr %lace[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %lv = llvm.load %lp : !llvm.ptr -> i8
          %l = arith.extui %lv : i8 to i64
          %a = arith.addi %acc, %l : i64
          scf.yield %a : i64
        }
        %size = arith.addi %hlen, %body : i64
        %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %o4 = llvm.getelementptr %out[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %htype, %out : i64, !llvm.ptr
        llvm.store %serial, %o1 : i64, !llvm.ptr
        llvm.store %seq, %o2 : i64, !llvm.ptr
        llvm.store %hlen, %o3 : i64, !llvm.ptr
        llvm.store %size, %o4 : i64, !llvm.ptr
        scf.yield %c5 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
