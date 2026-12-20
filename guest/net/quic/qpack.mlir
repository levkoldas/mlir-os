// QPACK (RFC 9204): field compression for HTTP/3 with the static table,
// the dynamic table, Huffman string literals, a decoder and an encoder.
//
// Integers are RFC 7541 §5.1 prefix integers bounded to values below 2^62
// (at most 9 continuation bytes); strings (RFC 9204 §4.1.2, RFC 7541 §5.2)
// are raw or Huffman coded with the canonical code of RFC 7541 Appendix B.
// Huffman decoding is canonical-code decoding (A. Moffat, A. Turpin, "On
// the Implementation of Minimum Redundancy Prefix Codes", IEEE Trans.
// Commun. 45(10), 1997): the next 32 input bits, left-justified in a
// 64-bit buffer refilled a byte at a time (bits past the end read as
// ones), are below @qp_hlim[L] exactly when the symbol they start has a
// code of at most L bits; the shortest such L is its length and the
// symbol is @qp_hsyms[@qp_hoff[L] + the L-bit code] (symbols in (length,
// symbol) order).  A 5-8 bit symbol (most of HTTP text) costs 1-4 compares
// on a 248-byte table instead of one loop step per bit.  Decoding EOS,
// padding longer than 7 bits or padding that is not all ones is an
// error.  Encoding uses @qp_hcode /
// @qp_hlen (code and length per symbol) and is chosen when it is shorter
// than the raw string, unless the encoder was created with flag 1.
//
// Static table: RFC 9204 Appendix A, 99 entries, one blob of names
// (@qp_names) and one of values (@qp_vals) with 100 u16 offsets each.
// qpack_static_find hashes a name to bucket (8 x length + last octet) mod
// 128, whose entries (index order, CSR @qp_sb_off / @qp_sb_idx) are the
// only candidates: at most 14 (:status), 5.3 on average, instead of a
// scan of all 99.
//
// Dynamic table (§3.2): entries are kept in insertion order in a ring of
// MaxEntries = capacity limit / 32 slots of 32 bytes {data (name bytes
// then value bytes, one heap block), name length, value length, references}
// indexed by absolute index mod MaxEntries; an entry's size is name + value
// + 32 (§3.2.1), so live entries never exceed the slots.  Insertion evicts
// from the oldest end until the new entry fits (§3.2.2); a name reference
// to an entry evicted by that very insertion is copied first.  The table is
// @qp_table, embedded in both objects.
//
// Decoder: @qp_dec (guest/layout/qpack.mlir): pending decoder-stream output,
// the table, our SETTINGS limits, the Known Received Count, up to QP_PEND =
// 20480 bytes of an incomplete encoder-stream instruction, the blocked
// sections @qp_blocked and statistics (qpack_dec_stat 0..4).
//   Encoder instructions (§4.3): Set Dynamic Table Capacity (above the
//   maximum: error), Insert With Name Reference (static index < 99 or a
//   live dynamic relative index), Insert With Literal Name, Duplicate; an
//   entry larger than the capacity is an error.  Every error is
//   QPACK_ENCODER_STREAM_ERROR for the caller.  An instruction longer
//   than QP_PEND bytes is an error.
//   Field sections (§4.5): Required Insert Count decoded with the
//   MaxEntries wrap of §4.5.1.1, Base from the sign bit and Delta Base
//   (§4.5.1.2, sign 1 needs RIC > Delta Base).  A section whose RIC
//   exceeds the insert count is blocked (§2.1.2): its stream id is queued
//   (more than the maximum blocked streams is an error) and the caller
//   keeps the bytes and retries once qpack_dec_unblocked names the stream.
//   Field lines: indexed (static / relative dynamic), indexed post-Base,
//   literal with name reference (static / relative dynamic), literal with
//   post-Base name reference, literal with literal name (§4.5.2-4.5.6); a
//   dynamic reference must name a live entry with absolute index below
//   the RIC, and the RIC must be exactly the largest referenced absolute
//   index + 1 (§2.2.1, a larger RIC is treated as an error too).  Errors
//   are QPACK_DECOMPRESSION_FAILED for the caller.  A decoded section with
//   RIC > 0 emits Section Acknowledgment (§4.4.1) and raises the Known
//   Received Count to the RIC; qpack_dec_cancel emits Stream Cancellation
//   (§4.4.2); qpack_dec_out first emits Insert Count Increment (§4.4.3)
//   for insertions not yet acknowledged that way.
//
// Encoder: @qp_enc: pending encoder-stream output, the table, the peer's
// SETTINGS, the Known Received Count, flags, outstanding sections
// @qp_section, a partial decoder instruction, statistics (qpack_enc_stat
// 0..5) and whether settings were applied.
//   The capacity is min(peer maximum, 4096), announced with Set Dynamic
//   Table Capacity.  Per field line (Appendix C, single pass, Base = the
//   insert count when the section starts): a static exact match is
//   indexed; a dynamic exact match is indexed when it may be referenced,
//   after a Duplicate when it is draining (among the oldest entries
//   filling <= 1/4 of the capacity while the table is > 3/4 full) and a
//   copy fits; otherwise a field worth indexing (no identical entry is
//   waiting for acknowledgment, not content-length, date, authorization,
//   cookie or set-cookie, size <= 3/4 of the capacity) is
//   inserted (name reference to the static or a live dynamic entry, else a
//   literal name) when room can be made by evicting only evictable entries
//   (acknowledged, Known Received Count > index, and unreferenced by
//   outstanding sections, §2.1.1) and referenced at once (post-Base) when
//   the section may block; else a literal with a static or referenceable
//   dynamic name reference, else a literal name.  A section may block when
//   its stream already has a section above the Known Received Count or
//   fewer than the peer's blocked-streams limit sections are (§2.1.2;
//   counting sections over-approximates streams).  Each section with
//   dynamic references keeps {next, stream id, RIC, n, absolute indices[n]}
//   and holds a reference on each entry until its Section Acknowledgment
//   (which raises the Known Received Count to its RIC) or a Stream
//   Cancellation of its stream; Insert Count Increment raises the Known
//   Received Count.  Decoder-stream errors (acknowledging a stream without
//   outstanding sections, increment 0 or beyond the insert count, a
//   malformed instruction) are QPACK_DECODER_STREAM_ERROR for the caller.
//
// API (errors: -71 EPROTO = the QPACK error of the stream named above,
// -12 ENOMEM, -105 ENOBUFS):
//   qpack_dec_new(max_capacity, max_blocked) -> dec | null;  qpack_dec_free
//   qpack_dec_encoder_input(dec, data, len) -> 0 | -71 | -12
//   qpack_dec_section(dec, sid, block, len, cb, ctx) -> 0 | 1 (blocked: call
//       again with the same bytes once qpack_dec_unblocked returns sid) |
//       -71 | -12 | callback error.  cb(ctx, name, nlen, value, vlen) -> 0
//       | err for each field line in order; name/value are valid only
//       during the call.  Takes one 2 * len + 16 byte scratch buffer
//       from the calling task's scratch arena (sched_scratch,
//       mm/arena.mlir) and releases it before returning, unless a
//       callback allocated from that arena after it (h3.mlir keeps the
//       request path there): then the buffer stays until the caller
//       releases the mark it took around the call.  -12 when the task has
//       no arena.
//   qpack_dec_unblocked(dec) -> sid | -1   removes and returns a blocked
//       stream whose section can now be decoded
//   qpack_dec_cancel(dec, sid) -> 0 | -12  drops a blocked section of sid
//       and emits Stream Cancellation (none with maximum capacity 0)
//   qpack_dec_out(dec, &ptr) -> pending decoder-stream bytes | -12
//   qpack_dec_stat(dec, k) -> 0 inserts received, 1 dynamic references
//       decoded, 2 sections blocked, 3 Section Acknowledgments sent,
//       4 Stream Cancellations sent | -22
//   qpack_enc_new(flags) -> enc | null  (flags 1: never Huffman);
//       qpack_enc_free
//   qpack_enc_settings(enc, peer_max_capacity, peer_blocked) -> 0 | -12 |
//       -22 (applied before)
//   qpack_enc_decoder_input(enc, data, len) -> 0 | -71 | -12
//   qpack_enc_section(enc, sid, fields, n, out, cap) -> section length |
//       -105 | -12.  fields: n records {name, nlen, value, vlen} (32 B);
//       needs cap >= 20 + sum(nlen + vlen + 32)
//   qpack_enc_out(enc, &ptr) -> pending encoder-stream bytes
//   qpack_enc_stat(enc, k) -> 0 inserts, 1 dynamic references encoded,
//       2 sections encoded above the Known Received Count, 3 duplicates,
//       4 Section Acknowledgments received, 5 Stream Cancellations
//       received | -22
//   qpack_out_consume(obj, n)     drops n bytes from the front of the
//       decoder's or encoder's pending output (both keep it at offset 0)
//   qpack_huff_decode(src, n, dst) -> length | -71 (dst >= 8 n / 5 bytes)
//   qpack_huff_len(s, n) -> encoded bytes;  qpack_huff_encode(dst, s, n) ->
//       encoded bytes
//   qpack_static_find(name, nlen, value, vlen, out_name_index_ptr) ->
//       index of the matching entry | -1; *out = first entry with the name
//       or -1 (out may be null)
// Costs: decoding is O(len) plus at most 30 table steps per Huffman-coded
// output byte, O(1) per dynamic reference; an encoder-stream instruction
// is O(its length) plus O(1) per eviction; the encoder's static search is
// O(99) and its dynamic search O(MaxEntries) per field line, room checks
// O(MaxEntries) per insertion, blocked-stream checks and acknowledgments
// O(outstanding sections).  Space: the table holds at most its capacity
// of decoded bytes (a decoder entry block is sized for the longest
// decoding of its Huffman strings, at most 8/5 of their encoded length)
// and MaxEntries slots; the decoder
// QP_PEND bytes of instruction buffer and 16 bytes per blocked stream; the
// encoder 32 + 8 n bytes per outstanding section.
module {
  llvm.mlir.global internal constant @qp_names(":authority:pathagecontent-dispositioncontent-lengthcookiedateetagif-modified-sinceif-none-matchlast-modifiedlinklocationrefererset-cookie:method:method:method:method:method:method:method:scheme:scheme:status:status:status:status:statusacceptacceptaccept-encodingaccept-rangesaccess-control-allow-headersaccess-control-allow-headersaccess-control-allow-origincache-controlcache-controlcache-controlcache-controlcache-controlcache-controlcontent-encodingcontent-encodingcontent-typecontent-typecontent-typecontent-typecontent-typecontent-typecontent-typecontent-typecontent-typecontent-typecontent-typerangestrict-transport-securitystrict-transport-securitystrict-transport-securityvaryvaryx-content-type-optionsx-xss-protection:status:status:status:status:status:status:status:status:statusaccept-languageaccess-control-allow-credentialsaccess-control-allow-credentialsaccess-control-allow-headersaccess-control-allow-methodsaccess-control-allow-methodsaccess-control-allow-methodsaccess-control-expose-headersaccess-control-request-headersaccess-control-request-methodaccess-control-request-methodalt-svcauthorizationcontent-security-policyearly-dataexpect-ctforwardedif-rangeoriginpurposeservertiming-allow-originupgrade-insecure-requestsuser-agentx-forwarded-forx-frame-optionsx-frame-options")
  llvm.mlir.global internal constant @qp_noff(dense<[0, 10, 15, 18, 37, 51, 57, 61, 65, 82, 95, 108, 112, 120, 127, 137, 144, 151, 158, 165, 172, 179, 186, 193, 200, 207, 214, 221, 228, 235, 241, 247, 262, 275, 303, 331, 358, 371, 384, 397, 410, 423, 436, 452, 468, 480, 492, 504, 516, 528, 540, 552, 564, 576, 588, 600, 605, 630, 655, 680, 684, 688, 710, 726, 733, 740, 747, 754, 761, 768, 775, 782, 789, 804, 836, 868, 896, 924, 952, 980, 1009, 1039, 1068, 1097, 1104, 1117, 1140, 1150, 1159, 1168, 1176, 1182, 1189, 1195, 1214, 1239, 1249, 1264, 1279, 1294]> : tensor<100xi16>) {alignment = 2 : i64} : !llvm.array<100 x i16>
  llvm.mlir.global internal constant @qp_sb_off(dense<[0, 0, 0, 0, 0, 0, 1, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 10, 10, 11, 18, 21, 22, 22, 22, 22, 23, 24, 26, 27, 27, 27, 27, 27, 28, 42, 43, 43, 44, 44, 44, 46, 46, 46, 46, 47, 47, 47, 47, 47, 47, 48, 49, 49, 49, 49, 49, 52, 52, 52, 53, 64, 65, 65, 65, 66, 66, 66, 69, 69, 69, 69, 70, 70, 70, 76, 82, 82, 83, 83, 84, 84, 84, 86, 86, 87, 87, 88, 88, 88, 88, 89, 89, 89, 89, 91, 91, 91, 92, 94, 94, 95, 96, 96, 96, 96, 96, 98, 98, 98, 98, 98, 98, 98, 98, 98, 98, 99, 99, 99]> : tensor<129xi8>) {alignment = 64 : i64} : !llvm.array<129 x i8>
  llvm.mlir.global internal constant @qp_sb_idx(dense<[6, 3, 93, 7, 11, 55, 1, 5, 59, 60, 83, 15, 16, 17, 18, 19, 20, 21, 22, 23, 91, 90, 92, 61, 29, 30, 89, 13, 24, 25, 26, 27, 28, 63, 64, 65, 66, 67, 68, 69, 70, 71, 88, 12, 85, 86, 14, 94, 87, 56, 57, 58, 95, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 35, 0, 10, 81, 82, 9, 33, 34, 75, 76, 77, 78, 36, 37, 38, 39, 40, 41, 84, 4, 32, 79, 72, 31, 80, 42, 43, 96, 97, 98, 8, 62, 73, 74, 2]> : tensor<99xi8>) {alignment = 64 : i64} : !llvm.array<99 x i8>
  llvm.mlir.global internal constant @qp_vals("/00CONNECTDELETEGETHEADOPTIONSPOSTPUThttphttps103200304404503*/*application/dns-messagegzip, deflate, brbytescache-controlcontent-type*max-age=0max-age=2592000max-age=604800no-cacheno-storepublic, max-age=31536000brgzipapplication/dns-messageapplication/javascriptapplication/jsonapplication/x-www-form-urlencodedimage/gifimage/jpegimage/pngtext/csstext/html; charset=utf-8text/plaintext/plain;charset=utf-8bytes=0-max-age=31536000max-age=31536000; includesubdomainsmax-age=31536000; includesubdomains; preloadaccept-encodingoriginnosniff1; mode=block100204206302400403421425500FALSETRUE*getget, post, optionsoptionscontent-lengthcontent-typegetpostclearscript-src 'none'; object-src 'none'; base-uri 'none'1prefetch*1denysameorigin")
  llvm.mlir.global internal constant @qp_voff(dense<[0, 0, 1, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 10, 16, 19, 23, 30, 34, 37, 41, 46, 49, 52, 55, 58, 61, 64, 87, 104, 109, 122, 134, 135, 144, 159, 173, 181, 189, 213, 215, 219, 242, 264, 280, 313, 322, 332, 341, 349, 373, 383, 407, 415, 431, 466, 510, 525, 531, 538, 551, 554, 557, 560, 563, 566, 569, 572, 575, 578, 578, 583, 587, 588, 591, 609, 616, 630, 642, 645, 649, 654, 654, 707, 708, 708, 708, 708, 708, 716, 716, 717, 718, 718, 718, 722, 732]> : tensor<100xi16>) {alignment = 2 : i64} : !llvm.array<100 x i16>
  // Canonical code of RFC 7541 Appendix B (code counts per length 5..30:
  // 10 26 32 6 0 5 3 2 6 2 3 0 0 0 3 8 13 26 29 12 4 15 19 29 0 4):
  // @qp_hlim[L] = (first code of length L + count of length L) << (32 - L)
  // (2^32 at L = 30, so the search always ends), @qp_hoff[L] = symbols of
  // shorter codes - first code of length L.
  llvm.mlir.global internal constant @qp_hlim(dense<[0, 0, 0, 0, 0, 1342177280, 3087007744, 4160749568, 4261412864, 4261412864, 4282384384, 4288675840, 4290772992, 4293918720, 4294443008, 4294836224, 4294836224, 4294836224, 4294836224, 4294860800, 4294893568, 4294920192, 4294946816, 4294961664, 4294964736, 4294965248, 4294966208, 4294966816, 4294967280, 4294967280, 4294967296]> : tensor<31xi64>) {alignment = 64 : i64} : !llvm.array<31 x i64>
  llvm.mlir.global internal constant @qp_hoff(dense<[0, 0, 0, 0, 0, 0, -10, -56, -180, -434, -942, -1963, -4008, -8100, -16290, -32672, -65439, -130973, -262041, -524177, -1048452, -2097010, -4194139, -8388423, -16777020, -33554226, -67108642, -134217489, -268435202, -536870657, -1073741567]> : tensor<31xi64>) {alignment = 64 : i64} : !llvm.array<31 x i64>
  llvm.mlir.global internal constant @qp_hsyms(dense<[48, 49, 50, 97, 99, 101, 105, 111, 115, 116, 32, 37, 45, 46, 47, 51, 52, 53, 54, 55, 56, 57, 61, 65, 95, 98, 100, 102, 103, 104, 108, 109, 110, 112, 114, 117, 58, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 89, 106, 107, 113, 118, 119, 120, 121, 122, 38, 42, 44, 59, 88, 90, 33, 34, 40, 41, 63, 39, 43, 124, 35, 62, 0, 36, 64, 91, 93, 126, 94, 125, 60, 96, 123, 92, 195, 208, 128, 130, 131, 162, 184, 194, 224, 226, 153, 161, 167, 172, 176, 177, 179, 209, 216, 217, 227, 229, 230, 129, 132, 133, 134, 136, 146, 154, 156, 160, 163, 164, 169, 170, 173, 178, 181, 185, 186, 187, 189, 190, 196, 198, 228, 232, 233, 1, 135, 137, 138, 139, 140, 141, 143, 147, 149, 150, 151, 152, 155, 157, 158, 165, 166, 168, 174, 175, 180, 182, 183, 188, 191, 197, 231, 239, 9, 142, 144, 145, 148, 159, 171, 206, 215, 225, 236, 237, 199, 207, 234, 235, 192, 193, 200, 201, 202, 205, 210, 213, 218, 219, 238, 240, 242, 243, 255, 203, 204, 211, 212, 214, 221, 222, 223, 241, 244, 245, 246, 247, 248, 250, 251, 252, 253, 254, 2, 3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 127, 220, 249, 10, 13, 22, 256]> : tensor<257xi16>) {alignment = 2 : i64} : !llvm.array<257 x i16>
  llvm.mlir.global internal constant @qp_hcode(dense<[8184, 8388568, 268435426, 268435427, 268435428, 268435429, 268435430, 268435431, 268435432, 16777194, 1073741820, 268435433, 268435434, 1073741821, 268435435, 268435436, 268435437, 268435438, 268435439, 268435440, 268435441, 268435442, 1073741822, 268435443, 268435444, 268435445, 268435446, 268435447, 268435448, 268435449, 268435450, 268435451, 20, 1016, 1017, 4090, 8185, 21, 248, 2042, 1018, 1019, 249, 2043, 250, 22, 23, 24, 0, 1, 2, 25, 26, 27, 28, 29, 30, 31, 92, 251, 32764, 32, 4091, 1020, 8186, 33, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 252, 115, 253, 8187, 524272, 8188, 16380, 34, 32765, 3, 35, 4, 36, 5, 37, 38, 39, 6, 116, 117, 40, 41, 42, 7, 43, 118, 44, 8, 9, 45, 119, 120, 121, 122, 123, 32766, 2044, 16381, 8189, 268435452, 1048550, 4194258, 1048551, 1048552, 4194259, 4194260, 4194261, 8388569, 4194262, 8388570, 8388571, 8388572, 8388573, 8388574, 16777195, 8388575, 16777196, 16777197, 4194263, 8388576, 16777198, 8388577, 8388578, 8388579, 8388580, 2097116, 4194264, 8388581, 4194265, 8388582, 8388583, 16777199, 4194266, 2097117, 1048553, 4194267, 4194268, 8388584, 8388585, 2097118, 8388586, 4194269, 4194270, 16777200, 2097119, 4194271, 8388587, 8388588, 2097120, 2097121, 4194272, 2097122, 8388589, 4194273, 8388590, 8388591, 1048554, 4194274, 4194275, 4194276, 8388592, 4194277, 4194278, 8388593, 67108832, 67108833, 1048555, 524273, 4194279, 8388594, 4194280, 33554412, 67108834, 67108835, 67108836, 134217694, 134217695, 67108837, 16777201, 33554413, 524274, 2097123, 67108838, 134217696, 134217697, 67108839, 134217698, 16777202, 2097124, 2097125, 67108840, 67108841, 268435453, 134217699, 134217700, 134217701, 1048556, 16777203, 1048557, 2097126, 4194281, 2097127, 2097128, 8388595, 4194282, 4194283, 33554414, 33554415, 16777204, 16777205, 67108842, 8388596, 67108843, 134217702, 67108844, 67108845, 134217703, 134217704, 134217705, 134217706, 134217707, 268435454, 134217708, 134217709, 134217710, 134217711, 134217712, 67108846, 1073741823]> : tensor<257xi32>) {alignment = 4 : i64} : !llvm.array<257 x i32>
  llvm.mlir.global internal constant @qp_hlen(dense<[13, 23, 28, 28, 28, 28, 28, 28, 28, 24, 30, 28, 28, 30, 28, 28, 28, 28, 28, 28, 28, 28, 30, 28, 28, 28, 28, 28, 28, 28, 28, 28, 6, 10, 10, 12, 13, 6, 8, 11, 10, 10, 8, 11, 8, 6, 6, 6, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7, 8, 15, 6, 12, 10, 13, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 7, 8, 13, 19, 13, 14, 6, 15, 5, 6, 5, 6, 5, 6, 6, 6, 5, 7, 7, 6, 6, 6, 5, 6, 7, 6, 5, 5, 6, 7, 7, 7, 7, 7, 15, 11, 14, 13, 28, 20, 22, 20, 20, 22, 22, 22, 23, 22, 23, 23, 23, 23, 23, 24, 23, 24, 24, 22, 23, 24, 23, 23, 23, 23, 21, 22, 23, 22, 23, 23, 24, 22, 21, 20, 22, 22, 23, 23, 21, 23, 22, 22, 24, 21, 22, 23, 23, 21, 21, 22, 21, 23, 22, 23, 23, 20, 22, 22, 22, 23, 22, 22, 23, 26, 26, 20, 19, 22, 23, 22, 25, 26, 26, 26, 27, 27, 26, 24, 25, 19, 21, 26, 27, 27, 26, 27, 24, 21, 21, 26, 26, 28, 27, 27, 27, 20, 24, 20, 21, 22, 21, 21, 23, 22, 22, 25, 25, 24, 24, 26, 23, 26, 27, 26, 26, 27, 27, 27, 27, 27, 28, 27, 27, 27, 27, 27, 26, 30]> : tensor<257xi8>) : !llvm.array<257 x i8>
  llvm.mlir.global internal constant @qp_ni0("content-length")
  llvm.mlir.global internal constant @qp_ni1("date")
  llvm.mlir.global internal constant @qp_ni2("authorization")
  llvm.mlir.global internal constant @qp_ni3("cookie")
  llvm.mlir.global internal constant @qp_ni4("set-cookie")

  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @sched_scratch() -> !llvm.ptr
  llvm.func @arena_mark(!llvm.ptr) -> i64
  llvm.func @arena_alloc(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @arena_release(!llvm.ptr, i64)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  //===-- helpers ----------------------------------------------------------===//

  func.func private @ld8(%p: !llvm.ptr, %off: i64) -> i64 {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }
  func.func private @st8(%p: !llvm.ptr, %off: i64, %v: i64) {
    %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %t = arith.trunci %v : i64 to i8
    llvm.store %t, %q : i8, !llvm.ptr
    return
  }
  // Element i of a 100-entry u16 offset table.
  func.func private @off16(%tab: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %tab[0, %i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<100 x i16>
    %v = llvm.load %q : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }
  // Static entry i (< 99): name, name length, value, value length.
  func.func private @qp_static(%i: i64) -> (!llvm.ptr, i64, !llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %i1 = arith.addi %i, %c1 : i64
    %nt = llvm.mlir.addressof @qp_noff : !llvm.ptr
    %vt = llvm.mlir.addressof @qp_voff : !llvm.ptr
    %n0 = func.call @off16(%nt, %i) : (!llvm.ptr, i64) -> i64
    %n1 = func.call @off16(%nt, %i1) : (!llvm.ptr, i64) -> i64
    %v0 = func.call @off16(%vt, %i) : (!llvm.ptr, i64) -> i64
    %v1 = func.call @off16(%vt, %i1) : (!llvm.ptr, i64) -> i64
    %names = llvm.mlir.addressof @qp_names : !llvm.ptr
    %vals = llvm.mlir.addressof @qp_vals : !llvm.ptr
    %np = llvm.getelementptr %names[%n0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %vp = llvm.getelementptr %vals[%v0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %nl = arith.subi %n1, %n0 : i64
    %vl = arith.subi %v1, %v0 : i64
    return %np, %nl, %vp, %vl : !llvm.ptr, i64, !llvm.ptr, i64
  }
  func.func private @qp_eq(%a: !llvm.ptr, %al: i64, %b: !llvm.ptr, %bl: i64) -> i1 {
    %c0 = arith.constant 0 : i32
    %same = arith.cmpi eq, %al, %bl : i64
    %r = scf.if %same -> (i1) {
      %d = llvm.call @memcmp(%a, %b, %al) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.cmpi eq, %d, %c0 : i32
      scf.yield %z : i1
    } else {
      scf.yield %same : i1
    }
    return %r : i1
  }
  // Fields the encoder never inserts (they change per message or are
  // sensitive).
  func.func private @qp_noindex(%n: !llvm.ptr, %nl: i64) -> i1 {
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %g0 = llvm.mlir.addressof @qp_ni0 : !llvm.ptr
    %g1 = llvm.mlir.addressof @qp_ni1 : !llvm.ptr
    %g2 = llvm.mlir.addressof @qp_ni2 : !llvm.ptr
    %g3 = llvm.mlir.addressof @qp_ni3 : !llvm.ptr
    %g4 = llvm.mlir.addressof @qp_ni4 : !llvm.ptr
    %e0 = func.call @qp_eq(%n, %nl, %g0, %c14) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e1 = func.call @qp_eq(%n, %nl, %g1, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e2 = func.call @qp_eq(%n, %nl, %g2, %c13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e3 = func.call @qp_eq(%n, %nl, %g3, %c6) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %e4 = func.call @qp_eq(%n, %nl, %g4, %c10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    %a = arith.ori %e0, %e1 : i1
    %b = arith.ori %e2, %e3 : i1
    %c = arith.ori %a, %b : i1
    %r = arith.ori %c, %e4 : i1
    return %r : i1
  }

  //===-- prefix integers (RFC 7541 §5.1) ---------------------------------===//

  // Decodes the nbits-prefix integer at p[pos]: (next position, value), or
  // (-1, 0) when the input ends inside it, (-2, 0) when it is >= 2^62.
  func.func private @qp_int(%p: !llvm.ptr, %len: i64, %pos: i64, %nbits: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c56 = arith.constant 56 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %cm2 = arith.constant -2 : i64
    %lim = arith.constant 4611686018427387904 : i64
    %have = arith.cmpi slt, %pos, %len : i64
    cf.cond_br %have, ^first, ^ret(%cm1, %c0 : i64, i64)
  ^first:
    %b = func.call @ld8(%p, %pos) : (!llvm.ptr, i64) -> i64
    %one = arith.shli %c1, %nbits : i64
    %mask = arith.subi %one, %c1 : i64
    %v0 = arith.andi %b, %mask : i64
    %p1 = arith.addi %pos, %c1 : i64
    %small = arith.cmpi ult, %v0, %mask : i64
    cf.cond_br %small, ^ret(%p1, %v0 : i64, i64), ^more(%p1, %mask, %c0 : i64, i64, i64)
  ^more(%q: i64, %v: i64, %m: i64):
    %mok = arith.cmpi ule, %m, %c56 : i64
    cf.cond_br %mok, ^avail, ^ret(%cm2, %c0 : i64, i64)
  ^avail:
    %qhave = arith.cmpi slt, %q, %len : i64
    cf.cond_br %qhave, ^byte, ^ret(%cm1, %c0 : i64, i64)
  ^byte:
    %bb = func.call @ld8(%p, %q) : (!llvm.ptr, i64) -> i64
    %q1 = arith.addi %q, %c1 : i64
    %low = arith.andi %bb, %c127 : i64
    %add = arith.shli %low, %m : i64
    %v1 = arith.addi %v, %add : i64
    %over = arith.cmpi uge, %v1, %lim : i64
    %m1 = arith.addi %m, %c7 : i64
    %cont = arith.andi %bb, %c128 : i64
    %again = arith.cmpi ne, %cont, %c0 : i64
    cf.cond_br %over, ^ret(%cm2, %c0 : i64, i64), ^next
  ^next:
    cf.cond_br %again, ^more(%q1, %v1, %m1 : i64, i64, i64), ^ret(%q1, %v1 : i64, i64)
  ^ret(%rp: i64, %rv: i64):
    return %rp, %rv : i64, i64
  }

  // Encodes v with an nbits prefix whose upper bits are flags: bytes written
  // (at most 10).
  func.func private @qp_put_int(%out: !llvm.ptr, %flags: i64, %nbits: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %one = arith.shli %c1, %nbits : i64
    %mask = arith.subi %one, %c1 : i64
    %small = arith.cmpi ult, %v, %mask : i64
    cf.cond_br %small, ^one, ^multi
  ^one:
    %b0 = arith.ori %flags, %v : i64
    func.call @st8(%out, %c0, %b0) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%c1 : i64)
  ^multi:
    %bm = arith.ori %flags, %mask : i64
    func.call @st8(%out, %c0, %bm) : (!llvm.ptr, i64, i64) -> ()
    %r0 = arith.subi %v, %mask : i64
    cf.br ^loop(%r0, %c1 : i64, i64)
  ^loop(%r: i64, %i: i64):
    %big = arith.cmpi uge, %r, %c128 : i64
    cf.cond_br %big, ^emit, ^last
  ^emit:
    %lo = arith.andi %r, %c127 : i64
    %eb = arith.ori %lo, %c128 : i64
    func.call @st8(%out, %i, %eb) : (!llvm.ptr, i64, i64) -> ()
    %rn = arith.shrui %r, %c7 : i64
    %in = arith.addi %i, %c1 : i64
    cf.br ^loop(%rn, %in : i64, i64)
  ^last:
    func.call @st8(%out, %i, %r) : (!llvm.ptr, i64, i64) -> ()
    %n = arith.addi %i, %c1 : i64
    cf.br ^ret(%n : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  //===-- strings (RFC 9204 §4.1.2, RFC 7541 §5.2, Appendix B) ------------===//

  func.func @qpack_huff_decode(%src: !llvm.ptr, %n: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c32 = arith.constant 32 : i64
    %c56 = arith.constant 56 : i64
    %c255 = arith.constant 255 : i64
    %c256 = arith.constant 256 : i64
    %eproto = arith.constant -71 : i64
    %nbits = arith.shli %n, %c3 : i64
    %ltab = llvm.mlir.addressof @qp_hlim : !llvm.ptr
    %otab = llvm.mlir.addressof @qp_hoff : !llvm.ptr
    %stab = llvm.mlir.addressof @qp_hsyms : !llvm.ptr
    cf.br ^sym(%c0, %c0, %c0, %c0, %c0 : i64, i64, i64, i64, i64)
  // bp: bits consumed; acc: the next nb bits, left-justified; rd: next
  // input byte for acc.
  ^sym(%bp: i64, %acc: i64, %nb: i64, %rd: i64, %olen: i64):
    %end = arith.cmpi uge, %bp, %nbits : i64
    cf.cond_br %end, ^ret(%olen : i64), ^fill(%acc, %nb, %rd : i64, i64, i64)
  ^fill(%fa: i64, %fn: i64, %fr: i64):
    %room = arith.cmpi ule, %fn, %c56 : i64
    cf.cond_br %room, ^more, ^peek(%fa, %fn, %fr : i64, i64, i64)
  ^more:
    %inb = arith.cmpi ult, %fr, %n : i64
    %byte = scf.if %inb -> (i64) {
      %v = func.call @ld8(%src, %fr) : (!llvm.ptr, i64) -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c255 : i64
    }
    %sh = arith.subi %c56, %fn : i64
    %bv = arith.shli %byte, %sh : i64
    %fa1 = arith.ori %fa, %bv : i64
    %fn1 = arith.addi %fn, %c8 : i64
    %fr1 = arith.addi %fr, %c1 : i64
    cf.br ^fill(%fa1, %fn1, %fr1 : i64, i64, i64)
  ^peek(%pa: i64, %pn: i64, %pr: i64):
    %top = arith.shrui %pa, %c32 : i64
    cf.br ^len(%c5 : i64)
  ^len(%l: i64):
    %lq = llvm.getelementptr %ltab[0, %l] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<31 x i64>
    %lim = llvm.load %lq : !llvm.ptr -> i64
    %longer = arith.cmpi uge, %top, %lim : i64
    %l1 = arith.addi %l, %c1 : i64
    cf.cond_br %longer, ^len(%l1 : i64), ^got
  ^got:
    %rem = arith.subi %nbits, %bp : i64
    %fits = arith.cmpi ule, %l, %rem : i64
    cf.cond_br %fits, ^emit, ^tail(%rem : i64)
  ^emit:
    %csh = arith.subi %c32, %l : i64
    %code = arith.shrui %top, %csh : i64
    %oq = llvm.getelementptr %otab[0, %l] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<31 x i64>
    %off = llvm.load %oq : !llvm.ptr -> i64
    %si = arith.addi %off, %code : i64
    %sq = llvm.getelementptr %stab[0, %si] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<257 x i16>
    %sym16 = llvm.load %sq : !llvm.ptr -> i16
    %sym = arith.extui %sym16 : i16 to i64
    %eos = arith.cmpi eq, %sym, %c256 : i64
    cf.cond_br %eos, ^ret(%eproto : i64), ^store
  ^store:
    func.call @st8(%dst, %olen, %sym) : (!llvm.ptr, i64, i64) -> ()
    %olen1 = arith.addi %olen, %c1 : i64
    %acc1 = arith.shli %pa, %l : i64
    %nb1 = arith.subi %pn, %l : i64
    %bp1 = arith.addi %bp, %l : i64
    cf.br ^sym(%bp1, %acc1, %nb1, %pr, %olen1 : i64, i64, i64, i64, i64)
  ^tail(%r: i64):
    // The input ends inside a symbol: its last r bits are padding, which
    // must be at most 7 bits of the EOS prefix (all ones).
    %long = arith.cmpi ugt, %r, %c7 : i64
    cf.cond_br %long, ^ret(%eproto : i64), ^pad
  ^pad:
    %psh = arith.subi %c32, %r : i64
    %pbits = arith.shrui %top, %psh : i64
    %one = arith.shli %c1, %r : i64
    %ones = arith.subi %one, %c1 : i64
    %allone = arith.cmpi eq, %pbits, %ones : i64
    cf.cond_br %allone, ^ret(%olen : i64), ^ret(%eproto : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func private @qp_hbits(%sym: i64) -> i64 {
    %t = llvm.mlir.addressof @qp_hlen : !llvm.ptr
    %q = llvm.getelementptr %t[0, %sym] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<257 x i8>
    %b = llvm.load %q : !llvm.ptr -> i8
    %v = arith.extui %b : i8 to i64
    return %v : i64
  }

  func.func @qpack_huff_len(%s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %bits = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %sym = func.call @ld8(%s, %i) : (!llvm.ptr, i64) -> i64
      %l = func.call @qp_hbits(%sym) : (i64) -> i64
      %a1 = arith.addi %acc, %l : i64
      scf.yield %a1 : i64
    }
    %r7 = arith.addi %bits, %c7 : i64
    %r = arith.shrui %r7, %c3 : i64
    return %r : i64
  }

  func.func @qpack_huff_encode(%dst: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %ct = llvm.mlir.addressof @qp_hcode : !llvm.ptr
    cf.br ^loop(%c0, %c0, %c0, %c0 : i64, i64, i64, i64)
  ^loop(%i: i64, %acc: i64, %nb: i64, %o: i64):
    %done = arith.cmpi uge, %i, %n : i64
    cf.cond_br %done, ^tail(%acc, %nb, %o : i64, i64, i64), ^sym
  ^sym:
    %sym = func.call @ld8(%s, %i) : (!llvm.ptr, i64) -> i64
    %cq = llvm.getelementptr %ct[0, %sym] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<257 x i32>
    %c32 = llvm.load %cq : !llvm.ptr -> i32
    %code = arith.extui %c32 : i32 to i64
    %l = func.call @qp_hbits(%sym) : (i64) -> i64
    %sa = arith.shli %acc, %l : i64
    %acc1 = arith.ori %sa, %code : i64
    %nb1 = arith.addi %nb, %l : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.br ^emit(%acc1, %nb1, %o, %i1 : i64, i64, i64, i64)
  ^emit(%a: i64, %b: i64, %oo: i64, %ni: i64):
    %full = arith.cmpi uge, %b, %c8 : i64
    cf.cond_br %full, ^byte, ^loop(%ni, %a, %b, %oo : i64, i64, i64, i64)
  ^byte:
    %b8 = arith.subi %b, %c8 : i64
    %top = arith.shrui %a, %b8 : i64
    %by = arith.andi %top, %c255 : i64
    func.call @st8(%dst, %oo, %by) : (!llvm.ptr, i64, i64) -> ()
    %one = arith.shli %c1, %b8 : i64
    %mask = arith.subi %one, %c1 : i64
    %a2 = arith.andi %a, %mask : i64
    %oo1 = arith.addi %oo, %c1 : i64
    cf.br ^emit(%a2, %b8, %oo1, %ni : i64, i64, i64, i64)
  ^tail(%ta: i64, %tb: i64, %to: i64):
    %none = arith.cmpi eq, %tb, %c0 : i64
    cf.cond_br %none, ^ret(%to : i64), ^pad
  ^pad:
    %sh = arith.subi %c8, %tb : i64
    %hi = arith.shli %ta, %sh : i64
    %ones = arith.shrui %c255, %tb : i64
    %pv = arith.ori %hi, %ones : i64
    %pb = arith.andi %pv, %c255 : i64
    func.call @st8(%dst, %to, %pb) : (!llvm.ptr, i64, i64) -> ()
    %to1 = arith.addi %to, %c1 : i64
    cf.br ^ret(%to1 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // String literal header at p[pos], H bit above an nbits length prefix:
  // (data position | -1 truncated (data included) | -2 invalid, encoded
  // length, H).
  func.func private @qp_str_hdr(%p: !llvm.ptr, %len: i64, %pos: i64, %nbits: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %have = arith.cmpi slt, %pos, %len : i64
    cf.cond_br %have, ^head, ^ret(%cm1, %c0, %c0 : i64, i64, i64)
  ^head:
    %b = func.call @ld8(%p, %pos) : (!llvm.ptr, i64) -> i64
    %hs = arith.shrui %b, %nbits : i64
    %h = arith.andi %hs, %c1 : i64
    %li:2 = func.call @qp_int(%p, %len, %pos, %nbits) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %bad = arith.cmpi slt, %li#0, %c0 : i64
    cf.cond_br %bad, ^ret(%li#0, %c0, %c0 : i64, i64, i64), ^size
  ^size:
    %avail = arith.subi %len, %li#0 : i64
    %fits = arith.cmpi ule, %li#1, %avail : i64
    cf.cond_br %fits, ^ret(%li#0, %li#1, %h : i64, i64, i64), ^ret(%cm1, %c0, %c0 : i64, i64, i64)
  ^ret(%rp: i64, %rl: i64, %rh: i64):
    return %rp, %rl, %rh : i64, i64, i64
  }

  // Bytes needed to hold the decoding of an n-byte string with flag h.
  func.func private @qp_str_cap(%n: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %huff = arith.cmpi ne, %h, %c0 : i64
    %x8 = arith.shli %n, %c3 : i64
    %d5 = arith.divui %x8, %c5 : i64
    %hc = arith.addi %d5, %c1 : i64
    %r = arith.select %huff, %hc, %n : i64
    return %r : i64
  }

  // Copies (h = 0) or Huffman-decodes the n bytes at src into dst: length
  // | -71.
  func.func private @qp_str_copy(%src: !llvm.ptr, %n: i64, %h: i64, %dst: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %huff = arith.cmpi ne, %h, %c0 : i64
    %r = scf.if %huff -> (i64) {
      %d = func.call @qpack_huff_decode(%src, %n, %dst) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %d : i64
    } else {
      %x = llvm.call @memcpy(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %n : i64
    }
    return %r : i64
  }

  // The string literal at p[pos] (field sections): (next position | -1 |
  // -2, data, length).  Huffman output goes to dst.
  func.func private @qp_str(%p: !llvm.ptr, %len: i64, %pos: i64, %nbits: i64, %dst: !llvm.ptr) -> (i64, !llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %cm2 = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %sh:3 = func.call @qp_str_hdr(%p, %len, %pos, %nbits) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
    %bad = arith.cmpi slt, %sh#0, %c0 : i64
    cf.cond_br %bad, ^ret(%sh#0, %null, %c0 : i64, !llvm.ptr, i64), ^body
  ^body:
    %sp = llvm.getelementptr %p[%sh#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %end = arith.addi %sh#0, %sh#1 : i64
    %huff = arith.cmpi ne, %sh#2, %c0 : i64
    cf.cond_br %huff, ^huff, ^ret(%end, %sp, %sh#1 : i64, !llvm.ptr, i64)
  ^huff:
    %dl = func.call @qpack_huff_decode(%sp, %sh#1, %dst) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %hbad = arith.cmpi slt, %dl, %c0 : i64
    cf.cond_br %hbad, ^ret(%cm2, %null, %c0 : i64, !llvm.ptr, i64), ^ret(%end, %dst, %dl : i64, !llvm.ptr, i64)
  ^ret(%rp: i64, %rs: !llvm.ptr, %rl: i64):
    return %rp, %rs, %rl : i64, !llvm.ptr, i64
  }

  // Writes s as a string literal whose length has an nbits prefix under
  // flags (H = 1 << nbits): Huffman when huff != 0 and shorter.  Bytes
  // written (at most 10 + n).
  func.func private @qp_put_str(%out: !llvm.ptr, %flags: i64, %nbits: i64, %s: !llvm.ptr, %n: i64, %huff: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %hl = func.call @qpack_huff_len(%s, %n) : (!llvm.ptr, i64) -> i64
    %shorter = arith.cmpi ult, %hl, %n : i64
    %allowed = arith.cmpi ne, %huff, %c0 : i64
    %use = arith.andi %shorter, %allowed : i1
    cf.cond_br %use, ^h, ^raw
  ^h:
    %hb = arith.shli %c1, %nbits : i64
    %f = arith.ori %flags, %hb : i64
    %k = func.call @qp_put_int(%out, %f, %nbits, %hl) : (!llvm.ptr, i64, i64, i64) -> i64
    %d = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w = func.call @qpack_huff_encode(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %r = arith.addi %k, %w : i64
    return %r : i64
  ^raw:
    %k2 = func.call @qp_put_int(%out, %flags, %nbits, %n) : (!llvm.ptr, i64, i64, i64) -> i64
    %d2 = llvm.getelementptr %out[%k2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%d2, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %r2 = arith.addi %k2, %n : i64
    return %r2 : i64
  }

  //===-- output buffer {ptr, len, cap} at offset 0 -----------------------===//

  // Room for need more bytes: where to write | null (out of memory).
  func.func private @qp_room(%o: !llvm.ptr, %need: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %len = layout.load %o, @qp_out::@len : !llvm.ptr -> i64
    %cap = layout.load %o, @qp_out::@cap : !llvm.ptr -> i64
    %want = arith.addi %len, %need : i64
    %fits = arith.cmpi ule, %want, %cap : i64
    cf.cond_br %fits, ^have, ^grow
  ^grow:
    %dbl = arith.shli %cap, %c1 : i64
    %m0 = arith.maxui %dbl, %want : i64
    %ncap = arith.maxui %m0, %c256 : i64
    %nb = llvm.call @alloc(%ncap) : (i64) -> !llvm.ptr
    %nomem_z = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %nb, %nomem_z : !llvm.ptr
    cf.cond_br %nomem, ^ret(%null : !llvm.ptr), ^move
  ^move:
    %old = layout.load %o, @qp_out::@buf : !llvm.ptr -> !llvm.ptr
    %x = llvm.call @memcpy(%nb, %old, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.call @free(%old) : (!llvm.ptr) -> ()
    layout.store %nb, %o, @qp_out::@buf : !llvm.ptr, !llvm.ptr
    layout.store %ncap, %o, @qp_out::@cap : i64, !llvm.ptr
    cf.br ^have
  ^have:
    %buf = layout.load %o, @qp_out::@buf : !llvm.ptr -> !llvm.ptr
    %w = llvm.getelementptr %buf[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.br ^ret(%w : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // Appends one prefix integer: 0 | -12.
  func.func private @qp_out_int(%o: !llvm.ptr, %flags: i64, %nbits: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c10 = arith.constant 10 : i64
    %enomem = arith.constant -12 : i64
    %w = func.call @qp_room(%o, %c10) : (!llvm.ptr, i64) -> !llvm.ptr
    %nomem_z = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %w, %nomem_z : !llvm.ptr
    cf.cond_br %nomem, ^ret(%enomem : i64), ^put
  ^put:
    %k = func.call @qp_put_int(%w, %flags, %nbits, %v) : (!llvm.ptr, i64, i64, i64) -> i64
    %ly1 = layout.load %o, @qp_out::@len : !llvm.ptr -> i64
    %ly2 = arith.addi %ly1, %k : i64
    layout.store %ly2, %o, @qp_out::@len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @qpack_out_consume(%o: !llvm.ptr, %n: i64) {
    %len = layout.load %o, @qp_out::@len : !llvm.ptr -> i64
    %rest = arith.subi %len, %n : i64
    %buf = layout.load %o, @qp_out::@buf : !llvm.ptr -> !llvm.ptr
    %src = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memmove(%buf, %src, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rest, %o, @qp_out::@len : i64, !llvm.ptr
    return
  }

  //===-- dynamic table (§3.2), t = object + 24 ---------------------------===//

  func.func private @tab_slot(%t: !llvm.ptr, %a: i64) -> !llvm.ptr {
    %slots = layout.load %t, @qp_table::@slots : !llvm.ptr -> !llvm.ptr
    %ns = layout.load %t, @qp_table::@nslots : !llvm.ptr -> i64
    %i = arith.remui %a, %ns : i64
    %esz = layout.size @qp_entry
    %o = arith.muli %i, %esz : i64
    %s = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %s : !llvm.ptr
  }

  // Slots for a capacity limit of maxcap bytes: 0 | -12.
  func.func private @tab_init(%t: !llvm.ptr, %maxcap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %enomem = arith.constant -12 : i64
    %ns = arith.shrui %maxcap, %c5 : i64
    layout.store %ns, %t, @qp_table::@nslots : i64, !llvm.ptr
    %none = arith.cmpi eq, %ns, %c0 : i64
    cf.cond_br %none, ^ret(%c0 : i64), ^alloc
  ^alloc:
    %bytes = arith.shli %ns, %c5 : i64
    %s = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    layout.store %s, %t, @qp_table::@slots : !llvm.ptr, !llvm.ptr
    %nomem_z = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %s, %nomem_z : !llvm.ptr
    cf.cond_br %nomem, ^ret(%enomem : i64), ^ret(%c0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func private @tab_esize(%s: !llvm.ptr) -> i64 {
    %c32 = arith.constant 32 : i64
    %nl = layout.load %s, @qp_entry::@nlen : !llvm.ptr -> i64
    %vl = layout.load %s, @qp_entry::@vlen : !llvm.ptr -> i64
    %a = arith.addi %nl, %vl : i64
    %r = arith.addi %a, %c32 : i64
    return %r : i64
  }

  // Evicts the oldest entry.
  func.func private @tab_evict(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %a = layout.load %t, @qp_table::@oldest : !llvm.ptr -> i64
    %s = func.call @tab_slot(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
    %sz = func.call @tab_esize(%s) : (!llvm.ptr) -> i64
    %data = layout.load %s, @qp_entry::@data : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%data) : (!llvm.ptr) -> ()
    layout.store %null, %s, @qp_entry::@data : !llvm.ptr, !llvm.ptr
    %neg = arith.subi %c0, %sz : i64
    %ly3 = layout.load %t, @qp_table::@size : !llvm.ptr -> i64
    %ly4 = arith.addi %ly3, %neg : i64
    layout.store %ly4, %t, @qp_table::@size : i64, !llvm.ptr
    %a1 = arith.addi %a, %c1 : i64
    layout.store %a1, %t, @qp_table::@oldest : i64, !llvm.ptr
    return
  }

  // Evicts oldest entries until sz more bytes fit the capacity.
  func.func private @tab_make_room(%t: !llvm.ptr, %sz: i64) {
    cf.br ^loop
  ^loop:
    %cap = layout.load %t, @qp_table::@cap : !llvm.ptr -> i64
    %size = layout.load %t, @qp_table::@size : !llvm.ptr -> i64
    %ins = layout.load %t, @qp_table::@inserts : !llvm.ptr -> i64
    %drop = layout.load %t, @qp_table::@oldest : !llvm.ptr -> i64
    %need = arith.addi %size, %sz : i64
    %over = arith.cmpi ugt, %need, %cap : i64
    %live = arith.cmpi ult, %drop, %ins : i64
    %go = arith.andi %over, %live : i1
    cf.cond_br %go, ^evict, ^ret
  ^evict:
    func.call @tab_evict(%t) : (!llvm.ptr) -> ()
    cf.br ^loop
  ^ret:
    return
  }

  // Appends an entry (room already made): its absolute index.
  func.func private @tab_add(%t: !llvm.ptr, %data: !llvm.ptr, %nl: i64, %vl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %a = layout.load %t, @qp_table::@inserts : !llvm.ptr -> i64
    %s = func.call @tab_slot(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %data, %s, @qp_entry::@data : !llvm.ptr, !llvm.ptr
    layout.store %nl, %s, @qp_entry::@nlen : i64, !llvm.ptr
    layout.store %vl, %s, @qp_entry::@vlen : i64, !llvm.ptr
    layout.store %c0, %s, @qp_entry::@refs : i64, !llvm.ptr
    %sz = func.call @tab_esize(%s) : (!llvm.ptr) -> i64
    %ly5 = layout.load %t, @qp_table::@size : !llvm.ptr -> i64
    %ly6 = arith.addi %ly5, %sz : i64
    layout.store %ly6, %t, @qp_table::@size : i64, !llvm.ptr
    %a1 = arith.addi %a, %c1 : i64
    layout.store %a1, %t, @qp_table::@inserts : i64, !llvm.ptr
    return %a : i64
  }

  func.func private @tab_free(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ns = layout.load %t, @qp_table::@nslots : !llvm.ptr -> i64
    %any = arith.cmpi ne, %ns, %c0 : i64
    cf.cond_br %any, ^loop, ^ret
  ^loop:
    %ins = layout.load %t, @qp_table::@inserts : !llvm.ptr -> i64
    %drop = layout.load %t, @qp_table::@oldest : !llvm.ptr -> i64
    %live = arith.cmpi ult, %drop, %ins : i64
    cf.cond_br %live, ^evict, ^slots
  ^evict:
    func.call @tab_evict(%t) : (!llvm.ptr) -> ()
    cf.br ^loop
  ^slots:
    %s = layout.load %t, @qp_table::@slots : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // Newest live entry equal to (name, value) and newest with the name:
  // (absolute index | -1, absolute index | -1).
  func.func private @tab_find(%t: !llvm.ptr, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ins = layout.load %t, @qp_table::@inserts : !llvm.ptr -> i64
    %drop = layout.load %t, @qp_table::@oldest : !llvm.ptr -> i64
    %a0 = arith.subi %ins, %c1 : i64
    cf.br ^loop(%a0, %cm1 : i64, i64)
  ^loop(%a: i64, %nm: i64):
    %end = arith.cmpi slt, %a, %drop : i64
    %a1 = arith.subi %a, %c1 : i64
    cf.cond_br %end, ^ret(%cm1, %nm : i64, i64), ^check
  ^check:
    %s = func.call @tab_slot(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
    %d = layout.load %s, @qp_entry::@data : !llvm.ptr -> !llvm.ptr
    %enl = layout.load %s, @qp_entry::@nlen : !llvm.ptr -> i64
    %evl = layout.load %s, @qp_entry::@vlen : !llvm.ptr -> i64
    %namq = func.call @qp_eq(%n, %nl, %d, %enl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %namq, ^named, ^loop(%a1, %nm : i64, i64)
  ^named:
    %unset = arith.cmpi slt, %nm, %c0 : i64
    %nm1 = arith.select %unset, %a, %nm : i64
    %ev = llvm.getelementptr %d[%enl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %valq = func.call @qp_eq(%v, %vl, %ev, %evl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %valq, ^ret(%a, %nm1 : i64, i64), ^loop(%a1, %nm1 : i64, i64)
  ^ret(%r: i64, %rn: i64):
    return %r, %rn : i64, i64
  }

  // Bytes of the live entries older than absolute index a.
  func.func private @tab_older(%t: !llvm.ptr, %a: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %drop = layout.load %t, @qp_table::@oldest : !llvm.ptr -> i64
    %c0 = arith.constant 0 : i64
    %sum = scf.for %i = %drop to %a step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = func.call @tab_slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %sz = func.call @tab_esize(%s) : (!llvm.ptr) -> i64
      %acc1 = arith.addi %acc, %sz : i64
      scf.yield %acc1 : i64
    }
    return %sum : i64
  }

  //===-- decoder (§2.2, §4.3, §4.4, §4.5) ------------------------------===//

  func.func @qpack_dec_new(%maxcap: i64, %maxblocked: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %size = layout.size @qp_dec
    %pend = arith.constant 20480 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %d = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %d, %none_z : !llvm.ptr
    cf.cond_br %none, ^ret(%null : !llvm.ptr), ^init
  ^init:
    layout.store %maxcap, %d, @qp_dec::@max_cap : i64, !llvm.ptr
    layout.store %maxblocked, %d, @qp_dec::@max_blocked : i64, !llvm.ptr
    %pb = llvm.call @alloc(%pend) : (i64) -> !llvm.ptr
    layout.store %pb, %d, @qp_dec::@pend : !llvm.ptr, !llvm.ptr
    %bn = arith.maxui %maxblocked, %c1 : i64
    %bb = arith.shli %bn, %c4 : i64
    %bl = llvm.call @alloc(%bb) : (i64) -> !llvm.ptr
    layout.store %bl, %d, @qp_dec::@blocked : !llvm.ptr, !llvm.ptr
    %t = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %rt = func.call @tab_init(%t, %maxcap) : (!llvm.ptr, i64) -> i64
    %n0_z = llvm.mlir.zero : !llvm.ptr
    %n0 = llvm.icmp "eq" %pb, %n0_z : !llvm.ptr
    %n1_z = llvm.mlir.zero : !llvm.ptr
    %n1 = llvm.icmp "eq" %bl, %n1_z : !llvm.ptr
    %n2 = arith.cmpi ne, %rt, %c0 : i64
    %n01 = arith.ori %n0, %n1 : i1
    %bad = arith.ori %n01, %n2 : i1
    cf.cond_br %bad, ^fail, ^ret(%d : !llvm.ptr)
  ^fail:
    func.call @qpack_dec_free(%d) : (!llvm.ptr) -> ()
    cf.br ^ret(%null : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  func.func @qpack_dec_free(%d: !llvm.ptr) {
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %d, %none_z : !llvm.ptr
    cf.cond_br %none, ^ret, ^free
  ^free:
    %t = layout.addr %d, @qp_dec::@table : !llvm.ptr
    func.call @tab_free(%t) : (!llvm.ptr) -> ()
    %ly7 = layout.addr %d, @qp_dec::@out : !llvm.ptr
    %o = layout.load %ly7, @qp_out::@buf : !llvm.ptr -> !llvm.ptr
    %p = layout.load %d, @qp_dec::@pend : !llvm.ptr -> !llvm.ptr
    %b = layout.load %d, @qp_dec::@blocked : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%b) : (!llvm.ptr) -> ()
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  // Inserts the entry held in buf (name then value, owned): 0 | -71 (larger
  // than the capacity; buf is freed).
  func.func private @qd_insert(%d: !llvm.ptr, %buf: !llvm.ptr, %nl: i64, %vl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %eproto = arith.constant -71 : i64
    %t = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %a = arith.addi %nl, %vl : i64
    %sz = arith.addi %a, %c32 : i64
    %ly8 = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %cap = layout.load %ly8, @qp_table::@cap : !llvm.ptr -> i64
    %big = arith.cmpi ugt, %sz, %cap : i64
    cf.cond_br %big, ^toobig, ^add
  ^toobig:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %eproto : i64
  ^add:
    func.call @tab_make_room(%t, %sz) : (!llvm.ptr, i64) -> ()
    %abs = func.call @tab_add(%t, %buf, %nl, %vl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ly9 = arith.constant 0 : i64
    %ly10 = layout.load %d, @qp_dec::@stats[%ly9] : !llvm.ptr -> i64
    %ly11 = arith.addi %ly10, %c1 : i64
    layout.store %ly11, %d, @qp_dec::@stats[%ly9] : i64, !llvm.ptr
    return %c0 : i64
  }

  // Live entry by relative index rel from the insert count (encoder
  // stream, §3.2.4): slot | null.
  func.func private @qd_enc_rel(%d: !llvm.ptr, %rel: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ly12 = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %ins = layout.load %ly12, @qp_table::@inserts : !llvm.ptr -> i64
    %ly13 = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %drop = layout.load %ly13, @qp_table::@oldest : !llvm.ptr -> i64
    %live = arith.subi %ins, %drop : i64
    %ok = arith.cmpi ult, %rel, %live : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %t = layout.addr %d, @qp_dec::@table : !llvm.ptr
      %i1 = arith.subi %ins, %c1 : i64
      %a = arith.subi %i1, %rel : i64
      %s = func.call @tab_slot(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // One encoder-stream instruction at p[0..len): bytes consumed, 0 when
  // incomplete, -71 | -12.
  func.func private @qd_instr(%d: !llvm.ptr, %p: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c99 = arith.constant 99 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %eproto = arith.constant -71 : i64
    %enomem = arith.constant -12 : i64
    %b = func.call @ld8(%p, %c0) : (!llvm.ptr, i64) -> i64
    %b80 = arith.andi %b, %c128 : i64
    %b40 = arith.andi %b, %c64 : i64
    %b20 = arith.andi %b, %c32 : i64
    %isref = arith.cmpi ne, %b80, %c0 : i64
    %islit = arith.cmpi ne, %b40, %c0 : i64
    %iscap = arith.cmpi ne, %b20, %c0 : i64
    cf.cond_br %isref, ^nref, ^k2
  ^k2:
    cf.cond_br %islit, ^lit, ^k3
  ^k3:
    cf.cond_br %iscap, ^cap, ^dup
  ^nref:
    %ii:2 = func.call @qp_int(%p, %len, %c0, %c6) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    cf.br ^intchk(%ii#0 : i64)
  ^intchk(%ip: i64):
    %itrunc = arith.cmpi eq, %ip, %cm1 : i64
    %ibad = arith.cmpi slt, %ip, %c0 : i64
    cf.cond_br %itrunc, ^ret(%c0 : i64), ^intchk2
  ^intchk2:
    cf.cond_br %ibad, ^ret(%eproto : i64), ^nwhich
  ^nwhich:
    // Only Insert With Name Reference reaches here through ^intchk.
    cf.cond_br %islit, ^nstat, ^ndyn
  ^nstat:
    %sok = arith.cmpi ult, %ii#1, %c99 : i64
    cf.cond_br %sok, ^nstat2, ^ret(%eproto : i64)
  ^nstat2:
    %e:4 = func.call @qp_static(%ii#1) : (i64) -> (!llvm.ptr, i64, !llvm.ptr, i64)
    cf.br ^nval(%e#0, %e#1 : !llvm.ptr, i64)
  ^ndyn:
    %ds = func.call @qd_enc_rel(%d, %ii#1) : (!llvm.ptr, i64) -> !llvm.ptr
    %dnull_z = llvm.mlir.zero : !llvm.ptr
    %dnull = llvm.icmp "eq" %ds, %dnull_z : !llvm.ptr
    cf.cond_br %dnull, ^ret(%eproto : i64), ^ndyn2
  ^ndyn2:
    %dd = layout.load %ds, @qp_entry::@data : !llvm.ptr -> !llvm.ptr
    %dnl = layout.load %ds, @qp_entry::@nlen : !llvm.ptr -> i64
    cf.br ^nval(%dd, %dnl : !llvm.ptr, i64)
  ^nval(%np: !llvm.ptr, %nl: i64):
    %vh:3 = func.call @qp_str_hdr(%p, %len, %ii#0, %c7) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
    %vtrunc = arith.cmpi eq, %vh#0, %cm1 : i64
    %vbad = arith.cmpi slt, %vh#0, %c0 : i64
    cf.cond_br %vtrunc, ^ret(%c0 : i64), ^nval2
  ^nval2:
    cf.cond_br %vbad, ^ret(%eproto : i64), ^nval3
  ^nval3:
    %vcap = func.call @qp_str_cap(%vh#1, %vh#2) : (i64, i64) -> i64
    %t0 = arith.addi %nl, %vcap : i64
    %t1 = arith.addi %t0, %c1 : i64
    %buf = llvm.call @alloc(%t1) : (i64) -> !llvm.ptr
    %bnull_z = llvm.mlir.zero : !llvm.ptr
    %bnull = llvm.icmp "eq" %buf, %bnull_z : !llvm.ptr
    cf.cond_br %bnull, ^ret(%enomem : i64), ^nval4
  ^nval4:
    %x = llvm.call @memcpy(%buf, %np, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %vsrc = llvm.getelementptr %p[%vh#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %vdst = llvm.getelementptr %buf[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %vl = func.call @qp_str_copy(%vsrc, %vh#1, %vh#2, %vdst) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %vend = arith.addi %vh#0, %vh#1 : i64
    cf.br ^insert(%buf, %nl, %vl, %vend : !llvm.ptr, i64, i64, i64)
  ^insert(%ib: !llvm.ptr, %inl: i64, %ivl: i64, %iend: i64):
    %ivbad = arith.cmpi slt, %ivl, %c0 : i64
    cf.cond_br %ivbad, ^badstr(%ib : !llvm.ptr), ^insert2
  ^insert2:
    %ir = func.call @qd_insert(%d, %ib, %inl, %ivl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %irbad = arith.cmpi slt, %ir, %c0 : i64
    cf.cond_br %irbad, ^ret(%ir : i64), ^ret(%iend : i64)
  ^badstr(%fb: !llvm.ptr):
    llvm.call @free(%fb) : (!llvm.ptr) -> ()
    cf.br ^ret(%eproto : i64)
  ^lit:
    %nh:3 = func.call @qp_str_hdr(%p, %len, %c0, %c5) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
    %ntrunc = arith.cmpi eq, %nh#0, %cm1 : i64
    %nbad = arith.cmpi slt, %nh#0, %c0 : i64
    cf.cond_br %ntrunc, ^ret(%c0 : i64), ^lit2
  ^lit2:
    cf.cond_br %nbad, ^ret(%eproto : i64), ^lit3
  ^lit3:
    %nend = arith.addi %nh#0, %nh#1 : i64
    %lh:3 = func.call @qp_str_hdr(%p, %len, %nend, %c7) : (!llvm.ptr, i64, i64, i64) -> (i64, i64, i64)
    %ltrunc = arith.cmpi eq, %lh#0, %cm1 : i64
    %lbad = arith.cmpi slt, %lh#0, %c0 : i64
    cf.cond_br %ltrunc, ^ret(%c0 : i64), ^lit4
  ^lit4:
    cf.cond_br %lbad, ^ret(%eproto : i64), ^lit5
  ^lit5:
    %ncap = func.call @qp_str_cap(%nh#1, %nh#2) : (i64, i64) -> i64
    %lcap = func.call @qp_str_cap(%lh#1, %lh#2) : (i64, i64) -> i64
    %l0 = arith.addi %ncap, %lcap : i64
    %l1 = arith.addi %l0, %c1 : i64
    %lb = llvm.call @alloc(%l1) : (i64) -> !llvm.ptr
    %lbnull_z = llvm.mlir.zero : !llvm.ptr
    %lbnull = llvm.icmp "eq" %lb, %lbnull_z : !llvm.ptr
    cf.cond_br %lbnull, ^ret(%enomem : i64), ^lit6
  ^lit6:
    %nsrc = llvm.getelementptr %p[%nh#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lnl = func.call @qp_str_copy(%nsrc, %nh#1, %nh#2, %lb) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %lnbad = arith.cmpi slt, %lnl, %c0 : i64
    cf.cond_br %lnbad, ^badstr(%lb : !llvm.ptr), ^lit7
  ^lit7:
    %lsrc = llvm.getelementptr %p[%lh#0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ldst = llvm.getelementptr %lb[%lnl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lvl = func.call @qp_str_copy(%lsrc, %lh#1, %lh#2, %ldst) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %lend = arith.addi %lh#0, %lh#1 : i64
    cf.br ^insert(%lb, %lnl, %lvl, %lend : !llvm.ptr, i64, i64, i64)
  ^cap:
    %ci:2 = func.call @qp_int(%p, %len, %c0, %c5) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %ctrunc = arith.cmpi eq, %ci#0, %cm1 : i64
    %cbad = arith.cmpi slt, %ci#0, %c0 : i64
    cf.cond_br %ctrunc, ^ret(%c0 : i64), ^cap2
  ^cap2:
    cf.cond_br %cbad, ^ret(%eproto : i64), ^cap3
  ^cap3:
    %max = layout.load %d, @qp_dec::@max_cap : !llvm.ptr -> i64
    %over = arith.cmpi ugt, %ci#1, %max : i64
    cf.cond_br %over, ^ret(%eproto : i64), ^cap4
  ^cap4:
    %t = layout.addr %d, @qp_dec::@table : !llvm.ptr
    layout.store %ci#1, %t, @qp_table::@cap : i64, !llvm.ptr
    func.call @tab_make_room(%t, %c0) : (!llvm.ptr, i64) -> ()
    cf.br ^ret(%ci#0 : i64)
  ^dup:
    %di:2 = func.call @qp_int(%p, %len, %c0, %c5) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %dtrunc = arith.cmpi eq, %di#0, %cm1 : i64
    %dbad = arith.cmpi slt, %di#0, %c0 : i64
    cf.cond_br %dtrunc, ^ret(%c0 : i64), ^dup2
  ^dup2:
    cf.cond_br %dbad, ^ret(%eproto : i64), ^dup3
  ^dup3:
    %us = func.call @qd_enc_rel(%d, %di#1) : (!llvm.ptr, i64) -> !llvm.ptr
    %unull_z = llvm.mlir.zero : !llvm.ptr
    %unull = llvm.icmp "eq" %us, %unull_z : !llvm.ptr
    cf.cond_br %unull, ^ret(%eproto : i64), ^dup4
  ^dup4:
    %ud = layout.load %us, @qp_entry::@data : !llvm.ptr -> !llvm.ptr
    %unl = layout.load %us, @qp_entry::@nlen : !llvm.ptr -> i64
    %uvl = layout.load %us, @qp_entry::@vlen : !llvm.ptr -> i64
    %ut = arith.addi %unl, %uvl : i64
    %ut1 = arith.addi %ut, %c1 : i64
    %ub = llvm.call @alloc(%ut1) : (i64) -> !llvm.ptr
    %ubnull_z = llvm.mlir.zero : !llvm.ptr
    %ubnull = llvm.icmp "eq" %ub, %ubnull_z : !llvm.ptr
    cf.cond_br %ubnull, ^ret(%enomem : i64), ^dup5
  ^dup5:
    %ux = llvm.call @memcpy(%ub, %ud, %ut) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    cf.br ^insert(%ub, %unl, %uvl, %di#0 : !llvm.ptr, i64, i64, i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @qpack_dec_encoder_input(%d: !llvm.ptr, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cap = arith.constant 20480 : i64
    %eproto = arith.constant -71 : i64
    %pend = layout.load %d, @qp_dec::@pend : !llvm.ptr -> !llvm.ptr
    cf.br ^fill(%c0 : i64)
  ^fill(%off: i64):
    %plen = layout.load %d, @qp_dec::@pend_len : !llvm.ptr -> i64
    %room = arith.subi %cap, %plen : i64
    %left = arith.subi %n, %off : i64
    %lt = arith.cmpi ult, %room, %left : i64
    %take = arith.select %lt, %room, %left : i64
    %dst = llvm.getelementptr %pend[%plen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %src = llvm.getelementptr %data[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%dst, %src, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %plen1 = arith.addi %plen, %take : i64
    %next = arith.addi %off, %take : i64
    cf.br ^parse(%c0 : i64)
  ^parse(%pos: i64):
    %end = arith.cmpi sge, %pos, %plen1 : i64
    cf.cond_br %end, ^shift(%pos : i64), ^one
  ^one:
    %ip = llvm.getelementptr %pend[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %il = arith.subi %plen1, %pos : i64
    %r = func.call @qd_instr(%d, %ip, %il) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %err = arith.cmpi slt, %r, %c0 : i64
    %inc = arith.cmpi eq, %r, %c0 : i64
    %pos1 = arith.addi %pos, %r : i64
    cf.cond_br %err, ^ret(%r : i64), ^one2
  ^one2:
    cf.cond_br %inc, ^shift(%pos : i64), ^parse(%pos1 : i64)
  ^shift(%used: i64):
    %rest = arith.subi %plen1, %used : i64
    %rp = llvm.getelementptr %pend[%used] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %y = llvm.call @memmove(%pend, %rp, %rest) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %rest, %d, @qp_dec::@pend_len : i64, !llvm.ptr
    %stuck = arith.cmpi uge, %rest, %cap : i64
    cf.cond_br %stuck, ^ret(%eproto : i64), ^more
  ^more:
    %more = arith.cmpi ult, %next, %n : i64
    cf.cond_br %more, ^fill(%next : i64), ^ret(%c0 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Dynamic entry a referenced by a field section with Required Insert
  // Count ric: slot | null (evicted or not below ric).
  func.func private @qd_abs(%d: !llvm.ptr, %a: i64, %ric: i64) -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %ly14 = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %drop = layout.load %ly14, @qp_table::@oldest : !llvm.ptr -> i64
    %lo = arith.cmpi uge, %a, %drop : i64
    %hi = arith.cmpi ult, %a, %ric : i64
    %ok = arith.andi %lo, %hi : i1
    %r = scf.if %ok -> (!llvm.ptr) {
      %t = layout.addr %d, @qp_dec::@table : !llvm.ptr
      %s = func.call @tab_slot(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Absolute index of relative index rel below base, or -1.
  func.func private @qd_rel(%base: i64, %rel: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ok = arith.cmpi ult, %rel, %base : i64
    %b1 = arith.subi %base, %c1 : i64
    %a = arith.subi %b1, %rel : i64
    %r = arith.select %ok, %a, %cm1 : i64
    return %r : i64
  }

  // One field line at blk[pos]: (next position | -71, name, nlen, value,
  // vlen, referenced absolute index | -1).
  func.func private @qd_line(%d: !llvm.ptr, %blk: !llvm.ptr, %len: i64, %pos: i64, %base: i64, %ric: i64, %scr: !llvm.ptr) -> (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c99 = arith.constant 99 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %eproto = arith.constant -71 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = func.call @ld8(%blk, %pos) : (!llvm.ptr, i64) -> i64
    %b80 = arith.andi %b, %c128 : i64
    %b40 = arith.andi %b, %c64 : i64
    %b20 = arith.andi %b, %c32 : i64
    %b10 = arith.andi %b, %c16 : i64
    %is80 = arith.cmpi ne, %b80, %c0 : i64
    %is40 = arith.cmpi ne, %b40, %c0 : i64
    %is20 = arith.cmpi ne, %b20, %c0 : i64
    %is10 = arith.cmpi ne, %b10, %c0 : i64
    cf.cond_br %is80, ^indexed, ^k2
  ^k2:
    cf.cond_br %is40, ^nameref, ^k3
  ^k3:
    cf.cond_br %is20, ^literal, ^k4
  ^k4:
    cf.cond_br %is10, ^postidx, ^postref
  ^indexed:
    %ii:2 = func.call @qp_int(%blk, %len, %pos, %c6) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %ibad = arith.cmpi slt, %ii#0, %c0 : i64
    cf.cond_br %ibad, ^fail, ^iwhich
  ^iwhich:
    cf.cond_br %is40, ^istat, ^idyn
  ^istat:
    %sok = arith.cmpi ult, %ii#1, %c99 : i64
    cf.cond_br %sok, ^istat2, ^fail
  ^istat2:
    %e:4 = func.call @qp_static(%ii#1) : (i64) -> (!llvm.ptr, i64, !llvm.ptr, i64)
    cf.br ^ret(%ii#0, %e#0, %e#1, %e#2, %e#3, %cm1 : i64, !llvm.ptr, i64, !llvm.ptr, i64, i64)
  ^idyn:
    %ia = func.call @qd_rel(%base, %ii#1) : (i64, i64) -> i64
    cf.br ^dynentry(%ia, %ii#0 : i64, i64)
  ^postidx:
    %pi:2 = func.call @qp_int(%blk, %len, %pos, %c4) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %pbad = arith.cmpi slt, %pi#0, %c0 : i64
    %pa = arith.addi %base, %pi#1 : i64
    cf.cond_br %pbad, ^fail, ^dynentry(%pa, %pi#0 : i64, i64)
  ^dynentry(%da: i64, %dnext: i64):
    %dneg = arith.cmpi slt, %da, %c0 : i64
    cf.cond_br %dneg, ^fail, ^dyn2
  ^dyn2:
    %ds = func.call @qd_abs(%d, %da, %ric) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %dnull_z = llvm.mlir.zero : !llvm.ptr
    %dnull = llvm.icmp "eq" %ds, %dnull_z : !llvm.ptr
    cf.cond_br %dnull, ^fail, ^dyn3
  ^dyn3:
    %dd = layout.load %ds, @qp_entry::@data : !llvm.ptr -> !llvm.ptr
    %dnl = layout.load %ds, @qp_entry::@nlen : !llvm.ptr -> i64
    %dvl = layout.load %ds, @qp_entry::@vlen : !llvm.ptr -> i64
    %dv = llvm.getelementptr %dd[%dnl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    cf.br ^ret(%dnext, %dd, %dnl, %dv, %dvl, %da : i64, !llvm.ptr, i64, !llvm.ptr, i64, i64)
  ^nameref:
    %ni:2 = func.call @qp_int(%blk, %len, %pos, %c4) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %nbad = arith.cmpi slt, %ni#0, %c0 : i64
    cf.cond_br %nbad, ^fail, ^nwhich
  ^nwhich:
    cf.cond_br %is10, ^nstat, ^ndyn
  ^nstat:
    %nsok = arith.cmpi ult, %ni#1, %c99 : i64
    cf.cond_br %nsok, ^nstat2, ^fail
  ^nstat2:
    %ne:4 = func.call @qp_static(%ni#1) : (i64) -> (!llvm.ptr, i64, !llvm.ptr, i64)
    cf.br ^value(%ni#0, %ne#0, %ne#1, %cm1 : i64, !llvm.ptr, i64, i64)
  ^ndyn:
    %na = func.call @qd_rel(%base, %ni#1) : (i64, i64) -> i64
    cf.br ^dynname(%na, %ni#0 : i64, i64)
  ^postref:
    %qi:2 = func.call @qp_int(%blk, %len, %pos, %c3) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %qbad = arith.cmpi slt, %qi#0, %c0 : i64
    %qa = arith.addi %base, %qi#1 : i64
    cf.cond_br %qbad, ^fail, ^dynname(%qa, %qi#0 : i64, i64)
  ^dynname(%ma: i64, %mnext: i64):
    %mneg = arith.cmpi slt, %ma, %c0 : i64
    cf.cond_br %mneg, ^fail, ^dn2
  ^dn2:
    %ms = func.call @qd_abs(%d, %ma, %ric) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %mnull_z = llvm.mlir.zero : !llvm.ptr
    %mnull = llvm.icmp "eq" %ms, %mnull_z : !llvm.ptr
    cf.cond_br %mnull, ^fail, ^dn3
  ^dn3:
    %md = layout.load %ms, @qp_entry::@data : !llvm.ptr -> !llvm.ptr
    %mnl = layout.load %ms, @qp_entry::@nlen : !llvm.ptr -> i64
    cf.br ^value(%mnext, %md, %mnl, %ma : i64, !llvm.ptr, i64, i64)
  ^value(%vpos: i64, %vn: !llvm.ptr, %vnl: i64, %vref: i64):
    %vs:3 = func.call @qp_str(%blk, %len, %vpos, %c7, %scr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, !llvm.ptr, i64)
    %vbad = arith.cmpi slt, %vs#0, %c0 : i64
    cf.cond_br %vbad, ^fail, ^ret(%vs#0, %vn, %vnl, %vs#1, %vs#2, %vref : i64, !llvm.ptr, i64, !llvm.ptr, i64, i64)
  ^literal:
    %ln:3 = func.call @qp_str(%blk, %len, %pos, %c3, %scr) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, !llvm.ptr, i64)
    %lnbad = arith.cmpi slt, %ln#0, %c0 : i64
    cf.cond_br %lnbad, ^fail, ^lvalue
  ^lvalue:
    %vdst = llvm.getelementptr %scr[%ln#2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lv:3 = func.call @qp_str(%blk, %len, %ln#0, %c7, %vdst) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> (i64, !llvm.ptr, i64)
    %lvbad = arith.cmpi slt, %lv#0, %c0 : i64
    cf.cond_br %lvbad, ^fail, ^ret(%lv#0, %ln#1, %ln#2, %lv#1, %lv#2, %cm1 : i64, !llvm.ptr, i64, !llvm.ptr, i64, i64)
  ^fail:
    cf.br ^ret(%eproto, %null, %c0, %null, %c0, %cm1 : i64, !llvm.ptr, i64, !llvm.ptr, i64, i64)
  ^ret(%rp: i64, %rn: !llvm.ptr, %rnl: i64, %rv: !llvm.ptr, %rvl: i64, %rr: i64):
    return %rp, %rn, %rnl, %rv, %rvl, %rr : i64, !llvm.ptr, i64, !llvm.ptr, i64, i64
  }

  func.func @qpack_dec_section(%d: !llvm.ptr, %sid: i64, %blk: !llvm.ptr, %len: i64, %cb: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    %eproto = arith.constant -71 : i64
    %enomem = arith.constant -12 : i64
    %ri:2 = func.call @qp_int(%blk, %len, %c0, %c8) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %rbad = arith.cmpi slt, %ri#0, %c0 : i64
    cf.cond_br %rbad, ^ret(%eproto : i64), ^ric
  ^ric:
    %maxcap = layout.load %d, @qp_dec::@max_cap : !llvm.ptr -> i64
    %maxent = arith.shrui %maxcap, %c5 : i64
    %full = arith.shli %maxent, %c1 : i64
    %ly15 = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %ins = layout.load %ly15, @qp_table::@inserts : !llvm.ptr -> i64
    %zero = arith.cmpi eq, %ri#1, %c0 : i64
    cf.cond_br %zero, ^base(%c0 : i64), ^ric2
  ^ric2:
    // §4.5.1.1: encoded = RIC mod 2 * MaxEntries + 1.
    %range = arith.cmpi ugt, %ri#1, %full : i64
    cf.cond_br %range, ^ret(%eproto : i64), ^ric3
  ^ric3:
    %maxval = arith.addi %ins, %maxent : i64
    %wraps = arith.divui %maxval, %full : i64
    %maxwrap = arith.muli %wraps, %full : i64
    %r1 = arith.addi %maxwrap, %ri#1 : i64
    %r0 = arith.subi %r1, %c1 : i64
    %above = arith.cmpi ugt, %r0, %maxval : i64
    cf.cond_br %above, ^wrap, ^ric4(%r0 : i64)
  ^wrap:
    %small = arith.cmpi ule, %r0, %full : i64
    %rw = arith.subi %r0, %full : i64
    cf.cond_br %small, ^ret(%eproto : i64), ^ric4(%rw : i64)
  ^ric4(%rv: i64):
    %rz = arith.cmpi eq, %rv, %c0 : i64
    cf.cond_br %rz, ^ret(%eproto : i64), ^base(%rv : i64)
  ^base(%ric: i64):
    %bi:2 = func.call @qp_int(%blk, %len, %ri#0, %c7) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %bbad = arith.cmpi slt, %bi#0, %c0 : i64
    cf.cond_br %bbad, ^ret(%eproto : i64), ^sign
  ^sign:
    %sb = func.call @ld8(%blk, %ri#0) : (!llvm.ptr, i64) -> i64
    %sbit = arith.andi %sb, %c128 : i64
    %neg = arith.cmpi ne, %sbit, %c0 : i64
    cf.cond_br %neg, ^negbase, ^blocked(%ric, %ric : i64, i64)
  ^negbase:
    %nok = arith.cmpi ugt, %ric, %bi#1 : i64
    %nb0 = arith.subi %ric, %bi#1 : i64
    %nb = arith.subi %nb0, %c1 : i64
    cf.cond_br %nok, ^blocked(%ric, %nb : i64, i64), ^ret(%eproto : i64)
  ^blocked(%bric: i64, %bbase0: i64):
    %pos_base = arith.addi %bric, %bi#1 : i64
    %base = arith.select %neg, %bbase0, %pos_base : i64
    %isblocked = arith.cmpi ugt, %bric, %ins : i64
    cf.cond_br %isblocked, ^queue, ^decode(%base : i64)
  ^queue:
    %nbl = layout.load %d, @qp_dec::@nblocked : !llvm.ptr -> i64
    %mbl = layout.load %d, @qp_dec::@max_blocked : !llvm.ptr -> i64
    %qfull = arith.cmpi uge, %nbl, %mbl : i64
    cf.cond_br %qfull, ^ret(%eproto : i64), ^queue2
  ^queue2:
    %bl = layout.load %d, @qp_dec::@blocked : !llvm.ptr -> !llvm.ptr
    %bo_sz = layout.size @qp_blocked
    %bo = arith.muli %nbl, %bo_sz : i64
    %be = llvm.getelementptr %bl[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %sid, %be, @qp_blocked::@sid : i64, !llvm.ptr
    layout.store %bric, %be, @qp_blocked::@ric : i64, !llvm.ptr
    %nbl1 = arith.addi %nbl, %c1 : i64
    layout.store %nbl1, %d, @qp_dec::@nblocked : i64, !llvm.ptr
    %ly16 = arith.constant 2 : i64
    %ly17 = layout.load %d, @qp_dec::@stats[%ly16] : !llvm.ptr -> i64
    %ly18 = arith.addi %ly17, %c1 : i64
    layout.store %ly18, %d, @qp_dec::@stats[%ly16] : i64, !llvm.ptr
    cf.br ^ret(%c1 : i64)
  ^decode(%dbase: i64):
    %dbl = arith.shli %len, %c1 : i64
    %sz = arith.addi %dbl, %c16 : i64
    %nomem_z = llvm.mlir.zero : !llvm.ptr
    %sca = llvm.call @sched_scratch() : () -> !llvm.ptr
    %noar = llvm.icmp "eq" %sca, %nomem_z : !llvm.ptr
    cf.cond_br %noar, ^ret(%enomem : i64), ^scratch
  ^scratch:
    %m0 = llvm.call @arena_mark(%sca) : (!llvm.ptr) -> i64
    %c8a = arith.constant 8 : i64
    %scr = llvm.call @arena_alloc(%sca, %sz, %c8a) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %m1 = llvm.call @arena_mark(%sca) : (!llvm.ptr) -> i64
    %nomem = llvm.icmp "eq" %scr, %nomem_z : !llvm.ptr
    cf.cond_br %nomem, ^ret(%enomem : i64), ^line(%bi#0, %c0, %c0 : i64, i64, i64)
  ^line(%pos: i64, %mref: i64, %nref: i64):
    %end = arith.cmpi sge, %pos, %len : i64
    cf.cond_br %end, ^done(%mref, %nref : i64, i64), ^one
  ^one:
    %l:6 = func.call @qd_line(%d, %blk, %len, %pos, %dbase, %bric, %scr) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64)
    %lbad = arith.cmpi slt, %l#0, %c0 : i64
    cf.cond_br %lbad, ^fin(%eproto : i64), ^emit
  ^emit:
    %isref = arith.cmpi sge, %l#5, %c0 : i64
    %ra1 = arith.addi %l#5, %c1 : i64
    %mr = arith.maxsi %mref, %ra1 : i64
    %mref1 = arith.select %isref, %mr, %mref : i64
    %inc = arith.extui %isref : i1 to i64
    %nref1 = arith.addi %nref, %inc : i64
    %r = llvm.call %cb(%ctx, %l#1, %l#2, %l#3, %l#4) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %stop = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %stop, ^fin(%r : i64), ^line(%l#0, %mref1, %nref1 : i64, i64, i64)
  ^done(%fmref: i64, %fnref: i64):
    // The RIC must be exactly the largest reference + 1 (§2.2.1).
    %exact = arith.cmpi eq, %fmref, %bric : i64
    cf.cond_br %exact, ^ack, ^fin(%eproto : i64)
  ^ack:
    %ly19 = arith.constant 1 : i64
    %ly20 = layout.load %d, @qp_dec::@stats[%ly19] : !llvm.ptr -> i64
    %ly21 = arith.addi %ly20, %fnref : i64
    layout.store %ly21, %d, @qp_dec::@stats[%ly19] : i64, !llvm.ptr
    %dyn = arith.cmpi ugt, %bric, %c0 : i64
    cf.cond_br %dyn, ^ack2, ^fin(%c0 : i64)
  ^ack2:
    %ar = func.call @qp_out_int(%d, %c128, %c7, %sid) : (!llvm.ptr, i64, i64, i64) -> i64
    %krc = layout.load %d, @qp_dec::@krc : !llvm.ptr -> i64
    %krc1 = arith.maxui %krc, %bric : i64
    layout.store %krc1, %d, @qp_dec::@krc : i64, !llvm.ptr
    %ly22 = arith.constant 3 : i64
    %ly23 = layout.load %d, @qp_dec::@stats[%ly22] : !llvm.ptr -> i64
    %ly24 = arith.addi %ly23, %c1 : i64
    layout.store %ly24, %d, @qp_dec::@stats[%ly22] : i64, !llvm.ptr
    cf.br ^fin(%ar : i64)
  ^fin(%fr: i64):
    // Release the scratch unless a callback allocated above it.
    %m2 = llvm.call @arena_mark(%sca) : (!llvm.ptr) -> i64
    %untouched = arith.cmpi eq, %m2, %m1 : i64
    scf.if %untouched {
      llvm.call @arena_release(%sca, %m0) : (!llvm.ptr, i64) -> ()
    }
    cf.br ^ret(%fr : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @qpack_dec_unblocked(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ly25 = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %ins = layout.load %ly25, @qp_table::@inserts : !llvm.ptr -> i64
    %n = layout.load %d, @qp_dec::@nblocked : !llvm.ptr -> i64
    %bl = layout.load %d, @qp_dec::@blocked : !llvm.ptr -> !llvm.ptr
    cf.br ^loop(%c0 : i64)
  ^loop(%i: i64):
    %end = arith.cmpi uge, %i, %n : i64
    cf.cond_br %end, ^ret(%cm1 : i64), ^check
  ^check:
    %o_sz = layout.size @qp_blocked
    %o = arith.muli %i, %o_sz : i64
    %e = llvm.getelementptr %bl[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ric = layout.load %e, @qp_blocked::@ric : !llvm.ptr -> i64
    %ready = arith.cmpi ule, %ric, %ins : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %ready, ^take, ^loop(%i1 : i64)
  ^take:
    %sid = layout.load %e, @qp_blocked::@sid : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    %lo_sz = layout.size @qp_blocked
    %lo = arith.muli %n1, %lo_sz : i64
    %last = llvm.getelementptr %bl[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%e, %last, %lo_sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %n1, %d, @qp_dec::@nblocked : i64, !llvm.ptr
    cf.br ^ret(%sid : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @qpack_dec_cancel(%d: !llvm.ptr, %sid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c64 = arith.constant 64 : i64
    %bl = layout.load %d, @qp_dec::@blocked : !llvm.ptr -> !llvm.ptr
    cf.br ^loop(%c0 : i64)
  ^loop(%i: i64):
    %n = layout.load %d, @qp_dec::@nblocked : !llvm.ptr -> i64
    %end = arith.cmpi uge, %i, %n : i64
    cf.cond_br %end, ^emit, ^check
  ^check:
    %o_sz = layout.size @qp_blocked
    %o = arith.muli %i, %o_sz : i64
    %e = llvm.getelementptr %bl[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %es = layout.load %e, @qp_blocked::@sid : !llvm.ptr -> i64
    %hit = arith.cmpi eq, %es, %sid : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %hit, ^drop, ^loop(%i1 : i64)
  ^drop:
    %n1 = arith.subi %n, %c1 : i64
    %lo_sz = layout.size @qp_blocked
    %lo = arith.muli %n1, %lo_sz : i64
    %last = llvm.getelementptr %bl[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memcpy(%e, %last, %lo_sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %n1, %d, @qp_dec::@nblocked : i64, !llvm.ptr
    cf.br ^loop(%i : i64)
  ^emit:
    %max = layout.load %d, @qp_dec::@max_cap : !llvm.ptr -> i64
    %dyn = arith.cmpi ne, %max, %c0 : i64
    cf.cond_br %dyn, ^emit2, ^ret(%c0 : i64)
  ^emit2:
    %r = func.call @qp_out_int(%d, %c64, %c6, %sid) : (!llvm.ptr, i64, i64, i64) -> i64
    %ly31 = arith.constant 4 : i64
    %ly32 = layout.load %d, @qp_dec::@stats[%ly31] : !llvm.ptr -> i64
    %ly33 = arith.addi %ly32, %c1 : i64
    layout.store %ly33, %d, @qp_dec::@stats[%ly31] : i64, !llvm.ptr
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @qpack_dec_out(%d: !llvm.ptr, %pptr: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %ly34 = layout.addr %d, @qp_dec::@table : !llvm.ptr
    %ins = layout.load %ly34, @qp_table::@inserts : !llvm.ptr -> i64
    %krc = layout.load %d, @qp_dec::@krc : !llvm.ptr -> i64
    %pending = arith.cmpi ugt, %ins, %krc : i64
    cf.cond_br %pending, ^ici, ^out
  ^ici:
    %inc = arith.subi %ins, %krc : i64
    %r = func.call @qp_out_int(%d, %c0, %c6, %inc) : (!llvm.ptr, i64, i64, i64) -> i64
    %bad = arith.cmpi slt, %r, %c0 : i64
    cf.cond_br %bad, ^ret(%r : i64), ^ici2
  ^ici2:
    layout.store %ins, %d, @qp_dec::@krc : i64, !llvm.ptr
    cf.br ^out
  ^out:
    %ly35 = layout.addr %d, @qp_dec::@out : !llvm.ptr
    %buf = layout.load %ly35, @qp_out::@buf : !llvm.ptr -> !llvm.ptr
    llvm.store %buf, %pptr : !llvm.ptr, !llvm.ptr
    %ly36 = layout.addr %d, @qp_dec::@out : !llvm.ptr
    %n = layout.load %ly36, @qp_out::@len : !llvm.ptr -> i64
    cf.br ^ret(%n : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @qpack_dec_stat(%d: !llvm.ptr, %k: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %k, %c5 : i64
    %r = scf.if %ok -> (i64) {
      %v = layout.load %d, @qp_dec::@stats[%k] : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  //===-- encoder (§2.1, §4.3, §4.4, §4.5, Appendix C) ------------------===//

  func.func @qpack_enc_new(%flags: i64) -> !llvm.ptr {
    %size = layout.size @qp_enc
    %e = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %e, %none_z : !llvm.ptr
    %true = arith.constant true
    %some = arith.xori %none, %true : i1
    scf.if %some {
      layout.store %flags, %e, @qp_enc::@flags : i64, !llvm.ptr
    }
    return %e : !llvm.ptr
  }

  func.func @qpack_enc_free(%e: !llvm.ptr) {
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %e, %none_z : !llvm.ptr
    cf.cond_br %none, ^ret, ^free
  ^free:
    %t = layout.addr %e, @qp_enc::@table : !llvm.ptr
    func.call @tab_free(%t) : (!llvm.ptr) -> ()
    %first = layout.load %e, @qp_enc::@sections : !llvm.ptr -> !llvm.ptr
    cf.br ^sec(%first : !llvm.ptr)
  ^sec(%s: !llvm.ptr):
    %end_z = llvm.mlir.zero : !llvm.ptr
    %end = llvm.icmp "eq" %s, %end_z : !llvm.ptr
    cf.cond_br %end, ^rest, ^drop
  ^drop:
    %next = layout.load %s, @qp_section::@next : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    cf.br ^sec(%next : !llvm.ptr)
  ^rest:
    %ly37 = layout.addr %e, @qp_enc::@out : !llvm.ptr
    %o = layout.load %ly37, @qp_out::@buf : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%o) : (!llvm.ptr) -> ()
    llvm.call @free(%e) : (!llvm.ptr) -> ()
    cf.br ^ret
  ^ret:
    return
  }

  func.func @qpack_enc_settings(%e: !llvm.ptr, %maxcap: i64, %blocked: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %limit = arith.constant 4096 : i64
    %einval = arith.constant -22 : i64
    %done = layout.load %e, @qp_enc::@applied : !llvm.ptr -> i64
    %again = arith.cmpi ne, %done, %c0 : i64
    cf.cond_br %again, ^ret(%einval : i64), ^apply
  ^apply:
    layout.store %c1, %e, @qp_enc::@applied : i64, !llvm.ptr
    layout.store %maxcap, %e, @qp_enc::@peer_cap : i64, !llvm.ptr
    layout.store %blocked, %e, @qp_enc::@peer_blocked : i64, !llvm.ptr
    %cap = arith.minui %maxcap, %limit : i64
    %t = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %ri = func.call @tab_init(%t, %cap) : (!llvm.ptr, i64) -> i64
    %ibad = arith.cmpi ne, %ri, %c0 : i64
    cf.cond_br %ibad, ^ret(%ri : i64), ^cap
  ^cap:
    %any = arith.cmpi ne, %cap, %c0 : i64
    cf.cond_br %any, ^announce, ^ret(%c0 : i64)
  ^announce:
    layout.store %cap, %t, @qp_table::@cap : i64, !llvm.ptr
    %r = func.call @qp_out_int(%e, %c32, %c5, %cap) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^ret(%r : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  func.func @qpack_enc_out(%e: !llvm.ptr, %pptr: !llvm.ptr) -> i64 {
    %ly38 = layout.addr %e, @qp_enc::@out : !llvm.ptr
    %buf = layout.load %ly38, @qp_out::@buf : !llvm.ptr -> !llvm.ptr
    llvm.store %buf, %pptr : !llvm.ptr, !llvm.ptr
    %n = layout.load %ly38, @qp_out::@len : !llvm.ptr -> i64
    return %n : i64
  }

  func.func @qpack_enc_stat(%e: !llvm.ptr, %k: i64) -> i64 {
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %k, %c6 : i64
    %r = scf.if %ok -> (i64) {
      %v = layout.load %e, @qp_enc::@stats[%k] : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Drops the section's references and unlinks and frees it.
  func.func private @qe_drop(%e: !llvm.ptr, %sec: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %n = layout.load %sec, @qp_section::@n : !llvm.ptr -> i64
    %cm1 = arith.constant -1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %hb = layout.size @qp_section
      %ix = llvm.getelementptr %sec[%hb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ro = llvm.getelementptr %ix[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %a = llvm.load %ro : !llvm.ptr -> i64
      %s = func.call @tab_slot(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
      %ly40 = layout.load %s, @qp_entry::@refs : !llvm.ptr -> i64
      %ly41 = arith.addi %ly40, %cm1 : i64
      layout.store %ly41, %s, @qp_entry::@refs : i64, !llvm.ptr
    }
    %head = layout.load %e, @qp_enc::@sections : !llvm.ptr -> !llvm.ptr
    %next = layout.load %sec, @qp_section::@next : !llvm.ptr -> !llvm.ptr
    %first = llvm.icmp "eq" %head, %sec : !llvm.ptr
    cf.cond_br %first, ^unhead, ^walk(%head : !llvm.ptr)
  ^unhead:
    layout.store %next, %e, @qp_enc::@sections : !llvm.ptr, !llvm.ptr
    cf.br ^free
  ^walk(%p: !llvm.ptr):
    %pnull_z = llvm.mlir.zero : !llvm.ptr
    %pnull = llvm.icmp "eq" %p, %pnull_z : !llvm.ptr
    cf.cond_br %pnull, ^free, ^walk2
  ^walk2:
    %pn = layout.load %p, @qp_section::@next : !llvm.ptr -> !llvm.ptr
    %hit = llvm.icmp "eq" %pn, %sec : !llvm.ptr
    cf.cond_br %hit, ^unlink(%p : !llvm.ptr), ^walk(%pn : !llvm.ptr)
  ^unlink(%prev: !llvm.ptr):
    layout.store %next, %prev, @qp_section::@next : !llvm.ptr, !llvm.ptr
    cf.br ^free
  ^free:
    llvm.call @free(%sec) : (!llvm.ptr) -> ()
    return
  }

  // Oldest outstanding section of stream sid | null.
  func.func private @qe_find(%e: !llvm.ptr, %sid: i64) -> !llvm.ptr {
    %first = layout.load %e, @qp_enc::@sections : !llvm.ptr -> !llvm.ptr
    cf.br ^loop(%first : !llvm.ptr)
  ^loop(%s: !llvm.ptr):
    %end_z = llvm.mlir.zero : !llvm.ptr
    %end = llvm.icmp "eq" %s, %end_z : !llvm.ptr
    cf.cond_br %end, ^ret(%s : !llvm.ptr), ^cmp
  ^cmp:
    %id = layout.load %s, @qp_section::@sid : !llvm.ptr -> i64
    %hit = arith.cmpi eq, %id, %sid : i64
    %next = layout.load %s, @qp_section::@next : !llvm.ptr -> !llvm.ptr
    cf.cond_br %hit, ^ret(%s : !llvm.ptr), ^loop(%next : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // One decoder-stream instruction at p[0..len): bytes consumed, 0 when
  // incomplete, -71.
  func.func private @qe_instr(%e: !llvm.ptr, %p: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %cm1 = arith.constant -1 : i64
    %eproto = arith.constant -71 : i64
    %b = func.call @ld8(%p, %c0) : (!llvm.ptr, i64) -> i64
    %b80 = arith.andi %b, %c128 : i64
    %b40 = arith.andi %b, %c64 : i64
    %isack = arith.cmpi ne, %b80, %c0 : i64
    %iscancel = arith.cmpi ne, %b40, %c0 : i64
    %nbits = arith.select %isack, %c7, %c6 : i64
    %ii:2 = func.call @qp_int(%p, %len, %c0, %nbits) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
    %trunc = arith.cmpi eq, %ii#0, %cm1 : i64
    %bad = arith.cmpi slt, %ii#0, %c0 : i64
    cf.cond_br %trunc, ^ret(%c0 : i64), ^c2
  ^c2:
    cf.cond_br %bad, ^ret(%eproto : i64), ^c3
  ^c3:
    cf.cond_br %isack, ^ack, ^c4
  ^c4:
    cf.cond_br %iscancel, ^cancel, ^ici
  ^ack:
    %s = func.call @qe_find(%e, %ii#1) : (!llvm.ptr, i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %s, %none_z : !llvm.ptr
    cf.cond_br %none, ^ret(%eproto : i64), ^ack2
  ^ack2:
    %ric = layout.load %s, @qp_section::@ric : !llvm.ptr -> i64
    %krc = layout.load %e, @qp_enc::@krc : !llvm.ptr -> i64
    %krc1 = arith.maxui %krc, %ric : i64
    layout.store %krc1, %e, @qp_enc::@krc : i64, !llvm.ptr
    func.call @qe_drop(%e, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    %ly42 = arith.constant 4 : i64
    %ly43 = layout.load %e, @qp_enc::@stats[%ly42] : !llvm.ptr -> i64
    %ly44 = arith.addi %ly43, %c1 : i64
    layout.store %ly44, %e, @qp_enc::@stats[%ly42] : i64, !llvm.ptr
    cf.br ^ret(%ii#0 : i64)
  ^cancel:
    %cs = func.call @qe_find(%e, %ii#1) : (!llvm.ptr, i64) -> !llvm.ptr
    %cnone_z = llvm.mlir.zero : !llvm.ptr
    %cnone = llvm.icmp "eq" %cs, %cnone_z : !llvm.ptr
    cf.cond_br %cnone, ^cancelled, ^cdrop
  ^cdrop:
    func.call @qe_drop(%e, %cs) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^cancel
  ^cancelled:
    %ly45 = arith.constant 5 : i64
    %ly46 = layout.load %e, @qp_enc::@stats[%ly45] : !llvm.ptr -> i64
    %ly47 = arith.addi %ly46, %c1 : i64
    layout.store %ly47, %e, @qp_enc::@stats[%ly45] : i64, !llvm.ptr
    cf.br ^ret(%ii#0 : i64)
  ^ici:
    %ly48 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %ins = layout.load %ly48, @qp_table::@inserts : !llvm.ptr -> i64
    %k = layout.load %e, @qp_enc::@krc : !llvm.ptr -> i64
    %zero = arith.cmpi eq, %ii#1, %c0 : i64
    %room = arith.subi %ins, %k : i64
    %beyond = arith.cmpi ugt, %ii#1, %room : i64
    %ibad = arith.ori %zero, %beyond : i1
    cf.cond_br %ibad, ^ret(%eproto : i64), ^ici2
  ^ici2:
    %k1 = arith.addi %k, %ii#1 : i64
    layout.store %k1, %e, @qp_enc::@krc : i64, !llvm.ptr
    cf.br ^ret(%ii#0 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @qpack_enc_decoder_input(%e: !llvm.ptr, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %eproto = arith.constant -71 : i64
    %stash = layout.addr %e, @qp_enc::@partial : !llvm.ptr
    cf.br ^top(%c0 : i64)
  ^top(%pos: i64):
    %sl = layout.load %e, @qp_enc::@partial_len : !llvm.ptr -> i64
    %has = arith.cmpi ne, %sl, %c0 : i64
    %end = arith.cmpi sge, %pos, %n : i64
    cf.cond_br %end, ^ret(%c0 : i64), ^which
  ^which:
    cf.cond_br %has, ^stash, ^direct
  ^stash:
    // Completes the partial instruction one byte at a time.
    %b = func.call @ld8(%data, %pos) : (!llvm.ptr, i64) -> i64
    func.call @st8(%stash, %sl, %b) : (!llvm.ptr, i64, i64) -> ()
    %sl1 = arith.addi %sl, %c1 : i64
    layout.store %sl1, %e, @qp_enc::@partial_len : i64, !llvm.ptr
    %r = func.call @qe_instr(%e, %stash, %sl1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %err = arith.cmpi slt, %r, %c0 : i64
    %inc = arith.cmpi eq, %r, %c0 : i64
    %pos1 = arith.addi %pos, %c1 : i64
    cf.cond_br %err, ^ret(%r : i64), ^s2
  ^s2:
    cf.cond_br %inc, ^s3, ^s4
  ^s3:
    %full = arith.cmpi uge, %sl1, %c16 : i64
    cf.cond_br %full, ^ret(%eproto : i64), ^top(%pos1 : i64)
  ^s4:
    layout.store %c0, %e, @qp_enc::@partial_len : i64, !llvm.ptr
    cf.br ^top(%pos1 : i64)
  ^direct:
    %dp = llvm.getelementptr %data[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %left = arith.subi %n, %pos : i64
    %dr = func.call @qe_instr(%e, %dp, %left) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %derr = arith.cmpi slt, %dr, %c0 : i64
    %dinc = arith.cmpi eq, %dr, %c0 : i64
    %dpos = arith.addi %pos, %dr : i64
    cf.cond_br %derr, ^ret(%dr : i64), ^d2
  ^d2:
    cf.cond_br %dinc, ^keep, ^top(%dpos : i64)
  ^keep:
    // An incomplete instruction is at most 10 bytes (qp_int bound).
    %x = llvm.call @memcpy(%stash, %dp, %left) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    layout.store %left, %e, @qp_enc::@partial_len : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^ret(%res: i64):
    return %res : i64
  }

  // Entry a may be referenced by the section being encoded.
  func.func private @qe_usable(%e: !llvm.ptr, %a: i64, %mayblock: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %ly49 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %drop = layout.load %ly49, @qp_table::@oldest : !llvm.ptr -> i64
    %krc = layout.load %e, @qp_enc::@krc : !llvm.ptr -> i64
    %pos = arith.cmpi sge, %a, %c0 : i64
    %live = arith.cmpi sge, %a, %drop : i64
    %acked = arith.cmpi slt, %a, %krc : i64
    %ok0 = arith.ori %acked, %mayblock : i1
    %ok1 = arith.andi %pos, %live : i1
    %ok = arith.andi %ok1, %ok0 : i1
    return %ok : i1
  }

  // Room for an entry of sz bytes can be made by evicting only evictable
  // entries (§2.1.1): acknowledged and unreferenced, oldest first.
  func.func private @qe_can_insert(%e: !llvm.ptr, %sz: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %true = arith.constant true
    %t = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %ly50 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %cap = layout.load %ly50, @qp_table::@cap : !llvm.ptr -> i64
    %ly51 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %size = layout.load %ly51, @qp_table::@size : !llvm.ptr -> i64
    %ly52 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %ins = layout.load %ly52, @qp_table::@inserts : !llvm.ptr -> i64
    %ly53 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %drop = layout.load %ly53, @qp_table::@oldest : !llvm.ptr -> i64
    %krc = layout.load %e, @qp_enc::@krc : !llvm.ptr -> i64
    %fits = arith.cmpi ule, %sz, %cap : i64
    cf.cond_br %fits, ^loop(%drop, %size : i64, i64), ^ret(%false : i1)
  ^loop(%a: i64, %left: i64):
    %need = arith.addi %left, %sz : i64
    %ok = arith.cmpi ule, %need, %cap : i64
    cf.cond_br %ok, ^ret(%true : i1), ^try
  ^try:
    %live = arith.cmpi ult, %a, %ins : i64
    %acked = arith.cmpi ult, %a, %krc : i64
    %cand = arith.andi %live, %acked : i1
    cf.cond_br %cand, ^refs, ^ret(%false : i1)
  ^refs:
    %s = func.call @tab_slot(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = layout.load %s, @qp_entry::@refs : !llvm.ptr -> i64
    %free = arith.cmpi eq, %r, %c0 : i64
    %esz = func.call @tab_esize(%s) : (!llvm.ptr) -> i64
    %left1 = arith.subi %left, %esz : i64
    %a1 = arith.addi %a, %c1 : i64
    cf.cond_br %free, ^loop(%a1, %left1 : i64, i64), ^ret(%false : i1)
  ^ret(%res: i1):
    return %res : i1
  }

  // Records a reference of the section to entry a.
  func.func private @qe_track(%e: !llvm.ptr, %sec: !llvm.ptr, %a: i64) {
    %c1 = arith.constant 1 : i64
    %t = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %s = func.call @tab_slot(%t, %a) : (!llvm.ptr, i64) -> !llvm.ptr
    %ly54 = layout.load %s, @qp_entry::@refs : !llvm.ptr -> i64
    %ly55 = arith.addi %ly54, %c1 : i64
    layout.store %ly55, %s, @qp_entry::@refs : i64, !llvm.ptr
    %n = layout.load %sec, @qp_section::@n : !llvm.ptr -> i64
    %hb = layout.size @qp_section
    %ix = llvm.getelementptr %sec[%hb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ro = llvm.getelementptr %ix[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %a, %ro : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %sec, @qp_section::@n : i64, !llvm.ptr
    %ric = layout.load %sec, @qp_section::@ric : !llvm.ptr -> i64
    %a1 = arith.addi %a, %c1 : i64
    %ric1 = arith.maxui %ric, %a1 : i64
    layout.store %ric1, %sec, @qp_section::@ric : i64, !llvm.ptr
    return
  }

  // Indexed field line for dynamic entry a (relative below Base, else
  // post-Base): bytes written.
  func.func private @qe_ref_line(%e: !llvm.ptr, %sec: !llvm.ptr, %base: i64, %dst: !llvm.ptr, %a: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c128 = arith.constant 128 : i64
    func.call @qe_track(%e, %sec, %a) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %below = arith.cmpi ult, %a, %base : i64
    %r = scf.if %below -> (i64) {
      %b1 = arith.subi %base, %c1 : i64
      %rel = arith.subi %b1, %a : i64
      %k = func.call @qp_put_int(%dst, %c128, %c6, %rel) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %k : i64
    } else {
      %pb = arith.subi %a, %base : i64
      %k2 = func.call @qp_put_int(%dst, %c16, %c4, %pb) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %k2 : i64
    }
    return %r : i64
  }

  // Literal with a dynamic name reference to entry a: bytes written.
  func.func private @qe_nameref_line(%e: !llvm.ptr, %sec: !llvm.ptr, %base: i64, %dst: !llvm.ptr, %a: i64, %v: !llvm.ptr, %vl: i64, %huff: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    func.call @qe_track(%e, %sec, %a) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %below = arith.cmpi ult, %a, %base : i64
    %k = scf.if %below -> (i64) {
      %b1 = arith.subi %base, %c1 : i64
      %rel = arith.subi %b1, %a : i64
      %k1 = func.call @qp_put_int(%dst, %c64, %c4, %rel) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %k1 : i64
    } else {
      %pb = arith.subi %a, %base : i64
      %k2 = func.call @qp_put_int(%dst, %c0, %c3, %pb) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %k2 : i64
    }
    %vd = llvm.getelementptr %dst[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w = func.call @qp_put_str(%vd, %c0, %c7, %v, %vl, %huff) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %r = arith.addi %k, %w : i64
    return %r : i64
  }

  // Copies (name, value) into a new block, emits an encoder instruction
  // (insert with static name sname, dynamic name dname, a literal name, or
  // Duplicate of entry dup when dup >= 0), evicts and inserts: absolute
  // index | -12.  The caller checked qe_can_insert.
  func.func private @qe_insert(%e: !llvm.ptr, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64, %sname: i64, %dname: i64, %dup: i64, %huff: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c128 = arith.constant 128 : i64
    %c192 = arith.constant 192 : i64
    %enomem = arith.constant -12 : i64
    %t = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %tot = arith.addi %nl, %vl : i64
    %tot1 = arith.addi %tot, %c1 : i64
    %buf = llvm.call @alloc(%tot1) : (i64) -> !llvm.ptr
    %bnull_z = llvm.mlir.zero : !llvm.ptr
    %bnull = llvm.icmp "eq" %buf, %bnull_z : !llvm.ptr
    cf.cond_br %bnull, ^ret(%enomem : i64), ^copy
  ^copy:
    %x0 = llvm.call @memcpy(%buf, %n, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %vd = llvm.getelementptr %buf[%nl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x1 = llvm.call @memcpy(%vd, %v, %vl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %need0 = arith.addi %tot, %c32 : i64
    %w = func.call @qp_room(%e, %need0) : (!llvm.ptr, i64) -> !llvm.ptr
    %wnull_z = llvm.mlir.zero : !llvm.ptr
    %wnull = llvm.icmp "eq" %w, %wnull_z : !llvm.ptr
    cf.cond_br %wnull, ^nomem, ^instr
  ^nomem:
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^instr:
    %ly56 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %ins = layout.load %ly56, @qp_table::@inserts : !llvm.ptr -> i64
    %i1 = arith.subi %ins, %c1 : i64
    %isdup = arith.cmpi sge, %dup, %c0 : i64
    %hasstat = arith.cmpi sge, %sname, %c0 : i64
    %hasdyn = arith.cmpi sge, %dname, %c0 : i64
    cf.cond_br %isdup, ^dup, ^i2
  ^i2:
    cf.cond_br %hasstat, ^stat, ^i3
  ^i3:
    cf.cond_br %hasdyn, ^dyn, ^lit
  ^dup:
    %drel = arith.subi %i1, %dup : i64
    %kd = func.call @qp_put_int(%w, %c0, %c5, %drel) : (!llvm.ptr, i64, i64, i64) -> i64
    %ly57 = arith.constant 3 : i64
    %ly58 = layout.load %e, @qp_enc::@stats[%ly57] : !llvm.ptr -> i64
    %ly59 = arith.addi %ly58, %c1 : i64
    layout.store %ly59, %e, @qp_enc::@stats[%ly57] : i64, !llvm.ptr
    cf.br ^commit(%kd : i64)
  ^stat:
    %ks = func.call @qp_put_int(%w, %c192, %c6, %sname) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^value(%ks : i64)
  ^dyn:
    %rel = arith.subi %i1, %dname : i64
    %kr = func.call @qp_put_int(%w, %c128, %c6, %rel) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^value(%kr : i64)
  ^lit:
    %kl = func.call @qp_put_str(%w, %c64, %c5, %n, %nl, %huff) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    cf.br ^value(%kl : i64)
  ^value(%k: i64):
    %wv = llvm.getelementptr %w[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kv = func.call @qp_put_str(%wv, %c0, %c7, %v, %vl, %huff) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %kt = arith.addi %k, %kv : i64
    cf.br ^commit(%kt : i64)
  ^commit(%kc: i64):
    %ly60 = layout.addr %e, @qp_enc::@out : !llvm.ptr
    %ly61 = layout.load %ly60, @qp_out::@len : !llvm.ptr -> i64
    %ly62 = arith.addi %ly61, %kc : i64
    layout.store %ly62, %ly60, @qp_out::@len : i64, !llvm.ptr
    %sz = arith.addi %tot, %c32 : i64
    func.call @tab_make_room(%t, %sz) : (!llvm.ptr, i64) -> ()
    %a = func.call @tab_add(%t, %buf, %nl, %vl) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    %ly63 = arith.constant 0 : i64
    %ly64 = layout.load %e, @qp_enc::@stats[%ly63] : !llvm.ptr -> i64
    %ly65 = arith.addi %ly64, %c1 : i64
    layout.store %ly65, %e, @qp_enc::@stats[%ly63] : i64, !llvm.ptr
    cf.br ^ret(%a : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // A section of stream sid may reference unacknowledged entries (§2.1.2).
  func.func private @qe_may_block(%e: !llvm.ptr, %sid: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %krc = layout.load %e, @qp_enc::@krc : !llvm.ptr -> i64
    %limit = layout.load %e, @qp_enc::@peer_blocked : !llvm.ptr -> i64
    %first = layout.load %e, @qp_enc::@sections : !llvm.ptr -> !llvm.ptr
    cf.br ^loop(%first, %c0 : !llvm.ptr, i64)
  ^loop(%s: !llvm.ptr, %nb: i64):
    %end_z = llvm.mlir.zero : !llvm.ptr
    %end = llvm.icmp "eq" %s, %end_z : !llvm.ptr
    cf.cond_br %end, ^count(%nb : i64), ^check
  ^check:
    %ric = layout.load %s, @qp_section::@ric : !llvm.ptr -> i64
    %id = layout.load %s, @qp_section::@sid : !llvm.ptr -> i64
    %blocking = arith.cmpi ugt, %ric, %krc : i64
    %same = arith.cmpi eq, %id, %sid : i64
    %mine = arith.andi %blocking, %same : i1
    %inc = arith.extui %blocking : i1 to i64
    %nb1 = arith.addi %nb, %inc : i64
    %next = layout.load %s, @qp_section::@next : !llvm.ptr -> !llvm.ptr
    cf.cond_br %mine, ^ret(%true : i1), ^loop(%next, %nb1 : !llvm.ptr, i64)
  ^count(%total: i64):
    %ok = arith.cmpi ult, %total, %limit : i64
    cf.br ^ret(%ok : i1)
  ^ret(%r: i1):
    return %r : i1
  }

  // Encodes one field line into dst: bytes written | -12.
  func.func private @qe_field(%e: !llvm.ptr, %sec: !llvm.ptr, %mayblock: i1, %base: i64, %huff: i64, %dst: !llvm.ptr, %n: !llvm.ptr, %nl: i64, %v: !llvm.ptr, %vl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %c80 = arith.constant 80 : i64
    %c192 = arith.constant 192 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %t = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %si = func.call @qpack_static_find(%n, %nl, %v, %vl, %slot) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %sname = llvm.load %slot : !llvm.ptr -> i64
    %stat = arith.cmpi sge, %si, %c0 : i64
    cf.cond_br %stat, ^static, ^dyn
  ^static:
    %ks = func.call @qp_put_int(%dst, %c192, %c6, %si) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^ret(%ks : i64)
  ^dyn:
    %df:2 = func.call @tab_find(%t, %n, %nl, %v, %vl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64)
    %hit = func.call @qe_usable(%e, %df#0, %mayblock) : (!llvm.ptr, i64, i1) -> i1
    %ly66 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %cap = layout.load %ly66, @qp_table::@cap : !llvm.ptr -> i64
    %ly67 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %size = layout.load %ly67, @qp_table::@size : !llvm.ptr -> i64
    %t0 = arith.addi %nl, %vl : i64
    %esz = arith.addi %t0, %c32 : i64
    cf.cond_br %hit, ^found, ^miss
  ^found:
    // Draining (§2.1.1.1): the table is > 3/4 full and the entry lies in
    // its oldest quarter; re-insert it with Duplicate when that may block.
    %older = func.call @tab_older(%t, %df#0) : (!llvm.ptr, i64) -> i64
    %upto = arith.addi %older, %esz : i64
    %upto4 = arith.shli %upto, %c2 : i64
    %size4 = arith.shli %size, %c2 : i64
    %cap3 = arith.muli %cap, %c3 : i64
    %inold = arith.cmpi ule, %upto4, %cap : i64
    %full = arith.cmpi ugt, %size4, %cap3 : i64
    %drain0 = arith.andi %inold, %full : i1
    %drain = arith.andi %drain0, %mayblock : i1
    cf.cond_br %drain, ^dupchk, ^ref(%df#0 : i64)
  ^dupchk:
    %dupok = func.call @qe_can_insert(%e, %esz) : (!llvm.ptr, i64) -> i1
    cf.cond_br %dupok, ^dup, ^ref(%df#0 : i64)
  ^dup:
    %da = func.call @qe_insert(%e, %n, %nl, %v, %vl, %cm1, %cm1, %df#0, %huff) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %dbad = arith.cmpi slt, %da, %c0 : i64
    cf.cond_br %dbad, ^ret(%da : i64), ^ref(%da : i64)
  ^ref(%ra: i64):
    %kr = func.call @qe_ref_line(%e, %sec, %base, %dst, %ra) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%kr : i64)
  ^miss:
    %noidx = func.call @qp_noindex(%n, %nl) : (!llvm.ptr, i64) -> i1
    %esz4 = arith.shli %esz, %c2 : i64
    %capq = arith.muli %cap, %c3 : i64
    %small = arith.cmpi ule, %esz4, %capq : i64
    %want0 = arith.xori %noidx, %true : i1
    %want1 = arith.andi %want0, %small : i1
    // An identical entry that may not be referenced yet is not re-inserted.
    %nocopy = arith.cmpi slt, %df#0, %c0 : i64
    %want = arith.andi %want1, %nocopy : i1
    cf.cond_br %want, ^roomchk, ^literal
  ^roomchk:
    %room = func.call @qe_can_insert(%e, %esz) : (!llvm.ptr, i64) -> i1
    cf.cond_br %room, ^insert, ^literal
  ^insert:
    %dnlive = func.call @qe_usable(%e, %df#1, %true) : (!llvm.ptr, i64, i1) -> i1
    %dname = arith.select %dnlive, %df#1, %cm1 : i64
    %ia = func.call @qe_insert(%e, %n, %nl, %v, %vl, %sname, %dname, %cm1, %huff) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %ibad = arith.cmpi slt, %ia, %c0 : i64
    cf.cond_br %ibad, ^ret(%ia : i64), ^inserted
  ^inserted:
    cf.cond_br %mayblock, ^ref(%ia : i64), ^literal
  ^literal:
    %hasstat = arith.cmpi sge, %sname, %c0 : i64
    cf.cond_br %hasstat, ^lstat, ^ldyn
  ^lstat:
    %kn = func.call @qp_put_int(%dst, %c80, %c4, %sname) : (!llvm.ptr, i64, i64, i64) -> i64
    %vd = llvm.getelementptr %dst[%kn] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %kv = func.call @qp_put_str(%vd, %c0, %c7, %v, %vl, %huff) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %kt = arith.addi %kn, %kv : i64
    cf.br ^ret(%kt : i64)
  ^ldyn:
    // The newest entry with this name (possibly just inserted).
    %nf:2 = func.call @tab_find(%t, %n, %nl, %v, %vl) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, i64)
    %nok = func.call @qe_usable(%e, %nf#1, %mayblock) : (!llvm.ptr, i64, i1) -> i1
    cf.cond_br %nok, ^lnref, ^lname
  ^lnref:
    %kd = func.call @qe_nameref_line(%e, %sec, %base, %dst, %nf#1, %v, %vl, %huff) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%kd : i64)
  ^lname:
    %c32f = arith.constant 32 : i64
    %k1 = func.call @qp_put_str(%dst, %c32f, %c3, %n, %nl, %huff) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %vd2 = llvm.getelementptr %dst[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k2 = func.call @qp_put_str(%vd2, %c0, %c7, %v, %vl, %huff) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %kk = arith.addi %k1, %k2 : i64
    cf.br ^ret(%kk : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @qpack_enc_section(%e: !llvm.ptr, %sid: i64, %fields: !llvm.ptr, %n: i64, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c32 = arith.constant 32 : i64
    %c128 = arith.constant 128 : i64
    %enomem = arith.constant -12 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %small = arith.cmpi ult, %cap, %c20 : i64
    cf.cond_br %small, ^ret(%enobufs : i64), ^alloc
  ^alloc:
    %rb0 = arith.shli %n, %c3 : i64
    %rb = arith.addi %rb0, %c32 : i64
    %sec = llvm.call @alloc_zeroed(%rb) : (i64) -> !llvm.ptr
    %snull_z = llvm.mlir.zero : !llvm.ptr
    %snull = llvm.icmp "eq" %sec, %snull_z : !llvm.ptr
    cf.cond_br %snull, ^ret(%enomem : i64), ^setup
  ^setup:
    layout.store %sid, %sec, @qp_section::@sid : i64, !llvm.ptr
    %ly68 = layout.addr %e, @qp_enc::@table : !llvm.ptr
    %base = layout.load %ly68, @qp_table::@inserts : !llvm.ptr -> i64
    %mayblock = func.call @qe_may_block(%e, %sid) : (!llvm.ptr, i64) -> i1
    %flags = layout.load %e, @qp_enc::@flags : !llvm.ptr -> i64
    %nohuff = arith.andi %flags, %c1 : i64
    %huff = arith.xori %nohuff, %c1 : i64
    cf.br ^field(%c0, %c20 : i64, i64)
  ^field(%i: i64, %pos: i64):
    %done = arith.cmpi uge, %i, %n : i64
    cf.cond_br %done, ^prefix(%pos : i64), ^one
  ^one:
    %fsz = layout.size @qpack_field
    %fo = arith.muli %i, %fsz : i64
    %f = llvm.getelementptr %fields[%fo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %fn = layout.load %f, @qpack_field::@name : !llvm.ptr -> !llvm.ptr
    %fnl = layout.load %f, @qpack_field::@nlen : !llvm.ptr -> i64
    %fv = layout.load %f, @qpack_field::@value : !llvm.ptr -> !llvm.ptr
    %fvl = layout.load %f, @qpack_field::@vlen : !llvm.ptr -> i64
    %t0 = arith.addi %fnl, %fvl : i64
    %need = arith.addi %t0, %c32 : i64
    %end = arith.addi %pos, %need : i64
    %over = arith.cmpi ugt, %end, %cap : i64
    cf.cond_br %over, ^fail(%enobufs : i64), ^enc
  ^enc:
    %dst = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k = func.call @qe_field(%e, %sec, %mayblock, %base, %huff, %dst, %fn, %fnl, %fv, %fvl) : (!llvm.ptr, !llvm.ptr, i1, i64, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %kbad = arith.cmpi slt, %k, %c0 : i64
    %pos1 = arith.addi %pos, %k : i64
    %i1 = arith.addi %i, %c1 : i64
    cf.cond_br %kbad, ^fail(%k : i64), ^field(%i1, %pos1 : i64, i64)
  ^prefix(%lend: i64):
    %ric = layout.load %sec, @qp_section::@ric : !llvm.ptr -> i64
    %pre = llvm.alloca %c1 x !llvm.array<24 x i8> : (i64) -> !llvm.ptr
    %nodyn = arith.cmpi eq, %ric, %c0 : i64
    cf.cond_br %nodyn, ^p0, ^p1
  ^p0:
    func.call @st8(%pre, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st8(%pre, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
    %two = arith.constant 2 : i64
    cf.br ^place(%two : i64)
  ^p1:
    // §4.5.1.1 with MaxEntries from the peer's maximum capacity.
    %pmax = layout.load %e, @qp_enc::@peer_cap : !llvm.ptr -> i64
    %maxent = arith.shrui %pmax, %c5 : i64
    %full = arith.shli %maxent, %c1 : i64
    %m = arith.remui %ric, %full : i64
    %enc = arith.addi %m, %c1 : i64
    %k0 = func.call @qp_put_int(%pre, %c0, %c8, %enc) : (!llvm.ptr, i64, i64, i64) -> i64
    %pb = llvm.getelementptr %pre[%k0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %ge = arith.cmpi uge, %base, %ric : i64
    %k1 = scf.if %ge -> (i64) {
      %db = arith.subi %base, %ric : i64
      %kp = func.call @qp_put_int(%pb, %c0, %c7, %db) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %kp : i64
    } else {
      %dn0 = arith.subi %ric, %base : i64
      %dn = arith.subi %dn0, %c1 : i64
      %kn = func.call @qp_put_int(%pb, %c128, %c7, %dn) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %kn : i64
    }
    %kt = arith.addi %k0, %k1 : i64
    cf.br ^place(%kt : i64)
  ^place(%plen: i64):
    %lines = arith.subi %lend, %c20 : i64
    %ldst = llvm.getelementptr %out[%plen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lsrc = llvm.getelementptr %out[%c20] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %x = llvm.call @memmove(%ldst, %lsrc, %lines) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %y = llvm.call @memcpy(%out, %pre, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %nrefs = layout.load %sec, @qp_section::@n : !llvm.ptr -> i64
    %ly69 = arith.constant 1 : i64
    %ly70 = layout.load %e, @qp_enc::@stats[%ly69] : !llvm.ptr -> i64
    %ly71 = arith.addi %ly70, %nrefs : i64
    layout.store %ly71, %e, @qp_enc::@stats[%ly69] : i64, !llvm.ptr
    %total = arith.addi %plen, %lines : i64
    cf.cond_br %nodyn, ^nokeep, ^keep
  ^nokeep:
    llvm.call @free(%sec) : (!llvm.ptr) -> ()
    cf.br ^ret(%total : i64)
  ^keep:
    %krc = layout.load %e, @qp_enc::@krc : !llvm.ptr -> i64
    %blk = arith.cmpi ugt, %ric, %krc : i64
    %binc = arith.extui %blk : i1 to i64
    %ly72 = arith.constant 2 : i64
    %ly73 = layout.load %e, @qp_enc::@stats[%ly72] : !llvm.ptr -> i64
    %ly74 = arith.addi %ly73, %binc : i64
    layout.store %ly74, %e, @qp_enc::@stats[%ly72] : i64, !llvm.ptr
    // Appended at the tail: acknowledgments of a stream come in order.
    %head = layout.load %e, @qp_enc::@sections : !llvm.ptr -> !llvm.ptr
    %empty_z = llvm.mlir.zero : !llvm.ptr
    %empty = llvm.icmp "eq" %head, %empty_z : !llvm.ptr
    cf.cond_br %empty, ^first, ^tail(%head : !llvm.ptr)
  ^first:
    layout.store %sec, %e, @qp_enc::@sections : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%total : i64)
  ^tail(%p: !llvm.ptr):
    %pn = layout.load %p, @qp_section::@next : !llvm.ptr -> !llvm.ptr
    %last_z = llvm.mlir.zero : !llvm.ptr
    %last = llvm.icmp "eq" %pn, %last_z : !llvm.ptr
    cf.cond_br %last, ^link(%p : !llvm.ptr), ^tail(%pn : !llvm.ptr)
  ^link(%lp: !llvm.ptr):
    layout.store %sec, %lp, @qp_section::@next : !llvm.ptr, !llvm.ptr
    cf.br ^ret(%total : i64)
  ^fail(%err: i64):
    // Not linked yet: qe_drop only releases the references.
    func.call @qe_drop(%e, %sec) : (!llvm.ptr, !llvm.ptr) -> ()
    cf.br ^ret(%err : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  func.func @qpack_static_find(%name: !llvm.ptr, %nlen: i64, %value: !llvm.ptr, %vlen: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c127 = arith.constant 127 : i64
    %cm1 = arith.constant -1 : i64
    %empty = arith.cmpi eq, %nlen, %c0 : i64
    cf.cond_br %empty, ^fin(%cm1, %cm1 : i64, i64), ^hash
  ^hash:
    %lasti = arith.subi %nlen, %c1 : i64
    %last = func.call @ld8(%name, %lasti) : (!llvm.ptr, i64) -> i64
    %l8 = arith.shli %nlen, %c3 : i64
    %h0 = arith.addi %l8, %last : i64
    %h = arith.andi %h0, %c127 : i64
    %h1 = arith.addi %h, %c1 : i64
    %ot = llvm.mlir.addressof @qp_sb_off : !llvm.ptr
    %lo = func.call @ld8(%ot, %h) : (!llvm.ptr, i64) -> i64
    %hi = func.call @ld8(%ot, %h1) : (!llvm.ptr, i64) -> i64
    %it = llvm.mlir.addressof @qp_sb_idx : !llvm.ptr
    cf.br ^loop(%lo, %cm1 : i64, i64)
  ^loop(%j: i64, %nm: i64):
    %done = arith.cmpi uge, %j, %hi : i64
    %j1 = arith.addi %j, %c1 : i64
    cf.cond_br %done, ^fin(%cm1, %nm : i64, i64), ^check
  ^check:
    %i = func.call @ld8(%it, %j) : (!llvm.ptr, i64) -> i64
    %e:4 = func.call @qp_static(%i) : (i64) -> (!llvm.ptr, i64, !llvm.ptr, i64)
    %nameq = func.call @qp_eq(%name, %nlen, %e#0, %e#1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %nameq, ^named, ^loop(%j1, %nm : i64, i64)
  ^named:
    %unset = arith.cmpi slt, %nm, %c0 : i64
    %nm1 = arith.select %unset, %i, %nm : i64
    %valq = func.call @qp_eq(%value, %vlen, %e#2, %e#3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
    cf.cond_br %valq, ^fin(%i, %nm1 : i64, i64), ^loop(%j1, %nm1 : i64, i64)
  ^fin(%res: i64, %fnm: i64):
    %null = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %out, %null : !llvm.ptr
    cf.cond_br %has, ^store, ^ret
  ^store:
    llvm.store %fnm, %out : i64, !llvm.ptr
    cf.br ^ret
  ^ret:
    return %res : i64
  }
}
