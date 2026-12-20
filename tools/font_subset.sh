#!/usr/bin/env bash
# Reproducibly regenerates the text renderer's committed fonts in
# guest/render/fonts/ (embedded by `r0-gen tables` in the order of
# build/build.sh, which is the font id order of guest/layout/text.mlir,
# parsed by guest/render/font.mlir).  Every font is SIL OFL 1.1; each
# upstream's licence text is copied next to the fonts.
#
#   Geist-Regular.ttf, Geist-SemiBold.ttf, GeistMono-Regular.ttf
#       Geist 1.10.0 (Vercel, LICENSE-Geist): the interface faces, the
#       static TrueType instances of the release, every code point they map
#       kept (Latin, Latin-1, most of Latin Extended-A, Cyrillic, the
#       common combining marks, punctuation, currency, arrows, box drawing in
#       the mono face), with GDEF, GSUB and GPOS and all their features
#       (tnum, pnum, case, ss01..ss11 ...); hinting is dropped (the
#       renderer is unhinted).
#   NotoSans-Regular.ttf, NotoSans-SemiBold.ttf
#       Noto Sans 2.015 (LICENSE-NotoSans): what Geist lacks in the Latin,
#       Greek and Cyrillic scripts: Basic Latin, Latin-1, Latin Extended-A,
#       all combining diacritics U+0300..U+036F, Greek and Coptic,
#       Cyrillic, general punctuation, the euro sign, U+25CC and U+FFFD.
#       A cluster needs one font mapping all of its code points, so the
#       Latin letters are kept for clusters with a mark Geist lacks.
#   NotoSansHebrew-Regular.ttf, NotoSansHebrew-SemiBold.ttf
#       Noto Sans Hebrew 3.001 (LICENSE-NotoSansHebrew): U+0590..U+05FF
#       with the points (GPOS mark positioning), U+25CC.
#   NotoSansArabicUI-Regular.ttf, NotoSansArabicUI-SemiBold.ttf
#       Noto Sans Arabic UI 2.011 (LICENSE-NotoSansArabic): U+0600..U+06FF
#       with the joining forms (isol, fina, medi, init), ligatures and mark
#       positioning, U+25CC.  The UI design has the vertical metrics of a
#       Latin interface face (Noto's UI variants are made for that).
#   NotoSansCoptic-Regular.ttf
#       Noto Sans Coptic 2.004 (LICENSE-NotoSansCoptic): the Coptic letters
#       of the Greek block, U+03E2..U+03EF.
#   NotoSansMath-Regular.ttf
#       Noto Sans Math 3.000 (LICENSE-NotoSansMath): the double-struck
#       mathematical letters U+1D538..U+1D56B, outside the BMP, so the cmap
#       format 12 subtable stays in use.
#   NotoSansCJKsc-subset.ttf
#       Noto Sans CJK SC 2.004 (LICENSE-NotoSansCJK) cut to the CJK sample
#       below (CJK punctuation, all hiragana and katakana, the Han and
#       Hangul lists, fullwidth ASCII, the combining diacritics the face
#       has: U+0300, U+0301, U+0304, U+0307, U+030C) and converted from CFF
#       cubic to TrueType quadratic outlines (fontTools cu2qu, the
#       Snippets/otf2ttf.py procedure: max error 1 font unit, contours
#       reversed to TrueType orientation, post format 2), because the
#       renderer decodes 'glyf' outlines only.  A TrueType-outline CJK font
#       with an OFL licence and Source-Han design quality does not exist
#       (Noto/Source Han ship CFF only), and the conversion keeps the design
#       exact to 1 unit of a 1000-unit em.  GSUB and GDEF are kept; GPOS is
#       dropped: its lookups are vertical (vert, vkrn, vpal, vhal) or
#       optional proportional alternates (palt, halt) plus kerning and mark
#       anchors for Latin outside this sample, so combining marks over CJK
#       use the shaper's fallback mark positioning (as HarfBuzz does for a
#       face without GPOS).  BASE, VORG, vhea, vmtx and DSIG are dropped
#       (no vertical layout).
# The Noto fallbacks come in the weights of the Geist faces that exist
# upstream (Regular and SemiBold for Noto Sans, Hebrew and Arabic UI;
# Coptic, Math and CJK only in Regular), so a SemiBold label stays
# SemiBold across scripts.  Every cut keeps GDEF, GSUB and GPOS with every
# script and feature and drops hinting; the cut must leave no GSUB lookup
# of type 8 and no GPOS lookup of type 3 (render/otlayout.mlir does not
# apply them), and each weight's chain must map every code point the
# renderer's coverage promises (checked below).
#
# Inputs are pinned by URL and SHA-256; fontTools is a pinned version in a
# throwaway venv.  Timestamps are not recalculated, so a rerun writes
# byte-identical files.  Usage: tools/font_subset.sh  (needs python3, curl)
set -euo pipefail
cd "$(dirname "$0")/.."

FONTTOOLS_VERSION=4.60.1
GEIST_URL=https://github.com/vercel/geist-font/releases/download/v1.10.0/geist-font-v1.10.0.zip
GEIST_SHA256=d1d0044f445342e257e83689207d38c0ebb027906b37f353d31ffb773af13232
# notofonts.github.io holds every Noto family's released static fonts;
# pinned to one commit.
NOTO_FONTS=https://raw.githubusercontent.com/notofonts/notofonts.github.io/3a2262c1710440df154ef613c8d7a206c51035d8/fonts
NOTO_FILES=(
  "NotoSans/unhinted/ttf/NotoSans-Regular.ttf f3961a9cde016d41a4879aecda1474d3a36d6bf54fa0e4643de029cc2248b0e8"
  "NotoSans/unhinted/ttf/NotoSans-SemiBold.ttf a7af8d4a11e8e49fea9a19786a6469210b512cd4061413e8036bdd2425722795"
  "NotoSansHebrew/unhinted/ttf/NotoSansHebrew-Regular.ttf 04272f5600d0ec816d31d0df73b23aa8d3501ea359ebe820da31c11ffcf00853"
  "NotoSansHebrew/unhinted/ttf/NotoSansHebrew-SemiBold.ttf e6d0059bef465781da0258d9b7631cf63c18963a016be0987e50611a1db4aa90"
  "NotoSansArabicUI/unhinted/ttf/NotoSansArabicUI-Regular.ttf f4fe1866a64cba1e8b8d08a67cd29070f919edf778ca5de983c1f2a690fc953b"
  "NotoSansArabicUI/unhinted/ttf/NotoSansArabicUI-SemiBold.ttf b50e8a4fb449cd0c8e5b61d9a7f6510e6daf728c9d19c99f88211574ff8e27ab"
  "NotoSansCoptic/unhinted/ttf/NotoSansCoptic-Regular.ttf 37712bf2c7e2d0b9597769663a7b7db97a7845a34ae1bff85d8285a45a4771c0"
  "NotoSansMath/unhinted/ttf/NotoSansMath-Regular.ttf b127e84699212b6b2ef50aff58e0ebebeec04ffe6db1b9eb9e209c8c3d97b4aa"
)
# Each family's licence from its source repository at the release tag.
NOTO_LICENSES=(
  "LICENSE-NotoSans https://raw.githubusercontent.com/notofonts/latin-greek-cyrillic/NotoSans-v2.015/OFL.txt cee9892f9f0cc8fe882c9e9537ee6a89621d86ee7ceaf70b02e2b2b1c25c061a"
  "LICENSE-NotoSansHebrew https://raw.githubusercontent.com/notofonts/hebrew/NotoSansHebrew-v3.001/OFL.txt 9b9fe028b5ba74d231659a1bbaf0ed09b11e759d1ca6a070999e16d151616b47"
  "LICENSE-NotoSansArabic https://raw.githubusercontent.com/notofonts/arabic/NotoSansArabicUI-v2.011/OFL.txt a7a5a25eb188bf1cd96982030d53e23c33485c69b1044a562254226857ee13af"
  "LICENSE-NotoSansCoptic https://raw.githubusercontent.com/notofonts/coptic/NotoSansCoptic-v2.004/OFL.txt 322570ceef6e9935b2422470682e42481903eb444fc416455c32c2c3c888c78c"
  "LICENSE-NotoSansMath https://raw.githubusercontent.com/notofonts/math/NotoSansMath-v3.000/OFL.txt c9c63b8ed6cf76b2ce0c58b241acfc1195c2c928334c989c7047cbdac58773d9"
  "LICENSE-NotoSansCJK https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/LICENSE 6a73f9541c2de74158c0e7cf6b0a58ef774f5a780bf191f2d7ec9cc53efe2bf2"
)
CJK_URL=https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
CJK_SHA256=2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b

OUT=guest/render/fonts
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

fetch() { # URL SHA256 FILE
  curl -fsSL -o "$3" "$1"
  echo "$2  $3" | sha256sum -c --quiet -
}
# Every download and the fontTools venv are independent: one background
# job each, every status checked.  The cuts then run as concurrent
# processes (the subsetter and the CJK cu2qu conversion are pure Python, so
# processes rather than threads); the wall time is the CJK cut alone.
pids=()
fetch "$GEIST_URL" "$GEIST_SHA256" "$TMP/geist.zip" & pids+=($!)
for e in "${NOTO_FILES[@]}"; do
  read -r path sha <<<"$e"
  fetch "$NOTO_FONTS/$path" "$sha" "$TMP/$(basename "$path")" & pids+=($!)
done
for e in "${NOTO_LICENSES[@]}"; do
  read -r name url sha <<<"$e"
  fetch "$url" "$sha" "$TMP/$name" & pids+=($!)
done
fetch "$CJK_URL" "$CJK_SHA256" "$TMP/cjk.otf" & pids+=($!)
{ python3 -m venv "$TMP/venv" && "$TMP/venv/bin/pip" install -q "fonttools==$FONTTOOLS_VERSION"; } & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done
python3 - "$TMP" <<'EOF'
import sys, zipfile
tmp = sys.argv[1]
with zipfile.ZipFile(f"{tmp}/geist.zip") as z:
    for src, dst in (("geist-font/Geist/ttf/Geist-Regular.ttf", "Geist-Regular.ttf"),
                     ("geist-font/Geist/ttf/Geist-SemiBold.ttf", "Geist-SemiBold.ttf"),
                     ("geist-font/GeistMono/ttf/GeistMono-Regular.ttf", "GeistMono-Regular.ttf"),
                     ("geist-font/OFL.txt", "LICENSE-Geist")):
        with open(f"{tmp}/{dst}", "wb") as f:
            f.write(z.read(src))
EOF

cat >"$TMP/subset.py" <<'EOF'
import sys
from fontTools.ttLib import TTFont, newTable
from fontTools import subset
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

tmp, out, name = sys.argv[1], sys.argv[2], sys.argv[3]

def ranges(*rs):
    return [c for a, b in rs for c in range(a, b + 1)]

def cut(src, cps, drop):
    opts = subset.Options()
    opts.layout_features = ["*"]
    opts.layout_scripts = ["*"]
    opts.hinting = False
    opts.notdef_outline = True
    opts.name_IDs = ["*"]
    opts.name_languages = ["*"]
    opts.recalc_timestamp = False
    opts.drop_tables += drop
    opts.desubroutinize = True
    f = TTFont(src, recalcTimestamp=False)
    if cps is None:
        cps = sorted(f.getBestCmap())
    missing = [hex(c) for c in cps if c not in f.getBestCmap()]
    s = subset.Subsetter(opts)
    s.populate(unicodes=cps)
    s.subset(f)
    return f, missing

def check_lookups(f):
    # render/otlayout.mlir applies neither GSUB type 8 nor GPOS type 3.
    for tag, bad in (("GSUB", 8), ("GPOS", 3)):
        if tag not in f:
            continue
        ext = 7 if tag == "GSUB" else 9
        for lk in f[tag].table.LookupList.Lookup:
            t = lk.LookupType
            if t == ext:
                t = lk.SubTable[0].ExtensionLookupType
            if t == bad:
                sys.exit(f"{name}: {tag} lookup type {bad} survives the cut")

# The fallbacks' cuts (code points the source does not map are skipped).
latin_greek_cyrillic = ranges((0x20, 0x7E), (0xA0, 0x17F), (0x300, 0x36F),
                              (0x370, 0x3FF), (0x400, 0x4FF),
                              (0x2000, 0x206F), (0x20AC, 0x20AC),
                              (0x25CC, 0x25CC), (0xFFFD, 0xFFFD))
hebrew = ranges((0x20, 0x7E), (0x590, 0x5FF), (0x25CC, 0x25CC))
arabic = ranges((0x20, 0x7E), (0x600, 0x6FF), (0x25CC, 0x25CC))
coptic = ranges((0x3E2, 0x3EF))
math = ranges((0x1D538, 0x1D56B))
FALLBACK = {
    "NotoSans-Regular": latin_greek_cyrillic,
    "NotoSans-SemiBold": latin_greek_cyrillic,
    "NotoSansHebrew-Regular": hebrew,
    "NotoSansHebrew-SemiBold": hebrew,
    "NotoSansArabicUI-Regular": arabic,
    "NotoSansArabicUI-SemiBold": arabic,
    "NotoSansCoptic-Regular": coptic,
    "NotoSansMath-Regular": math,
}

if name.startswith("Geist"):
    f, _ = cut(f"{tmp}/{name}.ttf", None, ["MATH", "FFTM", "meta"])
    check_lookups(f)
    f.save(f"{out}/{name}.ttf")
    sys.exit(0)
if name in FALLBACK:
    f, _ = cut(f"{tmp}/{name}.ttf", FALLBACK[name], ["MATH", "FFTM"])
    check_lookups(f)
    f.save(f"{out}/{name}.ttf")
    sys.exit(0)

# Noto Sans CJK SC: the sample must be covered completely.
han = ("的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得就那要下"
       "以生会自着去之过家学对可她里后小么心多天而能好都然没日于起还发成事只作"
       "当想看文无开手十用主行方又如前所本见经头面公同三已老从动两长知民样现分"
       "将外但身些与高意进把法此实回二理美点月明其种声全工己话儿者向情部正名定"
       "女问力机给等几很业最间新什打便位因重被走电四第门相次东政海口使教西再平"
       "真听世气信北少关并内加化由却代军产入先山五太水万市眼体别处总才场师书比"
       "住员九笑性通目华报立马命张活难神数件安表原车白应路期叫死常提感金何更反"
       "合放做系计或司利受光王果亲界及今京务制解各任至清物台象记边共风战干接它"
       "许八特觉望直服毛林题建南度统色字请交爱让认算论百吃义科怎元社术结六功指"
       "思非流每青管夫连远资队跟带花快条院变联言权往展该领传近留红治决周保达办"
       "运武半候七必城父强步完革深区即求品士转量空甚众技轻程告江语英基满式李息"
       "写呢识极令黄德收脸钱党倒未持取设始版双历越史商千片容研像找友孩站广改议"
       "形委早房音火际则首单据导影失拿网香似斯专石若兵弟谁校读志飞观争究包组造"
       "落视济喜离虽坏兴切汉字漢語日本韓國中文")
hangul = ("가각간갈감갑강개거건걸검것게겨격견결경계고곡곤골공과관광교구국군굴궁권"
          "귀규그극근글금급기긴길김까깨꼬꽃꾸끄끝나난날남납낭내너널넘네녀년념녕노"
          "녹논놀농높누눈뉴느는늘능니님다단달담답당대더덕던데도독돌동두둘뒤드든들"
          "등디따때또뚜뜨라락란람랑래러런럼레려력련렬령례로록론롭료루류르른를름리"
          "린림립마막만많말맛망매머먹멀메며면명모목몰몸못무문물므미민밀바박반받발"
          "밤방배백버번벌범법베벽변별병보복본봉부북분불붙비빌빛빠빨사산살삼상새색"
          "생서석선설성세소속손솔송수숙순술숨쉬스슬습승시식신실심십싸쓰씨아악안않"
          "알암압앙앞애야약양어억언얼엄업없에여역연열염영예오옥온올옷와완왕외요용"
          "우욱운울움웃원월위유육윤은을음응의이익인일임입있잊자작잔잘잠장재저적전"
          "절점접정제조족존졸종좋좌죄주죽준줄중즈즉증지직진질집짓짜차착찬참창찾채"
          "책처천철첫청체초촌총최추축춘출충취츠측치친칠침카커코쿠크큰키타탁탄탈탐"
          "탕태터테토통투트특티파판팔패퍼페편평포표푸품프피필하학한할함합항해했행"
          "향허헌험현혈협형혜호혹혼홍화확환활황회획효후훈휘휴흐흑흔흘흥희흰히")
cjk = sorted(set(ranges((0x20, 0x7E), (0x3000, 0x303F),
                        (0x3041, 0x3096), (0x3099, 0x30FF), (0xFF01, 0xFF5E))
                 + [0x300, 0x301, 0x304, 0x307, 0x30C]
                 + [ord(c) for c in han + hangul]))
f, missing = cut(f"{tmp}/cjk.otf", cjk,
                 ["GPOS", "BASE", "VORG", "vhea", "vmtx", "DSIG"])
if missing:
    sys.exit("Noto Sans CJK SC lacks " + " ".join(missing))

# CFF -> glyf (fontTools Snippets/otf2ttf.py).
order = f.getGlyphOrder()
gs = f.getGlyphSet()
glyf = newTable("glyf")
glyf.glyphOrder = order
glyf.glyphs = {}
for gname in order:
    pen = TTGlyphPen(gs)
    gs[gname].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
    glyf.glyphs[gname] = pen.glyph()
f["loca"] = newTable("loca")
f["glyf"] = glyf
del f["CFF "]
glyf.compile(f)
hmtx = f["hmtx"]
for gname, g in glyf.glyphs.items():
    adv, _ = hmtx.metrics[gname]
    hmtx.metrics[gname] = (adv, g.xMin if hasattr(g, "xMin") else 0)
maxp = newTable("maxp")
maxp.tableVersion = 0x00010000
maxp.numGlyphs = len(order)
for field in ("maxZones",):
    setattr(maxp, field, 1)
for field in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs",
              "maxInstructionDefs", "maxStackElements",
              "maxSizeOfInstructions", "maxComponentElements"):
    setattr(maxp, field, 0)
f["maxp"] = maxp
post = f["post"]
post.formatType = 2.0
post.extraNames = []
post.mapping = {}
post.glyphOrder = order
f["head"].glyphDataFormat = 0
f.sfntVersion = "\0\1\0\0"
f.save(f"{out}/NotoSansCJKsc-subset.ttf")
EOF

# The coverage each weight's chain promises (the faces of
# guest/layout/text.mlir): every listed code point mapped by some font.
cat >"$TMP/cover.py" <<'EOF'
import sys, unicodedata
from fontTools.ttLib import TTFont
out = sys.argv[1]
def ranges(*rs):
    return [c for a, b in rs for c in range(a, b + 1)]
need = [c for c in ranges((0x20, 0x7E), (0xA0, 0x17F), (0x300, 0x36F),
                          (0x370, 0x3FF), (0x400, 0x4FF), (0x5B0, 0x5C7),
                          (0x5D0, 0x5EA), (0x621, 0x64A), (0x64B, 0x65F),
                          (0x660, 0x669), (0x2010, 0x2027), (0x2030, 0x205E),
                          (0x20AC, 0x20AC), (0x25CC, 0x25CC), (0xFFFD, 0xFFFD),
                          (0x1D538, 0x1D56B))
        if unicodedata.category(chr(c)) != "Cn"]
tail = ["NotoSansCoptic-Regular", "NotoSansMath-Regular", "NotoSansCJKsc-subset"]
chains = {
    "sans": ["Geist-Regular", "NotoSans-Regular", "NotoSansHebrew-Regular",
             "NotoSansArabicUI-Regular"] + tail,
    "sans semibold": ["Geist-SemiBold", "NotoSans-SemiBold",
                      "NotoSansHebrew-SemiBold",
                      "NotoSansArabicUI-SemiBold"] + tail,
    "mono": ["GeistMono-Regular", "NotoSans-Regular",
             "NotoSansHebrew-Regular", "NotoSansArabicUI-Regular"] + tail,
}
bad = False
for face, fonts in chains.items():
    have = set()
    for n in fonts:
        have |= set(TTFont(f"{out}/{n}.ttf").getBestCmap())
    gap = [f"U+{c:04X}" for c in need if c not in have]
    if gap:
        bad = True
        print(f"face {face} lacks", " ".join(gap), file=sys.stderr)
sys.exit(1 if bad else 0)
EOF

pids=()
for name in Geist-Regular Geist-SemiBold GeistMono-Regular \
    NotoSans-Regular NotoSans-SemiBold NotoSansHebrew-Regular \
    NotoSansHebrew-SemiBold NotoSansArabicUI-Regular NotoSansArabicUI-SemiBold \
    NotoSansCoptic-Regular NotoSansMath-Regular cjk; do
  "$TMP/venv/bin/python" "$TMP/subset.py" "$TMP" "$OUT" "$name" & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$TMP/venv/bin/python" "$TMP/cover.py" "$OUT"

cp "$TMP/LICENSE-Geist" "$OUT/LICENSE-Geist"
for e in "${NOTO_LICENSES[@]}"; do
  read -r name _ <<<"$e"
  cp "$TMP/$name" "$OUT/$name"
done
sha256sum "$OUT"/*.ttf
