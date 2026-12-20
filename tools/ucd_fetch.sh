#!/usr/bin/env bash
# Fetches the pinned Unicode 18.0.0 Character Database files the guest's
# text layer is generated from into guest/lib/text/ucd/ (committed; the
# build never downloads).  Every download is checked against its sha256
# before it is used; a mismatch aborts without touching the tree.
#
#   tools/ucd_fetch.sh
#
# Inputs of `r0-gen ucd` (property tables, guest/lib/text/ucd.mlir):
#   DerivedBidiClass, DerivedGeneralCategory, DerivedCombiningClass
#   (extracted/), LineBreak, EastAsianWidth, Scripts, ArabicShaping
#   (Joining_Type), BidiBrackets, BidiMirroring, DerivedCoreProperties
#   (InCB), GraphemeBreakProperty, WordBreakProperty (auxiliary/),
#   emoji-data (Extended_Pictographic), PropertyValueAliases (value names),
#   UnicodeData (canonical decompositions: UAX #15 normalization data and
#   the canonical equivalents of paired brackets, UAX #9 BD16),
#   DerivedNormalizationProps (Full_Composition_Exclusion), CaseFolding
#   (simple case folding, statuses C and S).
# Inputs of `r0-gen ucdtest` (conformance vectors of the test image):
#   GraphemeBreakTest, WordBreakTest, LineBreakTest (auxiliary/),
#   BidiCharacterTest, NormalizationTest.
#
# Deterministic reductions (applied after the hash check, documented here
# because the committed files are their output):
#   DerivedCoreProperties.txt  only the header comment and the
#       Indic_Conjunct_Break (InCB) block: the lines from the first line
#       containing "Indic_Conjunct_Break" to the end of file.
#   UnicodeData.txt  only the lines with a canonical decomposition mapping
#       (field 6 present and without a <tag>); Hangul syllables decompose
#       algorithmically and are not listed.
#   DerivedNormalizationProps.txt  only the header comment and the
#       Full_Composition_Exclusion lines.
#   CaseFolding.txt  without the F (full) and T (Turkic) mappings: the
#       comments and the C + S lines of simple case folding remain.
#   LineBreakTest.txt, NormalizationTest.txt  the trailing "# ..."
#       annotation of every data line is removed (the data is unchanged).
#   BidiCharacterTest.txt  the comment lines, every data line before the
#       generated "# ON and ()" sections (the hand-written cases: UAX #9
#       examples, overrides, isolates, embeddings, nonspacing marks on
#       brackets, the 62/63/64-deep bracket stack, numbers, canonical
#       equivalents), the first data line of every generated section, and
#       every 64th data line of the file (counting data lines from 1).
#       3906 of 91707 cases; every section, and so every rule class, stays
#       represented.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=https://www.unicode.org/Public/18.0.0/ucd
DEST=guest/lib/text/ucd

# path under $BASE (or absolute URL), sha256 of the download
FILES=(
  "ArabicShaping.txt 8ccde4ebd070500a68e8bcb9d5514522fb0bebe57b9ebad3ff925b8e1e669f83"
  "BidiBrackets.txt 4b3b62e4a14b84ee752808c810c602534921c09a4a1bf78cfbee566d66c125b3"
  "BidiCharacterTest.txt 045b24d2c8ab066951bd32fe8c6b4de34647f72b5b1c7df0265f24ab53573e01"
  "CaseFolding.txt a004797658a457bec4dc11683e39f69249ea3b595b752dbea6721c4c9f587b0d"
  "BidiMirroring.txt cd54810ebf52f0e61a730c8b9cb25975de6c85f6d788a559b416afd548923fd6"
  "DerivedNormalizationProps.txt 98ac7f67d985fe781e317f6182e885e94cabb0c314769e6dd73e48b226931ccd"
  "DerivedCoreProperties.txt 09c928886a178fcafd93c29e4bd59073a058e5a100b716d425cb563ab50f68c9"
  "EastAsianWidth.txt a0cf29eacd00cfcaec4381c6b7c281685f18dbb4e7ff82b4076ccb342ca839aa"
  "LineBreak.txt ae8cf1970c73f3f1a12d77852df96c4b2b1723ca8b388e36bb5739250c6849de"
  "NormalizationTest.txt 25a50d816764b04abfb4a646d3eb2b2a803284c3873d9a06757b94fe4513dde3"
  "PropertyValueAliases.txt 06c4c8eaf7b0bf34abe73b113da1215bd784ac254d4c223600b90267caa4bbbd"
  "Scripts.txt 0071fd81b6aeae25f6e8bce8efec3066a6476a91b49bdb2f52dc76e817862a6a"
  "UnicodeData.txt 0736451de439ae7baf1425136617da495e09ee5afbe6e394374db7009ea08950"
  "auxiliary/GraphemeBreakProperty.txt 0839dcb79e4ac639ecd538b1abf7c9d22e3f9dd265b7e182d33627aa4d75b45a"
  "auxiliary/GraphemeBreakTest.txt b0cf047ee94485bbdc846de2b902f5f8a815f6b674f9d04223cddadd91c9df31"
  "auxiliary/LineBreakTest.txt fd9ff9eca411080085b41471bba79ae19d9db2e16924f9770b8509f1affd3f95"
  "auxiliary/WordBreakProperty.txt 8dbfa17063e11084201f33c3e76d485d3b9166930c71db8e39ed1c9234171aec"
  "auxiliary/WordBreakTest.txt 3dd70c071781276067c680d87303f60434adce7b067bd063194af374edad86a5"
  "emoji/emoji-data.txt 80d00f8e616a0ef27fd6b8de3b758c06383b5d917e2977709578e68baf733bf1"
  "extracted/DerivedBidiClass.txt d9e23222522551348ea1ccfbb4f62efbf98982afb95840f8959c08ed992c5607"
  "extracted/DerivedCombiningClass.txt ef6b2611cfb660dba3f6b458b9eb4b05f44ed2417302ee7749d7f0f348793121"
  "extracted/DerivedGeneralCategory.txt d6b151d2d40ee9b1876d26f417980f45ffae47b6055ccf7203cb31f07a030f94"
  # Unicode License v3, the terms of every file above.
  "https://www.unicode.org/license.txt e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96"
)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# One curl process downloads every file concurrently (--parallel: one
# multiplexed HTTP/2 connection to unicode.org, up to 32 transfers in
# flight), then every hash is checked before anything is reduced.  The wall
# time is the slowest download instead of the sum of 23 round trips.
cfg=$tmp/.curl
declare -A want
: >"$cfg"
for entry in "${FILES[@]}"; do
  read -r path sum <<<"$entry"
  if [[ $path == https://* ]]; then url=$path; name=LICENSE
  else url=$BASE/$path; name=$(basename "$path")
  fi
  want[$name]=$sum
  printf 'url = "%s"\noutput = "%s"\n' "$url" "$tmp/$name" >>"$cfg"
done
curl -sSfL --retry 3 --parallel --parallel-max 32 -K "$cfg"
for name in "${!want[@]}"; do
  got=$(sha256sum "$tmp/$name" | cut -d' ' -f1)
  if [[ $got != "${want[$name]}" ]]; then
    echo "ucd_fetch: $name: sha256 $got, expected ${want[$name]}" >&2
    exit 1
  fi
done

# Reductions (see the header): independent files, one background job each;
# every job's status is checked.
reduce() { # FILE COMMAND...: FILE <- COMMAND FILE
  local f=$tmp/$1; shift
  "$@" "$f" >"$f.r" && mv "$f.r" "$f"
}
pids=()
reduce DerivedCoreProperties.txt \
  awk 'NR == 1, /^# =+$/ { print; next } /Indic_Conjunct_Break/ { on = 1 } on' & pids+=($!)

# shellcheck disable=SC2016 # an awk program: its $6 is awk's field
reduce UnicodeData.txt awk -F';' '$6 != "" && $6 !~ /^</' & pids+=($!)

reduce DerivedNormalizationProps.txt \
  awk 'NR == 1, /^# =+$/ { print; next }
       /^[0-9A-F.]+[[:space:]]*; Full_Composition_Exclusion([[:space:]#]|$)/' & pids+=($!)

reduce CaseFolding.txt awk '!/^[0-9A-F]+; [FT];/' & pids+=($!)

for f in LineBreakTest NormalizationTest; do
  reduce "$f.txt" sed -E 's/^([^#]*[^#[:space:]])[[:space:]]*#.*$/\1/' & pids+=($!)
done

reduce BidiCharacterTest.txt \
  awk 'BEGIN { hand = 1 }
       /^# ON and \(\)$/ { hand = 0 }
       /^#/ { first = 1; print; next }
       !NF { print; next }
       { n++; if (hand || first || n % 64 == 0) print; first = 0 }' & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done

mkdir -p "$DEST"
rm -f "$DEST"/*.txt "$DEST"/LICENSE
cp "$tmp"/* "$DEST"/
files=("$DEST"/*)
echo "ucd_fetch: ${#files[@]} files in $DEST"
