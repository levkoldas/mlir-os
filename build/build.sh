#!/usr/bin/env bash
# Sole build driver.
#   build.sh toolchain   build the patched MLIR/LLVM/lld/BOLT 23.1.5 into
#                        $TOOLCHAIN_DIR (default toolchain/; build/toolchain.sh)
#   build.sh compiler    build r0-opt/r0-gen/r0-lower into build/out/compiler
#   build.sh check       compiler lit tests (check-ring0)
#   build.sh image       production image build/out/os.elf (default); runs check
#   build.sh test        test image build/out/test/os.elf; runs check
#   build.sh pgo         profile-guided and BOLT-optimised images under
#                        build/out/pgo (see pgo_build below); runs check
#   build.sh venv        Python venv of the verify helpers, build/out/venv,
#                        from tools/requirements.txt (pinned versions)
# Environment: JOBS (parallel jobs, default nproc); R0_COMPILER_DIR (use the
# r0-opt/r0-gen of that prebuilt compiler build directory, e.g. another
# worktree's build/out/compiler: image/test/pgo then skip building and
# checking the compiler); for pgo, PGO_CASES (the verify cases profiled)
# and PGO_VERIFY_JOBS (their VM cap, tools/verify.sh --jobs).
#
# Every image is a CPU-variant ("fat") image: the guest is code-generated
# twice from the same ThinLTO bitcode, for x86-64 (baseline) and for
# x86-64-v3 (AVX2, BMI1/2, FMA, MOVBE), and the PVH entry picks the copy the
# CPU supports at boot (build/fatelf.py, ring0-lower-native boot entry).
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT=$PWD
TC=$ROOT/toolchain/mlir/bin
OUT=$ROOT/build/out
# R0_COMPILER_DIR: an already built compiler build directory (another
# checkout's build/out/compiler) whose r0-opt/r0-gen this build uses; the
# compiler is then neither built nor checked here.  JOBS: parallel jobs of
# every step (default: all CPUs).
COMPILER_DIR=${R0_COMPILER_DIR:-$OUT/compiler}
CB=$COMPILER_DIR/bin
JOBS=${JOBS:-$(nproc)}
# ThinLTO backend threads of one link (build_images splits JOBS between the
# links it runs at once).
LINK_JOBS=$JOBS
# Load address of the x86-64-v3 copy in a fat image: above any baseline
# image (checked by build/fatelf.py), 2 MiB aligned.
V3_BASE=0x4000000

need_toolchain() {
  [[ -x $TC/mlir-opt && -x $TC/llvm-bolt ]] ||
    { echo "error: toolchain missing or without BOLT; run build.sh toolchain" >&2; exit 1; }
}

build_compiler() {
  need_toolchain
  if [[ -n ${R0_COMPILER_DIR:-} ]]; then
    [[ -x $CB/r0-opt && -x $CB/r0-gen && -x $CB/r0-lower ]] ||
      { echo "error: R0_COMPILER_DIR=$R0_COMPILER_DIR has no bin/r0-opt, bin/r0-gen and bin/r0-lower" >&2; exit 1; }
    echo "compiler: $COMPILER_DIR (prebuilt, R0_COMPILER_DIR)"
    return 0
  fi
  cmake -S compiler -B "$OUT/compiler" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DMLIR_DIR="$ROOT/toolchain/mlir/lib/cmake/mlir" \
    -DLLVM_EXTERNAL_LIT="$ROOT/toolchain/build/bin/llvm-lit" >/dev/null
  ninja -C "$OUT/compiler" -j"$JOBS" r0-opt r0-gen r0-lower
}

# concurrently CMD...: runs every CMD (a command line, evaluated in the
# caller's scope) concurrently and waits for all of them; fails when any
# failed.  The build's independent steps (generators, checks, links) run
# through it, so each target's critical path is its longest chain of
# dependent steps, not the sum of its steps.
concurrently() {
  local -a pids=()
  local c p rc=0
  for c in "$@"; do
    eval "$c" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do
    wait "$p" || rc=1
  done
  return "$rc"
}

# Guest lowering: compiler/tools/r0-lower lowers every module of a build in
# one process on all CPUs (one MLIRContext and thread pool, guest/layout
# parsed once, modules longest first) to LLVM IR and ThinLTO bitcode (see
# its header for the per-module pipeline: Transform schedule, the ring0
# guest lowering, translation, `thinlto-pre-link<O2>` with a module summary,
# Johnson et al. CGO 2017).  Every module is lowered on its own (internal
# symbol names are module-local).  A module with the attribute
# `ring0.schedule = "<name>"` first runs the Transform-dialect schedule
# compiler/transforms/<name>.mlir (linalg tiling and vectorisation); the
# tile sizes of a schedule come from its autotuned parameter file
# compiler/transforms/<name>.tuned (compiler/tools/autotune.py) when that
# exists.  math ops become libm-free arithmetic (ring0-lower-math); memref
# descriptors lower to plain LLVM structs.  Record layouts and shared
# constants come from the definition modules in guest/layout
# (ring0-lower-layout); those modules hold no code and are not lowered
# themselves.  Structs with `repr "auto"` take the representation their
# whole-program field access plan prices cheapest (build/out/gen/
# layout.plan, `r0-gen layoutplan` over the production sources, so both
# images agree).
#
# The LLVM module is named after its source (source_filename = the path
# relative to the checkout), so the PGO names of internal functions
# ("<file>;<function>") and the ThinLTO module ids are the same in every
# image that contains the module.  LOWER_PGO adds IR-level PGO
# instrumentation or profile use to the pre-link pipeline (pgo_build).
# Outputs are cached by content in $OUT/cache (r0-lower --cache): a module
# both images contain, or one unchanged since the last build with the same
# compiler, plan and profile, is lowered once.
LOWER_PGO=
PGO_LINK=

# instantiate_schedules: every Transform schedule compiler/transforms/<name>.mlir
# into $OUT/schedules/<name>.mlir, once per build and before any lowering
# starts (several modules may name one schedule: guest/media/iir.mlir and the
# gemm test both name gemm).  The instance is the autotuned one when
# compiler/transforms/<name>.tuned exists (written by
# compiler/tools/autotune.py search), else a copy of the committed schedule.
instantiate_schedules() {
  local s name
  rm -rf "$OUT/schedules" && mkdir -p "$OUT/schedules"
  for s in compiler/transforms/*.mlir; do
    name=${s##*/}; name=${name%.mlir}
    [[ $name == *.bench ]] && continue
    if [[ -f compiler/transforms/$name.tuned ]]; then
      python3 compiler/tools/autotune.py instantiate "$s" \
        "compiler/transforms/$name.tuned" -o "$OUT/schedules/$name.mlir"
    else
      cp "$s" "$OUT/schedules/$name.mlir"
    fi
  done
}

# Generated modules: build/out/gen (both images), build/out/gen/test (tests).
# The shell command table and its perfect hash come from
# guest/apps/commands.txt, the resolver blocklist (Xor8 prefilter + exact
# name table) from guest/net/dns_blocklist.txt and the audio graph's static
# schedule from guest/media/audio.sdf.  The text renderer's fonts are the
# committed TrueType subsets in guest/render/fonts (tools/font_subset.sh),
# embedded by `r0-gen tables` in font id order (guest/layout/text.mlir
# @FONT_*): Geist Regular, Geist SemiBold, Geist Mono, the Noto script
# fallbacks, Noto Sans CJK SC.
# The Unicode 18.0.0 property tables (three-stage lookup, mirrored glyphs,
# paired brackets) come from the committed UCD files guest/lib/text/ucd/
# (tools/ucd_fetch.sh) with the record layout guest/layout/ucd.mlir; their
# conformance vectors (UAX #29, #14, #9 test files) go only into the test
# image.
# The X.509 trust store comes from the committed PEM bundle
# guest/crypto/trust.pem (pinned, so builds are reproducible); $R0_CA_BUNDLE
# names another bundle explicitly.  r0_prof_dump, the PGO counter dump of
# instrumented images, comes from `r0-gen profdump`.  The Venus renderer's
# and the typed-column decode kernel's SPIR-V shaders are compiled from
# their MLIR `spirv` dialect sources in guest/render/shaders (not guest
# modules: pruned from the lowered sources) by `r0-gen spirv`.
# The generators are independent of each other: they run concurrently
# (each internally parallel where its input is large: layoutplan, ucd,
# ucdtest, tests, the tables' stage search), and the test-only ones only
# for a build that contains the test image (generate test).
generate() {
  local gen=$OUT/gen
  rm -rf "$gen" && mkdir -p "$gen/test"
  local -a steps=(
    '"$CB/r0-gen" tables guest/render/fonts/Geist-Regular.ttf guest/render/fonts/Geist-SemiBold.ttf guest/render/fonts/GeistMono-Regular.ttf guest/render/fonts/NotoSans-Regular.ttf guest/render/fonts/NotoSans-SemiBold.ttf guest/render/fonts/NotoSansHebrew-Regular.ttf guest/render/fonts/NotoSansHebrew-SemiBold.ttf guest/render/fonts/NotoSansArabicUI-Regular.ttf guest/render/fonts/NotoSansArabicUI-SemiBold.ttf guest/render/fonts/NotoSansCoptic-Regular.ttf guest/render/fonts/NotoSansMath-Regular.ttf guest/render/fonts/NotoSansCJKsc-subset.ttf -o "$gen/tables.mlir"'
    '"$CB/r0-gen" certs "${R0_CA_BUNDLE:-guest/crypto/trust.pem}" -o "$gen/trust.mlir"'
    '"$CB/r0-gen" dnsblock guest/net/dns_blocklist.txt -o "$gen/dns_blocklist.mlir"'
    '"$CB/r0-gen" sdf guest/media/audio.sdf -o "$gen/audio_sdf.mlir"'
    '"$CB/r0-gen" fft 64,128,256,512,960,1024,2048,4096 -o "$gen/fft_plans.mlir"'
    '"$CB/r0-gen" mph guest/apps/commands.txt -o "$gen/shell_cmds.mlir"'
    '"$CB/r0-gen" profdump -o "$gen/profdump.mlir"'
    '"$CB/r0-gen" layoutplan guest --exclude guest/test -o "$gen/layout.plan"'
    '"$CB/r0-gen" ucd guest/lib/text/ucd guest/layout/ucd.mlir -o "$gen/ucd_tables.mlir"'
    '"$CB/r0-gen" spirv guest/render/shaders/compositor.mlir -o "$gen/spirv.mlir"'
    '"$CB/r0-gen" spirv guest/render/shaders/tcol.mlir -o "$gen/spirv_tcol.mlir"'
    instantiate_schedules)
  if [[ " $* " == *" test "* ]]; then
    steps+=(
      '"$CB/r0-gen" ucdtest guest/lib/text/ucd -o "$gen/test/ucd_vectors.mlir"'
      '"$CB/r0-gen" tests guest/test -o "$gen/test/test_table.mlir"')
  fi
  concurrently "${steps[@]}"
}

image_sources() {
  find guest "$OUT/gen" -path guest/test -prune -o -path "$OUT/gen/test" -prune \
    -o -path guest/layout -prune -o -path guest/render/shaders -prune \
    -o -name '*.mlir' -print
}
test_sources() {
  find guest "$OUT/gen" -path guest/boot/boot.mlir -prune -o -path guest/layout -prune \
    -o -path guest/render/shaders -prune -o -name '*.mlir' -print
}

# lower_sets WORK SET=OBJDIR...: lowers the union of the named source sets
# (image, test: image_sources, test_sources) in one r0-lower run into WORK,
# then fills each OBJDIR with hard links to its set's modules
# (<name>.mlir/.ll/.bc/.roots, <name> = the source path relative to the
# checkout, `/` -> `_`, as r0-lower names them).  A module of several
# sets is lowered once.
lower_sets() {
  local work=$1 spec set obj f rel
  shift
  rm -rf "$work" && mkdir -p "$work"
  for spec in "$@"; do
    "${spec%%=*}_sources" > "$work/${spec%%=*}.sources"
  done
  sort -u "$work"/*.sources > "$work/all.sources"
  # shellcheck disable=SC2086 # LOWER_PGO is a list of r0-lower flags
  "$CB/r0-lower" --obj "$work" --root "$ROOT" --defs "$ROOT/guest/layout" \
    --plan "$OUT/gen/layout.plan" --schedules "$OUT/schedules" \
    --cache "$OUT/cache" -j "$JOBS" $LOWER_PGO "@$work/all.sources"
  for spec in "$@"; do
    set=${spec%%=*} obj=${spec#*=}
    rm -rf "$obj" && mkdir -p "$obj"
    while read -r f; do
      rel=${f#"$ROOT"/}
      rel=${rel%.mlir}
      rel=${rel//\//_}
      printf '%s\n' "$work/$rel.mlir" "$work/$rel.ll" "$work/$rel.bc" "$work/$rel.roots"
    done < "$work/$set.sources" | xargs ln -t "$obj"
  done
}

# lint_guest OBJDIR: LLVM Lint over the guest's lowered modules: any
# undefined behaviour it can prove fails the build, and so does a function
# returning a pointer to its own stack (a dangling pointer: it only works
# while every caller happens to inline it, which ThinLTO does not promise).
# gs-relative loads of the per-CPU block are `addrspace(256) null` and are
# not null dereferences.  Lint is a function pass: the modules are linked
# into JOBS shards of about equal size (round robin over the modules by
# decreasing size) and each shard is linted on its own CPU; a call into
# another shard sees the callee's declaration, whose type r0-gen abi checks
# against the definition across all modules.
lint_guest() {
  local obj=$1 lint=$1/lint
  rm -rf "$lint" && mkdir -p "$lint"
  # shellcheck disable=SC2012 # ls -S: by size; paths have no newlines
  ls -S "$obj"/*.ll | awk -v n="$JOBS" -v d="$lint" '{ print > (d "/" (NR - 1) % n ".list") }'
  # shellcheck disable=SC2016 # expanded by the inner shell
  printf '%s\n' "$lint"/*.list | xargs -P"$JOBS" -I{} bash -c '
    set -euo pipefail
    s=${1%.list}
    mapfile -t mods < "$1"
    "$0/llvm-link" -o "$s.bc" "${mods[@]}"
    "$0/opt" -passes=lint -disable-output "$s.bc" 2> "$s.txt"' "$TC" {}
  local ub
  ub=$(awk '/^Undefined behavior/ {msg = $0; getline; if ($0 !~ /addrspace\(256\) null/) print msg "\n" $0}
            /^Unusual: Returning alloca value/ {msg = $0; getline; if ($0 ~ /ret ptr/) print msg "\n" $0}' "$lint"/*.txt)
  rm -rf "$lint"
  if [[ -n $ub ]]; then
    echo "$ub" >&2
    echo "lint: undefined behaviour in the linked guest" >&2
    return 1
  fi
}

# abi_check NAME=OBJDIR...: every declaration matches its single
# definition, in each image (OBJDIR's lowered modules) on its own; one
# r0-gen run parses the modules the images share (hard links of one
# lowered module) once.
abi_check() {
  local spec
  local -a args=()
  for spec in "$@"; do
    args+=(--set "${spec%%=*}" "${spec#*=}"/*.mlir)
  done
  "$CB/r0-gen" abi --lds build/linker.ld "${args[@]}"
}

# thin_link ELF OBJDIR CPU BASE [LLD ARGS...]: the ThinLTO link of every
# module summary in OBJDIR (lld: thin link, then parallel backends at -O2),
# code-generated for CPU (`-mcpu`), the image placed at BASE.
#   - kernel code model, static relocation model (lld: non-PIE executable);
#   - every symbol not named by the entry, the libcalls codegen may emit
#     (-u) or compiler-generated assembly (@llvm.compiler.used, ring0-
#     lower-native; link_image passes them as --undefined roots) is
#     internalised by the thin link;
#   - identical code folding (--icf=safe) over the per-function sections
#     the LTO backends emit: functions whose address is significant
#     (.llvm_addrsig) keep their own address;
#   - hot/cold splitting: the cold regions (blocks that only reach
#     `unreachable`/cold calls, and with a profile the zero-count ones) are
#     outlined into minsize `.cold.N` functions placed in
#     `.text.unlikely.*` (build/linker.ld; wide shifts in them stay inline,
#     build/llvm-patches/0003);
#   - with a profile ($PGO_LINK), the outlined regions and the internal
#     functions reached only from cold call sites take `coldcc` (callee
#     saves most registers; -x86-use-coldcc, build/llvm-patches/0003), the
#     machine function splitter cuts the remaining cold blocks into
#     `.text.split.*` and the machine outliner outlines repeated sequences
#     from profile-cold code (conservative-pgo);
#   - the frame budget ring0-max-frame of ring0-kernel-abi is enforced by
#     the patched X86 backend (build/llvm-patches/0002);
#   - the backends' objects are cached by lld (--thinlto-cache-dir
#     $LTO_CACHE, set by link_image): a module whose summary-derived inputs
#     (its bitcode, what it imports and exports, symbol resolutions, CPU,
#     code model, optimisation levels and every -mllvm option: LLVM's
#     computeLTOCacheKey) are unchanged is not code-generated again, in any
#     image or worktree sharing the cache.  The policy keeps at most 8 GiB
#     and drops entries unused for a week.
# The ELF entry is 0: the loader starts at the PVH note's entry
# (pvh_entry), and an e_entry would make BOLT take the 32-bit stub in .boot
# (build/linker.ld) for a 64-bit function.
# Symbols r0_variant_* are the CPU-variant parameters of the boot entry
# (ring0-lower-native): the x86-64-v3 copy's entry (0: none) and whether
# the copy enables AVX state before running compiled code.
thin_link() {
  local elf=$1 obj=$2 cpu=$3 base=$4
  shift 4
  local avx=0
  [[ $cpu == x86-64 ]] || avx=1
  local -a extra=()
  # shellcheck disable=SC2206 # PGO_LINK is a list of lld flags
  extra=($PGO_LINK "$@")
  "$TC/ld.lld" -T build/linker.ld --defsym=R0_IMAGE_BASE="$base" \
    --no-dynamic-linker -z noexecstack -e 0 \
    --lto-O2 --thinlto-jobs="$LINK_JOBS" \
    --thinlto-cache-dir="$LTO_CACHE" \
    --thinlto-cache-policy=cache_size_bytes=8g:prune_after=168h:prune_interval=1h \
    -mllvm -code-model=kernel -mllvm -mcpu="$cpu" \
    -mllvm -hot-cold-split=true \
    --icf=safe \
    -u memcpy -u memmove -u memset -u memcmp \
    --defsym=r0_variant_avx="$avx" \
    "${extra[@]}" -o "$elf" "$obj"/*.bc
}

# link_variant ELF OBJDIR CAP CPU BASE [LLD ARGS...]: one CPU-variant copy
# with its kernel symbol table (r0-gen ksyms, read by
# guest/core/ksyms.mlir), in one link: the link holds a zero-filled .ksyms
# reservation of CAP bytes (ksyms_capacity) that linker.ld places behind
# every loaded section, and the table generated from the linked ELF is
# written over it (llvm-objcopy --update-section), so no code moves.
link_variant() {
  local elf=$1 obj=$2 cap=$3
  local ks=$obj/ksyms.$4
  shift 3
  rm -rf "$ks" && mkdir -p "$ks"
  "$CB/r0-gen" ksyms --reserve "$cap" -o "$ks/reserve.mlir"
  ksyms_obj "$ks/reserve"
  thin_link "$elf" "$obj" "$@" "$ks/reserve.o"
  "$CB/r0-gen" ksyms "$elf" --capacity "$cap" -o "$ks/table.bin"
  "$TC/llvm-objcopy" --update-section .ksyms="$ks/table.bin" "$elf"
}

# ksyms_capacity OBJDIR: bytes reserved for the kernel symbol table of an
# image linked from OBJDIR's bitcode, an upper bound from its n defined
# text symbols and their name bytes m (llvm-nm reads the bitcode symbol
# tables, module assembly labels included): inlining only removes
# functions, hot/cold and machine function splitting give each at most
# one more part (2n entries, every name twice), ThinLTO promotion and
# split parts add a suffix (".llvm.<hash>", ".cold.<k>": 24 bytes).  So
# 8 + 2n * (8 + 4 + 24) + 2m bytes; r0-gen ksyms fails the build if the
# table outgrows it.
ksyms_capacity() {
  "$TC/llvm-nm" --defined-only "$1"/*.bc \
    | awk '$2 ~ /^[tT]$/ {n++; m += length($3) + 1} END {c = 8 + 2 * n * 36 + 2 * m; printf "%d\n", int((c + 7) / 8) * 8}'
}

# link_image ELF OBJDIR [LLD ARGS...]: the fat image ELF from the lowered
# modules in OBJDIR: the x86-64-v3 copy at V3_BASE, the baseline copy at
# 2 MiB whose boot entry jumps to the v3 copy when the CPU has its
# features, merged by build/fatelf.py.  ELF.x86-64 / ELF.x86-64-v3 keep the
# per-variant images (with symbols, for BOLT and symbolisation); ELF.lst is
# the generated assembly listing of the baseline copy.  The two variants
# link concurrently: the v3 copy's pvh_entry is the first byte of its .boot
# section, V3_BASE + 0x1000 (build/linker.ld asserts it), so the baseline
# needs no symbol of the v3 link; the listing is written while the other
# variant still links.  What both variants need from the bitcode is read
# once, before they start: the .ksyms reservation (ksyms_capacity) and the
# thin link's roots, the symbols compiler-generated assembly names (each
# module's @llvm.compiler.used, listed by r0-lower in <name>.roots): the
# summary of the defining module does not see references from another
# module's assembly, so they are marked used from outside the bitcode (-u).
# Measured on the test image (2026-12-18, 5 runs): llvm-nm 0.82-0.91 s,
# now once instead of once per variant; the roots 0.03-0.07 s from the
# .roots files against 0.24-0.41 s for the former scan of all 32 MB of .ll
# per variant.
link_image() {
  local elf=$1 obj=$2 cap
  shift 2
  local -a more=() roots=()
  local LTO_CACHE
  LTO_CACHE=$(lto_cache_dir)
  cap=$(ksyms_capacity "$obj")
  mapfile -t roots < <(sort -u "$obj"/*.roots | sed 's/^/--undefined=/')
  more=("${roots[@]}" "$@")
  concurrently \
    'link_variant "$elf.x86-64-v3" "$obj" "$cap" x86-64-v3 "$V3_BASE" --defsym=r0_variant_v3_entry=0 "${more[@]}"' \
    'link_variant "$elf.x86-64" "$obj" "$cap" x86-64 0x200000 --defsym=r0_variant_v3_entry=$((V3_BASE + 0x1000)) "${more[@]}" && "$TC/llvm-objdump" -d --no-show-raw-insn "$elf.x86-64" > "$elf.lst"'
  python3 build/fatelf.py "$elf.x86-64" "$elf.x86-64-v3" -o "$elf"
  echo "image: $elf ($(stat -c %s "$elf") bytes; x86-64 + x86-64-v3 at $V3_BASE)"
}

# lto_cache_dir: the ThinLTO backend cache of this toolchain,
# $OUT/cache/thinlto/<digest of ld.lld>, shared by every worktree that
# shares build/out/cache.  LLVM's cache key names the LLVM revision but
# not the ring0 patches applied on top of it (build/llvm-patches change
# code generation: frame budget, coldcc), so the directory is per linker
# binary; directories of other toolchains unused for a week are removed.
# r0-lower's own eviction of build/out/cache leaves the subdirectory alone.
# 0.3 s (b2sum of the 110 MB linker), once per image.
lto_cache_dir() {
  local root=$OUT/cache/thinlto id
  id=$(b2sum "$(readlink -f "$TC/ld.lld")" | cut -c1-16)
  mkdir -p "$root/$id"
  touch "$root/$id"
  find "$root" -mindepth 1 -maxdepth 1 -type d ! -name "$id" -mtime +7 \
    -exec rm -rf {} +
  echo "$root/$id"
}

# ksyms_obj BASE: BASE.mlir (an r0-gen ksyms reservation) -> BASE.o
ksyms_obj() {
  "$TC/mlir-translate" --mlir-to-llvmir "$1.mlir" -o "$1.ll"
  "$TC/llc" -O2 -mtriple=x86_64-unknown-none -relocation-model=static \
    -code-model=kernel -filetype=obj "$1.ll" -o "$1.o"
}

# The verify helpers' venv; recreated whenever tools/requirements.txt is
# newer than its stamp.  tools/verify.sh only uses it, it never installs.
build_venv() {
  local venv=$OUT/venv
  if [[ ! -x $venv/bin/python || tools/requirements.txt -nt $venv/.stamp ]]; then
    rm -rf "$venv"
    python3 -m venv "$venv"
    "$venv/bin/pip" install -q -r tools/requirements.txt
    touch "$venv/.stamp"
  fi
  echo "venv: $venv ($("$venv/bin/python" -c 'import aioquic, cryptography; print("aioquic", aioquic.__version__, "cryptography", cryptography.__version__)'))"
}

check_compiler() {
  build_compiler
  [[ -n ${R0_COMPILER_DIR:-} ]] && return 0 # checked where it was built
  ninja -C "$OUT/compiler" -j"$JOBS" check-ring0
}

# with_check CMD...: CMD (a guest build) and the compiler's lit tests run
# concurrently once the compiler is built; the target fails when either
# failed, after both ended.
with_check() {
  build_compiler
  local -a cmd=("$@") # concurrently's own "$@" would shadow it
  if [[ -n ${R0_COMPILER_DIR:-} ]]; then
    "${cmd[@]}"
  else
    concurrently 'ninja -C "$OUT/compiler" -j"$JOBS" check-ring0 > "$OUT/check.log" 2>&1 || { cat "$OUT/check.log" >&2; false; }' '"${cmd[@]}"'
  fi
}

# build_images SET...: the images of SET (image: build/out/os.elf, test:
# build/out/test/os.elf, all: both) from one generation and one lowering of
# their modules' union; then, concurrently, the ABI check of each image's
# modules (one r0-gen run over all images), the lint of all of them and the
# link of each image (LINK_JOBS
# splits the ThinLTO backend threads between the concurrent variant links).
# The images are linked as <ELF>.new*; publish_images renames them once
# every check (and the compiler's lit tests, with_check) passed, so a
# failed build never leaves an unchecked image in place.
build_images() {
  local -a sets=("$@") specs=() checks=()
  local set
  [[ " ${sets[*]} " == *" all "* ]] && sets=(image test)
  generate "${sets[@]}"
  for set in "${sets[@]}"; do
    case $set in
      image) specs+=("image=$OUT/obj"); checks+=('link_image "$OUT/os.elf.new" "$OUT/obj"') ;;
      test) specs+=("test=$OUT/test/obj"); checks+=('link_image "$OUT/test/os.elf.new" "$OUT/test/obj"') ;;
    esac
  done
  lower_sets "$OUT/lower" "${specs[@]}"
  LINK_JOBS=$(( JOBS / (2 * ${#sets[@]}) > 0 ? JOBS / (2 * ${#sets[@]}) : 1 )) \
    concurrently 'lint_guest "$OUT/lower"' 'abi_check "${specs[@]}"' "${checks[@]}"
}

# pgo_build: profile-guided optimisation and BOLT, without perf or LBR.
#  1. The test image instrumented at IR level (LOWER_PGO: pgo-instr-gen in the
#     ThinLTO pre-link pipeline, uncompressed names, no value profiling)
#     runs the verify cases PGO_CASES (default: base, net, storage, splash,
#     audio: the scheduler and test suite, the network stack, block I/O and
#     the object store, rendering, media) concurrently through
#     tools/verify.sh (PGO_VERIFY_JOBS caps its VMs; base is sharded), with
#     R0_PRF_DIR set: at exit each boot's runner calls r0_prof_dump, which
#     names the counter section and halts.
#  2. tools/pgo_profile.py sums the dumps per CPU-variant copy and rebuilds
#     the text profile with the instrumented image's __llvm_prf_data /
#     __llvm_prf_names sections; llvm-profdata merges it into
#     build/out/pgo/guest.profdata.
#  3. Test and production images are rebuilt with the profile
#     (pgo-instr-use; PGO_LINK adds the profile-driven machine function
#     splitting and outlining) and linked with --emit-relocs for BOLT: one
#     lowering of both images' modules, the two images linked at once.
pgo_build() {
  local pgo=$OUT/pgo
  rm -rf "$pgo" && mkdir -p "$pgo"
  # 1: instrumented test image.  __llvm_profile_runtime is the hook the
  # instrumentation references; r0_prof_dump replaces the runtime.
  LOWER_PGO="--pgo-gen=guest.profraw -disable-vp -enable-name-compression=false" \
    lower_sets "$pgo/gen/lower" "test=$pgo/gen/obj"
  { grep -m2 -E '^target (datalayout|triple)' "$pgo/gen/obj/guest_core_kernel.ll"
    echo '@__llvm_profile_runtime = global i32 0'; } > "$pgo/gen/obj/zz_profile_runtime.ll"
  "$TC/opt" --thinlto-bc "$pgo/gen/obj/zz_profile_runtime.ll" -o "$pgo/gen/obj/zz_profile_runtime.bc"
  LINK_JOBS=$(( JOBS / 2 > 0 ? JOBS / 2 : 1 )) PGO_LINK= \
    concurrently 'lint_guest "$pgo/gen/lower"' 'abi_check "test=$pgo/gen/obj"' \
      'link_image "$pgo/gen/os.elf" "$pgo/gen/obj"'
  local c
  local -a cases
  read -ra cases <<< "${PGO_CASES:-base net storage splash audio}"
  (( ${#cases[@]} )) || { echo 'pgo: no training cases' >&2; return 1; }
  IMAGE=$pgo/gen/os.elf VERIFY_OUT=$pgo/gen/verify R0_PRF_DIR=$pgo/gen/prf \
    tools/verify.sh ${PGO_VERIFY_JOBS:+--jobs "$PGO_VERIFY_JOBS"} "${cases[@]}" \
    > "$pgo/gen/verify.log" 2>&1 || { cat "$pgo/gen/verify.log" >&2; return 1; }
  for c in "${cases[@]}"; do
    compgen -G "$pgo/gen/prf/$c*.cnts" > /dev/null || {
      cat "$pgo/gen/verify.log" >&2
      echo "pgo: case $c left no PGO counter dump (build/out/pgo/gen/verify/$c.log)" >&2
      return 1
    }
  done
  # 2: the profile of whichever copy ran (its counter section address).
  python3 tools/pgo_profile.py text "$pgo/gen/prf/"*.cnts \
    --elf "$pgo/gen/os.elf.x86-64" "$pgo/gen/os.elf.x86-64-v3" -o "$pgo/guest.proftext"
  "$TC/llvm-profdata" merge -num-threads="$JOBS" -o "$pgo/guest.profdata" "$pgo/guest.proftext"
  "$TC/llvm-profdata" show --detailed-summary "$pgo/guest.profdata" > "$pgo/profile.summary"
  # 3: profile use: both images' modules lowered once, the images (and
  # their checks) linked concurrently.
  LOWER_PGO="--pgo-use=$pgo/guest.profdata -disable-vp" \
    lower_sets "$pgo/use/lower" "test=$pgo/use/test/obj" "image=$pgo/use/obj"
  LINK_JOBS=$(( JOBS / 4 > 0 ? JOBS / 4 : 1 )) \
  PGO_LINK="-mllvm -x86-use-coldcc -mllvm -split-machine-functions -mllvm -enable-machine-outliner=conservative-pgo --emit-relocs" \
    concurrently 'lint_guest "$pgo/use/lower"' \
      'abi_check "test=$pgo/use/test/obj" "image=$pgo/use/obj"' \
      'link_image "$pgo/use/test/os.elf" "$pgo/use/test/obj"' \
      'link_image "$pgo/use/os.elf" "$pgo/use/obj"'
  mkdir -p "$pgo/test" "$pgo/samples" "$pgo/test/samples"
  IMAGE=$pgo/use/test/os.elf PROD_IMAGE=$pgo/use/os.elf R0_BOLT_DIR=$pgo/test/samples \
    VERIFY_OUT=$pgo/use/test/verify tools/verify.sh --jobs 1 "${cases[@]}"
  IMAGE=$pgo/use/test/os.elf PROD_IMAGE=$pgo/use/os.elf R0_BOLT_DIR=$pgo/samples \
    VERIFY_OUT=$pgo/use/verify tools/verify.sh --jobs 1 monitor
  concurrently 'bolt_fat "$pgo/use/test/os.elf" "$pgo/test/samples" "$pgo/test/os.elf"' \
    'bolt_fat "$pgo/use/os.elf" "$pgo/samples" "$pgo/os.elf"'
  IMAGE=$pgo/test/os.elf PROD_IMAGE=$pgo/os.elf VERIFY_OUT=$pgo/verify \
    tools/verify.sh --jobs 1 monitor
}

# ksyms_rewrite ELF: BOLT moved ELF's functions, so its kernel symbol table
# (.ksyms, r0-gen ksyms) is regenerated from the rewritten symbols and
# written over the old one, within the section's reservation.
ksyms_rewrite() {
  local elf=$1
  "$TC/llvm-objcopy" --dump-section .ksyms="$elf.ksyms.old" "$elf" /dev/null
  "$CB/r0-gen" ksyms "$elf" --capacity "$(stat -c %s "$elf.ksyms.old")" -o "$elf.ksyms.new"
  "$TC/llvm-objcopy" --update-section .ksyms="$elf.ksyms.new" "$elf"
  rm -f "$elf.ksyms.new" "$elf.ksyms.old"
}

# priv_insns ELF: how many cli, sti and hlt instructions ELF's code holds.
priv_insns() {
  "$TC/llvm-objdump" -d --no-show-raw-insn "$1" \
    | awk -F'\t' '$2 ~ /^(cli|sti|hlt)$/ {n[$2]++} END {printf "cli %d sti %d hlt %d\n", n["cli"], n["sti"], n["hlt"]}'
}

# bolt_fat IN SAMPLES OUT: BOLT every variant of the fat image IN that has
# samples (a copy no sample hit is kept as linked) and merge them into OUT.
# Execution continues after HLT here (the idle loop's sti;hlt;cli and
# haltpoll), so BOLT must not treat HLT as a terminator: its default
# (-terminal-x86-hlt, turned off by itself only for a Linux vmlinux) drops
# what follows a HLT as unreachable, which removed the idle loop's cli and
# let it take run-queue locks with interrupts enabled (a timer tick on the
# same CPU then spun on its own lock).  The rewrite must keep every cli,
# sti and hlt; a different count fails the build.
bolt_fat() {
  local in=$1 samples=$2 out=$3
  concurrently 'bolt_variant "$in" "$samples" "$out" x86-64' \
    'bolt_variant "$in" "$samples" "$out" x86-64-v3'
  [[ -s $out.x86-64.fdata || -s $out.x86-64-v3.fdata ]] || {
    echo "bolt: no samples in either text segment of $in" >&2
    return 1
  }
  python3 build/fatelf.py "$out.x86-64" "$out.x86-64-v3" -o "$out"
  echo "bolt: $out"
}

# bolt_variant IN SAMPLES OUT V: one variant of bolt_fat (the variants are
# rewritten concurrently; llvm-bolt is itself multithreaded).
bolt_variant() {
  local in=$1 samples=$2 out=$3 v=$4
  local fdata=$out.$v.fdata
  python3 tools/bolt_sample.py fdata "$in.$v" "$samples"/*.ips -o "$fdata"
  if [[ ! -s $fdata ]]; then
    cp "$in.$v" "$out.$v"
    return 0
  fi
  "$TC/llvm-bolt" "$in.$v" -o "$out.$v" -p "$fdata" --pa -ba \
    -reorder-blocks=ext-tsp -reorder-functions=cdsort \
    -use-old-text -align-text=4096 -align-functions=1 -dyno-stats \
    -terminal-x86-hlt=false \
    > "$out.$v.bolt.log" 2>&1 || { cat "$out.$v.bolt.log" >&2; return 1; }
  local before after
  before=$(priv_insns "$in.$v")
  after=$(priv_insns "$out.$v")
  if [[ $before != "$after" ]]; then
    echo "bolt: $out.$v: privileged instructions changed ($before -> $after)" >&2
    return 1
  fi
  # The rewritten code must fit in the old .text: BOLT would otherwise put
  # it in a new segment past the image the kernel reserves ([__image_start,
  # __bss_end)).  Functions are packed unaligned (-align-functions=1) for
  # that; at the default 64-byte alignment the code outgrows the linked
  # text.
  if grep -q -- '--use-old-text failed' "$out.$v.bolt.log"; then
    grep -- '--use-old-text failed' "$out.$v.bolt.log" >&2
    return 1
  fi
  ksyms_rewrite "$out.$v"
}

# publish_images SET...: the images build_images linked, under their names.
publish_images() {
  local set elf f
  for set in "$@"; do
    case $set in
      all) publish_images image test; continue ;;
      image) elf=$OUT/os.elf ;;
      test) elf=$OUT/test/os.elf ;;
    esac
    for f in "$elf.new"*; do
      mv -f "$f" "$elf${f#"$elf.new"}"
    done
    echo "image: $elf"
  done
}

cmd=${1:-image}
case $cmd in
  toolchain) exec build/toolchain.sh ;;
  compiler) build_compiler ;;
  check)
    need_toolchain
    [[ -z ${R0_COMPILER_DIR:-} ]] ||
      { echo "error: build.sh check runs in the checkout that builds the compiler (unset R0_COMPILER_DIR)" >&2; exit 2; }
    check_compiler ;;
  image|test|all) need_toolchain; with_check build_images "$cmd"; publish_images "$cmd" ;;
  pgo) need_toolchain; with_check eval 'generate test; pgo_build' ;;
  venv) build_venv ;;
  *) echo "usage: build.sh [toolchain|compiler|check|image|test|all|pgo|venv]" >&2; exit 2 ;;
esac
