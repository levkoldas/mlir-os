#!/usr/bin/env bash
# Builds the ring0 toolchain (MLIR, LLVM, lld and BOLT 23.1.5 plus the patches
# in build/llvm-patches) into $TOOLCHAIN_DIR/mlir (invoked by
# `build.sh toolchain`).
#
#   TOOLCHAIN_DIR  install root (default: toolchain/, usually a symlink to a
#                  toolchain shared by several checkouts; a new patch set is
#                  built into a fresh directory and the symlink switched)
#   LLVM_REPO      clone source (default: upstream GitHub; a local clone of
#                  the same tag avoids the network)
#
# The patches (build/llvm-patches/*.patch, applied in name order) are part of
# the toolchain's identity: a source tree that has some of them but not
# others stops the build (git apply fails) rather than half-patching it.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
TAG=llvmorg-23.1.5
TOOLCHAIN_DIR=${TOOLCHAIN_DIR:-$ROOT/toolchain}
LLVM_REPO=${LLVM_REPO:-https://github.com/llvm/llvm-project}
SRC=$TOOLCHAIN_DIR/src
PREFIX=$TOOLCHAIN_DIR/mlir
mkdir -p "$TOOLCHAIN_DIR"
if [[ ! -d $SRC/.git ]]; then
  git clone --depth 1 --branch "$TAG" "$LLVM_REPO" "$SRC"
fi
for p in "$ROOT"/build/llvm-patches/*.patch; do
  if git -C "$SRC" apply --reverse --check "$p" 2>/dev/null; then
    echo "toolchain: $(basename "$p") already applied"
  else
    git -C "$SRC" apply --index "$p"
    echo "toolchain: applied $(basename "$p")"
  fi
done
cmake -S "$SRC/llvm" -B "$TOOLCHAIN_DIR/build" -G Ninja \
  -DLLVM_ENABLE_PROJECTS="mlir;lld;bolt" \
  -DLLVM_TARGETS_TO_BUILD=X86 \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_INSTALL_UTILS=ON \
  -DLLVM_ENABLE_LLD=ON \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DCMAKE_INSTALL_PREFIX="$PREFIX"
ninja -C "$TOOLCHAIN_DIR/build" -j"$(( $(nproc) * 3 / 4 ))" install
echo "toolchain: $PREFIX"
