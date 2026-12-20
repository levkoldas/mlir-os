#!/usr/bin/env bash
# Interactive boot of the production image on the serial console.
# Extra arguments are passed to QEMU (devices, drives, netdevs).
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/lib.sh
IMAGE="${IMAGE:-build/out/os.elf}"
[[ -f $IMAGE ]] || { echo "error: $IMAGE missing; run build/build.sh image" >&2; exit 1; }
# HOST_MEM / HOST_NODE apply (tools/lib.sh); PIN_CPUS needs boot's pinning.
host_check
mapfile -t args < <(qemu_base "$IMAGE" "$@")
exec "$QEMU" "${args[@]}" -device virtio-rng-pci "$@"
