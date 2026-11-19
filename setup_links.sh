#!/usr/bin/env bash
# Link the EvoGauss project to an existing GaussianFormer data / checkpoint
# checkout.  The dataset and the perception checkpoint are not copied: only
# symlinks are created, so the original files stay where they are.
#
# Usage:
#   ./setup_links.sh [/path/to/GaussianFormer]
#
# Default source: ../GaussianFormer (the sibling checkout this subset was
# extracted from).
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="${1:-$PROJECT/../GaussianFormer}"
SOURCE="$(cd "$SOURCE" && pwd)"

if [[ ! -d "$SOURCE" ]]; then
  echo "GaussianFormer checkout not found: $SOURCE" >&2
  echo "Usage: $0 /path/to/GaussianFormer" >&2
  exit 1
fi

if [[ -L "$PROJECT/data" ]]; then
  # Left over from an older layout: replace the whole-directory link.
  rm "$PROJECT/data"
fi
mkdir -p "$PROJECT/data"

link() {
  local target="$1"
  local link_path="$2"
  if [[ ! -e "$target" ]]; then
    echo "skip (missing source): $target" >&2
    return 0
  fi
  if [[ -e "$link_path" && ! -L "$link_path" ]]; then
    echo "skip (exists):          $link_path"
    return 0
  fi
  ln -sfnT "$target" "$link_path"
  echo "linked                  $link_path -> $target"
}

# nuScenes sensor data, Occ3D labels and the optional GT-sampling bank.
link "$SOURCE/data/nuscenes"      "$PROJECT/data/nuscenes"
link "$SOURCE/data/nuscenes_cam"  "$PROJECT/data/nuscenes_cam"
link "$SOURCE/data/occ3d"         "$PROJECT/data/occ3d"
link "$SOURCE/data/gt_bank"       "$PROJECT/data/gt_bank"

# Future-occupancy / planning inputs used by the world dataset.
link "$SOURCE/admlp"    "$PROJECT/data/admlp"
link "$SOURCE/occworld" "$PROJECT/data/occworld"

# Perception warm-start checkpoint (the img4f epoch-17 weights).
link "$SOURCE/ckpts" "$PROJECT/ckpts"

cat <<EOF

Done.  Run:

  ./build_extensions.sh
  python train.py --py-config configs/EvoGauss.py --work-dir out/EvoGauss

If ./data/gt_bank was missing, build it once with:

  python tools/build_occ_gt_bank.py \\
      --imageset data/nuscenes_cam/nuscenes_infos_train_sweeps_occ.pkl \\
      --out data/gt_bank/nuscenes_occ_train
EOF
