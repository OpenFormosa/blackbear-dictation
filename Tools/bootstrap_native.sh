#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
pin=00afc1ddefbd31b5440d6423ae7ad34941e13108
mkdir -p .build
if [[ ! -d .build/mlx-swift/.git ]]; then
  git clone --filter=blob:none https://github.com/ml-explore/mlx-swift.git .build/mlx-swift
  git -C .build/mlx-swift checkout --detach "$pin"
  git -C .build/mlx-swift submodule update --init --recursive --depth 1
fi
if [[ "$(git -C .build/mlx-swift rev-parse HEAD)" != "$pin" ]]; then
  printf 'Unexpected MLX Swift checkout; use the pinned revision in this workspace.\n' >&2
  exit 1
fi
ruby Tools/project.rb
printf 'Open BlackBearLocal.xcodeproj in Xcode 27.\n'
