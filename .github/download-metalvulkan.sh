#!/bin/bash
set -euo pipefail

version=12.0
archive="moltenvk-v$version-universal.tar.zst"
curl -fsSLO --retry 3 "https://github.com/metalsharp/MetalVulkan/releases/download/v$version/$archive"
echo "ff8e2de969df0afc5cc46c3052931f755db336e3eac549e1ba312aa6f69830c7  $archive" | shasum -a 256 -c -
mkdir -p metalvulkan
zstd -dc "$archive" | tar -xf - -C metalvulkan --strip-components 1 \
    "moltenvk-v$version-universal/libMoltenVK.dylib" "moltenvk-v$version-universal/LICENSE.MoltenVK"
lipo metalvulkan/libMoltenVK.dylib -verify_arch x86_64 arm64
