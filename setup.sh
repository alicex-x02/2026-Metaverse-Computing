#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source scripts/find_conda.sh

if [[ $(uname -s) != Linux ]]; then
    printf 'Run this script in WSL Ubuntu.\n' >&2
    exit 1
fi

if ! conda_exe=$(find_conda); then
    prefix="$HOME/miniforge3"
    if [[ -e "$prefix" || -L "$prefix" ]]; then
        printf 'An incomplete or inaccessible Miniforge installation exists at %s.\n' "$prefix" >&2
        exit 1
    fi

    version=26.9.4-2
    installer="Miniforge3-$version-Linux-$(uname -m).sh"
    release="https://github.com/conda-forge/miniforge/releases/download/$version"
    temp_dir=$(mktemp -d)
    trap 'rm -f -- "$temp_dir/$installer" "$temp_dir/$installer.sha256"; rmdir -- "$temp_dir"' EXIT
    (
        cd -- "$temp_dir"
        curl -fsSL --retry 3 -o "$installer.sha256" "$release/$installer.sha256"
        curl -fsSL --retry 3 -o "$installer" "$release/$installer"
        sha256sum --check "$installer.sha256"
        bash "$installer" -b -p "$prefix"
    )
    conda_exe="$prefix/bin/conda"
fi

"$conda_exe" --version
"$conda_exe" env update --name reality2craft --file environment.yml
