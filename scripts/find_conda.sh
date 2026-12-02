# Source this file to locate a Linux Conda installation.
find_conda() {
    local candidate base
    for candidate in "${CONDA_EXE:-}" "$(type -P conda || true)" \
        "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" \
        "$HOME/anaconda3/bin/conda" "/opt/conda/bin/conda" \
        "/opt/miniforge3/bin/conda" "/opt/miniconda3/bin/conda" \
        "/opt/anaconda3/bin/conda"; do
        if [[ -n "$candidate" && -x "$candidate" && "$candidate" != *.exe ]] &&
            base=$("$candidate" info --base 2>/dev/null) && [[ "$base" == /* && -d "$base" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}
