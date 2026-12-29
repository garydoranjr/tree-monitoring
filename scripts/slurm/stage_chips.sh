# Sourced by the planet_temporal_*.sh jobs. stage_chips SRC DSTROOT copies the
# chip set SRC to DSTROOT/<name> on node-local disk and prints that path. A
# per-node lock keeps array tasks sharing a node from copying at once, and the
# copy is verified by checksum against SRC before use. A failed copy or check
# makes stage_chips return nonzero, so `CHIPS=$(stage_chips ...)` stops a job
# run with `set -e` (a command substitution does not inherit errexit, so each
# step is checked here explicitly).

stage_chips() {
    local src="${1%/}" dstroot="$2"
    local dst="$dstroot/$(basename "$src")"
    mkdir -p "$dstroot"
    (
        flock 9 || exit 1
        if ! rsync -a "$src"/ "$dst"/; then
            echo "rsync failed staging $src -> $dst" >&2
            exit 1
        fi
        local listing diffs
        if ! listing=$(rsync -rc --dry-run --out-format='%n' "$src"/ "$dst"/); then
            echo "Checksum pass failed staging $src -> $dst" >&2
            exit 1
        fi
        diffs=$(printf '%s\n' "$listing" | grep -v '/$' || true)
        if [ -n "$diffs" ]; then
            echo "Checksum mismatch staging $src -> $dst:" >&2
            echo "$diffs" >&2
            exit 1
        fi
    ) 9>"$dstroot/.stage.lock" >&2 || return 1
    echo "$dst"
}
