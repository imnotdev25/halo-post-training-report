#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
run_root="$(cd "$script_dir/.." && pwd)"
project_dir="$(cd "$script_dir/../../.." && pwd)"
run_dir="$(mktemp -d "$run_root/archive/batch.XXXXXXXX")"
mkdir "$run_dir/inputs"

for catalog in REFERENCES ENGINEERING_BLOGS ROADMAP_RESOURCES; do
    cp "$project_dir/data/sysdesign/expansion/$catalog.md" "$run_dir/inputs/"
done
cp "$run_root/SOURCE_ROLES.md" "$run_dir/inputs/"
cat "$run_root/BRIEF.md" "$run_root/EVIDENCE.md" "$run_root/SOURCE_ROLES.md" > "$run_dir/prompt.md"
printf 'Vibe run directory: %s\n' "$run_dir"

if vibe --workdir "$run_dir/inputs" --prompt-file "$run_dir/prompt.md" \
    --output text --max-turns 8 --max-price 1 --time-limit "${VIBE_DATASET_TIME_LIMIT:-900}" \
    --enabled-tools read_file --output-dir "$run_dir/vibe-export" "$@" > "$run_dir/reply.txt"; then
    :
else
    status=$?
    printf 'Vibe exited with status %s. Reply and session export are under %s.\n' "$status" "$run_dir" >&2
    exit "$status"
fi
python3 "$script_dir/check_batch.py" "$run_dir"