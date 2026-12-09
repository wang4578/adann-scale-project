set -euo pipefail

work_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
repo_root="$(cd -- "$work_dir/../.." && pwd)"
python_bin="${PYTHON:-python}"
output="${1:-$repo_root/runs/scale-sweep-$(date -u +%Y%m%d-%H%M%S)}"

"$python_bin" -u "$work_dir/prepare_scale_server.py"
exec "$python_bin" -u "$repo_root/adann/evaluate_learned_scale.py" \
    --data "$work_dir/scale-data" \
    --checkpoint "$work_dir/AdaptiveNN_ckpt.pth" \
    --labels "$work_dir/validation_synset_labels.txt" \
    --prior "$work_dir/prior-pilot.txt" \
    --out "$output" --sweep --fine-sweep
