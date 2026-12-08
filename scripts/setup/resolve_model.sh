# source scripts/setup/resolve_model.sh <hf repo id>
# Finds a complete snapshot of the model in the /data hub caches and exports MODEL_PATH, a local directory named
# after the repo (e.g. .../models/Qwen2.5-VL-7B-Instruct) that symlinks to the snapshot.
# A local path matters: transformers 4.57.3 calls the Hub API while loading a tokenizer by repo id,
# which fails with HF_HUB_OFFLINE=1 on compute nodes. The directory name keeps the "2.5-vl" model
# detection and the results/<model name>/ layout of vkv/qwen_inference_ovu.py.
_repo_dir="models--${1//\//--}"
_snapshot=
for _hub in "${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}" \
            "${HF_HOME:-$HOME/.cache/huggingface}/hub"; do
    [[ -f "$_hub/$_repo_dir/refs/main" ]] || continue
    _candidate="$_hub/$_repo_dir/snapshots/$(< "$_hub/$_repo_dir/refs/main")"
    if [[ -f "$_candidate/model.safetensors.index.json" ]] \
        && ! compgen -G "$_hub/$_repo_dir/blobs/*.incomplete" > /dev/null; then
        _snapshot=$_candidate
        break
    fi
done
if [[ -z "$_snapshot" ]]; then
    echo "Model $1 is not in HF_HUB_CACHE. Download it first (scripts/setup/download_models.sh)." >&2
    unset _repo_dir _snapshot _hub _candidate
    return 1 2>/dev/null || exit 1
fi
_links="${INFINIPOT_DATA:-./datasets}/models"
mkdir -p "$_links"
# Only relink when stale: array tasks source this concurrently while other workers read the link.
[[ "$(readlink "$_links/${1##*/}")" == "$_snapshot" ]] || ln -sfn "$_snapshot" "$_links/${1##*/}"
export MODEL_PATH="$_links/${1##*/}"
unset _repo_dir _snapshot _hub _candidate _links
