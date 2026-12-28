#!/usr/bin/env bash
# Pack DeepSeek-V4.1-Flash-1214 for ds41-fast, optionally with the drowzeys Keys
# L10-35 attn.wo_b abliteration overlay (ABLIT=1).
#
#   ABLIT=0 (default): pack the stock checkpoint unchanged (upstream behavior).
#   ABLIT=1: download (gated) or use ABLIT_OVERLAY, build a hardlinked index-remap
#            view at --model-dir + "-ablit", verify only layers.10-35 attn.wo_b
#            differ, then pack that view. The stock checkpoint is never modified.
#
# No weights are stored in git. Overlay: drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

ABLIT="${ABLIT:-0}"
ABLIT_REPO="${ABLIT_REPO:-drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo}"
ABLIT_REVISION="${ABLIT_REVISION:-1a12e48df741b3a8033b467319e720c1f51794f0}"
ABLIT_SIDECAR="${ABLIT_SIDECAR:-wo_b_l10_35_1214.safetensors}"
ABLIT_OVERLAY_SHA256="${ABLIT_OVERLAY_SHA256:-5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431}"
ABLIT_OVERLAY="${ABLIT_OVERLAY:-}"

die() { echo "ablit_pack: error: $*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: ABLIT=1 scripts/ablit_pack.sh --model-dir STOCK --pack-dir PACK --world-size N [options]

Packs DeepSeek-V4.1-Flash-1214 for ds41-fast. ABLIT=0 (default) packs STOCK
unchanged. ABLIT=1 builds a hardlinked abliterated view (drowzeys Keys
wo_b L10-35, lambda 3.5) and packs that; STOCK is never modified.

Required:
  --model-dir DIR       Stock checkpoint directory containing config.json,
                        tokenizer.json, model.safetensors.index.json and shards
  --pack-dir DIR        Output pack directory
  --world-size N        Number of Sparks (1..4)

Options:
  --ablit-dir DIR       Abliterated view path (default: STOCK-ablit)
  --force-overlay       Rebuild the view even if it already exists
  --dry-run             Print planned commands; download/modify nothing
  -h, --help            Show this help

Environment:
  ABLIT=0|1             Off (default) or on
  ABLIT_OVERLAY=FILE    Local wo_b_l10_35_1214.safetensors (skips HF download)
  ABLIT_CACHE_DIR=DIR   Overlay download directory (default ~/.cache/ds41-fast/ablit)
  ABLIT_OVERLAY_SHA256  Pinned sidecar SHA-256 override (default: verified drowzeys sidecar)

For ABLIT=1 without ABLIT_OVERLAY, accept the gated terms at
https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo and run
`hf auth login` (or export HF_TOKEN=...).
EOF
}

MODEL_DIR=""
PACK_DIR=""
WORLD=""
ABLIT_DIR=""
DRY_RUN=0
FORCE_OVERLAY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir) [[ $# -ge 2 ]] || die "--model-dir needs a value"; MODEL_DIR="$2"; shift 2 ;;
    --pack-dir) [[ $# -ge 2 ]] || die "--pack-dir needs a value"; PACK_DIR="$2"; shift 2 ;;
    --world-size) [[ $# -ge 2 ]] || die "--world-size needs a value"; WORLD="$2"; shift 2 ;;
    --ablit-dir) [[ $# -ge 2 ]] || die "--ablit-dir needs a value"; ABLIT_DIR="$2"; shift 2 ;;
    --force-overlay) FORCE_OVERLAY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1 (try --help)" ;;
  esac
done

[[ "$ABLIT" == 0 || "$ABLIT" == 1 ]] || die "ABLIT must be 0 or 1 (got $ABLIT)"
[[ -n "$MODEL_DIR" ]] || die "--model-dir is required"
[[ -n "$PACK_DIR" ]] || die "--pack-dir is required"
[[ -n "$WORLD" ]] || die "--world-size is required"
[[ "$WORLD" =~ ^[1-4]$ ]] || die "--world-size must be 1..4 (got $WORLD)"
[[ -d "$MODEL_DIR" ]] || die "model dir not found: $MODEL_DIR (download the stock checkpoint first)"
for f in config.json tokenizer.json model.safetensors.index.json; do
  [[ -s "$MODEL_DIR/$f" ]] || die "model dir $MODEL_DIR is missing $f (download the stock checkpoint first)"
done

PACK_MODEL="$MODEL_DIR"

if [[ "$ABLIT" == 1 ]]; then
  [[ -n "$ABLIT_DIR" ]] || ABLIT_DIR="${MODEL_DIR}-ablit"
  [[ "$(readlink -f "$ABLIT_DIR")" != "$(readlink -f "$MODEL_DIR")" ]] || \
    die "ABLIT=1 refuses to write the stock checkpoint in place: --ablit-dir equals --model-dir"

  if [[ -n "$ABLIT_OVERLAY" ]]; then
    overlay_file="$ABLIT_OVERLAY"
    overlay_src="local:$overlay_file"
    if [[ "$DRY_RUN" -eq 0 ]]; then
      [[ -s "$overlay_file" ]] || die "ABLIT_OVERLAY not found or empty: $overlay_file"
    fi
  else
    overlay_dir="${ABLIT_CACHE_DIR:-$HOME/.cache/ds41-fast/ablit}"
    overlay_file="$overlay_dir/$ABLIT_SIDECAR"
    overlay_src="HF $ABLIT_REPO@${ABLIT_REVISION:0:12} ($ABLIT_SIDECAR)"
    if [[ "$DRY_RUN" -eq 0 ]]; then
      command -v hf >/dev/null 2>&1 || \
        die "ABLIT=1 needs the Hugging Face CLI 'hf' (pip install -U huggingface_hub), or set ABLIT_OVERLAY=/path/to/$ABLIT_SIDECAR"
      mkdir -p "$overlay_dir"
      echo "ABLIT=1: downloading gated overlay $ABLIT_REPO @ ${ABLIT_REVISION:0:12} ($ABLIT_SIDECAR)"
      if ! hf download "$ABLIT_REPO" --revision "$ABLIT_REVISION" --include "$ABLIT_SIDECAR" --local-dir "$overlay_dir"; then
        die "cannot download gated overlay. Accept terms at https://huggingface.co/$ABLIT_REPO and authenticate with 'hf auth login' or HF_TOKEN=...; or set ABLIT_OVERLAY=/path/to/$ABLIT_SIDECAR"
      fi
      [[ -s "$overlay_file" ]] || die "downloaded overlay missing or empty: $overlay_file"
    fi
  fi

  apply_cmd=("$PYTHON" -B "$ROOT/scripts/ablit_overlay.py" apply --stock "$MODEL_DIR" --dst "$ABLIT_DIR" --overlay "$overlay_file" --overlay-sha256 "$ABLIT_OVERLAY_SHA256")
  verify_cmd=("$PYTHON" -B "$ROOT/scripts/ablit_overlay.py" verify --stock "$MODEL_DIR" --dst "$ABLIT_DIR" --overlay-sha256 "$ABLIT_OVERLAY_SHA256")

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "ABLIT=1: dry run (downloads nothing, changes nothing)"
    echo "  overlay: $overlay_src"
    echo "  view: $ABLIT_DIR"
    echo "  ${apply_cmd[*]}"
    echo "  ${verify_cmd[*]}"
  elif [[ -e "$ABLIT_DIR" && "$FORCE_OVERLAY" -eq 0 ]]; then
    echo "ABLIT=1: verifying existing view $ABLIT_DIR (use --force-overlay to rebuild)"
    "${verify_cmd[@]}"
  else
    [[ "$FORCE_OVERLAY" -eq 0 ]] || apply_cmd+=(--force)
    "${apply_cmd[@]}"
    "${verify_cmd[@]}"
  fi
  PACK_MODEL="$ABLIT_DIR"
fi

pack_cmd=("$PYTHON" "$ROOT/pack/pack_model_1214.py" --model-dir "$PACK_MODEL" --all-ranks --world-size "$WORLD" --out-dir "$PACK_DIR")
aux_cmd=("$PYTHON" "$ROOT/pack/export_aux_tables_1214.py" --model-dir "$PACK_MODEL" --world-size "$WORLD" --out-dir "$PACK_DIR" --split-engram --cert-int8)
engram_cmd=("$PYTHON" -B "$ROOT/pack/export_engram_hash_1214.py" --tokenizer "$PACK_DIR/tokenizer.json" --out-dir "$PACK_DIR")

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "ABLIT=$ABLIT: pack plan for $PACK_MODEL -> $PACK_DIR (TP$WORLD)"
  echo "  ${pack_cmd[*]}"
  echo "  ${aux_cmd[*]}"
  echo "  cp $PACK_MODEL/tokenizer.json $PACK_DIR/tokenizer.json"
  echo "  ${engram_cmd[*]}"
  exit 0
fi

mkdir -p "$PACK_DIR"
echo "ABLIT=$ABLIT: packing $PACK_MODEL -> $PACK_DIR (TP$WORLD)"
"${pack_cmd[@]}"
"${aux_cmd[@]}"
cp "$PACK_MODEL/tokenizer.json" "$PACK_DIR/tokenizer.json"
"${engram_cmd[@]}"
echo "ABLIT=$ABLIT: pack complete: $PACK_DIR (model $PACK_MODEL)"
