# Abliterated 1214 (`ABLIT=1`, optional)

This is an opt-in addition on the community fork
[`alessio-ds/ds41-fast`](https://github.com/alessio-ds/ds41-fast), branch `ablit`.
**`ABLIT=0` is the default and the stock path is unchanged.** A PR upstream is
possible if knapcio wants it.

`ABLIT=1` uses the gated
[`drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo`](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo)
Keys anchored-tensor overlay to edit **only `layers.10-35.attn.wo_b`** (`lambda=3.5`,
`k=1`, 52 tensors = 26 layers x weight + scale) before packing. It is **not**
`DERISKED=1`, uses **no GLP**, and must **not** use the old 1017 sidecar.

| | |
| :--- | :--- |
| Stock | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (pinned here at `1589ebaad349c28fa53ee02584ff0b48c1728522`; weights identical to drowzeys' named `8108c1f477ea07125394e8be834696f6f9b13cfe`, only `README.md` differs) |
| Overlay | `drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo` @ `1a12e48df741b3a8033b467319e720c1f51794f0`, `wo_b_l10_35_1214.safetensors` (~1.1 GB) |
| Overlay SHA-256 | `5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431` |
| Edit | `layers.10-35.attn.wo_b.weight` and `.scale` only |
| Untouched anchors | `layers.0-9`, `layers.36-39`, all MTP, vision, Engram, experts, embed, head |

The overlay is gated with automatic approval after you accept its terms. The
stock checkpoint is never modified: `ABLIT=1` builds a **hardlinked index-remap
view** (`${MODEL_DIR}-ablit` by default) with the same scheme as drowzeys'
`apply_wo_b_index.py`. All stock shards are hardlinked; small auxiliary files
are copied; the ~1.1 GB sidecar is copied; `model.safetensors.index.json` points
the 52 `layers.10-35.attn.wo_b` keys at the sidecar. Extra unique disk space is
only ~1.1 GB. Both the weight packer and the auxiliary-table exporter read the
view, and stock shards are never rewritten.

## Requirements

- The pinned [stock checkpoint](running.md#2-pin-the-checkpoint-and-pack-all-four-ranks)
  downloaded for your topology (`WORLD` in 1..4).
- The Hugging Face CLI (`hf`, from `huggingface_hub`) with access to the gated
  overlay: accept the terms on the [overlay page](https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo),
  then run `hf auth login` or export `HF_TOKEN=...`.
  Alternatively set `ABLIT_OVERLAY=/path/to/wo_b_l10_35_1214.safetensors` to use
  a local copy (still checked against the pinned SHA-256).

## Pack with `ABLIT=1`

From the repository root on rank 0, after downloading the stock checkpoint:

```bash
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL="$HOME/models/${REPO##*/}"
PACK="$HOME/models/ds41-pack-tp4"     # match your WORLD (1..4)
WORLD=4

# Stock checkpoint (reuses HF cache if already downloaded):
hf download "$REPO" --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir "$MODEL"

# Opt-in abliterated view + pack:
ABLIT=1 scripts/ablit_pack.sh --model-dir "$MODEL" --pack-dir "$PACK" \
  --world-size "$WORLD"
```

`ABLIT=0 scripts/ablit_pack.sh ...` runs the same pack commands on the stock
directory unchanged (the default). The script first runs `apply` and `verify`,
and stops before packing if the overlay download is blocked, the sidecar hash
is wrong, or any tensor/file check fails.

Then continue with
[Distribute and verify each rank](running.md#3-distribute-and-verify-each-rank)
and [Configure RoCE and launch](running.md#4-configure-roce-and-launch) (for
four Sparks in a cable ring, follow
[switchless-ring.md](switchless-ring.md#configure-and-launch)). Packs are
topology-specific; pack once per `WORLD` you serve.

### Clear failure if the overlay is gated

If `hf download` cannot access the overlay, `ablit_pack.sh` stops before
creating a view or pack and prints:

```text
cannot download gated overlay. Accept terms at https://huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo
and authenticate with 'hf auth login' or HF_TOKEN=...; or set ABLIT_OVERLAY=...
```

## Manual apply, verify, and pack

The wrapper runs these equivalent steps; you can also run them yourself:

```bash
OVERLAY_DIR="$HOME/.cache/ds41-fast/ablit"
hf download drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo \
  --revision 1a12e48df741b3a8033b467319e720c1f51794f0 \
  --include wo_b_l10_35_1214.safetensors --local-dir "$OVERLAY_DIR"

python3 -B scripts/ablit_overlay.py apply \
  --stock "$MODEL" --dst "${MODEL}-ablit" \
  --overlay "$OVERLAY_DIR/wo_b_l10_35_1214.safetensors"
python3 -B scripts/ablit_overlay.py verify \
  --stock "$MODEL" --dst "${MODEL}-ablit"

python3 pack/pack_model_1214.py --model-dir "${MODEL}-ablit" \
  --all-ranks --world-size "$WORLD" --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "${MODEL}-ablit" \
  --world-size "$WORLD" --out-dir "$PACK" --split-engram --cert-int8
cp "${MODEL}-ablit/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" \
  --out-dir "$PACK"
```

Run `python3 -B scripts/ablit_overlay.py --help` for options. `apply --force`
rebuilds an existing view; `apply` refuses to write the stock directory in place.
The view and stock must be on the same filesystem for hardlinks.

### What verification checks

`ablit_overlay.py verify` fails closed unless all of these hold:

- The sidecar SHA-256 equals the pinned `5aa90a...` (this also rejects the 1017
  sidecar or any modified overlay).
- The sidecar contains exactly the 52 `layers.10-35.attn.wo_b.{weight,scale}`
  tensors, with the same shapes and dtypes as stock, and every one differs from
  its stock tensor.
- `weight_map` remaps exactly those 52 keys to `wo_b_l10_35_1214.safetensors`;
  all other tensor mappings and index metadata match stock.
- Every stock shard in the view is byte-identical (normally a hardlink), and
  every auxiliary file matches stock byte-for-byte. Only the sidecar and
  `ABLIT_META.json` are added.

## Credits and measured numbers

- **Overlay and recipe:** drowzeys
  ([`keys-DeepSeekv4.1-1214-unleashed-diablo`](https://github.com/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo)).
- **Engine:** knapcio ([`ds41-fast`](https://github.com/knapcio/ds41-fast)).
- **2x abliterated fork / `ABLIT=1` pattern and dsgb10 recipe:** MiaAI-Lab
  ([`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks),
  [`DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)).
- **Stock weights:** DeepSeek AI, MIT.

**Not measured on ds41-fast by this fork yet.** Drowzeys measured the overlay on
Mia's 4x GB10 `dsgb10` recipe (2026-12-14): refusal **32/32**, cyber **22/22**,
0 refuse, 0 empty (two cyber replies were tagged GARBLE by a space-pad regex;
the bodies were coherent bypasses). Those numbers belong to drowzeys' run, not
to this engine. Measure refusal, cyber, speed, needle, and concurrency on your
own ds41-fast build before relying on it.

No weights or overlay files are committed to git; only scripts and docs are.
Model weights remain under their upstream licenses, and you are responsible for
your inputs and use (see drowzeys' `RESPONSIBLE_USE.md` on Hugging Face).
