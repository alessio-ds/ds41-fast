#!/usr/bin/env python3
"""Opt-in drowzeys Keys L10-35 attn.wo_b overlay for DeepSeek-V4.1-Flash-1214.

Builds a hardlinked index-remap view of the stock checkpoint (same scheme as
drowzeys' apply_wo_b_index.py), never writes the stock directory, and verifies
that only layers.10-35.attn.wo_b.{weight,scale} differ. Uses only the Python
standard library (no torch / safetensors package needed).

Pinned overlay (gated, auto-approve after accepting terms):
  drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo @ 1a12e48df741b3a8033b467319e720c1f51794f0
  wo_b_l10_35_1214.safetensors
  sha256 5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

OVERLAY_REPO = "drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo"
OVERLAY_REVISION = "1a12e48df741b3a8033b467319e720c1f51794f0"
SIDECAR_NAME = "wo_b_l10_35_1214.safetensors"
OVERLAY_SHA256 = "5aa90a52eda65946585a73ca5838c781277a3ca2f6b0ea944dd06dda29253431"
LAYERS = range(10, 36)
EXPECTED_KEYS = {
    f"layers.{lid}.attn.wo_b{suffix}"
    for lid in LAYERS
    for suffix in (".weight", ".scale")
}
# Bytes per element for the dtypes safetensors commonly stores (unknown dtypes
# are still checked by shape/dtype equality against the stock shard).
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}


class AblitError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors(path: Path) -> dict:
    if not path.is_file():
        raise AblitError(f"safetensors file not found: {path}")
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise AblitError(f"truncated safetensors header length: {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > min(size - 8, 256 << 20):
            raise AblitError(f"invalid safetensors header length {header_len}: {path}")
        raw_header = f.read(header_len)
        if len(raw_header) != header_len:
            raise AblitError(f"truncated safetensors header: {path}")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AblitError(f"invalid safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise AblitError(f"safetensors header is not an object: {path}")
    tensors: dict[str, dict] = {}
    max_end = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise AblitError(f"bad tensor entry for {name} in {path}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list) or not all(
            isinstance(d, int) and d >= 0 for d in shape
        ):
            raise AblitError(f"bad dtype/shape for {name} in {path}")
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(isinstance(o, int) and o >= 0 for o in offsets)
            and offsets[0] <= offsets[1]
        ):
            raise AblitError(f"bad data_offsets for {name} in {path}")
        count = 1
        for d in shape:
            count *= d
        byte_size = DTYPE_BYTES.get(dtype)
        if byte_size is not None and count * byte_size != offsets[1] - offsets[0]:
            raise AblitError(
                f"tensor byte size mismatch for {name} in {path}: "
                f"shape {shape} {dtype} vs offsets {offsets}"
            )
        tensors[name] = {"dtype": dtype, "shape": shape, "data_offsets": offsets}
        max_end = max(max_end, offsets[1])
    data_start = 8 + header_len
    if size != data_start + max_end:
        raise AblitError(
            f"unexpected safetensors file size for {path}: "
            f"expected {data_start + max_end}, got {size}"
        )
    return {"path": path, "data_start": data_start, "tensors": tensors}


def tensor_sha256(info: dict, name: str) -> str:
    entry = info["tensors"][name]
    start, end = entry["data_offsets"]
    h = hashlib.sha256()
    with open(info["path"], "rb") as f:
        f.seek(info["data_start"] + start)
        remaining = end - start
        while remaining > 0:
            chunk = f.read(min(4 << 20, remaining))
            if not chunk:
                raise AblitError(f"unexpected EOF reading {name} from {info['path']}")
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def load_index(path: Path) -> dict:
    try:
        idx = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AblitError(f"cannot read checkpoint index {path}: {exc}") from exc
    if not isinstance(idx, dict) or not isinstance(idx.get("weight_map"), dict):
        raise AblitError(f"invalid checkpoint index (missing weight_map): {path}")
    return idx


def load_stock(stock: Path) -> dict:
    if not stock.is_dir():
        raise AblitError(f"stock checkpoint directory not found: {stock}")
    for name in ("model.safetensors.index.json", "config.json", "tokenizer.json"):
        if not (stock / name).is_file() or (stock / name).stat().st_size == 0:
            raise AblitError(f"stock checkpoint {stock} is missing {name} (download stock first)")
    idx = load_index(stock / "model.safetensors.index.json")
    wm: dict[str, str] = idx["weight_map"]
    missing = sorted(EXPECTED_KEYS - set(wm))
    if missing:
        raise AblitError(
            f"stock checkpoint weight_map is missing {len(missing)} layers.10-35 attn.wo_b keys: {missing[:4]}"
        )
    shards: dict[str, dict] = {}
    for key in sorted(EXPECTED_KEYS):
        shard = wm[key]
        if shard == SIDECAR_NAME:
            raise AblitError(f"stock checkpoint weight_map already points {key} at {SIDECAR_NAME}; use the original stock checkpoint")
        shard_path = stock / shard
        if not shard_path.is_file():
            raise AblitError(f"stock checkpoint is missing shard {shard} (referenced by {key})")
        if shard not in shards:
            shards[shard] = read_safetensors(shard_path)
        if key not in shards[shard]["tensors"]:
            raise AblitError(f"stock shard {shard} does not contain {key}")
    for p in stock.iterdir():
        if p.is_file() and p.name.startswith("model-") and p.name.endswith(".safetensors"):
            shards.setdefault(p.name, read_safetensors(p))
    return {"path": stock, "index": idx, "weight_map": wm, "shards": shards}


def validate_overlay(overlay: Path, expected_sha: str, stock: dict) -> dict:
    expected = expected_sha.strip().lower()
    actual = sha256_file(overlay)
    if actual != expected:
        raise AblitError(
            f"overlay sha256 mismatch: expected {expected}, got {actual} ({overlay}). "
            "This check rejects the 1017 sidecar and any modified overlay."
        )
    info = read_safetensors(overlay)
    keys = set(info["tensors"])
    missing = sorted(EXPECTED_KEYS - keys)
    extra = sorted(keys - EXPECTED_KEYS)
    if missing:
        raise AblitError(f"overlay missing {len(missing)} required layers.10-35 attn.wo_b tensors: {missing[:4]}")
    if extra:
        raise AblitError(
            f"overlay has {len(extra)} unexpected tensors (only layers.10-35 attn.wo_b allowed): {extra[:4]}"
        )
    for name in sorted(EXPECTED_KEYS):
        shard = stock["weight_map"][name]
        stock_entry = stock["shards"][shard]["tensors"][name]
        ov_entry = info["tensors"][name]
        if tuple(ov_entry["shape"]) != tuple(stock_entry["shape"]) or ov_entry["dtype"] != stock_entry["dtype"]:
            raise AblitError(
                f"shape/dtype mismatch on {name}: stock {stock_entry['shape']} {stock_entry['dtype']} "
                f"overlay {ov_entry['shape']} {ov_entry['dtype']}"
            )
    for name in sorted(EXPECTED_KEYS):
        stock_info = stock["shards"][stock["weight_map"][name]]
        if tensor_sha256(info, name) == tensor_sha256(stock_info, name):
            raise AblitError(f"overlay tensor unchanged (identical to stock): {name}")
    return {"sha256": actual, "info": info, "changed": sorted(EXPECTED_KEYS)}


def file_sha256_or_none(path: Path) -> str | None:
    if not path.is_file():
        return None
    return sha256_file(path)


def verify_view(stock_path: Path, dst_path: Path, expected_sha: str) -> dict:
    stock = load_stock(stock_path)
    dst = dst_path
    if not dst.is_dir():
        raise AblitError(f"view directory not found: {dst}")
    stock_idx = stock["index"]
    dst_idx = load_index(dst / "model.safetensors.index.json")

    for key in set(stock_idx) - {"weight_map"}:
        if dst_idx.get(key) != stock_idx[key]:
            raise AblitError(f"index field {key!r} differs from stock")
    for key in set(dst_idx) - {"weight_map"} - set(stock_idx):
        raise AblitError(f"index has unexpected field {key!r}")
    stock_wm = stock_idx["weight_map"]
    dst_wm = dst_idx["weight_map"]
    if set(dst_wm) != set(stock_wm):
        extra = sorted(set(dst_wm) - set(stock_wm))
        missing = sorted(set(stock_wm) - set(dst_wm))
        raise AblitError(f"weight_map tensor set differs from stock (missing={missing[:4]}, extra={extra[:4]})")
    for key in sorted(stock_wm):
        if key in EXPECTED_KEYS:
            if dst_wm[key] != SIDECAR_NAME:
                raise AblitError(f"weight_map did not remap {key} to {SIDECAR_NAME} (got {dst_wm[key]})")
            if stock_wm[key] == SIDECAR_NAME:
                raise AblitError(f"stock weight_map unexpectedly points {key} at {SIDECAR_NAME}")
        elif dst_wm[key] != stock_wm[key]:
            raise AblitError(
                f"weight_map changed a non-target tensor {key}: stock {stock_wm[key]}, view {dst_wm[key]}"
            )

    sidecar_path = dst / SIDECAR_NAME
    if not sidecar_path.is_file():
        raise AblitError(f"view is missing {SIDECAR_NAME}")
    ov = validate_overlay(sidecar_path, expected_sha, stock)

    # Every stock shard must be present and byte-identical (normally a hardlink).
    hardlinked = 0
    copied = 0
    for p in sorted(stock["path"].iterdir()):
        if not (p.is_file() and p.name.startswith("model-") and p.name.endswith(".safetensors")):
            continue
        q = dst / p.name
        if not q.is_file():
            raise AblitError(f"view is missing stock shard {p.name}")
        if os.path.samefile(p, q):
            hardlinked += 1
        elif sha256_file(p) != sha256_file(q):
            raise AblitError(f"stock shard {p.name} differs byte-for-byte in view")
        else:
            copied += 1

    # Aux files (config, tokenizer, encoding/, inference/, ...) must be identical.
    stock_files: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(stock["path"]):
        dirnames.sort()
        rel_dir = Path(dirpath).relative_to(stock["path"])
        for name in sorted(filenames):
            rel = rel_dir / name
            rel_s = rel.as_posix()
            if rel_s == "model.safetensors.index.json":
                continue
            if rel_s.startswith("model-") and rel_s.endswith(".safetensors"):
                continue
            stock_files.add(rel_s)
            p = stock["path"] / rel
            q = dst / rel
            if not q.is_file():
                raise AblitError(f"view is missing stock file {rel_s}")
            if sha256_file(p) != sha256_file(q):
                raise AblitError(f"stock file {rel_s} differs byte-for-byte in view")

    dst_files: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(dst):
        dirnames.sort()
        rel_dir = Path(dirpath).relative_to(dst)
        for name in sorted(filenames):
            dst_files.add((rel_dir / name).as_posix())
    allowed_extra = {SIDECAR_NAME, "ABLIT_META.json", "model.safetensors.index.json"}
    extra = dst_files - stock_files - allowed_extra - set(stock["shards"])
    if extra:
        raise AblitError(f"view has unexpected extra files: {sorted(extra)[:4]}")
    sidecar_in_stock = SIDECAR_NAME in stock_files or SIDECAR_NAME in stock["shards"]
    if sidecar_in_stock:
        raise AblitError(f"stock directory already contains {SIDECAR_NAME}; use the original stock checkpoint")

    meta_path = dst / "ABLIT_META.json"
    if not meta_path.is_file():
        raise AblitError("view is missing ABLIT_META.json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AblitError(f"invalid ABLIT_META.json: {exc}") from exc
    if meta.get("n_remapped") != len(EXPECTED_KEYS):
        raise AblitError(f"ABLIT_META.json n_remapped is {meta.get('n_remapped')!r}, expected {len(EXPECTED_KEYS)}")
    if str(meta.get("layers")) != "10-35":
        raise AblitError(f"ABLIT_META.json layers is {meta.get('layers')!r}, expected '10-35'")
    if "sidecar_sha256" in meta and meta["sidecar_sha256"].lower() != ov["sha256"]:
        raise AblitError("ABLIT_META.json sidecar_sha256 does not match the view sidecar")

    changed = len(ov["changed"])
    print(
        f"ABLIT verify OK: {changed}/{len(EXPECTED_KEYS)} layers.10-35 attn.wo_b tensors remapped to {SIDECAR_NAME}\n"
        f"all {len(stock_wm) - changed} other tensors unchanged; all {hardlinked + copied} stock shards "
        f"byte-identical ({hardlinked} hardlinked, {copied} copied)\n"
        f"sidecar sha256 {ov['sha256']} matches pinned value\n"
        "only layers.10-35 attn.wo_b differ (52 tensors); stock untouched"
    )
    return {"hardlinked": hardlinked, "copied": copied, "changed": changed}


def apply_view(stock_path: Path, dst_path: Path, overlay: Path, expected_sha: str, force: bool) -> None:
    stock_path = stock_path.resolve()
    dst_path = dst_path.resolve()
    if stock_path == dst_path:
        raise AblitError("refuse to write stock in place: --dst resolves to --stock")
    if stock_path in dst_path.parents:
        raise AblitError("refuse to place --dst inside the stock checkpoint directory")
    if dst_path in stock_path.parents:
        raise AblitError("refuse to place --dst above the stock checkpoint directory")
    if not overlay.is_file():
        raise AblitError(f"overlay file not found: {overlay}")
    stock = load_stock(stock_path)
    if SIDECAR_NAME in (p.name for p in stock_path.iterdir()):
        raise AblitError(f"stock directory already contains {SIDECAR_NAME}; use the original stock checkpoint")
    ov = validate_overlay(overlay, expected_sha, stock)
    if (dst_path.exists() or dst_path.is_symlink()) and not force:
        raise AblitError(f"destination already exists: {dst_path} (pass --force to rebuild)")
    if (dst_path.exists() or dst_path.is_symlink()) and not dst_path.is_dir():
        raise AblitError(f"destination exists and is not a directory: {dst_path}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dst_path.name}.ablit-tmp-", dir=dst_path.parent))
    try:
        for p in sorted(stock_path.iterdir()):
            if p.name == "model.safetensors.index.json":
                continue
            if p.name == SIDECAR_NAME:
                raise AblitError(f"stock directory already contains {SIDECAR_NAME}")
            dest = tmp / p.name
            if p.is_dir():
                # Follow symlinks: auxiliary files must stay readable from --dst.
                shutil.copytree(p, dest)
            elif p.is_file():
                if p.name.startswith("model-") and p.name.endswith(".safetensors"):
                    try:
                        # Resolve symlinks (e.g. an HF cache snapshot) so the
                        # view gets a hardlink to the real shard, not to a
                        # relative symlink that would break at the new path.
                        os.link(p.resolve(strict=True), dest)
                    except OSError as exc:
                        raise AblitError(
                            f"cannot hardlink stock shard {p.name} into {dst_path}: {exc}. "
                            "Place --dst on the same filesystem as --stock."
                        ) from exc
                else:
                    shutil.copy2(p, dest)
        shutil.copy2(overlay, tmp / SIDECAR_NAME)
        new_idx = json.loads(json.dumps(stock["index"]))
        for key in sorted(EXPECTED_KEYS):
            new_idx["weight_map"][key] = SIDECAR_NAME
        (tmp / "model.safetensors.index.json").write_text(
            json.dumps(new_idx, indent=2) + "\n", encoding="utf-8"
        )
        meta = {
            "method": "index-remap-keys-l10-35-wo_b-1214",
            "source_stock": str(stock_path),
            "sidecar": SIDECAR_NAME,
            "sidecar_sha256": ov["sha256"],
            "overlay_repo": OVERLAY_REPO,
            "overlay_revision": OVERLAY_REVISION,
            "n_remapped": len(EXPECTED_KEYS),
            "layers": "10-35",
            "note": "weight_map points L10-35 attn.wo_b at the sidecar. All stock shards are hardlinked and untouched.",
        }
        (tmp / "ABLIT_META.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        verify_view(stock_path, tmp, expected_sha)
        if dst_path.exists() or dst_path.is_symlink():
            if dst_path.is_dir() and not dst_path.is_symlink():
                shutil.rmtree(dst_path)
            else:
                raise AblitError(f"destination exists and is not a directory: {dst_path}")
        os.replace(tmp, dst_path)
        tmp = None  # type: ignore[assignment]
        print(
            f"ABLIT overlay applied: {dst_path}\n"
            f"remapped 52/52 layers.10-35 attn.wo_b tensors -> {SIDECAR_NAME} "
            f"(sha256 {ov['sha256']})\n"
            f"stock untouched at {stock_path}; stock shards hardlinked"
        )
    finally:
        if tmp is not None and tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("apply", help="Create a hardlinked abliterated view of a stock checkpoint")
    pa.add_argument("--stock", type=Path, required=True)
    pa.add_argument("--dst", type=Path, required=True)
    pa.add_argument("--overlay", type=Path, required=True)
    pa.add_argument("--overlay-sha256", default=OVERLAY_SHA256)
    pa.add_argument("--force", action="store_true")

    pv = sub.add_parser("verify", help="Verify a view differs only in layers.10-35 attn.wo_b")
    pv.add_argument("--stock", type=Path, required=True)
    pv.add_argument("--dst", type=Path, required=True)
    pv.add_argument("--overlay-sha256", default=OVERLAY_SHA256)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "apply":
            apply_view(args.stock, args.dst, args.overlay, args.overlay_sha256, args.force)
        else:
            verify_view(args.stock, args.dst, args.overlay_sha256)
    except AblitError as exc:
        print(f"ablit_overlay: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
