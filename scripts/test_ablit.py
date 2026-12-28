#!/usr/bin/env python3
"""Synthetic tests for scripts/ablit_overlay.py and scripts/ablit_pack.sh.

Run: python3 -B scripts/test_ablit.py
No model weights, GPU, or network access are needed.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OVERLAY = ROOT / "scripts" / "ablit_overlay.py"
PACK = ROOT / "scripts" / "ablit_pack.sh"
SIDECAR = "wo_b_l10_35_1214.safetensors"


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(payload)]}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((-len(raw)) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(payload)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_fixture(root: Path) -> tuple[Path, Path, str]:
    """Create a tiny synthetic stock checkpoint and matching overlay."""
    stock = root / "stock"
    stock.mkdir()

    # 26 layers x weight/scale, plus anchors and unrelated tensors.
    shard1: dict[str, tuple[str, list[int], bytes]] = {
        "embed.weight": ("BF16", [4], b"embed-00"),
        "layers.9.attn.wo_b.weight": ("F8_E4M3", [2, 2], b"\x01\x02\x03\x04"),
        "layers.9.attn.wo_b.scale": ("F8_E8M0", [1, 1], b"\x05"),
        "layers.10.attn.q_proj.weight": ("F8_E4M3", [2, 2], b"\x06\x07\x08\x09"),
    }
    shard2: dict[str, tuple[str, list[int], bytes]] = {
        "layers.36.attn.wo_b.weight": ("F8_E4M3", [2, 2], b"\x0a\x0b\x0c\x0d"),
        "layers.36.attn.wo_b.scale": ("F8_E8M0", [1, 1], b"\x0e"),
        "head.weight": ("BF16", [4], b"head-000"),
    }
    overlay: dict[str, tuple[str, list[int], bytes]] = {}
    for layer in range(10, 36):
        base = bytes([layer, layer + 1, layer + 2, layer + 3])
        shard = shard1 if layer < 23 else shard2
        shard[f"layers.{layer}.attn.wo_b.weight"] = ("F8_E4M3", [2, 2], base)
        shard[f"layers.{layer}.attn.wo_b.scale"] = ("F8_E8M0", [1, 1], bytes([layer]))
        overlay[f"layers.{layer}.attn.wo_b.weight"] = (
            "F8_E4M3",
            [2, 2],
            bytes([base[0] ^ 0xFF, base[1] ^ 0xAA, base[2] ^ 0x55, base[3] ^ 0x0F]),
        )
        overlay[f"layers.{layer}.attn.wo_b.scale"] = (
            "F8_E8M0",
            [1, 1],
            bytes([layer ^ 0x77]),
        )

    write_safetensors(stock / "model-00001-of-00002.safetensors", shard1)
    write_safetensors(stock / "model-00002-of-00002.safetensors", shard2)
    weight_map: dict[str, str] = {}
    for name in shard1:
        weight_map[name] = "model-00001-of-00002.safetensors"
    for name in shard2:
        weight_map[name] = "model-00002-of-00002.safetensors"
    index = {"metadata": {"total_size": 12345}, "weight_map": weight_map}
    (stock / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    (stock / "config.json").write_text('{"model_type": "deepseek_v4"}\n')
    (stock / "tokenizer.json").write_text('{"version": "1.0"}\n')
    (stock / "encoding").mkdir()
    (stock / "encoding" / "x.json").write_text('{"ok": true}\n')

    overlay_file = root / "overlay" / SIDECAR
    overlay_file.parent.mkdir()
    write_safetensors(overlay_file, overlay, )
    return stock, overlay_file, sha256_file(overlay_file)


def run_py(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(OVERLAY), *args],
        capture_output=True,
        text=True,
    )


class AblitOverlayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ablit-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stock, self.overlay, self.overlay_sha = make_fixture(self.tmp)

    def apply(
        self, dst: Path, *extra: str, sha: str | None = None, overlay: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        return run_py(
            "apply",
            "--stock", str(self.stock),
            "--dst", str(dst),
            "--overlay", str(overlay or self.overlay),
            "--overlay-sha256", sha or self.overlay_sha,
            *extra,
        )

    def test_apply_and_verify_builds_hardlinked_remapped_view(self) -> None:
        dst = self.tmp / "view"
        stock_index_before = (self.stock / "model.safetensors.index.json").read_bytes()
        stock_shard_before = sha256_file(self.stock / "model-00001-of-00002.safetensors")

        r = self.apply(dst)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("52", r.stdout)

        stock_idx = json.loads((self.stock / "model.safetensors.index.json").read_text())
        dst_idx = json.loads((dst / "model.safetensors.index.json").read_text())
        self.assertEqual(stock_idx["metadata"], dst_idx["metadata"])
        self.assertEqual(set(stock_idx["weight_map"]), set(dst_idx["weight_map"]))
        changed = [
            k for k, v in stock_idx["weight_map"].items()
            if dst_idx["weight_map"][k] != v
        ]
        expected = {
            f"layers.{layer}.attn.wo_b.{suffix}"
            for layer in range(10, 36)
            for suffix in ("weight", "scale")
        }
        self.assertEqual(set(changed), expected)
        for k in changed:
            self.assertEqual(dst_idx["weight_map"][k], SIDECAR)
        for k in set(stock_idx["weight_map"]) - expected:
            self.assertEqual(stock_idx["weight_map"][k], dst_idx["weight_map"][k])

        # Stock untouched, shards hardlinked, aux files copied byte-for-byte.
        self.assertEqual((self.stock / "model.safetensors.index.json").read_bytes(), stock_index_before)
        self.assertEqual(sha256_file(self.stock / "model-00001-of-00002.safetensors"), stock_shard_before)
        self.assertTrue(os.path.samefile(
            self.stock / "model-00001-of-00002.safetensors",
            dst / "model-00001-of-00002.safetensors",
        ))
        self.assertTrue(os.path.samefile(
            self.stock / "model-00002-of-00002.safetensors",
            dst / "model-00002-of-00002.safetensors",
        ))
        self.assertEqual(sha256_file(dst / SIDECAR), self.overlay_sha)
        for rel in ("config.json", "tokenizer.json", "encoding/x.json"):
            self.assertEqual((self.stock / rel).read_bytes(), (dst / rel).read_bytes())
        meta = json.loads((dst / "ABLIT_META.json").read_text())
        self.assertEqual(meta["n_remapped"], 52)
        self.assertEqual(meta["layers"], "10-35")
        self.assertEqual(meta["sidecar_sha256"], self.overlay_sha)

        v = run_py(
            "verify",
            "--stock", str(self.stock),
            "--dst", str(dst),
            "--overlay-sha256", self.overlay_sha,
        )
        self.assertEqual(v.returncode, 0, v.stdout + v.stderr)
        self.assertIn("52/52", v.stdout)
        self.assertIn("only layers.10-35 attn.wo_b differ", v.stdout)

    def test_apply_refuses_in_place_and_existing_dst(self) -> None:
        r = self.apply(self.stock, "--force")
        self.assertNotEqual(r.returncode, 0)
        self.assertRegex((r.stdout + r.stderr).lower(), r"refuse|in place")

        dst = self.tmp / "view"
        r = self.apply(dst)
        self.assertEqual(r.returncode, 0, r.stderr)
        before = (dst / "model.safetensors.index.json").read_bytes()
        r = self.apply(dst)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("already exists", r.stderr)
        self.assertEqual((dst / "model.safetensors.index.json").read_bytes(), before)
        r = self.apply(dst, "--force")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_apply_rejects_bad_hash_keys_shapes_and_unchanged_tensors(self) -> None:
        dst = self.tmp / "view"
        r = self.apply(dst, sha="0" * 64)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("sha256", (r.stdout + r.stderr).lower())
        self.assertFalse(dst.exists())

        # Missing one required tensor.
        bad = self.tmp / "bad-missing.safetensors"
        with open(self.overlay, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            data_start = 8 + n
            f.seek(0)
            raw = f.read()
        hdr.pop("layers.10.attn.wo_b.scale")
        hb = json.dumps(hdr, separators=(",", ":")).encode()
        hb += b" " * ((-len(hb)) % 8)
        bad.write_bytes(struct.pack("<Q", len(hb)) + hb + raw[data_start:])
        r = self.apply(dst, sha=sha256_file(bad), overlay=bad)
        self.assertNotEqual(r.returncode, 0)
        self.assertRegex((r.stdout + r.stderr).lower(), r"missing|expected")
        self.assertFalse(dst.exists())

        # Shape mismatch.
        bad_shape = self.tmp / "bad-shape.safetensors"
        write_safetensors(bad_shape, {
            **{
                f"layers.{layer}.attn.wo_b.{suffix}": ("F8_E4M3", [2, 2], b"\xaa\xbb\xcc\xdd")
                for layer in range(10, 36) for suffix in ("weight",)
            },
            **{
                f"layers.{layer}.attn.wo_b.scale": ("F8_E8M0", [1, 1], b"\x99")
                for layer in range(10, 36)
            },
            "layers.10.attn.wo_b.weight": ("F8_E4M3", [4, 1], b"\xaa\xbb\xcc\xdd"),
        })
        r = self.apply(dst, sha=sha256_file(bad_shape), overlay=bad_shape)
        self.assertNotEqual(r.returncode, 0)
        self.assertRegex((r.stdout + r.stderr).lower(), r"shape|dtype")
        self.assertFalse(dst.exists())

        # Identical tensor does not count as an overlay edit.
        unchanged = self.tmp / "unchanged.safetensors"
        tensors = {}
        with open(self.overlay, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            data_start = 8 + n
            raw = f.read()
        for name, ent in hdr.items():
            if name == "__metadata__":
                continue
            start, end = ent["data_offsets"]
            data = raw[start:end]
            if name == "layers.10.attn.wo_b.scale":
                data = b"\x0a"  # stock value for layer 10 scale
            tensors[name] = (ent["dtype"], ent["shape"], data)
        write_safetensors(unchanged, tensors)
        r = self.apply(dst, sha=sha256_file(unchanged), overlay=unchanged)
        self.assertNotEqual(r.returncode, 0)
        self.assertRegex((r.stdout + r.stderr).lower(), r"unchanged|differs|identical")
        self.assertFalse(dst.exists())

    def test_apply_handles_symlinked_stock_snapshot(self) -> None:
        # Simulate an HF cache snapshot whose files are relative symlinks to blobs.
        blobs = self.tmp / "blobs"
        blobs.mkdir()
        snapshot = self.tmp / "snapshots" / "rev"
        snapshot.mkdir(parents=True)
        for p in sorted(self.stock.rglob("*")):
            rel = p.relative_to(self.stock)
            dst = snapshot / rel
            if p.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
                continue
            blobs.mkdir(exist_ok=True)
            blob = blobs / (rel.as_posix().replace("/", "_") + ".blob")
            shutil.copy2(p, blob)
            rel_to_blob = os.path.relpath(blob, dst.parent)
            dst.symlink_to(rel_to_blob)
        dst_view = self.tmp / "from-symlink-view"
        r = run_py(
            "apply",
            "--stock", str(snapshot),
            "--dst", str(dst_view),
            "--overlay", str(self.overlay),
            "--overlay-sha256", self.overlay_sha,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            view_shard = dst_view / name
            self.assertFalse(view_shard.is_symlink())
            self.assertTrue(view_shard.is_file())
            self.assertEqual(sha256_file(view_shard), sha256_file(self.stock / name))
        v = run_py(
            "verify",
            "--stock", str(snapshot),
            "--dst", str(dst_view),
            "--overlay-sha256", self.overlay_sha,
        )
        self.assertEqual(v.returncode, 0, v.stdout + v.stderr)

    def test_verify_detects_tampering(self) -> None:
        # Index tampered (non-target mapping or target left on stock).
        dst = self.tmp / "idx-tamper"
        self.assertEqual(self.apply(dst).returncode, 0)
        idx = json.loads((dst / "model.safetensors.index.json").read_text())
        idx["weight_map"]["embed.weight"] = SIDECAR
        (dst / "model.safetensors.index.json").write_text(json.dumps(idx))
        v = run_py("verify", "--stock", str(self.stock), "--dst", str(dst), "--overlay-sha256", self.overlay_sha)
        self.assertNotEqual(v.returncode, 0)
        self.assertRegex((v.stdout + v.stderr).lower(), r"weight_map|remap|changed")

        # Shard replaced by a modified copy (bytes differ).
        dst = self.tmp / "shard-tamper"
        self.assertEqual(self.apply(dst).returncode, 0)
        shard = dst / "model-00001-of-00002.safetensors"
        shard.unlink()
        shutil.copy2(self.stock / "model-00001-of-00002.safetensors", shard)
        data = bytearray(shard.read_bytes())
        data[-1] ^= 0x01
        shard.write_bytes(data)
        v = run_py("verify", "--stock", str(self.stock), "--dst", str(dst), "--overlay-sha256", self.overlay_sha)
        self.assertNotEqual(v.returncode, 0)
        self.assertRegex((v.stdout + v.stderr).lower(), r"byte|shard|differ")

        # Sidecar tampered.
        dst = self.tmp / "sidecar-tamper"
        self.assertEqual(self.apply(dst).returncode, 0)
        sc = dst / SIDECAR
        data = bytearray(sc.read_bytes())
        data[-1] ^= 0x01
        sc.write_bytes(data)
        v = run_py("verify", "--stock", str(self.stock), "--dst", str(dst), "--overlay-sha256", self.overlay_sha)
        self.assertNotEqual(v.returncode, 0)
        self.assertIn("sha256", (v.stdout + v.stderr).lower())

        # Aux file tampered.
        dst = self.tmp / "aux-tamper"
        self.assertEqual(self.apply(dst).returncode, 0)
        (dst / "config.json").write_text('{"model_type": "tampered"}\n')
        v = run_py("verify", "--stock", str(self.stock), "--dst", str(dst), "--overlay-sha256", self.overlay_sha)
        self.assertNotEqual(v.returncode, 0)
        self.assertRegex((v.stdout + v.stderr).lower(), r"config\.json|byte|differ")


class AblitPackShellTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ablit-pack-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stock, self.overlay, self.overlay_sha = make_fixture(self.tmp)

    def test_bash_syntax_and_help_and_ablit_values(self) -> None:
        r = subprocess.run(["bash", "-n", str(PACK)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run(["bash", str(PACK), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ABLIT=1", r.stdout)
        r = subprocess.run(
            ["bash", str(PACK), "--model-dir", str(self.stock), "--pack-dir", str(self.tmp / "p"), "--world-size", "4"],
            capture_output=True, text=True, env={**os.environ, "ABLIT": "2"},
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("ABLIT must be 0 or 1", r.stderr)

    def test_dry_run_selects_stock_or_ablit_view(self) -> None:
        stock_args = [
            "bash", str(PACK), "--dry-run",
            "--model-dir", str(self.stock),
            "--pack-dir", str(self.tmp / "pack"),
            "--world-size", "4",
        ]
        env0 = {**os.environ, "ABLIT": "0"}
        r = subprocess.run(stock_args, capture_output=True, text=True, env=env0)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ABLIT=0", r.stdout)
        self.assertIn(f"--model-dir {self.stock} ", r.stdout)
        self.assertNotIn("-ablit", r.stdout)

        env1 = {**os.environ, "ABLIT": "1", "ABLIT_OVERLAY": str(self.overlay)}
        r = subprocess.run(stock_args, capture_output=True, text=True, env=env1)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ABLIT=1", r.stdout)
        self.assertIn("ablit_overlay.py apply", r.stdout)
        self.assertIn("ablit_overlay.py verify", r.stdout)
        self.assertIn(f"--model-dir {self.stock}-ablit ", r.stdout)
        self.assertFalse((self.stock.parent / "stock-ablit").exists())

    def test_gated_overlay_download_fails_with_actionable_error(self) -> None:
        fakebin = self.tmp / "bin"
        fakebin.mkdir()
        hf = fakebin / "hf"
        hf.write_text(
            "#!/usr/bin/env bash\n"
            "echo '401 Client Error: gated repo; access denied' >&2\n"
            "exit 1\n"
        )
        hf.chmod(hf.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        env = {
            **os.environ,
            "ABLIT": "1",
            "PATH": f"{fakebin}:{os.environ['PATH']}",
            "HOME": str(self.tmp / "home"),
        }
        env.pop("ABLIT_OVERLAY", None)
        r = subprocess.run(
            [
                "bash", str(PACK),
                "--model-dir", str(self.stock),
                "--pack-dir", str(self.tmp / "pack"),
                "--world-size", "4",
            ],
            capture_output=True, text=True, env=env,
        )
        self.assertNotEqual(r.returncode, 0)
        out = r.stdout + r.stderr
        self.assertIn("gated", out.lower())
        self.assertIn("accept terms", out.lower())
        self.assertIn("huggingface.co/drowzeys/keys-DeepSeekv4.1-1214-unleashed-diablo", out)
        self.assertFalse((self.tmp / "pack").exists())

    def test_ablit1_full_pipeline_with_fake_packers(self) -> None:
        repo = self.tmp / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "pack").mkdir()
        shutil.copy2(OVERLAY, repo / "scripts" / "ablit_overlay.py")
        shutil.copy2(PACK, repo / "scripts" / "ablit_pack.sh")
        log = self.tmp / "calls.log"
        for name in ("pack_model_1214.py", "export_aux_tables_1214.py"):
            (repo / "pack" / name).write_text(
                "#!/usr/bin/env python3\n"
                "import sys, pathlib\n"
                f"open({str(log)!r}, 'a').write(pathlib.Path(__file__).name + ' ' + ' '.join(sys.argv[1:]) + '\\n')\n"
            )
        (repo / "pack" / "export_engram_hash_1214.py").write_text(
            "#!/usr/bin/env python3\n"
            "import sys, pathlib\n"
            f"open({str(log)!r}, 'a').write('export_engram_hash_1214.py ' + ' '.join(sys.argv[1:]) + '\\n')\n"
        )
        pack = self.tmp / "pack-out"
        env = {
            **os.environ,
            "ABLIT": "1",
            "ABLIT_OVERLAY": str(self.overlay),
            "ABLIT_OVERLAY_SHA256": self.overlay_sha,
        }
        r = subprocess.run(
            [
                "bash", str(repo / "scripts" / "ablit_pack.sh"),
                "--model-dir", str(self.stock),
                "--pack-dir", str(pack),
                "--world-size", "4",
            ],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        ablit_view = self.tmp / "stock-ablit"
        self.assertTrue((ablit_view / SIDECAR).is_file())
        idx = json.loads((ablit_view / "model.safetensors.index.json").read_text())
        self.assertEqual(idx["weight_map"]["layers.20.attn.wo_b.weight"], SIDECAR)
        self.assertTrue((pack / "tokenizer.json").is_file())
        calls = log.read_text()
        self.assertIn(f"pack_model_1214.py --model-dir {ablit_view} --all-ranks --world-size 4 --out-dir {pack}", calls)
        self.assertIn(f"export_aux_tables_1214.py --model-dir {ablit_view} --world-size 4 --out-dir {pack} --split-engram --cert-int8", calls)
        self.assertIn(f"export_engram_hash_1214.py --tokenizer {pack}/tokenizer.json --out-dir {pack}", calls)
        # Stock shards were never touched.
        self.assertEqual(
            json.loads((self.stock / "model.safetensors.index.json").read_text())["weight_map"]["layers.20.attn.wo_b.weight"],
            "model-00001-of-00002.safetensors",
        )


if __name__ == "__main__":
    unittest.main()
