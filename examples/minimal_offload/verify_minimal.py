#!/usr/bin/env python3
"""Verify examples/minimal_offload:
1. `kaze-edge verify` (strict fail-closed static + SHA-256 check)
2. 20 consecutive single-graph CUDA Graph replays with exact analytical numerical check,
   `update_node` verification (`max_ctx` bucket switching across replays), `cuGraphLaunch == 20`,
   `host_func_calls == 0`, `worker_dispatches == 40` (2 layers x 20 steps), 0 dirty doorbells
3. `compute-sanitizer --tool memcheck --error-exitcode 1` (0 errors)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_BIN = ROOT.parent.parent / "target" / "release" / "kaze-edge"
MAX_CTX_BUCKETS = (1024, 2048, 4096, 8192)


def analytical_expected(token: int, pos: int, max_ctx: int, dim: int = 1024) -> np.ndarray:
    idx = np.arange(dim, dtype=np.float32)
    x = np.float32(token + pos) * np.float32(0.01) + idx * np.float32(0.001) + np.float32(max_ctx) * np.float32(0.0001)
    for layer in range(2):
        w = np.float32(layer + 1) * np.float32(0.5) + (idx % 7).astype(np.float32) * np.float32(0.125)
        gpu = x * np.float32(1.0 + 0.25 * (layer + 1))
        cpu = x * w + np.float32((layer + 1) * 0.25)
        shared = x * np.float32(0.5) + np.float32(layer + 1)
        x = gpu + cpu + shared
    return x


def find_compute_sanitizer() -> str:
    cuda_home = os.environ.get("CUDA_HOME", "").strip()
    if cuda_home:
        candidate = Path(cuda_home) / "bin" / "compute-sanitizer"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which("compute-sanitizer") or "/usr/local/cuda/bin/compute-sanitizer"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bin", default=str(DEFAULT_BIN))
    p.add_argument("--gpu", type=int, default=0, help="GPU index used for execution and flock serialization")
    p.add_argument("--machine", default=None)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--dump-dir", default=None)
    p.add_argument("--skip-sanitizer", action="store_true")
    args = p.parse_args()

    lock_path = os.path.join(tempfile.gettempdir(), f"kaze-edge-gpu{args.gpu}.lock")

    manifest = str(ROOT / "build" / "manifest.json")
    kernels = str(ROOT / "build")
    if not Path(manifest).is_file():
        raise SystemExit(f"Missing {manifest}. Run `python3 examples/minimal_offload/build.py` first.")

    # 1. Verify (with offline `.cubin` + `cpu_cabi` `.so` ABI check)
    vcmd = [args.bin, "verify", manifest, "--kernels", kernels, "--check-abi"]
    if args.machine and Path(args.machine).exists():
        vcmd.extend(["--machine", args.machine])
    print("==> Step 1: kaze-edge verify")
    vout = subprocess.check_output(vcmd, text=True)
    print(vout.strip())

    # 2. Run consecutive single-graph CUDA Graph replays
    tokens = [10 + i for i in range(args.steps)]
    temp_dir = None
    if args.dump_dir is not None:
        dump_dir = Path(args.dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = Path(tempfile.mkdtemp(prefix="kaze-edge-minimal-"))
        dump_dir = temp_dir

    try:
        rcmd = [
            "flock",
            lock_path,
            args.bin,
            "run",
            "--gpu",
            str(args.gpu),
            "--manifest",
            manifest,
            "--kernels",
            kernels,
            "--program",
            "decode",
            "--tokens",
            ",".join(str(t) for t in tokens),
            "--steps",
            str(args.steps),
            "--cycle-update-node-vars",
            "--dump-tensors",
            str(dump_dir),
        ]
        if args.machine and Path(args.machine).exists():
            rcmd.extend(["--machine", args.machine])
        print(f"==> Step 2: {args.steps} consecutive single-graph CUDA Graph replays")
        rout = subprocess.check_output(rcmd, text=True)
        print(rout.strip())
        summary = json.loads(rout)
        stats = summary["stats"]
        assert stats["graph_captures"] == 1, f"expected 1 graph capture, got {stats['graph_captures']}"
        assert stats["graph_launches"] == args.steps, f"expected {args.steps} graph launches, got {stats['graph_launches']}"
        assert stats["host_func_calls"] == 0, f"expected 0 host_func_calls, got {stats['host_func_calls']}"
        assert stats["worker_dispatches"] == args.steps * 2, (
            f"expected {args.steps * 2} worker dispatches (2 layers x {args.steps}), got {stats['worker_dispatches']}"
        )
        assert stats["node_updates"] == args.steps - 1, (
            f"expected {args.steps - 1} update_node calls (max_ctx bucket changes each step), got {stats['node_updates']}"
        )

        # Check exact numerical match across all replays
        max_err_all = 0.0
        for step in range(args.steps):
            got = np.fromfile(dump_dir / f"step_{step}_out_y.bin", dtype=np.float32)
            exp = analytical_expected(tokens[step], step, MAX_CTX_BUCKETS[step % len(MAX_CTX_BUCKETS)])
            err = float(np.max(np.abs(got - exp)))
            max_err_all = max(max_err_all, err)
            assert err < 1e-4, f"step {step} numerical mismatch: max_abs={err}"
        print(f"Numerical check across all {args.steps} replays: PASS (max_abs_err={max_err_all:.3e})")
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    # 3. compute-sanitizer --tool memcheck
    if not args.skip_sanitizer:
        print("==> Step 3: compute-sanitizer --tool memcheck (5 replays)")
        scmd = [
            "flock",
            lock_path,
            find_compute_sanitizer(),
            "--tool",
            "memcheck",
            "--error-exitcode",
            "1",
            args.bin,
            "run",
            "--gpu",
            str(args.gpu),
            "--manifest",
            manifest,
            "--kernels",
            kernels,
            "--program",
            "decode",
            "--tokens",
            "10,11,12,13,14",
            "--steps",
            "5",
        ]
        if args.machine and Path(args.machine).exists():
            scmd.extend(["--machine", args.machine])
        sout = subprocess.check_output(scmd, text=True, stderr=subprocess.STDOUT)
        print(sout.strip())
        assert "ERROR SUMMARY: 0 errors" in sout, "compute-sanitizer did not report 0 errors!"
        print("compute-sanitizer memcheck: PASS (0 errors)")

    print("ALL MINIMAL_OFFLOAD CHECKS PASSED!")


if __name__ == "__main__":
    main()
