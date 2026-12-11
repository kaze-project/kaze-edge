#!/usr/bin/env python3
"""Build minimal_offload GPU .cubin + cpu_cabi .so and generate build/manifest.json.

Detects the local GPU compute capability automatically via `nvidia-smi` (overridable
with `--arch sm_XX` or `KERN_EDGE_CUDA_ARCH`) so the example stays hardware-agnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
BUILD_DIR = ROOT / "build"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detect_cuda_arch(gpu_index: int) -> str:
    env_arch = os.environ.get("KERN_EDGE_CUDA_ARCH", "").strip()
    if env_arch:
        return env_arch
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
                "-i",
                str(gpu_index),
            ],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(
            f"Failed to auto-detect CUDA compute capability for GPU {gpu_index} via `nvidia-smi` ({exc}); "
            "pass `--arch sm_XX` or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        ) from exc

    first = out.splitlines()[0].strip() if out else ""
    if not first or first.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]", "NOT SUPPORTED"} or "." not in first:
        raise SystemExit(
            f"`nvidia-smi` returned unsupported compute capability `{first or '<empty>'}` for GPU {gpu_index} "
            "(common on Tegra/Orin/UMA hosts); pass `--arch sm_XX` or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )
    major, minor = first.split(".", 1)
    if not (major.isdigit() and minor.isdigit()):
        raise SystemExit(
            f"Could not parse compute capability `{first}` from `nvidia-smi` for GPU {gpu_index}; "
            "pass `--arch sm_XX` or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )
    return f"sm_{major}{minor}"


def find_nvcc() -> str:
    cuda_home = os.environ.get("CUDA_HOME", "").strip()
    if cuda_home:
        candidate = Path(cuda_home) / "bin" / "nvcc"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which("nvcc")
    if found:
        return found
    fallback = Path("/usr/local/cuda/bin/nvcc")
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise SystemExit("Could not locate `nvcc` (checked `CUDA_HOME`, `PATH`, and `/usr/local/cuda/bin/nvcc`).")


def build_artifacts(arch: str) -> tuple[str, str]:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cubin = BUILD_DIR / "minimal_gpu.cubin"
    so = BUILD_DIR / "minimal_cpu.so"

    subprocess.check_call(
        [
            find_nvcc(),
            f"-arch={arch}",
            "-O3",
            "-cubin",
            str(ROOT / "kernels" / "minimal_gpu.cu"),
            "-o",
            str(cubin),
        ]
    )
    subprocess.check_call(
        [
            "gcc",
            "-O3",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO / 'include'}",
            str(ROOT / "kernels" / "minimal_cpu.c"),
            "-o",
            str(so),
        ]
    )
    return sha256_file(cubin), sha256_file(so)


def generate_manifest(cubin_sha: str, so_sha: str) -> dict:
    dim = 1024
    num_layers = 2
    calls = []

    # Call 0: embed input token + position + max_ctx (update_on) + touch VMM expert_cache
    calls.append(
        {
            "label": "embed",
            "op": "embed_step",
            "update_on": ["max_ctx"],
            "args": [
                {"buf": "token_ids"},
                {"buf": "position"},
                {"buf": "expert_cap"},
                {"state": "expert_cache"},
                {"buf": "x_buf"},
                {"constant": "DIM"},
            ],
        }
    )

    # 2 layers in ONE single CUDA Graph with concurrent lane 1 shared branch + CPU worker + MemOp v2!
    for layer in range(num_layers):
        prev_idx = len(calls) - 1
        pub_idx = len(calls)
        calls.append(
            {
                "label": f"l{layer}.publish",
                "op": "publish_layer",
                "lane": 0,
                "triggers_worker": "cpu_worker",
                "bypass_signals": ["mb.done"],
                "args": [
                    {"buf": "x_buf"},
                    {"buf": "gpu_out"},
                    {"buf": "mb.io_x"},
                    {"buf": "mb.done"},
                    {"buf": "mb.ready"},
                    {"u32": layer},
                    {"constant": "DIM"},
                ],
            }
        )
        shared_idx = len(calls)
        calls.append(
            {
                "label": f"l{layer}.shared",
                "op": "shared_branch",
                "lane": 1,
                "after": [prev_idx],
                "args": [
                    {"buf": "x_buf"},
                    {"buf": "shared_out"},
                    {"u32": layer},
                    {"constant": "DIM"},
                ],
            }
        )
        calls.append(
            {
                "label": f"l{layer}.wait_cpu",
                "op": "wait_cpu_done",
                "lane": 0,
                "after": [pub_idx],
                "args": [{"buf": "mb.done"}],
            }
        )
        calls.append(
            {
                "label": f"l{layer}.combine",
                "op": "combine_layer",
                "lane": 0,
                "after": [shared_idx],
                "args": [
                    {"buf": "gpu_out"},
                    {"buf": "mb.io_y"},
                    {"buf": "shared_out"},
                    {"buf": "x_buf"},
                    {"constant": "DIM"},
                ],
            }
        )

    # Final output copy
    calls.append(
        {
            "label": "copy_out",
            "op": "copy_output",
            "lane": 0,
            "args": [{"buf": "x_buf"}, {"buf": "out_y"}, {"constant": "DIM"}],
        }
    )

    return {
        "schema_version": "edge-1",
        "model": "minimal-offload-2layer-smoke",
        "moe": {
            "num_experts_per_layer": 4,
            "top_k": 1,
        },
        "constants": {
            "DIM": dim,
            "NUM_LAYERS": num_layers,
        },
        "calib": {
            "FRAC_Q16": {
                "dtype": "u32",
                "default": 16384,
                "min": 0,
                "max": 65536,
                "role": "offload_frac_q16",
            },
            "CPU_WORKERS": {
                "dtype": "u32",
                "default": 6,
                "min": 1,
                "max": 128,
                "role": "cpu_workers",
            },
        },
        "arenas": {
            "vram": {"tier": "vram_static"},
            "elastic": {"tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64},
            "ram_pool": {
                "tier": "host_pinned",
                "numa": "gpu_local",
                "pin_strategy": "pin_after_fill",
                "respect_ram_budget": True,
            },
            "mailbox": {"tier": "host_mapped", "numa": "gpu_local", "coherent": True},
        },
        "vars": {
            "tokens": {"max": 1, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1]},
            "max_ctx": {
                "max": 8192,
                "role": "max_context",
                "graph_mode": "update_node",
                "buckets": [1024, 2048, 4096, 8192],
            },
        },
        "states": {
            "expert_cache": {
                "arena": "elastic",
                "kind": "byte_pool",
                "min_bytes": 67108864,
                "max_bytes": 134217728,
                "shrink_tail_first": True,
            }
        },
        "buffers": {
            "token_ids": {
                "arena": "vram",
                "dtype": "i64",
                "shape": ["tokens"],
                "kind": "input",
                "fill": "input_tokens",
            },
            "position": {
                "arena": "vram",
                "dtype": "i32",
                "shape": ["tokens"],
                "kind": "input",
                "fill": "position",
            },
            "expert_cap": {
                "arena": "vram",
                "dtype": "u64",
                "shape": [1],
                "kind": "input",
                "fill": "state_capacity",
                "domain": {"capacity_of": "expert_cache"},
            },
            "ram.weights": {
                "arena": "ram_pool",
                "dtype": "f32",
                "shape": ["NUM_LAYERS", "DIM"],
                "kind": "carry",
                "preserve_on_reset": True,
            },
            "x_buf": {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"},
            "gpu_out": {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"},
            "shared_out": {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"},
            "out_y": {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "output"},
            "mb.ready": {
                "arena": "mailbox",
                "dtype": "u64",
                "shape": [1],
                "align": 64,
                "reset_before_exec": 0,
                "kind": "workspace",
            },
            "mb.done": {
                "arena": "mailbox",
                "dtype": "u64",
                "shape": [1],
                "align": 64,
                "reset_before_exec": 0,
                "kind": "workspace",
            },
            "mb.io_x": {
                "arena": "mailbox",
                "dtype": "f32",
                "shape": ["tokens", "DIM"],
                "align": 64,
                "kind": "workspace",
            },
            "mb.io_y": {
                "arena": "mailbox",
                "dtype": "f32",
                "shape": ["tokens", "DIM"],
                "align": 64,
                "kind": "workspace",
            },
        },
        "modules": {
            "min_gpu": {
                "target": "cubin",
                "source": "minimal_gpu.cubin",
                "sha256": cubin_sha,
            },
            "min_cpu": {
                "target": "cpu_cabi",
                "source": "minimal_cpu.so",
                "sha256": so_sha,
            },
        },
        "ops": {
            "init_ram_weights": {
                "params": ["out buffer<f32>@ram_pool", "u32", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "min_gpu",
                            "entry": "init_ram_weights",
                            "grid": [{"ceil_div": [{"mul": ["NUM_LAYERS", "DIM"]}, 256]}, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
            "embed_step": {
                "params": [
                    "in buffer<i64>@vram",
                    "in buffer<i32>@vram",
                    "in buffer<u64>@vram",
                    "inout state@elastic",
                    "out buffer<f32>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "min_gpu",
                            "entry": "embed_step",
                            "params": ["bytes<48>"],
                            "grid": [{"ceil_div": ["DIM", 256]}, 1, 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 48,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 44, "var": "max_ctx"},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
            "publish_layer": {
                "params": [
                    "in buffer<f32>@vram",
                    "out buffer<f32>@vram",
                    "out buffer<f32>@mailbox",
                    "out buffer<u64>@mailbox",
                    "out buffer<u64>@mailbox",
                    "u32",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "min_gpu",
                            "entry": "publish_layer",
                            "params": ["bytes<56>"],
                            "grid": [1, 1, 1],
                            "block": [256, 1, 1],
                            "args": [
                                {
                                    "pack": {
                                        "size": 56,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "param": 4},
                                            {"at": 40, "param": 5},
                                            {"at": 44, "param": 6},
                                            {"at": 48, "calib": "FRAC_Q16"},
                                            {"at": 52, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
            "shared_branch": {
                "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "u32", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "min_gpu",
                            "entry": "shared_branch",
                            "grid": [{"ceil_div": ["DIM", 256]}, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
            "wait_cpu_done": {
                "params": ["in buffer<u64>@mailbox"],
                "impl": {
                    "launches": [
                        {
                            "entry": "memop:wait_u64_ge",
                            "args": [{"param": 0}, {"u64": 1}],
                        }
                    ]
                },
            },
            "combine_layer": {
                "params": [
                    "in buffer<f32>@vram",
                    "in buffer<f32>@mailbox",
                    "in buffer<f32>@vram",
                    "out buffer<f32>@vram",
                    "u32",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "min_gpu",
                            "entry": "combine_layer",
                            "grid": [{"ceil_div": ["DIM", 256]}, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
            "copy_output": {
                "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "u32"],
                "impl": {
                    "launches": [
                        {
                            "module": "min_gpu",
                            "entry": "copy_output",
                            "grid": [{"ceil_div": ["DIM", 256]}, 1, 1],
                            "block": [256, 1, 1],
                        }
                    ]
                },
            },
            "cpu_minimal_op": {
                "params": [
                    "in buffer<f32>@ram_pool",
                    "in buffer<f32>@mailbox",
                    "out buffer<f32>@mailbox",
                    "u64",
                ],
                "impl": {
                    "launches": [
                        {
                            "module": "min_cpu",
                            "entry": "kern_cpu_minimal_op",
                            "params": ["bytes<40>"],
                            "args": [
                                {
                                    "pack": {
                                        "size": 40,
                                        "fields": [
                                            {"at": 0, "param": 0},
                                            {"at": 8, "param": 1},
                                            {"at": 16, "param": 2},
                                            {"at": 24, "param": 3},
                                            {"at": 32, "calib": "FRAC_Q16"},
                                            {"at": 36, "u32": 0},
                                        ],
                                    }
                                }
                            ],
                        }
                    ]
                },
            },
        },
        "workers": {
            "cpu_worker": {
                "device": "cpu",
                "numa": "gpu_local",
                "threads": {"calib": "CPU_WORKERS"},
                "spin_budget": 32768,
                "watch": {"buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": True},
                "reads": ["ram.weights", "mb.io_x"],
                "writes": ["mb.io_y"],
                "op": "cpu_minimal_op",
                "args": [
                    {"buf": "ram.weights"},
                    {"buf": "mb.io_x"},
                    {"buf": "mb.io_y"},
                    {"watch_value": True},
                ],
                "signal": {"buf": "mb.done", "mode": "store_release_u64", "value": 1},
            }
        },
        "programs": {
            "init": {
                "init": True,
                "calls": [
                    {
                        "label": "init_weights",
                        "op": "init_ram_weights",
                        "preserve_on_reset": True,
                        "args": [
                            {"buf": "ram.weights"},
                            {"constant": "NUM_LAYERS"},
                            {"constant": "DIM"},
                        ],
                    }
                ],
            },
            "decode": {
                "step": {"max_seqs": 1, "tokens_per_seq": 1},
                "graph": True,
                "active_workers": ["cpu_worker"],
                "calls": calls,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build minimal_offload kernels and generate build/manifest.json")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index used to auto-detect compute capability")
    parser.add_argument("--arch", default=None, help="Explicit CUDA SM architecture (e.g. sm_86, sm_89, sm_120)")
    args = parser.parse_args()

    arch = args.arch or detect_cuda_arch(args.gpu)
    cubin_sha, so_sha = build_artifacts(arch)
    manifest = generate_manifest(cubin_sha, so_sha)
    out = BUILD_DIR / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built minimal_gpu.cubin ({arch}, {cubin_sha[:12]}...) + minimal_cpu.so ({so_sha[:12]}...)")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
