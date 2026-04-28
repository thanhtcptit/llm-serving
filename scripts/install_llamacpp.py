#!/usr/bin/env python3
"""
Install llama-cpp-python with the correct pre-built wheel.

Auto-detects the CUDA version via nvidia-smi / nvcc and picks the matching
wheel index from https://abetlen.github.io/llama-cpp-python/whl/.
Falls back to CPU wheel when CUDA is not found.

Usage:
    python scripts/install_llamacpp.py                     # auto-detect
    python scripts/install_llamacpp.py --backend cpu       # force CPU
    python scripts/install_llamacpp.py --backend cuda      # force CUDA (auto-version)
    python scripts/install_llamacpp.py --cuda-version 12.4 # pin CUDA version
    python scripts/install_llamacpp.py --dry-run           # print command only

Can also be called programmatically from another project's setup:
    from llm_serving.install_llamacpp import install_llamacpp
    install_llamacpp()
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys

WHEEL_BASE = "https://abetlen.github.io/llama-cpp-python/whl"

# Maps (major, minor) -> wheel tag, ordered highest-first so we pick the
# closest supported version that is <= the detected CUDA version.
_SUPPORTED: list[tuple[tuple[int, int], str]] = [
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 5), "cu125"),
    ((12, 4), "cu124"),
    ((12, 3), "cu123"),
    ((12, 2), "cu122"),
    ((11, 8), "cu118"),
]


# ---------------------------------------------------------------------------
# CUDA detection
# ---------------------------------------------------------------------------


def detect_cuda_version() -> tuple[int, int] | None:
    """Return (major, minor) of the installed CUDA runtime, or None."""
    # 1. nvidia-smi — available whenever a GPU driver is present
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output([smi], text=True, stderr=subprocess.STDOUT, timeout=10)
            m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
            if m:
                return int(m.group(1)), int(m.group(2))
        except Exception:
            pass

    # 2. nvcc — available when the CUDA toolkit is installed
    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            out = subprocess.check_output(
                [nvcc, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10
            )
            m = re.search(r"release\s+(\d+)\.(\d+)", out)
            if m:
                return int(m.group(1)), int(m.group(2))
        except Exception:
            pass

    return None


def cuda_wheel_tag(major: int, minor: int) -> str | None:
    """Return the highest supported wheel tag that is <= (major, minor)."""
    detected = (major, minor)
    for version, tag in _SUPPORTED:
        if version <= detected:
            return tag
    return None


# ---------------------------------------------------------------------------
# Core install logic
# ---------------------------------------------------------------------------


def resolve_index_url(backend: str, cuda_version: str | None) -> tuple[str, str]:
    """Return (index_url, description) for the requested backend."""
    if backend == "cpu":
        return f"{WHEEL_BASE}/cpu", "CPU"

    if backend == "metal":
        # Metal wheels are not on that index; must build from source.
        return "", "Metal (source build)"

    # backend == "cuda" (auto or pinned)
    if cuda_version:
        parts = cuda_version.split(".")
        if len(parts) < 2:
            raise ValueError(f"Invalid --cuda-version '{cuda_version}'. Expected format: MAJOR.MINOR")
        tag = cuda_wheel_tag(int(parts[0]), int(parts[1]))
        if tag is None:
            raise ValueError(
                f"No pre-built wheel for CUDA {cuda_version}. "
                "Oldest supported: 11.8. Use --backend cpu or build from source."
            )
        return f"{WHEEL_BASE}/{tag}", f"CUDA {cuda_version} ({tag})"

    # Auto-detect
    detected = detect_cuda_version()
    if detected is None:
        print(
            "No CUDA installation detected — falling back to CPU wheel.\n"
            "Pass --backend cuda --cuda-version X.Y to override.",
            file=sys.stderr,
        )
        return f"{WHEEL_BASE}/cpu", "CPU (auto-fallback)"

    tag = cuda_wheel_tag(*detected)
    if tag is None:
        print(
            f"Detected CUDA {detected[0]}.{detected[1]} but no matching wheel found "
            f"(oldest supported: 11.8). Falling back to CPU.",
            file=sys.stderr,
        )
        return f"{WHEEL_BASE}/cpu", "CPU (auto-fallback)"

    return f"{WHEEL_BASE}/{tag}", f"CUDA {detected[0]}.{detected[1]} ({tag})"


def install_llamacpp(
    backend: str = "auto",
    cuda_version: str | None = None,
    version_spec: str = ">=0.3.0",
    dry_run: bool = False,
    extra_pip_args: list[str] | None = None,
) -> int:
    """
    Install llama-cpp-python with the appropriate wheel.

    Args:
        backend:       "auto" | "cpu" | "cuda" | "metal"
        cuda_version:  e.g. "12.4" — overrides auto-detection when backend=="cuda"
        version_spec:  PEP 440 version specifier appended to the package name
        dry_run:       Print the pip command without running it
        extra_pip_args: Additional arguments forwarded to pip

    Returns:
        pip exit code (0 = success)
    """
    effective_backend = "cuda" if backend == "auto" else backend

    if effective_backend == "metal":
        # Build from source — CMAKE_ARGS must be set by the caller/user
        print(
            "Metal build: ensure CMAKE_ARGS='-DGGML_METAL=on' is set, then run:\n"
            f"  pip install 'llama-cpp-python{version_spec}' --no-cache-dir"
        )
        return 0

    index_url, description = resolve_index_url(effective_backend, cuda_version)

    cmd = [
        sys.executable, "-m", "pip", "install",
        f"llama-cpp-python{version_spec}",
        "--extra-index-url", index_url,
    ] + (extra_pip_args or [])

    print(f"Installing llama-cpp-python [{description}]")
    print("  " + " ".join(cmd))

    if dry_run:
        return 0

    result = subprocess.run(cmd)
    return result.returncode


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Install llama-cpp-python with the correct pre-built wheel."
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "cpu", "cuda", "metal"],
        default="auto",
        help="Wheel variant to install (default: auto-detect CUDA)",
    )
    parser.add_argument(
        "--cuda-version",
        metavar="MAJOR.MINOR",
        default=None,
        help="Override CUDA version detection, e.g. 12.4",
    )
    parser.add_argument(
        "--version",
        metavar="SPEC",
        default=">=0.3.0",
        dest="version_spec",
        help="llama-cpp-python version specifier (default: >=0.3.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the pip command without executing it",
    )
    parser.add_argument(
        "pip_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments forwarded to pip (e.g. --no-cache-dir)",
    )
    args = parser.parse_args()

    rc = install_llamacpp(
        backend=args.backend,
        cuda_version=args.cuda_version,
        version_spec=args.version_spec,
        dry_run=args.dry_run,
        extra_pip_args=args.pip_args or None,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
