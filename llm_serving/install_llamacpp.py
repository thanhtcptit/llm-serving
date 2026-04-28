"""
Programmatic API for installing llama-cpp-python with the correct wheel.

Other repos can use this after installing llm-serving:

    from llm_serving.install_llamacpp import install_llamacpp
    install_llamacpp()                          # auto-detect CPU/CUDA
    install_llamacpp(backend="cuda", cuda_version="12.4")
    install_llamacpp(backend="cpu")
"""

# Re-export everything from the canonical implementation in scripts/.
# When installed as a package we copy the logic here to keep the package
# self-contained without bundling the scripts/ directory.

from __future__ import annotations

import re
import shutil
import subprocess
import sys

WHEEL_BASE = "https://abetlen.github.io/llama-cpp-python/whl"

_SUPPORTED: list[tuple[tuple[int, int], str]] = [
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 5), "cu125"),
    ((12, 4), "cu124"),
    ((12, 3), "cu123"),
    ((12, 2), "cu122"),
    ((11, 8), "cu118"),
]


def detect_cuda_version() -> tuple[int, int] | None:
    """Return (major, minor) of the installed CUDA runtime, or None."""
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output([smi], text=True, stderr=subprocess.STDOUT, timeout=10)
            m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
            if m:
                return int(m.group(1)), int(m.group(2))
        except Exception:
            pass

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
    for version, tag in _SUPPORTED:
        if version <= (major, minor):
            return tag
    return None


def resolve_index_url(backend: str, cuda_version: str | None) -> tuple[str, str]:
    """Return (index_url, description). index_url is empty for source builds."""
    if backend == "cpu":
        return f"{WHEEL_BASE}/cpu", "CPU"

    if backend == "metal":
        return "", "Metal (source build)"

    # cuda / auto
    if cuda_version:
        parts = cuda_version.split(".")
        if len(parts) < 2:
            raise ValueError(f"Invalid cuda_version '{cuda_version}'. Expected 'MAJOR.MINOR'.")
        tag = cuda_wheel_tag(int(parts[0]), int(parts[1]))
        if tag is None:
            raise ValueError(
                f"No pre-built wheel for CUDA {cuda_version}. "
                "Oldest supported: 11.8. Use backend='cpu' or build from source."
            )
        return f"{WHEEL_BASE}/{tag}", f"CUDA {cuda_version} ({tag})"

    detected = detect_cuda_version()
    if detected is None:
        print(
            "No CUDA detected — falling back to CPU wheel. "
            "Pass cuda_version='X.Y' to override.",
            file=sys.stderr,
        )
        return f"{WHEEL_BASE}/cpu", "CPU (auto-fallback)"

    tag = cuda_wheel_tag(*detected)
    if tag is None:
        print(
            f"Detected CUDA {detected[0]}.{detected[1]} but no matching wheel. "
            "Falling back to CPU.",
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
    Install llama-cpp-python with the appropriate pre-built wheel.

    Args:
        backend:        "auto" | "cpu" | "cuda" | "metal"
        cuda_version:   e.g. "12.4" — overrides auto-detection (cuda backend only)
        version_spec:   PEP 440 specifier, e.g. ">=0.3.0" or "==0.3.4"
        dry_run:        Print the command without running it
        extra_pip_args: Additional arguments forwarded to pip

    Returns:
        pip exit code (0 = success)

    Example::

        from llm_serving.install_llamacpp import install_llamacpp
        install_llamacpp()                               # auto
        install_llamacpp(backend="cuda", cuda_version="12.4")
        install_llamacpp(backend="cpu", dry_run=True)
    """
    effective_backend = "cuda" if backend == "auto" else backend

    if effective_backend == "metal":
        print(
            "Metal build: set CMAKE_ARGS='-DGGML_METAL=on' then run:\n"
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

    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    from llm_serving.install_llamacpp_cli import main
    main()
