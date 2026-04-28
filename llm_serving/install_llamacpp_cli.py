"""Console script entry point for the `install-llamacpp` command."""

from llm_serving.install_llamacpp import (  # noqa: F401
    detect_cuda_version,
    install_llamacpp,
    resolve_index_url,
)
import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="install-llamacpp",
        description="Install llama-cpp-python with the correct pre-built wheel.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "cpu", "cuda", "metal"],
        default="auto",
        help="Wheel variant (default: auto-detect CUDA)",
    )
    parser.add_argument(
        "--cuda-version",
        metavar="MAJOR.MINOR",
        default=None,
        help="Override CUDA version, e.g. 12.4",
    )
    parser.add_argument(
        "--version",
        metavar="SPEC",
        default=">=0.3.0",
        dest="version_spec",
        help="Version specifier (default: >=0.3.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the pip command without running it",
    )
    parser.add_argument(
        "pip_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments forwarded to pip",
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
