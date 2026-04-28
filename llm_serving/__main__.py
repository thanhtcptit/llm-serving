"""
Entry point for `python -m llm_serving` and the `llm-serving` console script.

Requires the [server] extra:
    pip install "llm-serving[server]"

Usage:
    llm-serving --backend ollama --port 8000
    llm-serving --backend llamacpp --start-backend --model-path model.gguf
    llm-serving --backend llamacpp-local --model-path model.gguf
    python -m llm_serving --help
"""

import sys


def main() -> None:
    _check_server_deps()
    # Import here so missing [server] deps produce a clean error above, not a
    # raw ImportError traceback from deep inside the module.
    from llm_serving._server import run  # noqa: PLC0415

    run()


def _check_server_deps() -> None:
    missing = []
    for pkg in ("fastapi", "uvicorn", "httpx", "pydantic"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(
            "Missing server dependencies: " + ", ".join(missing) + "\n"
            'Install them with:  pip install "llm-serving[server]"',
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
