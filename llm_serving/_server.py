"""
Thin shim that exposes the server's argparse + uvicorn entry point as run().
Keeps __main__.py clean and avoids duplicating server logic.
"""

import importlib.util
import pathlib
import sys


def run() -> None:
    """Locate start_llm_server.py and execute it as __main__."""
    # When installed as a package the scripts/ dir is not packaged, so we look
    # for the script relative to this file (source install / editable install)
    # and fall back to the PATH-installed console script name as a last resort.
    candidates = [
        # editable / source install: llm_serving/ sits next to scripts/
        pathlib.Path(__file__).parent.parent / "scripts" / "start_llm_server.py",
    ]

    for candidate in candidates:
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("__main__", candidate)
            module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            sys.modules["__main__"] = module
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            return

    # Fallback: the server module may be importable directly if the user
    # installed a wheel that bundles it.
    try:
        import llm_serving.start_llm_server as _srv  # type: ignore[import]  # noqa: PLC0415

        _srv  # satisfy linter
    except ImportError:
        pass
    else:
        return

    print(
        "Cannot locate start_llm_server.py.\n"
        "Run it directly:  python scripts/start_llm_server.py",
        file=sys.stderr,
    )
    sys.exit(1)
