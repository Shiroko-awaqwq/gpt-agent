import sys

if __package__ in (None, ""):
    # Direct execution (used by the gpt-agent launcher scripts next to the repo root).
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpt_agent.cli import main
else:
    from .cli import main

if __name__ == "__main__":
    sys.exit(main())
