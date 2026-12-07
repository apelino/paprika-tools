#!/usr/bin/env python3
"""Client-only recipe tidy. Not an MCP tool. See paprika_mcp/tidy.py.

Run with the paprika-tools virtualenv so the client and its settings are used:

    ~/projects/paprika-tools/.venv/bin/python ~/projects/paprika-tools-tidy/scripts/tidy_recipes.py
    ... tidy_recipes.py --apply [--limit N]
    ... tidy_recipes.py --rollback [--uid UID] [--apply]
"""
import sys
from pathlib import Path

# Use this checkout's package, not whichever one the virtualenv installed.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paprika_mcp.tidy import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
