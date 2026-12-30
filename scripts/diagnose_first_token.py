"""Measure JSON first-token diagnostics."""

import sys

from npc_tinygpt.cli import main

if __name__ == "__main__":
    main(["diagnose", *sys.argv[1:]])
