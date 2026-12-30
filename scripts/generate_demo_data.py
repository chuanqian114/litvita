"""Generate deterministic fictional demonstration data."""

import sys

from npc_tinygpt.cli import main

if __name__ == "__main__":
    main(["demo-data", *sys.argv[1:]])
