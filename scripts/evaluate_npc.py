"""Evaluate NPC JSON generation after installing the package."""

import sys

from npc_tinygpt.cli import main

if __name__ == "__main__":
    main(["evaluate-npc", *sys.argv[1:]])
