"""Run controlled NPC training after installing the package."""

import sys

from npc_tinygpt.cli import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
