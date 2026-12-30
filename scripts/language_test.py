"""Run reproducible natural-language sampling checks."""

import sys

from npc_tinygpt.cli import main

if __name__ == "__main__":
    main(["language", *sys.argv[1:]])
