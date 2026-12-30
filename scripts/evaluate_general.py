"""Compare general-language validation NLL for two checkpoints."""

import sys

from npc_tinygpt.cli import main

if __name__ == "__main__":
    main(["evaluate-general", *sys.argv[1:]])
