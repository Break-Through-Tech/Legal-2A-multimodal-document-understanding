"""Old script name, kept for one release. Same as: python -m legal2a run"""

import sys

from legal2a.__main__ import main

sys.exit(main(["run", *sys.argv[1:]]))
