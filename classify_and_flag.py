"""Old script name, kept for one release. Same as: python -m legal2a classify"""

import sys

from legal2a.__main__ import main

sys.exit(main(["classify", *sys.argv[1:]]))
