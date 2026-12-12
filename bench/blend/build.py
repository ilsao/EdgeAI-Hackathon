"""Make both predeclared submissions, after the synthetic comparison."""

import sys

import choose
from assemble_pair import assemble

sys.argv = [sys.argv[0], *choose.winner[3:].split("x")]
assemble()
