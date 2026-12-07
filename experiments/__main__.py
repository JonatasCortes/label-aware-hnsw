"""``python -m experiments`` runs every dataset; ``python -m experiments cifar100`` one."""

import sys

from experiments.execute import main

sys.exit(main(sys.argv[1:]))
