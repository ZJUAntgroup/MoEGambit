"""torchrun ... -m vmm_checkpoint.launch --library build/vmm_checkpoint.so pretrain_gpt.py ..."""

import argparse
import os
import runpy
import sys

from .client import allocation_pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True)
    parser.add_argument('--keeper-ttl', type=float, default=600)
    parser.add_argument(
        '--module', action='store_true', help='Entry point is a module rather than a file'
    )
    parser.add_argument('entry')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.argv = [args.entry, *args.args]
    with allocation_pool(args.library, int(os.environ.get('LOCAL_RANK', '0')), args.keeper_ttl):
        if args.module:
            runpy.run_module(args.entry, run_name='__main__', alter_sys=True)
        else:
            runpy.run_path(args.entry, run_name='__main__')


if __name__ == '__main__':
    main()
