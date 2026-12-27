"""Build once in the GPU training container: python -m vmm_checkpoint.build."""

import argparse
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda-home', default=os.environ.get('CUDA_HOME', '/usr/local/cuda'))
    parser.add_argument('--output', default='build/vmm_checkpoint.so')
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            os.environ.get('CXX', 'c++'),
            '-std=c++17',
            '-shared',
            '-fPIC',
            '-O2',
            '-pthread',
            f'-I{args.cuda_home}/include',
            str(Path(__file__).parent / 'native/allocator.cpp'),
            f'-L{args.cuda_home}/lib64/stubs',
            '-lcuda',
            '-o',
            str(output),
        ],
        check=True,
    )
    print(output)


if __name__ == '__main__':
    main()
