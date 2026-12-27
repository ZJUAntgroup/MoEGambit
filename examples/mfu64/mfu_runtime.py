"""Load the PyTorch backend before Megatron and expose import errors directly."""
import importlib
import sys


def load_transformer_engine(report=False):
    import torch
    import transformer_engine as te

    if report:
        print(f"Python: {sys.executable}", flush=True)
        print(f"PyTorch: {torch.__version__}, CUDA build: {torch.version.cuda}", flush=True)
        print(f"Transformer Engine: {getattr(te, '__version__', 'unknown')}, "
              f"package: {getattr(te, '__file__', None)}", flush=True)
    backend = importlib.import_module("transformer_engine.pytorch")
    if not hasattr(backend, "Linear"):
        raise ImportError("transformer_engine.pytorch is missing Linear")
    if report:
        print(f"Transformer Engine PyTorch backend: {backend.__file__}", flush=True)


if __name__ == "__main__":
    load_transformer_engine(report=True)
    from megatron.training import training

    print(f"Megatron training import OK: {training.__file__}", flush=True)
