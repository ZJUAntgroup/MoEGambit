from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[2] / "examples/recovery_compare/compare.py"
spec = spec_from_file_location("recovery_compare", path)
compare = module_from_spec(spec)
spec.loader.exec_module(compare)


@pytest.mark.parametrize("world,local", [(2, 2), (8, 8), (16, 8), (64, 8)])
def test_gemini_groups(world, local):
    for rank in range(world):
        peer = compare.buddy(rank, world, local)
        assert peer != rank and compare.buddy(peer, world, local) == rank
        if world > local:
            assert peer // local != rank // local
            assert peer % local == rank % local


@pytest.mark.parametrize("world,local", [(1, 1), (24, 8), (7, 2), (4, 0)])
def test_unsupported_placement(world, local):
    with pytest.raises(ValueError):
        compare.buddy(0, world, local)


def test_no_silent_reference_omission():
    assert "restart" in compare.MODES and "uninterrupted" in compare.MODES
    assert len(set(compare.MODES)) == len(compare.MODES)


def test_invalid_peer_bucket():
    from moegambit.adapters.generic_ddp import build_generic_ddp_adapter
    with pytest.raises(ValueError, match="peer_bucket_bytes"):
        build_generic_ddp_adapter(peer_bucket_bytes=-1)
