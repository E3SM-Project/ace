import pytest
import torch

from fme.core.generics.sampler import DataParallelReplacementSampler


def _draws(rank: int, world: int, epoch: int = 0, seed: int = 0) -> list[int]:
    sampler = DataParallelReplacementSampler(
        dataset_size=1000,
        total_num_samples=40,
        num_replicas=world,
        rank=rank,
        seed=seed,
    )
    sampler.set_epoch(epoch)
    return list(sampler)


def test_ranks_draw_different_samples_from_one_global_draw():
    world = 4
    per_rank = [_draws(rank, world) for rank in range(world)]
    assert all(len(d) == 10 for d in per_rank)
    assert per_rank[0] != per_rank[1]
    g = torch.Generator()
    g.manual_seed(0)
    expected = torch.randint(0, 1000, (40,), generator=g).tolist()
    interleaved = [per_rank[i % world][i // world] for i in range(40)]
    assert interleaved == expected


def test_draws_change_with_epoch_and_repeat_with_seed():
    assert _draws(0, 2, epoch=0) != _draws(0, 2, epoch=1)
    assert _draws(1, 2, epoch=3, seed=7) == _draws(1, 2, epoch=3, seed=7)
    assert _draws(0, 2, seed=1) != _draws(0, 2, seed=2)


def test_len_is_per_rank_share():
    sampler = DataParallelReplacementSampler(
        dataset_size=5, total_num_samples=11, num_replicas=4, rank=3
    )
    assert len(sampler) == 2
    assert all(0 <= i < 5 for i in sampler)


def test_rejects_rank_outside_replicas():
    with pytest.raises(ValueError):
        DataParallelReplacementSampler(
            dataset_size=5, total_num_samples=8, num_replicas=2, rank=2
        )
