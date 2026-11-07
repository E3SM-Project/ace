import torch


class DataParallelReplacementSampler(torch.utils.data.Sampler[int]):
    """
    Samples with replacement so that data-parallel ranks draw different samples.

    Each epoch makes one global draw of ``num_replicas * len(self)`` indices from
    a generator seeded by ``seed + epoch``, and rank ``r`` takes the indices
    ``r, r + num_replicas, ...``. Every rank uses the same seed, so the ranks
    split one draw instead of repeating it, and the draw changes when
    ``set_epoch`` is called.

    Parameters:
        dataset_size: Number of samples to draw from.
        total_num_samples: Samples per epoch summed over ranks; each rank gets
            ``total_num_samples // num_replicas``.
        num_replicas: Number of data-parallel ranks.
        rank: Data-parallel rank of this process.
        seed: Seed shared by all ranks.
    """

    def __init__(
        self,
        dataset_size: int,
        total_num_samples: int,
        num_replicas: int,
        rank: int,
        seed: int = 0,
    ):
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank {rank} must be in [0, {num_replicas})")
        if dataset_size <= 0:
            raise ValueError(f"dataset_size must be positive, got {dataset_size}")
        self.dataset_size = dataset_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples = total_num_samples // num_replicas

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = torch.randint(
            0,
            self.dataset_size,
            (self.num_samples * self.num_replicas,),
            generator=generator,
        )
        return iter(indices[self.rank :: self.num_replicas].tolist())

    def __len__(self) -> int:
        return self.num_samples
