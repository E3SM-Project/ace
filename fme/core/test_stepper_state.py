import pytest
import torch

from fme.core.corrector.state import CorrectorState
from fme.core.random_state import RandomState
from fme.core.stepper_state import (
    GatheredStepperState,
    StepperState,
    UngatheredStateDictError,
)


def _make_random_state(seed: int) -> RandomState:
    return RandomState.from_seed(seed)


def _make_stepper_state(n_samples: int, seed: int | None = None) -> StepperState:
    corrector = CorrectorState(global_dry_air_mass=torch.randn(n_samples, 1, 1))
    random_state = _make_random_state(seed) if seed is not None else None
    return StepperState(corrector_state=corrector, random_state=random_state)


class TestGatheredStepperState:
    def test_get_for_rank(self):
        s0 = _make_stepper_state(n_samples=2, seed=10)
        s1 = _make_stepper_state(n_samples=2, seed=20)
        gathered = GatheredStepperState(states=[s0, s1])
        assert gathered.get_for_rank(0) is s0
        assert gathered.get_for_rank(1) is s1

    def test_n_ranks(self):
        s0 = _make_stepper_state(n_samples=2, seed=10)
        s1 = _make_stepper_state(n_samples=2, seed=20)
        gathered = GatheredStepperState(states=[s0, s1])
        assert gathered.n_ranks == 2

    def test_round_trip_state_dict(self):
        rs0 = _make_random_state(10)
        rs1 = _make_random_state(20)
        torch.randn(5, generator=rs0.generator)

        s0 = StepperState(
            corrector_state=CorrectorState(global_dry_air_mass=torch.tensor([[[1.0]]])),
            random_state=rs0,
        )
        s1 = StepperState(
            corrector_state=CorrectorState(global_dry_air_mass=torch.tensor([[[2.0]]])),
            random_state=rs1,
        )
        gathered = GatheredStepperState(states=[s0, s1])

        state_dict = gathered.to_state_dict()
        assert "n_ranks" in state_dict
        assert state_dict["n_ranks"].item() == 2
        assert "rank_0.corrector_state.global_dry_air_mass" in state_dict
        assert "rank_1.corrector_state.global_dry_air_mass" in state_dict

        restored = GatheredStepperState.from_state_dict(state_dict)
        assert restored.n_ranks == 2
        for i in range(2):
            original = gathered.get_for_rank(i)
            restored_rank = restored.get_for_rank(i)
            assert original.random_state is not None
            assert restored_rank.random_state is not None
            assert torch.equal(
                original.random_state.generator.get_state(),
                restored_rank.random_state.generator.get_state(),
            )
            assert original.corrector_state is not None
            assert restored_rank.corrector_state is not None
            torch.testing.assert_close(
                original.corrector_state.global_dry_air_mass,
                restored_rank.corrector_state.global_dry_air_mass,
            )

    def test_from_state_dict_raises_on_ungathered(self):
        stepper = _make_stepper_state(n_samples=2, seed=42)
        state_dict = stepper.to_state_dict()
        with pytest.raises(UngatheredStateDictError):
            GatheredStepperState.from_state_dict(state_dict)

    def test_per_sample_state_keys_is_empty(self):
        """Per-rank variables are not per-sample in the gathered sense."""
        s0 = _make_stepper_state(n_samples=2, seed=10)
        s1 = _make_stepper_state(n_samples=2, seed=20)
        gathered = GatheredStepperState(states=[s0, s1])
        assert gathered.per_sample_state_keys() == set()

    def test_to_cpu(self):
        s0 = _make_stepper_state(n_samples=1, seed=10)
        gathered = GatheredStepperState(states=[s0])
        cpu_gathered = gathered.to_cpu()
        result = cpu_gathered.get_for_rank(0)
        assert result.corrector_state is not None
        assert result.corrector_state.global_dry_air_mass is not None
        assert result.corrector_state.global_dry_air_mass.device.type == "cpu"

    def test_no_random_state(self):
        s0 = _make_stepper_state(n_samples=2, seed=None)
        s1 = _make_stepper_state(n_samples=2, seed=None)
        gathered = GatheredStepperState(states=[s0, s1])
        assert gathered.n_ranks == 2
        assert gathered.get_for_rank(0).random_state is None
        assert gathered.get_for_rank(1).random_state is None


def test_sst_prescribed_round_trips_and_is_kept_by_transforms():
    """sst_prescribed survives serialization and the sample/ensemble/device
    transforms, and an unset flag adds nothing to the state dict."""
    assert "sst_prescribed" not in StepperState().to_state_dict()
    state = StepperState(sst_prescribed=True)
    assert StepperState.from_state_dict(state.to_state_dict()).sst_prescribed
    assert not StepperState.from_state_dict({}).sst_prescribed
    assert state.to_cpu().sst_prescribed
    assert state.to_device().sst_prescribed
    assert state.select_sample_slice(slice(0, 1)).sst_prescribed
    assert state.broadcast_ensemble(2).sst_prescribed


def test_unprescribed_surface_temperature_round_trips_and_follows_samples():
    """unprescribed_surface_temperature is a per-sample field: it survives
    serialization, follows the sample/ensemble transforms, and an unset field
    adds nothing to the state dict."""
    assert "unprescribed_surface_temperature" not in StepperState().to_state_dict()
    assert "unprescribed_surface_temperature" in StepperState.per_sample_state_keys()
    temperature = torch.randn(3, 4, 8)
    state = StepperState(unprescribed_surface_temperature=temperature)
    assert state.sample_dim_size() == 3
    restored = StepperState.from_state_dict(state.to_state_dict())
    assert restored.unprescribed_surface_temperature is not None
    torch.testing.assert_close(restored.unprescribed_surface_temperature, temperature)
    assert StepperState.from_state_dict({}).unprescribed_surface_temperature is None
    for transformed in (state.to_cpu(), state.to_device()):
        assert transformed.unprescribed_surface_temperature is not None
        torch.testing.assert_close(
            transformed.unprescribed_surface_temperature.cpu(), temperature
        )
    selected = state.select_sample_slice(slice(1, 3))
    assert selected.unprescribed_surface_temperature is not None
    torch.testing.assert_close(
        selected.unprescribed_surface_temperature, temperature[1:3]
    )
    broadcast = state.broadcast_ensemble(2)
    assert broadcast.unprescribed_surface_temperature is not None
    torch.testing.assert_close(
        broadcast.unprescribed_surface_temperature,
        torch.repeat_interleave(temperature, 2, dim=0),
    )


def test_merge_samples_only_merges_states_without_per_rank_content():
    """States holding only the unprescribed surface temperature concatenate
    along samples in order; any other content keeps the per-rank layout."""
    first, second = torch.zeros(1, 2, 3), torch.ones(2, 2, 3)
    merged = StepperState.merge_samples(
        [
            StepperState(unprescribed_surface_temperature=first),
            StepperState(unprescribed_surface_temperature=second),
        ]
    )
    assert merged is not None
    assert merged.unprescribed_surface_temperature is not None
    torch.testing.assert_close(
        merged.unprescribed_surface_temperature, torch.cat([first, second])
    )
    for other in (
        StepperState(),
        StepperState(unprescribed_surface_temperature=second, sst_prescribed=True),
        StepperState(
            unprescribed_surface_temperature=second,
            random_state=_make_random_state(0),
        ),
        StepperState(
            unprescribed_surface_temperature=second,
            corrector_state=CorrectorState(global_dry_air_mass=torch.ones(2, 1, 1)),
        ),
    ):
        assert (
            StepperState.merge_samples(
                [StepperState(unprescribed_surface_temperature=first), other]
            )
            is None
        )
