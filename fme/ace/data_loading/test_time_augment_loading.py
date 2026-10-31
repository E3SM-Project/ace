"""The loaders accept a TimeAugmentDatasetConfig, or a concatenation of them,
and deliver its fields."""

import cftime
import dacite
import numpy as np
import pytest

from fme.ace.data_loading.batch_data import BatchData, PrognosticState
from fme.ace.data_loading.config import DataLoaderConfig
from fme.ace.data_loading.getters import (
    get_forcing_data,
    get_gridded_data,
    get_inference_data,
)
from fme.ace.data_loading.inference import (
    ExplicitIndices,
    ForcingDataLoaderConfig,
    InferenceDataLoaderConfig,
)
from fme.ace.requirements import DataRequirements, PrognosticStateDataRequirements
from fme.core.dataset.concat import ConcatDatasetConfig
from fme.core.dataset.merged import MergeDatasetConfig
from fme.core.dataset.testing import (
    END_STAMPED_CALENDAR,
    EndStampedData,
    end_stamped_hours,
    write_end_stamped_netcdfs,
)
from fme.core.dataset.time_augment import (
    ConcatTimeAugmentDatasetConfig,
    TimeAugmentDatasetConfig,
)
from fme.core.dataset.xarray import XarrayDataConfig

_SIX_HOURS = 6
_FIVE_DAYS = 120
_N_WINDOWS = 6
_N_PER_WINDOW = _FIVE_DAYS // _SIX_HOURS


def _write_ocean_and_atmosphere(tmp_path) -> tuple[EndStampedData, EndStampedData]:
    ocean_mask = np.ones((4, 8))
    ocean_mask[0] = 0.0
    ocean = write_end_stamped_netcdfs(
        tmp_path / "ocean", ["sst"], _FIVE_DAYS, n_records=_N_WINDOWS, mask=ocean_mask
    )
    atmosphere = write_end_stamped_netcdfs(
        tmp_path / "atmosphere",
        ["TS", "FLDS"],
        _SIX_HOURS,
        n_records=_N_WINDOWS * _N_PER_WINDOW,
        records_per_file=31,
    )
    return ocean, atmosphere


def _hold_dataset(ocean: EndStampedData, atmosphere: EndStampedData, subset=None):
    base: dict = {"data_path": atmosphere.config.data_path}
    if subset is not None:
        base["subset"] = subset
    return {
        "base": base,
        "source": {"data_path": ocean.config.data_path},
        "names": ["sst"],
        "mode": "hold",
    }


def _assert_held(batch: BatchData, ocean: EndStampedData):
    for i_sample in range(batch.time.sizes["sample"]):
        for j, t in enumerate(end_stamped_hours(batch.time.isel(sample=i_sample))):
            np.testing.assert_array_equal(
                batch.data["sst"][i_sample, j].cpu().numpy(), ocean.held("sst", t)
            )


@pytest.mark.parametrize("num_data_workers", [0, 2])
@pytest.mark.parametrize("time_buffer", [0, 3])
def test_training_loader_holds_the_ocean(tmp_path, num_data_workers, time_buffer):
    ocean, atmosphere = _write_ocean_and_atmosphere(tmp_path)
    config = dacite.from_dict(
        DataLoaderConfig,
        {
            "dataset": _hold_dataset(
                ocean, atmosphere, subset={"start_time": "2000-01-06"}
            ),
            "batch_size": 2,
            "num_data_workers": num_data_workers,
            "time_buffer": time_buffer,
        },
        config=dacite.Config(strict=True),
    )
    data = get_gridded_data(
        config, train=True, requirements=DataRequirements(["TS", "sst"], 2)
    )
    # the ocean's mask_2d must not reach the atmosphere's output masking
    mask_provider = data.dataset_info.spatial_mask_provider
    assert mask_provider.get_mask_tensor_for("TS") is None
    n_batches = 0
    for batch in data.loader:
        assert set(batch.data) == {"TS", "sst"}
        _assert_held(batch, ocean)
        n_batches += 1
    assert n_batches > 0


def test_training_loader_window_mean(tmp_path):
    ocean, atmosphere = _write_ocean_and_atmosphere(tmp_path)
    config = dacite.from_dict(
        DataLoaderConfig,
        {
            "dataset": {
                "base": {"data_path": ocean.config.data_path},
                "source": {"data_path": atmosphere.config.data_path},
                "names": ["FLDS"],
                "mode": "window_mean",
            },
            "batch_size": 2,
        },
        config=dacite.Config(strict=True),
    )
    data = get_gridded_data(
        config, train=False, requirements=DataRequirements(["sst", "FLDS"], 3)
    )
    for batch in data.loader:
        for i_sample in range(batch.time.sizes["sample"]):
            hours = end_stamped_hours(batch.time.isel(sample=i_sample))
            for j, t in enumerate(hours):
                np.testing.assert_allclose(
                    batch.data["FLDS"][i_sample, j].cpu().numpy(),
                    atmosphere.window_mean("FLDS", t, _FIVE_DAYS),
                    rtol=1e-6,
                    atol=1e-6,
                )


def test_inference_loader_holds_the_ocean(tmp_path):
    ocean, atmosphere = _write_ocean_and_atmosphere(tmp_path)
    config = dacite.from_dict(
        InferenceDataLoaderConfig,
        {
            "dataset": _hold_dataset(ocean, atmosphere),
            "start_indices": {"times": ["2000-01-06T00:00:00", "2000-01-08T12:00:00"]},
        },
        config=dacite.Config(strict=True),
    )
    data = get_inference_data(
        config,
        total_forward_steps=2 * _N_PER_WINDOW,
        window_requirements=DataRequirements(["TS", "sst"], _N_PER_WINDOW + 1),
        initial_condition=PrognosticStateDataRequirements(["TS", "sst"], 1),
    )
    n_windows = 0
    for batch in data.loader:
        _assert_held(batch, ocean)
        n_windows += 1
    assert n_windows == 2


def test_inference_loader_rejects_a_subset_base(tmp_path):
    ocean, atmosphere = _write_ocean_and_atmosphere(tmp_path)
    with pytest.raises(ValueError, match="may not be subset"):
        dacite.from_dict(
            InferenceDataLoaderConfig,
            {
                "dataset": _hold_dataset(
                    ocean, atmosphere, subset={"start_time": "2000-01-06"}
                ),
                "start_indices": {"times": ["2000-01-06T00:00:00"]},
            },
            config=dacite.Config(strict=True),
        )


def test_forcing_loader_holds_the_ocean(tmp_path):
    ocean, atmosphere = _write_ocean_and_atmosphere(tmp_path)
    config = dacite.from_dict(
        ForcingDataLoaderConfig,
        {"dataset": _hold_dataset(ocean, atmosphere)},
        config=dacite.Config(strict=True),
    )
    initial_condition = BatchData.new_for_testing(
        names=["TS"],
        n_samples=1,
        n_timesteps=1,
        t_initial=cftime.datetime(2000, 1, 6, calendar=END_STAMPED_CALENDAR),
        calendar=END_STAMPED_CALENDAR,
    )
    data = get_forcing_data(
        config,
        total_forward_steps=_N_PER_WINDOW,
        window_requirements=DataRequirements(["sst"], _N_PER_WINDOW + 1),
        initial_condition=PrognosticState(initial_condition),
    )
    batch = next(iter(data.loader))
    assert end_stamped_hours(batch.time.isel(sample=0))[0] == ocean.hours[0]
    _assert_held(batch, ocean)


_PERIODS = [
    {"start_time": "2000-01-06", "stop_time": "2000-01-12"},
    {"start_time": "2000-01-21", "stop_time": "2000-01-29"},
]


@pytest.mark.parametrize("num_data_workers", [0, 2])
def test_training_loader_concatenates_held_periods(tmp_path, num_data_workers):
    """Two periods of one simulation, each holding the ocean of the whole
    run, train as one dataset whose samples stay within a period."""
    ocean, atmosphere = _write_ocean_and_atmosphere(tmp_path)
    config = dacite.from_dict(
        DataLoaderConfig,
        {
            "dataset": {
                "concat": [
                    _hold_dataset(ocean, atmosphere, subset=period)
                    for period in _PERIODS
                ]
            },
            "batch_size": 2,
            "num_data_workers": num_data_workers,
        },
        config=dacite.Config(strict=True),
    )
    assert isinstance(config.dataset, ConcatTimeAugmentDatasetConfig)
    n_timesteps = 3
    data = get_gridded_data(
        config, train=False, requirements=DataRequirements(["TS", "sst"], n_timesteps)
    )
    # subsets select the sample start times, the 6-hourly times of 01-06..12
    # and of 01-21..29
    first_starts = 24 * 5 + _SIX_HOURS * np.arange(7 * 4)
    second_starts = 24 * 20 + _SIX_HOURS * np.arange(9 * 4)
    starts = []
    for batch in data.loader:
        _assert_held(batch, ocean)
        for i_sample in range(batch.time.sizes["sample"]):
            hours = end_stamped_hours(batch.time.isel(sample=i_sample))
            assert np.all(np.diff(hours) == _SIX_HOURS)
            starts.append(hours[0])
    np.testing.assert_array_equal(starts, np.concatenate([first_starts, second_starts]))


def _time_augment_dict(subset=None) -> dict:
    base: dict = {"data_path": "atmosphere"}
    if subset is not None:
        base["subset"] = subset
    return {
        "base": base,
        "source": {"data_path": "ocean"},
        "names": ["sst"],
        "mode": "hold",
    }


@pytest.mark.parametrize(
    "dataset, expected_type",
    [
        ({"data_path": "x"}, XarrayDataConfig),
        ({"concat": [{"data_path": "x"}, {"data_path": "y"}]}, ConcatDatasetConfig),
        ({"merge": [{"data_path": "x"}, {"data_path": "y"}]}, MergeDatasetConfig),
        (_time_augment_dict(), TimeAugmentDatasetConfig),
        (
            {"concat": [_time_augment_dict(period) for period in _PERIODS]},
            ConcatTimeAugmentDatasetConfig,
        ),
    ],
)
def test_training_loader_parses_each_dataset_kind(dataset, expected_type):
    config = dacite.from_dict(
        DataLoaderConfig,
        {"dataset": dataset, "batch_size": 1},
        config=dacite.Config(strict=True),
    )
    assert type(config.dataset) is expected_type


def test_training_loader_rejects_mixed_concat_members():
    with pytest.raises(dacite.UnionMatchError):
        dacite.from_dict(
            DataLoaderConfig,
            {
                "dataset": {"concat": [{"data_path": "x"}, _time_augment_dict()]},
                "batch_size": 1,
            },
            config=dacite.Config(strict=True),
        )


@pytest.mark.parametrize(
    "loader_type, extra",
    [
        (
            InferenceDataLoaderConfig,
            {"start_indices": {"times": ["2000-01-06T00:00:00"]}},
        ),
        (ForcingDataLoaderConfig, {}),
    ],
)
def test_inference_loaders_reject_concatenated_time_augmented_datasets(
    loader_type, extra
):
    with pytest.raises(dacite.UnionMatchError):
        dacite.from_dict(
            loader_type,
            {"dataset": {"concat": [_time_augment_dict()]}, **extra},
            config=dacite.Config(strict=True),
        )


@pytest.mark.parametrize(
    "dataset",
    [
        ConcatDatasetConfig(concat=[XarrayDataConfig(data_path="x")]),
        dacite.from_dict(
            ConcatTimeAugmentDatasetConfig,
            {"concat": [_time_augment_dict(period) for period in _PERIODS]},
            config=dacite.Config(strict=True),
        ),
    ],
)
@pytest.mark.parametrize(
    "loader_type, extra",
    [
        (InferenceDataLoaderConfig, {"start_indices": ExplicitIndices([0])}),
        (ForcingDataLoaderConfig, {}),
    ],
)
def test_inference_loaders_reject_a_concatenation_built_in_code(
    dataset, loader_type, extra
):
    # The dataset unions exclude a concatenation, so only code (e.g. reusing a
    # training loader's dataset) can pass one; the type is wrong on purpose.
    with pytest.raises(ValueError, match="cannot be used for inference"):
        loader_type(dataset=dataset, **extra)  # type: ignore[arg-type]
