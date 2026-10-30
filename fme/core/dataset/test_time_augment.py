import dataclasses

import dacite
import numpy as np
import pytest
import torch

from fme.core.dataset.concat import ConcatDatasetConfig
from fme.core.dataset.merged import MergeDatasetConfig, MergeNoConcatDatasetConfig
from fme.core.dataset.schedule import IntSchedule
from fme.core.dataset.testing import (
    SURFACE_EXCHANGE_OCEAN_NAMES,
    EndStampedData,
    SurfaceExchangeData,
    end_stamped_hours,
    write_end_stamped_netcdfs,
    write_surface_exchange_netcdfs,
)
from fme.core.dataset.time import TimeSlice
from fme.core.dataset.time_augment import (
    HeldSurfaceFractionsConfig,
    TimeAugmentDataset,
    TimeAugmentDatasetConfig,
)
from fme.core.dataset.xarray import XarrayDataConfig

_SIX_HOURS = 6
_FIVE_DAYS = 120
_N_PER_WINDOW = _FIVE_DAYS // _SIX_HOURS
_N_LAT, _N_LON = 4, 8


def _window_mean_expected(source: EndStampedData, name: str, t: int) -> np.ndarray:
    """What the coupler hands the ocean at ocean time t for a next-step
    forcing: the mean of the atmosphere records stamped in (t - 5 days, t]."""
    assert ((source.hours > t - _FIVE_DAYS) & (source.hours <= t)).sum() == (
        _N_PER_WINDOW
    )
    return source.window_mean(name, t, _FIVE_DAYS)


def _ocean_and_atmosphere(tmp_path, records_per_file=None, ocean_mask=None):
    ocean = write_end_stamped_netcdfs(
        tmp_path / "ocean", ["sst"], _FIVE_DAYS, n_records=8, mask=ocean_mask
    )
    atmosphere = write_end_stamped_netcdfs(
        tmp_path / "atmosphere",
        ["FLDS", "TS"],
        _SIX_HOURS,
        n_records=8 * _N_PER_WINDOW,
        records_per_file=records_per_file,
    )
    return ocean, atmosphere


@pytest.mark.parametrize("records_per_file", [None, 31])
@pytest.mark.parametrize("n_timesteps", [1, 3])
def test_window_mean_is_the_mean_over_the_preceding_window(
    tmp_path, records_per_file, n_timesteps
):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path, records_per_file)
    config = TimeAugmentDatasetConfig(
        base=ocean.config, source=atmosphere.config, names=["FLDS"], mode="window_mean"
    )
    dataset, properties = config.build(
        ["sst", "FLDS"], IntSchedule.from_constant(n_timesteps)
    )
    assert len(dataset) == 8 - n_timesteps + 1
    assert properties.timestep is not None
    assert properties.timestep.total_seconds() == _FIVE_DAYS * 3600
    for idx in range(len(dataset)):
        tensors, time, _, _, _ = dataset[idx]
        assert set(tensors) == {"sst", "FLDS"}
        hours = end_stamped_hours(time)
        np.testing.assert_array_equal(hours, ocean.hours[idx : idx + n_timesteps])
        np.testing.assert_array_equal(
            tensors["sst"].numpy(), ocean.data["sst"][idx : idx + n_timesteps]
        )
        assert tensors["FLDS"].shape == (n_timesteps, _N_LAT, _N_LON)
        for j, t in enumerate(hours):
            torch.testing.assert_close(
                tensors["FLDS"][j],
                torch.as_tensor(_window_mean_expected(atmosphere, "FLDS", t)),
            )


def test_window_mean_raises_when_a_window_is_not_covered(tmp_path):
    ocean = write_end_stamped_netcdfs(
        tmp_path / "ocean", ["sst"], _FIVE_DAYS, n_records=4
    )
    # starts 6 h late, so the first ocean window lacks its first record
    atmosphere = write_end_stamped_netcdfs(
        tmp_path / "atmosphere",
        ["FLDS"],
        _SIX_HOURS,
        n_records=4 * _N_PER_WINDOW,
        first_end_hours=2 * _SIX_HOURS,
    )
    config = TimeAugmentDatasetConfig(
        base=ocean.config, source=atmosphere.config, names=["FLDS"], mode="window_mean"
    )
    with pytest.raises(ValueError, match="does not cover 1 base time"):
        config.build(["sst", "FLDS"], IntSchedule.from_constant(2))
    # a subset that starts at the second window is covered
    covered = dataclasses.replace(
        config,
        base=dataclasses.replace(ocean.config, subset=TimeSlice("2000-01-10")),
    )
    dataset, _ = covered.build(["sst", "FLDS"], IntSchedule.from_constant(2))
    assert len(dataset) == 2


def test_window_mean_raises_when_windows_are_misaligned(tmp_path):
    ocean = write_end_stamped_netcdfs(
        tmp_path / "ocean", ["sst"], _FIVE_DAYS, n_records=3
    )
    # 6 h records offset by 3 h: no record ends at the ocean's window ends
    atmosphere = write_end_stamped_netcdfs(
        tmp_path / "atmosphere",
        ["FLDS"],
        _SIX_HOURS,
        n_records=4 * _N_PER_WINDOW,
        first_end_hours=3,
    )
    config = TimeAugmentDatasetConfig(
        base=ocean.config, source=atmosphere.config, names=["FLDS"], mode="window_mean"
    )
    with pytest.raises(ValueError, match="does not cover 3 base time"):
        config.build(["sst", "FLDS"], IntSchedule.from_constant(1))


def test_window_mean_raises_if_base_timestep_is_not_a_multiple(tmp_path):
    ocean = write_end_stamped_netcdfs(tmp_path / "ocean", ["sst"], 7 * 24, n_records=3)
    atmosphere = write_end_stamped_netcdfs(
        tmp_path / "atmosphere", ["FLDS"], 5 * 24, n_records=10
    )
    config = TimeAugmentDatasetConfig(
        base=ocean.config, source=atmosphere.config, names=["FLDS"], mode="window_mean"
    )
    with pytest.raises(ValueError, match="whole multiple"):
        config.build(["sst", "FLDS"], IntSchedule.from_constant(1))


def _hold_config(ocean: EndStampedData, atmosphere: EndStampedData, **subset_kwargs):
    return TimeAugmentDatasetConfig(
        base=dataclasses.replace(atmosphere.config, **subset_kwargs),
        source=ocean.config,
        names=["sst"],
        mode="hold",
    )


@pytest.mark.parametrize("n_timesteps", [2, _N_PER_WINDOW + 1])
def test_hold_takes_the_latest_record_at_or_before_each_time(tmp_path, n_timesteps):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path, records_per_file=31)
    # atmosphere times before the first ocean record have nothing to hold
    config = _hold_config(ocean, atmosphere, subset=TimeSlice("2000-01-06"))
    dataset, _ = config.build(["TS", "sst"], IntSchedule.from_constant(n_timesteps))
    assert len(dataset) == (8 - 1) * _N_PER_WINDOW + 1 - n_timesteps + 1
    for idx in range(len(dataset)):
        tensors, time, _, _, _ = dataset[idx]
        hours = end_stamped_hours(time)
        assert hours[0] == ocean.hours[0] + idx * _SIX_HOURS
        for j, t in enumerate(hours):
            np.testing.assert_array_equal(
                tensors["sst"][j].numpy(), ocean.held("sst", t)
            )


def test_hold_window_boundary_takes_the_new_record(tmp_path):
    """The atmosphere time that ends an ocean window gets the record labelled
    with that time, i.e. the one the coupler uses for the next window's initial
    condition, and the 20 times before it get the previous record."""
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    config = _hold_config(ocean, atmosphere, subset=TimeSlice("2000-01-06"))
    dataset, _ = config.build(
        ["TS", "sst"], IntSchedule.from_constant(_N_PER_WINDOW + 1)
    )
    tensors, time, _, _, _ = dataset[0]  # one coupled window: L_0, ..., L_1
    np.testing.assert_array_equal(end_stamped_hours(time)[[0, -1]], ocean.hours[:2])
    for j in range(_N_PER_WINDOW):
        np.testing.assert_array_equal(tensors["sst"][j].numpy(), ocean.data["sst"][0])
    np.testing.assert_array_equal(tensors["sst"][-1].numpy(), ocean.data["sst"][1])


def test_hold_raises_when_the_source_does_not_cover_a_time(tmp_path):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    config = _hold_config(ocean, atmosphere)
    with pytest.raises(ValueError, match="does not cover 19 base time"):
        config.build(["TS", "sst"], IntSchedule.from_constant(2))


def test_hold_raises_past_the_end_of_the_source(tmp_path):
    ocean = write_end_stamped_netcdfs(
        tmp_path / "ocean", ["sst"], _FIVE_DAYS, n_records=2
    )
    atmosphere = write_end_stamped_netcdfs(
        tmp_path / "atmosphere", ["TS"], _SIX_HOURS, n_records=4 * _N_PER_WINDOW
    )
    config = _hold_config(ocean, atmosphere, subset=TimeSlice("2000-01-06"))
    with pytest.raises(ValueError, match="hold needs a source record"):
        config.build(["TS", "sst"], IntSchedule.from_constant(2))


def test_hold_from_a_merged_source(tmp_path):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    ice = write_end_stamped_netcdfs(
        tmp_path / "ice", ["ice_frac"], _FIVE_DAYS, n_records=8
    )
    config = TimeAugmentDatasetConfig(
        base=dataclasses.replace(atmosphere.config, subset=TimeSlice("2000-01-06")),
        source=MergeNoConcatDatasetConfig(merge=[ocean.config, ice.config]),
        names=["sst", "ice_frac"],
        mode="hold",
    )
    dataset, _ = config.build(["TS", "sst", "ice_frac"], IntSchedule.from_constant(3))
    tensors, time, _, _, _ = dataset[_N_PER_WINDOW + 5]
    for j, t in enumerate(end_stamped_hours(time)):
        np.testing.assert_array_equal(
            tensors["ice_frac"][j].numpy(), ice.held("ice_frac", t)
        )
        np.testing.assert_array_equal(tensors["sst"][j].numpy(), ocean.held("sst", t))


def test_only_the_base_mask_provider_is_exported(tmp_path):
    ocean_mask = np.ones((_N_LAT, _N_LON))
    ocean_mask[0] = 0.0
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path, ocean_mask=ocean_mask)
    config = _hold_config(ocean, atmosphere, subset=TimeSlice("2000-01-06"))
    dataset, properties = config.build(["TS", "sst"], IntSchedule.from_constant(2))
    assert isinstance(dataset, TimeAugmentDataset)
    # the ocean's mask_2d would mask every 2D atmosphere output
    assert properties.spatial_mask_provider.get_mask_tensor_for("TS") is None
    assert dataset.properties.spatial_mask_provider.get_mask_tensor_for("sst") is None
    source_mask = dataset.source_properties.spatial_mask_provider.get_mask_tensor_for(
        "sst"
    )
    assert source_mask is not None
    np.testing.assert_array_equal(source_mask.numpy(), ocean_mask)
    assert set(properties.variable_metadata) == {"TS", "sst"}


def test_added_names_may_not_be_base_variables(tmp_path):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    config = TimeAugmentDatasetConfig(
        base=ocean.config, source=atmosphere.config, names=["FLDS"], mode="window_mean"
    )
    colliding = dataclasses.replace(
        config, base=dataclasses.replace(ocean.config, rename={"sst": "FLDS"})
    )
    with pytest.raises(ValueError, match="also variables of the base"):
        colliding.build(["FLDS"], IntSchedule.from_constant(1))


def test_added_names_must_be_in_the_source(tmp_path):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    ice = write_end_stamped_netcdfs(
        tmp_path / "ice", ["ice_frac"], _FIVE_DAYS, n_records=8
    )
    config = TimeAugmentDatasetConfig(
        base=dataclasses.replace(atmosphere.config, subset=TimeSlice("2000-01-06")),
        source=MergeNoConcatDatasetConfig(merge=[ocean.config, ice.config]),
        names=["sst", "not_there"],
        mode="hold",
    )
    with pytest.raises(ValueError, match="not_there"):
        config.build(["TS", "sst", "not_there"], IntSchedule.from_constant(2))


def test_unrequested_names_build_the_base_alone(tmp_path):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    config = TimeAugmentDatasetConfig(
        base=ocean.config, source=atmosphere.config, names=["FLDS"], mode="window_mean"
    )
    dataset, _ = config.build(["sst"], IntSchedule.from_constant(2))
    assert not isinstance(dataset, TimeAugmentDataset)
    assert set(dataset[0][0]) == {"sst"}


def test_merged_base(tmp_path):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    ice = write_end_stamped_netcdfs(
        tmp_path / "ice", ["ice_frac"], _FIVE_DAYS, n_records=8
    )
    config = TimeAugmentDatasetConfig(
        base=MergeDatasetConfig(merge=[ocean.config, ice.config]),
        source=atmosphere.config,
        names=["FLDS"],
        mode="window_mean",
    )
    dataset, _ = config.build(["sst", "ice_frac", "FLDS"], IntSchedule.from_constant(2))
    tensors, time, _, _, _ = dataset[3]
    assert set(tensors) == {"sst", "ice_frac", "FLDS"}
    t = end_stamped_hours(time)[1]
    torch.testing.assert_close(
        tensors["FLDS"][1],
        torch.as_tensor(_window_mean_expected(atmosphere, "FLDS", t)),
    )


@pytest.mark.parametrize(
    "mode, start_stamped_ocean",
    [
        ("window_mean", False),  # source (atmosphere) start-stamped
        ("window_mean", True),  # base (ocean) start-stamped
        ("hold", False),  # base (atmosphere) start-stamped
        ("hold", True),  # source (ocean) start-stamped
    ],
)
def test_start_stamped_files_are_rejected(tmp_path, mode, start_stamped_ocean):
    ocean = write_end_stamped_netcdfs(
        tmp_path / "ocean",
        ["sst"],
        _FIVE_DAYS,
        n_records=3,
        stamp="start" if start_stamped_ocean else "end",
    )
    atmosphere = write_end_stamped_netcdfs(
        tmp_path / "atmosphere",
        ["FLDS"],
        _SIX_HOURS,
        n_records=4 * _N_PER_WINDOW,
        stamp="end" if start_stamped_ocean else "start",
    )
    if mode == "window_mean":
        config = TimeAugmentDatasetConfig(
            base=ocean.config, source=atmosphere.config, names=["FLDS"], mode=mode
        )
        names = ["sst", "FLDS"]
    else:
        config = _hold_config(ocean, atmosphere, subset=TimeSlice("2000-01-06"))
        names = ["FLDS", "sst"]
    with pytest.raises(ValueError, match="not the ends of their bounds"):
        config.build(names, IntSchedule.from_constant(1))


def test_inference_dataset_reads_by_time_slice(tmp_path):
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    # inference data is not subset, so the times before the first ocean record
    # are only rejected when they are read
    config = _hold_config(ocean, atmosphere)
    dataset = config.build_inference_dataset(
        ["TS", "sst"], IntSchedule.from_constant(1)
    )
    first = _N_PER_WINDOW - 1  # the time of the first ocean record
    tensors, time, _, _, _ = dataset.get_sample_by_time_slice(
        slice(first, first + 2 * _N_PER_WINDOW + 1)
    )
    for j, t in enumerate(end_stamped_hours(time)):
        np.testing.assert_array_equal(tensors["sst"][j].numpy(), ocean.held("sst", t))
    np.testing.assert_array_equal(
        tensors["TS"].numpy(),
        atmosphere.data["TS"][first : first + 2 * _N_PER_WINDOW + 1],
    )
    with pytest.raises(ValueError, match="does not cover"):
        dataset.get_sample_by_time_slice(slice(0, 2))


def test_a_concatenated_base_is_rejected(tmp_path):
    """One source serves every member of a concatenated base, which would pair
    each ensemble member with one member's added fields."""
    ocean, atmosphere = _ocean_and_atmosphere(tmp_path)
    second_member = write_end_stamped_netcdfs(
        tmp_path / "ocean_member_2", ["sst"], _FIVE_DAYS, n_records=8
    )
    concat = {
        "concat": [
            {"data_path": data.config.data_path} for data in (ocean, second_member)
        ]
    }
    config = {
        "source": {"data_path": atmosphere.config.data_path},
        "names": ["FLDS"],
        "mode": "window_mean",
    }
    with pytest.raises(dacite.UnionMatchError):
        dacite.from_dict(
            TimeAugmentDatasetConfig,
            {**config, "base": concat},
            config=dacite.Config(strict=True),
        )
    with pytest.raises(ValueError, match="may not be concatenated"):
        dacite.from_dict(
            TimeAugmentDatasetConfig,
            {**config, "base": {"merge": [concat]}},
            config=dacite.Config(strict=True),
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"names": []}, "may not be empty"),
        ({"names": ["a", "a"]}, "duplicates"),
        ({"mode": "nearest"}, "must be 'window_mean' or 'hold'"),
        (
            {"source": XarrayDataConfig(data_path="x", subset=TimeSlice("2000-01-01"))},
            "may not be subset",
        ),
        (
            {"source": XarrayDataConfig(data_path="x", infer_timestep=False)},
            "source must have infer_timestep",
        ),
        (
            {"base": XarrayDataConfig(data_path="x", infer_timestep=False)},
            "base must have infer_timestep",
        ),
        (
            {
                "base": MergeDatasetConfig(
                    merge=[ConcatDatasetConfig(concat=[XarrayDataConfig("x")])]
                )
            },
            "may not be concatenated",
        ),
    ],
)
def test_config_validation(kwargs, match):
    defaults = dict(
        base=XarrayDataConfig(data_path="b"),
        source=XarrayDataConfig(data_path="s"),
        names=["a"],
        mode="hold",
    )
    with pytest.raises(ValueError, match=match):
        TimeAugmentDatasetConfig(**{**defaults, **kwargs})


def _surface_fractions(**kwargs) -> HeldSurfaceFractionsConfig:
    return HeldSurfaceFractionsConfig(
        **{
            "land_fraction_name": "LANDFRAC",
            "ocean_fraction_name": "OCNFRAC",
            "sea_ice_fraction_name": "ocean_sea_ice_fraction",
            "sea_ice_fraction_name_in_atmosphere": "ICEFRAC",
            **kwargs,
        }
    )


def _surface_hold_config(data: SurfaceExchangeData, **kwargs):
    # atmosphere times before the first ocean record have nothing to hold
    return TimeAugmentDatasetConfig(
        base=dataclasses.replace(
            data.atmosphere.config, subset=TimeSlice("2000-01-06")
        ),
        source=data.ocean.config,
        names=SURFACE_EXCHANGE_OCEAN_NAMES,
        mode="hold",
        surface_fractions=_surface_fractions(**kwargs),
    )


_SURFACE_NAMES = ["TS", "LANDFRAC", "OCNFRAC", "ICEFRAC", "sst"]


def test_hold_surface_fractions_partition_each_cell(tmp_path):
    """The base's land fraction and the held sea-ice concentration give a
    partition that sums to one, with the cells off the ocean's mask as land;
    it replaces the base's EAM fractions, and the held fields are 0 off the
    mask."""
    data = write_surface_exchange_netcdfs(tmp_path, n_windows=3)
    dataset, properties = _surface_hold_config(data).build(
        _SURFACE_NAMES, IntSchedule.from_constant(_N_PER_WINDOW + 1)
    )
    assert set(properties.variable_metadata) == set(_SURFACE_NAMES)
    off = torch.as_tensor(data.mask) == 0
    on = ~off
    for idx in (0, _N_PER_WINDOW - 1):
        tensors, time, _, _, _ = dataset[idx]
        # the sea ice is read for the partition but was not requested
        assert set(tensors) == set(_SURFACE_NAMES)
        for j, t in enumerate(end_stamped_hours(time)):
            land = torch.as_tensor(data.atmosphere.held("LANDFRAC", t))
            ice = torch.as_tensor(data.ocean.held("ocean_sea_ice_fraction", t))
            sst = torch.as_tensor(data.ocean.held("sst", t))
            fractions = [
                tensors[name][j] for name in ("LANDFRAC", "OCNFRAC", "ICEFRAC")
            ]
            total = sum(fractions)
            torch.testing.assert_close(total, torch.ones_like(total))
            assert torch.all(fractions[0][off] == 1)
            assert torch.all(fractions[1][off] == 0)
            assert torch.all(fractions[2][off] == 0)
            assert torch.all(tensors["sst"][j][off] == 0)
            torch.testing.assert_close(fractions[0][on], land[on])
            torch.testing.assert_close(fractions[1][on], ((1 - ice) * (1 - land))[on])
            torch.testing.assert_close(fractions[2][on], (ice * (1 - land))[on])
            torch.testing.assert_close(tensors["sst"][j][on], sst[on])
            np.testing.assert_array_equal(
                tensors["TS"][j].numpy(), data.atmosphere.held("TS", t)
            )


def test_hold_surface_fractions_without_an_atmosphere_sea_ice_name(tmp_path):
    """As in the coupler, the cell fraction then replaces the held sea ice."""
    data = write_surface_exchange_netcdfs(tmp_path, n_windows=2)
    config = _surface_hold_config(data, sea_ice_fraction_name_in_atmosphere=None)
    names = ["LANDFRAC", "OCNFRAC", "ocean_sea_ice_fraction", "sst"]
    dataset, _ = config.build(names, IntSchedule.from_constant(2))
    tensors = dataset[0][0]
    assert set(tensors) == set(names)
    total = tensors["LANDFRAC"] + tensors["OCNFRAC"] + tensors["ocean_sea_ice_fraction"]
    torch.testing.assert_close(total, torch.ones_like(total))


def test_hold_surface_fractions_replace_the_land_fraction_alone(tmp_path):
    """Requesting only the land fraction still gives the partition's."""
    data = write_surface_exchange_netcdfs(tmp_path, n_windows=2)
    dataset, _ = _surface_hold_config(data).build(
        ["TS", "LANDFRAC"], IntSchedule.from_constant(2)
    )
    tensors = dataset[0][0]
    assert set(tensors) == {"TS", "LANDFRAC"}
    assert torch.all(tensors["LANDFRAC"][:, torch.as_tensor(data.mask) == 0] == 1)


def test_hold_surface_fractions_inference_dataset(tmp_path):
    data = write_surface_exchange_netcdfs(tmp_path, n_windows=3)
    config = _surface_hold_config(data)
    training, _ = config.build(_SURFACE_NAMES, IntSchedule.from_constant(3))
    # inference data is not subset
    inference = dataclasses.replace(
        config, base=data.atmosphere.config
    ).build_inference_dataset(_SURFACE_NAMES, IntSchedule.from_constant(3))
    first = _N_PER_WINDOW - 1  # the time of the first ocean record
    tensors = inference.get_sample_by_time_slice(slice(first, first + 3))[0]
    expected = training[0][0]
    assert set(tensors) == set(expected)
    for name in _SURFACE_NAMES:
        assert torch.equal(tensors[name], expected[name])


def test_hold_surface_fractions_need_a_source_mask(tmp_path):
    data = write_surface_exchange_netcdfs(tmp_path, n_windows=2)
    unmasked = write_end_stamped_netcdfs(
        tmp_path / "unmasked",
        SURFACE_EXCHANGE_OCEAN_NAMES,
        _FIVE_DAYS,
        n_records=2,
        n_lat=6,
        n_lon=8,
    )
    config = dataclasses.replace(_surface_hold_config(data), source=unmasked.config)
    with pytest.raises(ValueError, match="no spatial mask for 'sst'"):
        config.build(["TS", "OCNFRAC"], IntSchedule.from_constant(2))


def test_hold_surface_fractions_override_only_their_own_names(tmp_path):
    """The base's OCNFRAC and ICEFRAC are replaced, but a held field may still
    not share a base variable's name."""
    data = write_surface_exchange_netcdfs(tmp_path, n_windows=2)
    config = _surface_hold_config(data)
    assert isinstance(config.base, XarrayDataConfig)
    colliding = dataclasses.replace(
        config, base=dataclasses.replace(config.base, rename={"TS": "sst"})
    )
    with pytest.raises(ValueError, match="also variables of the base"):
        colliding.build(["sst", "OCNFRAC"], IntSchedule.from_constant(2))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"mode": "window_mean"}, "needs mode 'hold'"),
        ({"names": ["sst"]}, "'ocean_sea_ice_fraction' must be one of the added"),
        ({"names": ["ocean_sea_ice_fraction"]}, "'sst' must be one of the added"),
        (
            {"names": SURFACE_EXCHANGE_OCEAN_NAMES + ["OCNFRAC"]},
            r"fractions \['OCNFRAC'\] may not also be added",
        ),
    ],
)
def test_surface_fractions_config_validation(kwargs, match):
    defaults = dict(
        base=XarrayDataConfig(data_path="b"),
        source=XarrayDataConfig(data_path="s"),
        names=SURFACE_EXCHANGE_OCEAN_NAMES,
        mode="hold",
        surface_fractions=_surface_fractions(),
    )
    with pytest.raises(ValueError, match=match):
        TimeAugmentDatasetConfig(**{**defaults, **kwargs})


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"sea_ice_fraction_name": "ICEFRAC"}, "must be registered"),
        ({"ocean_fraction_name": "LANDFRAC"}, "distinct"),
        ({"sea_ice_fraction_name_in_atmosphere": "OCNFRAC"}, "distinct"),
        ({"sea_surface_temperature_name": "OCNFRAC"}, "may not be a fraction"),
    ],
)
def test_held_surface_fractions_config_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _surface_fractions(**kwargs)
