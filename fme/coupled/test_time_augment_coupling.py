"""TimeAugmentDatasetConfig gives each model what the coupler does: window_mean
the ocean's atmosphere forcings, hold with surface fractions the atmosphere's
ocean fields."""

import dataclasses
import datetime
from unittest.mock import patch

import numpy as np
import torch

from fme.ace.data_loading.batch_data import BatchData
from fme.core.coordinates import NullVerticalCoordinate
from fme.core.dataset.schedule import IntSchedule
from fme.core.dataset.testing import (
    SURFACE_EXCHANGE_OCEAN_NAMES,
    end_stamped_hours,
    write_end_stamped_netcdfs,
    write_surface_exchange_netcdfs,
)
from fme.core.dataset.time import TimeSlice
from fme.core.dataset.time_augment import (
    HeldSurfaceFractionsConfig,
    TimeAugmentDatasetConfig,
)
from fme.core.dataset.xarray import XarrayDataset
from fme.core.optimization import NullOptimization
from fme.core.typing_ import TensorDict

from .data_loading.batch_data import CoupledBatchData, CoupledPrognosticState
from .data_loading.data_typing import CoupledVerticalCoordinate
from .stepper import CoupledOceanFractionConfig
from .test_stepper import CoupledDatasetInfoBuilder, get_stepper_config

_SIX_HOURS = 6
_FIVE_DAYS = 120
_N_PER_WINDOW = _FIVE_DAYS // _SIX_HOURS
_N_COUPLED_STEPS = 2


def test_window_mean_matches_the_coupled_ocean_forcing(tmp_path):
    """Replay EAM records through the coupler and compare the next-step forcing
    it hands the ocean with the window_mean the ocean trains on.

    FLDS is a prescribed atmosphere prognostic, so each atmosphere output is the
    EAM record stamped at that output's time: the atmosphere outputs are the
    records, and only the coupler's time alignment is tested.
    """
    n_windows = _N_COUPLED_STEPS + 1
    ocean = write_end_stamped_netcdfs(
        tmp_path / "ocean", ["sst"], _FIVE_DAYS, n_records=n_windows, n_lat=5, n_lon=5
    )
    atmosphere = write_end_stamped_netcdfs(
        tmp_path / "atmosphere",
        ["surface_temperature", "ocean_fraction", "FLDS"],
        _SIX_HOURS,
        n_records=n_windows * _N_PER_WINDOW,
        records_per_file=31,
        n_lat=5,
        n_lon=5,
    )
    n_ocean_times = _N_COUPLED_STEPS + 1
    ocean_dataset, _ = TimeAugmentDatasetConfig(
        base=ocean.config,
        source=atmosphere.config,
        names=["FLDS"],
        mode="window_mean",
    ).build(["sst", "FLDS"], IntSchedule.from_constant(n_ocean_times))
    ocean_item = ocean_dataset[0]
    ocean_hours = end_stamped_hours(ocean_item[1])
    # the coupled atmosphere window covers the same times, at 6 h
    first = int(np.flatnonzero(atmosphere.hours == ocean_hours[0])[0])
    n_atmosphere_times = _N_COUPLED_STEPS * _N_PER_WINDOW + 1
    atmosphere_item = XarrayDataset(
        atmosphere.config,
        ["surface_temperature", "ocean_fraction", "FLDS"],
        IntSchedule.from_constant(1),
    ).get_sample_by_time_slice(slice(first, first + n_atmosphere_times))
    np.testing.assert_array_equal(
        end_stamped_hours(atmosphere_item[1])[::_N_PER_WINDOW], ocean_hours
    )
    data = CoupledBatchData(
        ocean_data=BatchData.from_sample_tuples([ocean_item]),
        atmosphere_data=BatchData.from_sample_tuples([atmosphere_item]),
    ).to_device()

    config = get_stepper_config(
        ocean_in_names=["sst", "FLDS"],
        ocean_out_names=["sst"],
        atmosphere_in_names=["surface_temperature", "ocean_fraction", "FLDS"],
        atmosphere_out_names=["surface_temperature", "FLDS"],
        ocean_timedelta="5D",
        atmosphere_timedelta="6h",
        atmosphere_prescribed_prognostic_names=["FLDS"],
        ocean_next_step_forcing_names=["FLDS"],
    )
    coupler = config.get_stepper(
        CoupledDatasetInfoBuilder(
            vcoord=CoupledVerticalCoordinate(
                ocean=NullVerticalCoordinate(), atmosphere=NullVerticalCoordinate()
            ),
            ocean_timestep=datetime.timedelta(hours=_FIVE_DAYS),
            atmos_timestep=datetime.timedelta(hours=_SIX_HOURS),
        ).dataset_info
    )
    assert coupler.n_inner_steps == _N_PER_WINDOW
    ic = CoupledPrognosticState(
        atmosphere_data=data.atmosphere_data.get_start(
            coupler.atmosphere.prognostic_names, n_ic_timesteps=1
        ),
        ocean_data=data.ocean_data.get_start(
            coupler.ocean.prognostic_names, n_ic_timesteps=1
        ),
    )
    ocean_forcings: list[TensorDict] = []
    get_ocean_forcings = coupler._get_ocean_forcings

    def _record_ocean_forcings(*args, **kwargs):
        forcings = get_ocean_forcings(*args, **kwargs)
        ocean_forcings.append(forcings)
        return forcings

    with patch.object(coupler, "_get_ocean_forcings", _record_ocean_forcings):
        for _ in coupler.get_prediction_generator(ic, data, NullOptimization()):
            pass

    assert len(ocean_forcings) == _N_COUPLED_STEPS
    expected = data.ocean_data.data["FLDS"]
    for i, forcings in enumerate(ocean_forcings):
        # a next-step forcing for the step from ocean time i to i + 1
        assert torch.isnan(forcings["FLDS"][:, 0]).all()
        torch.testing.assert_close(forcings["FLDS"][:, 1], expected[:, i + 1])


_FRACTION_NAMES = ["LANDFRAC", "OCNFRAC", "ICEFRAC"]


def test_hold_surface_fractions_are_bit_identical_to_the_coupler(tmp_path):
    """For the same raw files, the fractions and the filled ocean fields the
    coupler hands the atmosphere in a window equal, bit for bit, what the hold
    dataset with surface fractions gives standalone atmosphere training at
    each input time of that window."""
    data = write_surface_exchange_netcdfs(tmp_path, n_windows=3, n_lat=5, n_lon=5)
    ocean = XarrayDataset(
        data.ocean.config, SURFACE_EXCHANGE_OCEAN_NAMES, IntSchedule.from_constant(1)
    )
    atmosphere = XarrayDataset(
        data.atmosphere.config, ["TS", "LANDFRAC"], IntSchedule.from_constant(1)
    )
    config = get_stepper_config(
        ocean_in_names=SURFACE_EXCHANGE_OCEAN_NAMES,
        ocean_out_names=SURFACE_EXCHANGE_OCEAN_NAMES,
        atmosphere_in_names=["TS", *_FRACTION_NAMES],
        atmosphere_out_names=["TS"],
        sfc_temp_name_in_atmosphere_data="TS",
        ocean_fraction_name="OCNFRAC",
        ocean_timedelta="5D",
        atmosphere_timedelta="6h",
        ocean_fraction_prediction=CoupledOceanFractionConfig(
            sea_ice_fraction_name="ocean_sea_ice_fraction",
            land_fraction_name="LANDFRAC",
            sea_ice_fraction_name_in_atmosphere="ICEFRAC",
            land_off_ocean_mask=True,
        ),
        atmosphere_sea_surface_temperature_name="sst",
    )
    coupler = config.get_stepper(
        CoupledDatasetInfoBuilder(
            vcoord=CoupledVerticalCoordinate(
                ocean=NullVerticalCoordinate(), atmosphere=NullVerticalCoordinate()
            ),
            ocean_timestep=datetime.timedelta(hours=_FIVE_DAYS),
            atmos_timestep=datetime.timedelta(hours=_SIX_HOURS),
            ocean_spatial_mask_provider=ocean.properties.spatial_mask_provider,
        ).dataset_info
    )
    standalone, _ = TimeAugmentDatasetConfig(
        # atmosphere times before the first ocean record have nothing to hold
        base=dataclasses.replace(
            data.atmosphere.config, subset=TimeSlice("2000-01-06")
        ),
        source=data.ocean.config,
        names=SURFACE_EXCHANGE_OCEAN_NAMES,
        mode="hold",
        surface_fractions=HeldSurfaceFractionsConfig(
            land_fraction_name="LANDFRAC",
            ocean_fraction_name="OCNFRAC",
            sea_ice_fraction_name="ocean_sea_ice_fraction",
            sea_ice_fraction_name_in_atmosphere="ICEFRAC",
        ),
    ).build(
        ["TS", *_FRACTION_NAMES, "sst"], IntSchedule.from_constant(_N_PER_WINDOW + 1)
    )
    for window in range(2):
        # the atmosphere window from ocean time L_window to L_window+1
        first = (window + 1) * _N_PER_WINDOW - 1
        atmosphere_window = atmosphere.get_sample_by_time_slice(
            slice(first, first + _N_PER_WINDOW + 1)
        )
        ocean_state = ocean.get_sample_by_time_slice(slice(window, window + 1))
        coupled = coupler._get_atmosphere_forcings(
            BatchData.from_sample_tuples([atmosphere_window]).to_device().data,
            BatchData.from_sample_tuples([ocean_state]).to_device().data,
        )
        tensors, time, _, _, _ = standalone[window * _N_PER_WINDOW]
        np.testing.assert_array_equal(
            end_stamped_hours(time), end_stamped_hours(atmosphere_window[1])
        )
        for name in [*_FRACTION_NAMES, "sst"]:
            received = coupled[name][0].cpu()
            assert torch.equal(received[:_N_PER_WINDOW], tensors[name][:_N_PER_WINDOW])
            # the time that ends the window still has the window's ocean
            # record in the coupler, and the next window's in the dataset
            assert torch.equal(received[-1], tensors[name][-2])
