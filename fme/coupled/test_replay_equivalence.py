"""Replay equivalence: each model receives the same inputs in a coupled run as
in standalone training on the raw files of the other model.

Two coupled windows are run on synthetic raw files with replay models whose
predictions are the raw records, so the coupled run reproduces the files and
what each model receives can be compared with what the standalone path builds
from the same files: TimeAugmentDatasetConfig in hold mode with surface
fractions plus the rollout initial-condition blend for the atmosphere, and in
window_mean mode for the ocean's atmosphere forcings.

The atmosphere receives the same inputs in both modes except at the time L
that ends a coupled window, where the coupler has two ocean records (see
TimeAugmentDataset):

- The output at L, the last of the window, is prescribed with the window's
  ocean record in the coupler and with the next record in standalone.
- The next window's initial condition is that output, prescribed again with the
  next record (_prescribe_ic_sst), so it carries the old record where the new
  prescription does not overwrite it, while standalone blends the raw state once.
  With interpolate, the coupled initial condition minus the standalone one is
  f_old * (1 - f_new) * (S_old - g) at every cell, where g is the atmosphere's
  unprescribed output at L, S_old the old SST and f_old, f_new the old and new
  ocean fractions (f * (1 - f) * (S_old - g) when the ocean fraction does not
  change). Without interpolate it is S_old - g where the old fraction rounds to
  1 and the new one to 0, and 0 elsewhere: it vanishes only if no cell's ocean
  fraction crosses 0.5 between the two windows.
"""

import dataclasses
import datetime
from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import pytest
import torch

from fme.ace.data_loading.batch_data import BatchData, PrognosticState
from fme.ace.stepper import Stepper
from fme.core.coordinates import NullVerticalCoordinate
from fme.core.dataset.schedule import IntSchedule
from fme.core.dataset.testing import (
    SURFACE_EXCHANGE_OCEAN_NAMES,
    SurfaceExchangeData,
    end_stamped_hours,
    write_surface_exchange_netcdfs,
)
from fme.core.dataset.time import TimeSlice
from fme.core.dataset.time_augment import (
    HeldSurfaceFractionsConfig,
    TimeAugmentDatasetConfig,
)
from fme.core.dataset.xarray import XarrayDataset
from fme.core.optimization import NullOptimization
from fme.core.registry.module import ModuleSelector
from fme.core.typing_ import TensorDict

from .data_loading.batch_data import CoupledBatchData, CoupledPrognosticState
from .data_loading.data_typing import CoupledVerticalCoordinate
from .stepper import CoupledOceanFractionConfig, CoupledStepper
from .test_stepper import N_LAT, N_LON, CoupledDatasetInfoBuilder, get_stepper_config

_SIX_HOURS = 6
_FIVE_DAYS = 120
_N_INNER = _FIVE_DAYS // _SIX_HOURS
_N_WINDOWS = 2
# the ocean fields the coupler hands the atmosphere, under the atmosphere's names
_OCEAN_SUPPLIED = ["sst", "LANDFRAC", "OCNFRAC", "ICEFRAC"]
_ATMOSPHERE_IN = ["TS", "FLDS", "LANDFRAC", "OCNFRAC", "ICEFRAC", "TS_next"]
_ATMOSPHERE_OUT = ["TS", "FLDS"]
_OCEAN_IN = SURFACE_EXCHANGE_OCEAN_NAMES + ["FLDS"]
_TS = _ATMOSPHERE_IN.index("TS")
_ATOL = 1e-6


class _Recorder(torch.nn.Module):
    """Records each network input and returns the given channels."""

    def __init__(self, output_channels: list[int]):
        super().__init__()
        self.output_channels = output_channels
        self.inputs: list[torch.Tensor] = []

    def forward(self, x):
        self.inputs.append(x.clone())
        return x[:, self.output_channels]


@dataclasses.dataclass
class _Received:
    """What one call of a component's get_prediction_generator receives."""

    initial_condition: TensorDict
    forcing: TensorDict


def _spy(stepper: Stepper, calls: list[_Received]) -> Callable:
    get_prediction_generator = stepper.get_prediction_generator

    def spy(
        initial_condition: PrognosticState, forcing_data: BatchData, *args, **kwargs
    ):
        calls.append(
            _Received(
                initial_condition={
                    k: v.clone()
                    for k, v in initial_condition.as_batch_data().data.items()
                },
                forcing={k: v.clone() for k, v in forcing_data.data.items()},
            )
        )
        return get_prediction_generator(
            initial_condition, forcing_data, *args, **kwargs
        )

    return spy


def _write_data(tmp_path) -> SurfaceExchangeData:
    rng = np.random.default_rng(1)
    n_records = (_N_WINDOWS + 1) * _N_INNER
    ts = rng.uniform(250.0, 310.0, size=(n_records, N_LAT, N_LON))
    # the replay atmosphere predicts TS from TS_next, the next record of TS
    ts_next = np.concatenate([ts[1:], ts[-1:]])
    return write_surface_exchange_netcdfs(
        tmp_path,
        n_windows=_N_WINDOWS + 1,
        atmosphere_names=["FLDS", "TS_next"],
        atmosphere_values={"TS": ts, "TS_next": ts_next},
        n_lat=N_LAT,
        n_lon=N_LON,
    )


def _get_coupler(
    interpolate: bool, data: SurfaceExchangeData, ocean: XarrayDataset
) -> CoupledStepper:
    config = get_stepper_config(
        ocean_in_names=_OCEAN_IN,
        ocean_out_names=SURFACE_EXCHANGE_OCEAN_NAMES,
        atmosphere_in_names=_ATMOSPHERE_IN,
        atmosphere_out_names=_ATMOSPHERE_OUT,
        sfc_temp_name_in_atmosphere_data="TS",
        ocean_fraction_name="OCNFRAC",
        # the ocean predicts the raw records: its outputs are prescribed
        ocean_builder=ModuleSelector(
            type="prebuilt", config={"module": _Recorder([0, 1])}
        ),
        # the atmosphere's unprescribed TS is the next raw record and its FLDS
        # is prescribed: its outputs are the raw records before the SST
        # prescription
        atmosphere_builder=ModuleSelector(
            type="prebuilt",
            config={
                "module": _Recorder(
                    [_ATMOSPHERE_IN.index("TS_next"), _ATMOSPHERE_IN.index("FLDS")]
                )
            },
        ),
        ocean_timedelta="5D",
        atmosphere_timedelta="6h",
        ocean_fraction_prediction=CoupledOceanFractionConfig(
            sea_ice_fraction_name="ocean_sea_ice_fraction",
            land_fraction_name="LANDFRAC",
            sea_ice_fraction_name_in_atmosphere="ICEFRAC",
            land_off_ocean_mask=True,
        ),
        ocean_prescribed_prognostic_names=SURFACE_EXCHANGE_OCEAN_NAMES,
        atmosphere_prescribed_prognostic_names=["FLDS"],
        ocean_next_step_forcing_names=["FLDS"],
        atmosphere_sea_surface_temperature_name="sst",
        atmosphere_interpolate_sst=interpolate,
    )
    return config.get_stepper(
        CoupledDatasetInfoBuilder(
            vcoord=CoupledVerticalCoordinate(
                ocean=NullVerticalCoordinate(), atmosphere=NullVerticalCoordinate()
            ),
            ocean_timestep=datetime.timedelta(hours=_FIVE_DAYS),
            atmos_timestep=datetime.timedelta(hours=_SIX_HOURS),
            ocean_spatial_mask_provider=ocean.properties.spatial_mask_provider,
        ).dataset_info
    )


def _recorded_inputs(stepper: Stepper) -> list[torch.Tensor]:
    module = stepper.modules[0].module  # the module is wrapped
    assert isinstance(module, _Recorder)
    return module.inputs


def _prescribe(
    interpolate: bool, fraction: torch.Tensor, sst: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """OceanConfig's prescription of the SST on the surface temperature."""
    if interpolate:
        return fraction * sst + (1 - fraction) * other
    return torch.where(torch.round(fraction).to(int) == 1, sst, other)


def _assert_equal(actual: torch.Tensor, expected: torch.Tensor):
    torch.testing.assert_close(
        actual, expected, atol=_ATOL, rtol=0, equal_nan=True, check_device=False
    )


@pytest.mark.parametrize("interpolate", [False, True])
def test_coupled_inputs_equal_standalone_inputs(tmp_path, interpolate: bool):
    data = _write_data(tmp_path)
    ocean_files = XarrayDataset(
        data.ocean.config, SURFACE_EXCHANGE_OCEAN_NAMES, IntSchedule.from_constant(1)
    )
    coupler = _get_coupler(interpolate, data, ocean_files)
    atmosphere, ocean = coupler.atmosphere, coupler.ocean

    # the coupled run, from the first ocean record
    first = _N_INNER - 1  # the atmosphere record at the first ocean time
    atmosphere_names = coupler.config.get_evaluation_window_data_requirements(
        n_coupled_steps=_N_WINDOWS
    ).atmosphere_requirements.names
    atmosphere_files = XarrayDataset(
        data.atmosphere.config, atmosphere_names, IntSchedule.from_constant(1)
    )
    coupled_data = CoupledBatchData(
        ocean_data=BatchData.from_sample_tuples(
            [ocean_files.get_sample_by_time_slice(slice(0, _N_WINDOWS + 1))]
        ),
        atmosphere_data=BatchData.from_sample_tuples(
            [
                atmosphere_files.get_sample_by_time_slice(
                    slice(first, first + _N_WINDOWS * _N_INNER + 1)
                )
            ]
        ),
    ).to_device()
    initial_condition = CoupledPrognosticState(
        atmosphere_data=coupled_data.atmosphere_data.get_start(
            atmosphere.prognostic_names, n_ic_timesteps=1
        ),
        ocean_data=coupled_data.ocean_data.get_start(
            ocean.prognostic_names, n_ic_timesteps=1
        ),
    )
    coupled_atmosphere: list[_Received] = []
    coupled_ocean: list[_Received] = []
    with (
        torch.no_grad(),
        patch.object(
            atmosphere,
            "get_prediction_generator",
            _spy(atmosphere, coupled_atmosphere),
        ),
        patch.object(ocean, "get_prediction_generator", _spy(ocean, coupled_ocean)),
    ):
        predictions = list(
            coupler.get_prediction_generator(
                initial_condition, coupled_data, NullOptimization()
            )
        )
    coupled_outputs = [p.data["TS"] for p in predictions if p.realm == "atmosphere"]
    coupled_atmosphere_inputs = list(_recorded_inputs(atmosphere))
    coupled_ocean_inputs = list(_recorded_inputs(ocean))
    assert len(coupled_atmosphere) == len(coupled_ocean) == _N_WINDOWS
    assert len(coupled_atmosphere_inputs) == len(coupled_outputs)
    assert len(coupled_outputs) == _N_WINDOWS * _N_INNER

    # standalone training data built from the same files
    standalone_atmosphere_data, _ = TimeAugmentDatasetConfig(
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
        atmosphere.config.get_evaluation_window_data_requirements(_N_INNER).names,
        IntSchedule.from_constant(_N_INNER + 1),
    )
    standalone_ocean_data, _ = TimeAugmentDatasetConfig(
        base=data.ocean.config,
        source=data.atmosphere.config,
        names=["FLDS"],
        mode="window_mean",
    ).build(
        _OCEAN_IN,
        IntSchedule.from_constant(2),
    )

    def ts_record(hours: int) -> torch.Tensor:
        return torch.as_tensor(data.atmosphere.held("TS", hours))

    for window in range(_N_WINDOWS):
        coupled = coupled_atmosphere[window]
        sample = standalone_atmosphere_data[window * _N_INNER]
        hours = end_stamped_hours(sample[1])
        assert hours[0] == data.ocean.hours[window]
        batch = BatchData.from_sample_tuples([sample]).to_device()
        standalone: list[_Received] = []
        n_recorded = len(_recorded_inputs(atmosphere))
        with (
            torch.no_grad(),
            patch.object(
                atmosphere,
                "get_prediction_generator",
                _spy(atmosphere, standalone),
            ),
        ):
            output, _ = atmosphere.predict(
                batch.get_start(atmosphere.prognostic_names, n_ic_timesteps=1), batch
            )
        standalone_inputs = _recorded_inputs(atmosphere)[n_recorded:]
        received = standalone[0]

        # the forcings, at every input time of the window
        assert set(received.forcing) <= set(coupled.forcing)
        assert set(_OCEAN_SUPPLIED) <= set(received.forcing)
        for name, tensor in received.forcing.items():
            _assert_equal(coupled.forcing[name][:, :_N_INNER], tensor[:, :_N_INNER])
            # at L, which ends the window, the coupler still holds the window's
            # ocean record, used only for the output prescription at L (the
            # land fraction is static, so its partition is that of the time
            # before)
            boundary = -2 if name in _OCEAN_SUPPLIED else -1
            _assert_equal(coupled.forcing[name][:, -1], tensor[:, boundary])

        # the network inputs, except the surface temperature of the window's
        # initial condition (checked below)
        window_inputs = coupled_atmosphere_inputs[
            window * _N_INNER : (window + 1) * _N_INNER
        ]
        assert len(standalone_inputs) == len(window_inputs) == _N_INNER
        for step, (coupled_x, standalone_x) in enumerate(
            zip(window_inputs, standalone_inputs)
        ):
            if step == 0:
                coupled_x = torch.cat(
                    [coupled_x[:, :_TS], coupled_x[:, _TS + 1 :]], dim=1
                )
                standalone_x = torch.cat(
                    [standalone_x[:, :_TS], standalone_x[:, _TS + 1 :]], dim=1
                )
            _assert_equal(coupled_x, standalone_x)

        # the initial condition: standalone blends the raw state once
        fraction = received.forcing["OCNFRAC"][:, 0]
        sst = received.forcing["sst"][:, 0]
        g = ts_record(hours[0]).to(fraction.device)
        standalone_ic = received.initial_condition["TS"][:, 0]
        _assert_equal(standalone_ic, _prescribe(interpolate, fraction, sst, g))
        _assert_equal(standalone_inputs[0][:, _TS], standalone_ic)
        coupled_ic = coupled.initial_condition["TS"][:, 0]
        _assert_equal(window_inputs[0][:, _TS], coupled_ic)
        if window == 0:
            _assert_equal(coupled_ic, standalone_ic)
        else:
            # the coupler prescribes the last output of the previous window,
            # itself prescribed with the previous window's record, again
            previous = coupled_atmosphere[window - 1]
            old_fraction = previous.forcing["OCNFRAC"][:, -1]
            old_sst = previous.forcing["sst"][:, -1]
            _assert_equal(
                coupled_ic,
                _prescribe(
                    interpolate,
                    fraction,
                    sst,
                    _prescribe(interpolate, old_fraction, old_sst, g),
                ),
            )
            difference = coupled_ic.double() - standalone_ic.double()
            if interpolate:
                term = old_fraction * (1 - fraction) * (old_sst - g)
                # float32 rounding of blends of ~300 K values
                torch.testing.assert_close(difference, term.double(), atol=1e-4, rtol=0)
            else:
                crossed = (torch.round(old_fraction) == 1) & (
                    torch.round(fraction) == 0
                )
                term = torch.where(crossed, old_sst - g, 0.0)
                _assert_equal(difference, term.double())
                assert crossed.any()  # the test data exercises the term
            assert torch.any(term != 0)

        # the outputs, all equal but the last, prescribed at L with the window's
        # ocean record in the coupler and with the next one in standalone
        window_outputs = torch.stack(
            coupled_outputs[window * _N_INNER : (window + 1) * _N_INNER], dim=1
        )
        _assert_equal(window_outputs[:, :-1], output.data["TS"][:, :-1])
        g_end = ts_record(hours[-1]).to(fraction.device)
        _assert_equal(
            window_outputs[:, -1],
            _prescribe(
                interpolate,
                coupled.forcing["OCNFRAC"][:, -1],
                coupled.forcing["sst"][:, -1],
                g_end,
            ),
        )
        _assert_equal(
            output.data["TS"][:, -1],
            _prescribe(
                interpolate,
                received.forcing["OCNFRAC"][:, -1],
                received.forcing["sst"][:, -1],
                g_end,
            ),
        )

        # the ocean: its initial condition, its forcings and its network input
        coupled = coupled_ocean[window]
        ocean_sample = standalone_ocean_data[window]
        np.testing.assert_array_equal(
            end_stamped_hours(ocean_sample[1]), data.ocean.hours[window : window + 2]
        )
        ocean_batch = BatchData.from_sample_tuples([ocean_sample]).to_device()
        n_recorded = len(_recorded_inputs(ocean))
        with torch.no_grad():
            ocean.predict(
                ocean_batch.get_start(ocean.prognostic_names, n_ic_timesteps=1),
                ocean_batch,
            )
        for name in SURFACE_EXCHANGE_OCEAN_NAMES:
            _assert_equal(
                coupled.initial_condition[name], ocean_batch.data[name][:, :1]
            )
            _assert_equal(coupled.forcing[name], ocean_batch.data[name])
        # the coupler leaves the first time of a next-step forcing NaN; it is
        # not read
        assert torch.isnan(coupled.forcing["FLDS"][:, 0]).all()
        _assert_equal(coupled.forcing["FLDS"][:, 1], ocean_batch.data["FLDS"][:, 1])
        (standalone_x,) = _recorded_inputs(ocean)[n_recorded:]
        _assert_equal(coupled_ocean_inputs[window], standalone_x)

    # a standalone sample that starts inside a coupled window: its forcings
    # follow the coupled ones across the window boundary, and its blended
    # initial condition is the coupled state at that time
    offset = 7
    sample = standalone_atmosphere_data[offset]
    batch = BatchData.from_sample_tuples([sample]).to_device()
    n_first = _N_INNER - offset
    for name in received.forcing:
        tensor = batch.data[name]
        _assert_equal(
            coupled_atmosphere[0].forcing[name][:, offset:_N_INNER], tensor[:, :n_first]
        )
        _assert_equal(
            coupled_atmosphere[1].forcing[name][:, : offset + 1], tensor[:, n_first:]
        )
    mid_window_ic = atmosphere.prescribe_rollout_ic_sst(
        batch.get_start(atmosphere.prognostic_names, n_ic_timesteps=1), batch
    )
    _assert_equal(
        mid_window_ic.as_batch_data().data["TS"][:, 0], coupled_outputs[offset - 1]
    )
