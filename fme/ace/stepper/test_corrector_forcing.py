"""Corrector-only forcings: loaded for the corrector, never a network input."""

import dataclasses
import datetime

import numpy as np
import pytest
import torch
import xarray as xr

from fme.ace.data_loading.batch_data import BatchData
from fme.ace.stepper.single_module import StepperConfig
from fme.core.coordinates import DepthCoordinate, LatLonCoordinates
from fme.core.device import get_device
from fme.core.ocean_data import OceanData
from fme.core.registry.corrector import CorrectorSelector
from fme.core.registry.module import ModuleSelector
from fme.core.spatial_mask_provider import SpatialMaskProvider
from fme.core.step import SingleModuleStepConfig, StepSelector
from fme.core.testing import get_dataset_info, trivial_network_and_loss_normalization

DEVICE = get_device()
SHAPE = (4, 8)
TIMESTEP = datetime.timedelta(days=5)
OUT_NAMES = ["thetao_0", "thetao_1"]
IN_NAMES = OUT_NAMES + ["sea_surface_fraction"]


class _Warm(torch.nn.Module):
    """Returns the two temperature channels plus a constant, recording the
    number of input channels on the class (the config copies the module)."""

    n_input_channels: int | None = None

    def forward(self, x):
        type(self).n_input_channels = x.shape[-3]
        return x[..., :2, :, :] + 0.1


def _step_config(module: torch.nn.Module, **kwargs) -> SingleModuleStepConfig:
    return SingleModuleStepConfig(
        builder=ModuleSelector(type="prebuilt", config={"module": module}),
        in_names=IN_NAMES,
        out_names=OUT_NAMES,
        # no normalization statistics for hfds
        normalization=trivial_network_and_loss_normalization(IN_NAMES),
        **kwargs,
    )


def _stepper_config(module: torch.nn.Module, **kwargs) -> StepperConfig:
    return StepperConfig(
        step=StepSelector(
            type="single_module",
            config=dataclasses.asdict(_step_config(module, **kwargs)),
        )
    )


def _ohc_corrector() -> CorrectorSelector:
    return CorrectorSelector(
        type="ocean_corrector",
        config={"ocean_heat_content_correction": {"method": "scaled_temperature"}},
    )


def _depth() -> DepthCoordinate:
    return DepthCoordinate(
        torch.tensor([0.0, 10.0, 30.0], device=DEVICE),
        torch.ones(*SHAPE, 2, device=DEVICE),
    )


def _dataset_info():
    return get_dataset_info(
        img_shape=SHAPE,
        spatial_mask_provider=SpatialMaskProvider(
            {"mask_2d": torch.ones(*SHAPE, device=DEVICE)}
        ),
        vertical_coordinate=_depth(),
        horizontal_coordinate=LatLonCoordinates(
            lat=torch.zeros(SHAPE[0], device=DEVICE),
            lon=torch.zeros(SHAPE[1], device=DEVICE),
        ),
        timestep=TIMESTEP,
    )


def _data(n_steps: int):
    torch.manual_seed(0)
    n_samples = 2
    time = xr.DataArray(
        np.stack(
            n_samples
            * [xr.date_range("2000", freq="5D", periods=n_steps + 1, use_cftime=True)]
        ),
        dims=["sample", "time"],
    )
    s = 0.5 + 0.5 * torch.rand(n_samples, 1, *SHAPE, device=DEVICE)
    # a distinct flux in every window: 0, 100, 200, ... W/m2
    hfds = torch.stack(
        [
            100.0 * i + torch.randn(n_samples, *SHAPE, device=DEVICE)
            for i in range(n_steps + 1)
        ],
        dim=1,
    )
    forcing = BatchData.new_on_device(
        data={
            "sea_surface_fraction": s.expand(-1, n_steps + 1, -1, -1).clone(),
            "hfds": hfds,
            # placeholders, as the forcing window holds them
            "thetao_0": torch.zeros(n_samples, n_steps + 1, *SHAPE, device=DEVICE),
            "thetao_1": torch.zeros(n_samples, n_steps + 1, *SHAPE, device=DEVICE),
        },
        time=time,
        labels=None,
    )
    ic = BatchData.new_on_device(
        data={
            "thetao_0": 15.0 + torch.rand(n_samples, 1, *SHAPE, device=DEVICE),
            "thetao_1": 5.0 + torch.rand(n_samples, 1, *SHAPE, device=DEVICE),
        },
        time=time.isel(time=[0]),
        labels=None,
    ).get_start(prognostic_names=OUT_NAMES, n_ic_timesteps=1)
    return ic, forcing, s[:, 0], hfds


def _global_heat_content(data, s):
    h = OceanData(data, _depth()).ocean_heat_content
    return (s * h).mean(dim=(-2, -1))


def test_corrector_forcing_is_loaded_but_not_a_network_input():
    _Warm.n_input_channels = None
    config = _stepper_config(
        _Warm(),
        corrector=CorrectorSelector(type="ocean_corrector", config={}),
        corrector_forcing_names=["hfds"],
    )
    assert "hfds" in config.input_names
    assert "hfds" not in config.output_names
    requirements = config.get_forcing_window_data_requirements(n_forward_steps=2)
    assert "hfds" in requirements.names
    stepper = config.get_stepper(_dataset_info())
    ic, forcing, _, _ = _data(n_steps=2)
    stepper.predict(ic, forcing)
    assert _Warm.n_input_channels == len(IN_NAMES)


@pytest.mark.parametrize("next_step", [True, False])
def test_heat_content_follows_corrector_forcing_window(next_step: bool):
    """With hfds also a next-step forcing the corrector closes each step's
    budget with the flux of the window the step ends (the target window);
    otherwise with the window it starts from."""
    n_steps = 3
    config = _stepper_config(
        _Warm(),
        corrector=_ohc_corrector(),
        corrector_forcing_names=["hfds"],
        next_step_forcing_names=["hfds"] if next_step else [],
    )
    stepper = config.get_stepper(_dataset_info())
    ic, forcing, s, hfds = _data(n_steps)
    output, _ = stepper.predict(ic, forcing)
    states = [{k: ic.as_batch_data().data[k][:, 0] for k in OUT_NAMES}] + [
        {k: output.data[k][:, i] for k in OUT_NAMES} for i in range(n_steps)
    ]
    dt = TIMESTEP.total_seconds()
    for i in range(n_steps):
        implied_flux = (
            _global_heat_content(states[i + 1], s) - _global_heat_content(states[i], s)
        ) / dt
        window = i + 1 if next_step else i
        expected = (s * hfds[:, window]).mean(dim=(-2, -1))
        torch.testing.assert_close(implied_flux, expected, atol=0.05, rtol=0.0)


def test_corrector_forcing_names_reject_network_inputs():
    with pytest.raises(ValueError, match="corrector_forcing_name"):
        _step_config(_Warm(), corrector_forcing_names=["sea_surface_fraction"])


def test_corrector_forcing_names_reject_outputs():
    with pytest.raises(ValueError, match="corrector_forcing_name"):
        _step_config(_Warm(), corrector_forcing_names=["thetao_0"])


def test_next_step_forcing_names_reject_unknown_names():
    with pytest.raises(ValueError, match="next_step_forcing_name"):
        _step_config(_Warm(), next_step_forcing_names=["hfds"])
