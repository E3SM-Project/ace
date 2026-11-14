"""CO2 heating in the energy corrector of a stepper whose network never sees
the CO2 forcing."""

import dataclasses
import datetime
import math
import pathlib

import numpy as np
import pytest
import torch
import xarray as xr

from fme.ace.data_loading.batch_data import BatchData
from fme.ace.stepper.single_module import (
    StepperConfig,
    StepperOverrideConfig,
    TrainStepperConfig,
    load_stepper,
)
from fme.core.atmosphere_data import AtmosphereData
from fme.core.coordinates import HybridSigmaPressureCoordinate, LatLonCoordinates
from fme.core.device import get_device
from fme.core.ema import EMATracker
from fme.core.loss import StepLossConfig
from fme.core.optimization import OptimizationConfig
from fme.core.registry.corrector import CorrectorSelector
from fme.core.registry.module import ModuleSelector
from fme.core.step import SingleModuleStepConfig, StepSelector
from fme.core.testing import get_dataset_info, trivial_network_and_loss_normalization

DEVICE = get_device()
SHAPE = (4, 8)
TIMESTEP = datetime.timedelta(hours=6)
CO2_REF = 3.6e-4
PROGNOSTIC = [
    "PRESsfc",
    "air_temperature_0",
    "air_temperature_1",
    "specific_total_water_0",
    "specific_total_water_1",
]
FORCING = ["DSWRFtoa", "HGTsfc"]
# constant diagnostic fluxes, W/m2
DIAGNOSTIC = {
    "USWRFtoa": 100.0,
    "ULWRFtoa": 240.0,
    "USWRFsfc": 20.0,
    "DSWRFsfc": 180.0,
    "ULWRFsfc": 390.0,
    "DLWRFsfc": 340.0,
    "LHTFLsfc": 80.0,
    "SHTFLsfc": 20.0,
}
IN_NAMES = PROGNOSTIC + FORCING
OUT_NAMES = PROGNOSTIC + list(DIAGNOSTIC)


class _Persist(torch.nn.Module):
    """Persists the prognostic channels and predicts constant fluxes, recording
    the number of input channels on the class (the config copies the module)."""

    n_input_channels: int | None = None

    def forward(self, x):
        type(self).n_input_channels = x.shape[-3]
        flux = torch.tensor(list(DIAGNOSTIC.values()), dtype=x.dtype, device=x.device)
        diagnostic = flux[:, None, None].expand(*x.shape[:-3], -1, *x.shape[-2:])
        return torch.cat([x[..., : len(PROGNOSTIC), :, :], diagnostic], dim=-3)


def _energy_corrector(co2_heating: dict | None) -> CorrectorSelector:
    budget: dict = {"method": "constant_temperature"}
    if co2_heating is not None:
        budget["co2_heating"] = co2_heating
    return CorrectorSelector(
        type="atmosphere_corrector",
        config={"total_energy_budget_correction": budget},
    )


def _stepper_config(**kwargs) -> StepperConfig:
    step = SingleModuleStepConfig(
        builder=ModuleSelector(type="prebuilt", config={"module": _Persist()}),
        in_names=IN_NAMES,
        out_names=OUT_NAMES,
        # no normalization statistics for global_mean_co2
        normalization=trivial_network_and_loss_normalization(IN_NAMES + OUT_NAMES),
        **kwargs,
    )
    return StepperConfig(
        step=StepSelector(type="single_module", config=dataclasses.asdict(step))
    )


def _vertical_coordinate() -> HybridSigmaPressureCoordinate:
    return HybridSigmaPressureCoordinate(
        ak=torch.tensor([3.0, 1.0, 0.0], device=DEVICE),
        bk=torch.tensor([0.0, 0.6, 1.0], device=DEVICE),
    )


def _dataset_info():
    return get_dataset_info(
        img_shape=SHAPE,
        vertical_coordinate=_vertical_coordinate(),
        horizontal_coordinate=LatLonCoordinates(
            lat=torch.linspace(-60.0, 60.0, SHAPE[0], device=DEVICE),
            lon=torch.linspace(0.0, 315.0, SHAPE[1], device=DEVICE),
        ),
        timestep=TIMESTEP,
    )


def _data(co2: list[float]):
    """An initial condition and a one-step forcing window per sample, with a
    constant CO2 for each sample."""
    torch.manual_seed(0)
    n_samples, n_times = len(co2), 2
    time = xr.DataArray(
        np.stack(
            n_samples * [xr.date_range("2000", freq="6h", periods=2, use_cftime=True)]
        ),
        dims=["sample", "time"],
    )

    def field(mean: float, scale: float) -> torch.Tensor:
        return mean + scale * torch.rand(n_samples, n_times, *SHAPE, device=DEVICE)

    state = {
        "PRESsfc": field(1.0e5, 1.0e3),
        "air_temperature_0": field(250.0, 10.0),
        "air_temperature_1": field(290.0, 10.0),
        "specific_total_water_0": field(1e-3, 1e-4),
        "specific_total_water_1": field(1e-2, 1e-3),
    }
    forcing = {
        "DSWRFtoa": field(340.0, 50.0),
        "HGTsfc": field(200.0, 50.0)[:, :1].expand(-1, n_times, -1, -1),
        "global_mean_co2": torch.tensor(co2, device=DEVICE)[:, None, None, None]
        * torch.ones(n_samples, n_times, *SHAPE, device=DEVICE),
    }
    forcing_data = BatchData.new_on_device(
        data={**forcing, **{k: torch.zeros_like(v) for k, v in state.items()}},
        time=time,
        labels=None,
    )
    ic = BatchData.new_on_device(
        data={k: v[:, :1] for k, v in state.items()},
        time=time.isel(time=[0]),
        labels=None,
    ).get_start(prognostic_names=PROGNOSTIC, n_ic_timesteps=1)
    ic_data = {k: v[:, 0] for k, v in {**state, **forcing}.items()}
    return ic, forcing_data, ic_data


def _implied_heating(stepper, co2: list[float]) -> torch.Tensor:
    """Global-mean heating in W/m2 the first step adds beyond its predicted
    energy flux into the atmosphere, per sample."""
    ic, forcing, ic_data = _data(co2)
    output, _ = stepper.predict(ic, forcing)
    vertical_coordinate = _vertical_coordinate()
    ops = _dataset_info().gridded_operations
    window = forcing.data
    step_forcing = {k: window[k][:, 1] for k in FORCING}
    gen = AtmosphereData(
        {k: output.data[k][:, 0] for k in OUT_NAMES} | step_forcing,
        vertical_coordinate,
    )
    ic_atm = AtmosphereData(ic_data, vertical_coordinate)
    tendency = (
        ops.area_weighted_mean(gen.total_energy_ace2_path)
        - ops.area_weighted_mean(ic_atm.total_energy_ace2_path)
    ) / TIMESTEP.total_seconds()
    return tendency - ops.area_weighted_mean(gen.net_energy_flux_into_atmosphere)


CO2 = [CO2_REF, 2 * CO2_REF]


def _assert_doubling_adds_b_ln2(heating: torch.Tensor, b: float):
    # float32 energy paths of ~2e9 J/m2 over a 6 h step resolve ~0.05 W/m2
    torch.testing.assert_close(
        heating[1] - heating[0],
        torch.tensor(b * math.log(2.0), device=heating.device),
        atol=0.05,
        rtol=0.0,
    )


def test_co2_corrector_forcing_is_loaded_but_not_a_network_input():
    _Persist.n_input_channels = None
    config = _stepper_config(
        corrector=_energy_corrector({"reference_co2": CO2_REF}),
        corrector_forcing_names=["global_mean_co2"],
    )
    assert "global_mean_co2" in config.input_names
    requirements = config.get_forcing_window_data_requirements(n_forward_steps=1)
    assert "global_mean_co2" in requirements.names
    stepper = config.get_stepper(_dataset_info())
    heating = _implied_heating(stepper, CO2)
    assert _Persist.n_input_channels == len(IN_NAMES)
    _assert_doubling_adds_b_ln2(heating, 5.35)
    torch.testing.assert_close(
        heating[0], torch.tensor(0.0, device=heating.device), atol=0.05, rtol=0.0
    )


def test_co2_heating_without_the_forcing_fails_loudly():
    config = _stepper_config(corrector=_energy_corrector({"reference_co2": CO2_REF}))
    stepper = config.get_stepper(_dataset_info())
    with pytest.raises(ValueError, match="corrector_forcing_names"):
        _implied_heating(stepper, CO2)


def test_override_turns_on_co2_heating_for_a_checkpoint_trained_without_it(
    tmp_path: pathlib.Path,
):
    """A checkpoint saved without the CO2 forcing gains it, and the CO2 heating,
    through StepperOverrideConfig, and the override survives serialization."""
    path = tmp_path / "stepper.tar"
    trained = _stepper_config(corrector=_energy_corrector(None)).get_stepper(
        _dataset_info()
    )
    torch.save({"stepper": trained.get_state()}, path)
    assert "global_mean_co2" not in trained.config.input_names
    torch.testing.assert_close(
        _implied_heating(trained, CO2),
        torch.zeros(2, device=DEVICE),
        atol=0.05,
        rtol=0.0,
    )

    override = StepperOverrideConfig(
        corrector_forcing_names=["global_mean_co2"],
        corrector=_energy_corrector(
            {"reference_co2": CO2_REF, "forcing_per_ln_co2": 10.7}
        ),
    )
    stepper = load_stepper(path, override)
    assert stepper.config.corrector_forcing_names == ["global_mean_co2"]
    assert "global_mean_co2" in stepper.config.input_names
    _Persist.n_input_channels = None
    _assert_doubling_adds_b_ln2(_implied_heating(stepper, CO2), 10.7)
    assert _Persist.n_input_channels == len(IN_NAMES)

    reloaded_path = tmp_path / "reloaded.tar"
    torch.save({"stepper": stepper.get_state()}, reloaded_path)
    reloaded = load_stepper(reloaded_path)
    assert reloaded.config.corrector_forcing_names == ["global_mean_co2"]
    _assert_doubling_adds_b_ln2(_implied_heating(reloaded, CO2), 10.7)


def test_override_rejects_corrector_forcing_names_that_are_network_inputs(
    tmp_path: pathlib.Path,
):
    path = tmp_path / "stepper.tar"
    trained = _stepper_config().get_stepper(_dataset_info())
    torch.save({"stepper": trained.get_state()}, path)
    with pytest.raises(ValueError, match="corrector_forcing_name"):
        load_stepper(path, StepperOverrideConfig(corrector_forcing_names=["HGTsfc"]))


LEARNED_B = {
    "reference_co2": CO2_REF,
    "learn_forcing_per_ln_co2": True,
    "coefficient_scale": 10.0,
}


def _train_batch(co2: list[float]) -> BatchData:
    """A one-step training window whose target is the initial state warmed by
    5 K at every level, so the loss pulls the CO2 heating up."""
    ic, forcing, ic_data = _data(co2)
    data = dict(forcing.data)
    for name in PROGNOSTIC:
        data[name] = torch.stack([ic_data[name], ic_data[name]], dim=1)
    for name in ["air_temperature_0", "air_temperature_1"]:
        data[name][:, 1] += 5.0
    for name, value in DIAGNOSTIC.items():
        data[name] = torch.full_like(data["DSWRFtoa"], value)
    return BatchData.new_on_device(data=data, time=forcing.time, labels=None)


def _learned_b(stepper) -> float:
    return float(stepper.learned_corrector_values()["co2_heating/forcing_per_ln_co2"])


def test_learned_co2_heating_is_trained_checkpointed_and_tracked_by_ema(
    tmp_path: pathlib.Path,
):
    config = _stepper_config(
        corrector=_energy_corrector(LEARNED_B),
        corrector_forcing_names=["global_mean_co2"],
    )
    train_stepper = TrainStepperConfig(
        loss=StepLossConfig(type="MSE")
    ).get_train_stepper(config, _dataset_info())
    stepper = train_stepper._stepper
    # the network has no parameters; the coefficient is the trainable one
    names = [name for name, _ in stepper.modules.named_parameters()]
    assert names == ["1.co2_heating.forcing_per_ln_co2_raw"]
    assert _learned_b(stepper) == pytest.approx(5.35)
    ema = EMATracker(stepper.modules, decay=0.9)
    optimization = OptimizationConfig(optimizer_type="Adam", lr=0.1).build(
        stepper.modules, max_epochs=1
    )
    train_stepper.set_train()
    output = train_stepper.train_on_batch(_train_batch([2 * CO2_REF]), optimization)
    ema(stepper.modules)
    # the gradient reached the coefficient through the corrector: one Adam
    # step moves it by lr * coefficient_scale toward more heating
    assert _learned_b(stepper) == pytest.approx(5.35 + 0.1 * 10.0, rel=1e-4)
    assert float(output.metrics["corrector/co2_heating/forcing_per_ln_co2"]) == (
        pytest.approx(_learned_b(stepper))
    )
    with ema.applied_params(stepper.modules):
        assert 5.35 < _learned_b(stepper) < 6.35

    path = tmp_path / "stepper.tar"
    torch.save({"stepper": stepper.get_state()}, path)
    reloaded = load_stepper(path)
    assert _learned_b(reloaded) == pytest.approx(_learned_b(stepper))
    _assert_doubling_adds_b_ln2(_implied_heating(reloaded, CO2), _learned_b(stepper))


def test_fixed_co2_heating_adds_no_trainable_modules():
    config = _stepper_config(
        corrector=_energy_corrector({"reference_co2": CO2_REF}),
        corrector_forcing_names=["global_mean_co2"],
    )
    stepper = config.get_stepper(_dataset_info())
    assert len(stepper.modules) == 1
    assert stepper.learned_corrector_values() == {}
    assert "corrector" not in stepper.get_state()["step"]
