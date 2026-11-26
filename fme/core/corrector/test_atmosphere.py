import dataclasses
import datetime
from collections.abc import Callable
from typing import Any, Literal

import dacite
import numpy as np
import pytest
import torch
import xarray as xr

from fme.core import AtmosphereData, metrics
from fme.core.coordinates import HybridSigmaPressureCoordinate
from fme.core.derived_variables import total_water_path_budget_residual
from fme.core.gridded_ops import GriddedOperations, HEALPixOperations, LatLonOperations
from fme.core.typing_ import TensorMapping

from .atmosphere import (
    AerosolRadiativeTermConfig,
    AtmosphereCorrectorConfig,
    CO2HeatingConfig,
    EnergyBudgetConfig,
    LearnedFluxForcingConfig,
    _adjust_gen_dry_air_to_target,
    _clip_frozen_precipitation,
    _energy_correction_factor,
    _energy_temperature_sensitivity,
    _force_conserve_moisture,
    _force_conserve_total_energy,
    _force_zero_global_mean_moisture_advection,
)

TIMESTEP = datetime.timedelta(hours=6)


def test_config_dataclass_round_trip():
    config = AtmosphereCorrectorConfig()
    new_config = dacite.from_dict(
        data_class=AtmosphereCorrectorConfig,
        data=dataclasses.asdict(config),
        config=dacite.Config(strict=True),
    )
    assert config == new_config


def compute_dry_air_absolute_differences(
    atmosphere_data: AtmosphereData,
    area_weighted_mean: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """
    Computes the absolute value of the dry air tendency of each time step.

    Args:
        atmosphere_data: AtmosphereData object.
        area_weighted_mean: Function which returns an area-weighted mean.
        vertical_coordinate: The vertical coordinate of the model.

    Returns:
        A tensor of shape (time,) of the absolute value of the dry air tendency
            of each time step.
    """
    try:
        surface_pressure = atmosphere_data.surface_pressure
        total_water_path = atmosphere_data.total_water_path
    except KeyError:
        return torch.tensor([torch.nan])
    ps_dry = metrics.surface_pressure_due_to_dry_air(surface_pressure, total_water_path)
    ps_dry_mean = area_weighted_mean(ps_dry)
    return ps_dry_mean.diff(dim=-1).abs().mean(dim=0)


def get_dry_air_nonconservation(
    data: TensorMapping,
    area_weighted_mean: Callable[[torch.Tensor], torch.Tensor],
    vertical_coordinate: HybridSigmaPressureCoordinate,
):
    """
    Computes the time-average one-step absolute difference in surface pressure due to
    changes in globally integrated dry air.

    Args:
        data: A mapping from variable name to tensor of shape
            [sample, time, lat, lon], in physical units. specific_total_water in kg/kg
            and surface_pressure in Pa must be present.
        area_weighted_mean: Computes the area-weighted mean of a tensor, removing the
            horizontal dimensions.
        vertical_coordinate: The vertical coordinates of the model.
    """
    return compute_dry_air_absolute_differences(
        AtmosphereData(data, vertical_coordinate),
        area_weighted_mean=area_weighted_mean,
    ).mean()


def test_force_no_global_mean_moisture_advection():
    torch.random.manual_seed(0)
    data = {
        "tendency_of_total_water_path_due_to_advection": torch.rand(size=(3, 2, 5, 5)),
    }
    area_weights = 1.0 + torch.rand(size=(5, 1)).broadcast_to(size=(5, 5))
    original_mean = metrics.weighted_mean(
        data["tendency_of_total_water_path_due_to_advection"],
        weights=area_weights,
        dim=[-2, -1],
    )
    assert (original_mean.abs() > 0.0).all()
    fixed_data = _force_zero_global_mean_moisture_advection(
        data,
        area_weighted_mean=LatLonOperations(area_weights).area_weighted_mean,
    )
    new_mean = metrics.weighted_mean(
        fixed_data["tendency_of_total_water_path_due_to_advection"],
        weights=area_weights,
        dim=[-2, -1],
    )
    assert (new_mean.abs() < original_mean.abs()).all()
    np.testing.assert_almost_equal(new_mean.cpu().numpy(), 0.0, decimal=6)


@pytest.mark.parametrize(
    "size, use_area",
    [
        pytest.param((3, 2, 5, 5), True, id="latlon"),
        pytest.param((3, 12, 2, 3, 3), False, id="healpix"),
    ],
)
def test_adjust_gen_dry_air_to_target(size: tuple[int, ...], use_area: bool):
    torch.random.manual_seed(0)
    data = {
        "PRESsfc": 10.0 + torch.rand(size=size),
        "specific_total_water_0": torch.rand(size=size),
        "specific_total_water_1": torch.rand(size=size),
    }
    vertical_coordinate = HybridSigmaPressureCoordinate(
        ak=torch.asarray([3.0, 1.0, 0.0]), bk=torch.asarray([0.0, 0.6, 1.0])
    )
    if use_area:
        area_weights: torch.Tensor | None = 1.0 + torch.rand(
            size=(size[-2], 1)
        ).broadcast_to(size=size[-2:])
    else:
        area_weights = None
    if area_weights is not None:
        gridded_operations: GriddedOperations = LatLonOperations(area_weights)
    else:
        gridded_operations = HEALPixOperations(nside=size[-1])
    original_nonconservation = get_dry_air_nonconservation(
        data,
        vertical_coordinate=vertical_coordinate,
        area_weighted_mean=gridded_operations.area_weighted_mean,
    )
    assert original_nonconservation > 0.0
    in_data = {k: v.select(dim=1, index=0) for k, v in data.items()}
    out_data = {k: v.select(dim=1, index=1) for k, v in data.items()}
    target = gridded_operations.area_weighted_mean(
        AtmosphereData(in_data, vertical_coordinate).surface_pressure_due_to_dry_air.to(
            torch.float64
        ),
        keepdim=True,
    )
    fixed_out_data = _adjust_gen_dry_air_to_target(
        out_data,
        target_global_dry_air=target,
        vertical_coordinate=vertical_coordinate,
        area_weighted_mean=gridded_operations.area_weighted_mean,
        precision=torch.float64,
    )
    # the helper returns only the modified surface pressure; merge it back onto
    # the full input state to evaluate conservation.
    assert set(fixed_out_data) == {"PRESsfc"}
    merged_out = {**out_data, **fixed_out_data}
    new_data = {k: torch.stack([v, merged_out[k]], dim=1) for k, v in in_data.items()}
    new_nonconservation = get_dry_air_nonconservation(
        new_data,
        vertical_coordinate=vertical_coordinate,
        area_weighted_mean=gridded_operations.area_weighted_mean,
    )
    assert new_nonconservation < original_nonconservation
    np.testing.assert_almost_equal(new_nonconservation.cpu().numpy(), 0.0, decimal=6)


@pytest.mark.parametrize("dataset", ["fv3", "e3sm"])
@pytest.mark.parametrize(
    "global_only, terms_to_modify",
    [
        (True, "precipitation"),
        (True, "evaporation"),
        (False, "advection_and_precipitation"),
        (False, "advection_and_evaporation"),
    ],
)
@pytest.mark.parametrize(
    "size, use_area",
    [
        pytest.param((3, 2, 5, 5), True, id="latlon"),
        pytest.param((3, 12, 2, 3, 3), False, id="healpix"),
    ],
)
def test_force_conserve_moisture(
    dataset: str,
    global_only: bool,
    terms_to_modify,
    size: tuple[int, ...],
    use_area: bool,
):
    torch.random.manual_seed(0)
    if dataset == "fv3":
        data = {
            "PRESsfc": 10.0 + torch.rand(size=size),
            "specific_total_water_0": torch.rand(size=size),
            "specific_total_water_1": torch.rand(size=size),
            "PRATEsfc": torch.rand(size=size),
            "LHTFLsfc": torch.rand(size=size),
            "tendency_of_total_water_path_due_to_advection": torch.rand(size=size),
        }
    if dataset == "e3sm":
        data = {
            "PS": 10.0 + torch.rand(size=size),
            "specific_total_water_0": torch.rand(size=size),
            "specific_total_water_1": torch.rand(size=size),
            "surface_precipitation_rate": torch.rand(size=size),
            "LHFLX": torch.rand(size=size),
            "tendency_of_total_water_path_due_to_advection": torch.rand(size=size),
        }
    vertical_coordinate = HybridSigmaPressureCoordinate(
        ak=torch.asarray([3.0, 1.0, 0.0]), bk=torch.asarray([0.0, 0.6, 1.0])
    )
    if use_area:
        ops: GriddedOperations = LatLonOperations(
            1.0 + torch.rand(size=(size[-2], 1)).broadcast_to(size=size[-2:])
        )
    else:
        ops = HEALPixOperations(nside=size[-1])
    data["tendency_of_total_water_path_due_to_advection"] -= ops.area_weighted_mean(
        data["tendency_of_total_water_path_due_to_advection"], keepdim=True
    )
    original_budget_residual = total_water_path_budget_residual(
        AtmosphereData(data, vertical_coordinate),
        timestep=TIMESTEP,
    )[:, 1]  # no meaning for initial value data, want first timestep
    if global_only:
        original_budget_residual = ops.area_weighted_mean(
            original_budget_residual, keepdim=True
        )
    original_budget_residual = original_budget_residual.cpu().numpy()
    original_dry_air = (
        AtmosphereData(data, vertical_coordinate)
        .surface_pressure_due_to_dry_air.cpu()
        .numpy()
    )
    assert np.any(np.abs(original_budget_residual) > 0.0)
    in_data = {k: v.select(dim=1, index=0) for k, v in data.items()}
    out_data = {k: v.select(dim=1, index=1) for k, v in data.items()}
    fixed_out_data = _force_conserve_moisture(
        in_data,
        out_data,
        vertical_coordinate=vertical_coordinate,
        area_weighted_mean=ops.area_weighted_mean,
        timestep_seconds=TIMESTEP.total_seconds(),
        terms_to_modify=terms_to_modify,
    )
    # the helper returns only the modified budget terms; merge them back onto
    # the full output state to evaluate the budget residual.
    merged_out = {**out_data, **fixed_out_data}
    new_data = {k: torch.stack([v, merged_out[k]], dim=1) for k, v in in_data.items()}
    new_budget_residual = total_water_path_budget_residual(
        AtmosphereData(new_data, vertical_coordinate),
        timestep=TIMESTEP,
    )[:, 1]  # no meaning for initial value data, want first timestep
    new_dry_air = (
        AtmosphereData(data, vertical_coordinate)
        .surface_pressure_due_to_dry_air.cpu()
        .numpy()
    )

    global_budget_residual = ops.area_weighted_mean(new_budget_residual).cpu().numpy()
    np.testing.assert_almost_equal(global_budget_residual, 0.0, decimal=6)

    if not global_only:
        new_budget_residual = new_budget_residual.cpu().numpy()
        assert np.all(np.abs(new_budget_residual) < np.abs(original_budget_residual))
        np.testing.assert_almost_equal(new_budget_residual, 0.0, decimal=6)

    np.testing.assert_almost_equal(new_dry_air, original_dry_air, decimal=6)


def test_clip_frozen_precipitation():
    data = {
        "PRATEsfc": torch.tensor([[1.0, 2.0], [3.0, 0.0]]),
        "total_frozen_precipitation_rate": torch.tensor([[2.0, 1.0], [3.0, 0.5]]),
    }
    fixed_data = _clip_frozen_precipitation(data)
    # only the modified field is returned, following the Correction contract.
    assert set(fixed_data) == {"total_frozen_precipitation_rate"}
    # frozen precip is clipped to total precip where it exceeds it, and left
    # unchanged where it is already below total precip.
    torch.testing.assert_close(
        fixed_data["total_frozen_precipitation_rate"],
        torch.tensor([[1.0, 1.0], [3.0, 0.0]]),
    )
    # the resulting frozen precip never exceeds total precip
    assert torch.all(fixed_data["total_frozen_precipitation_rate"] <= data["PRATEsfc"])
    # when frozen precip is not predicted, the clip is a no-op
    assert _clip_frozen_precipitation({"PRATEsfc": data["PRATEsfc"]}) == {}


def _with_frozen_precip_exceeding_total(gen_data: TensorMapping) -> dict:
    """Return a copy of gen_data where frozen precip strictly exceeds total precip.

    Uses an explicit multiple of ``PRATEsfc`` so the inequality does not depend
    on random draws (even seeded ones).
    """
    return {
        **gen_data,
        "total_frozen_precipitation_rate": 2.0 * gen_data["PRATEsfc"] + 1e-6,
    }


def test_moisture_budget_correction_clips_frozen_precipitation():
    torch.manual_seed(0)
    tensor_shape = (1, 5, 5)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        tensor_shape
    )
    gen_data = _with_frozen_precip_exceeding_total(gen_data)
    config = AtmosphereCorrectorConfig(
        zero_global_mean_moisture_advection=True,
        moisture_budget_correction="advection_and_precipitation",
        clip_frozen_precipitation=True,
    )
    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    corrector = config._build(ops, vertical_coord, datetime.timedelta(seconds=3600))
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    # clipped against the corrected total precipitation rate
    assert torch.all(
        corrected["total_frozen_precipitation_rate"] <= corrected["PRATEsfc"]
    )


def test_moisture_budget_correction_no_clip_when_toggle_off():
    # clip_frozen_precipitation defaults to False so existing checkpoints, which
    # never applied the clip, are unaffected: frozen precip exceeding total
    # precip is left untouched by the moisture budget correction.
    torch.manual_seed(0)
    tensor_shape = (1, 5, 5)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        tensor_shape
    )
    gen_data = _with_frozen_precip_exceeding_total(gen_data)
    config = AtmosphereCorrectorConfig(
        zero_global_mean_moisture_advection=True,
        moisture_budget_correction="advection_and_precipitation",
    )
    assert config.clip_frozen_precipitation is False
    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    corrector = config._build(ops, vertical_coord, datetime.timedelta(seconds=3600))
    result = corrector(input_data, gen_data, forcing_data, None)
    # frozen precip is neither modified nor clipped
    assert "total_frozen_precipitation_rate" not in result.modified_names
    torch.testing.assert_close(
        result.corrected["total_frozen_precipitation_rate"],
        gen_data["total_frozen_precipitation_rate"],
    )


def test_moisture_budget_correction_no_clip_without_frozen_precipitation():
    # When frozen precip is not predicted, the moisture budget correction runs
    # without touching (or requiring) it.
    torch.manual_seed(0)
    tensor_shape = (1, 5, 5)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        tensor_shape
    )
    assert "total_frozen_precipitation_rate" not in gen_data
    config = AtmosphereCorrectorConfig(
        zero_global_mean_moisture_advection=True,
        moisture_budget_correction="advection_and_precipitation",
        clip_frozen_precipitation=True,
    )
    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    corrector = config._build(ops, vertical_coord, datetime.timedelta(seconds=3600))
    result = corrector(input_data, gen_data, forcing_data, None)
    assert "total_frozen_precipitation_rate" not in result.modified_names


def test_frozen_precipitation_clip_runs_before_energy_correction():
    """Energy conservation must hold with respect to the clipped frozen
    precipitation. Frozen precipitation contributes to the surface energy flux
    via the latent heat of freezing, so the clip (performed by the moisture
    budget correction) must run before the energy budget correction; otherwise
    the enforced energy balance is broken by the subsequent clip.
    """
    torch.manual_seed(0)
    tensor_shape = (1, 5, 5)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        tensor_shape
    )
    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    timestep = datetime.timedelta(seconds=3600)
    # frozen precip strictly exceeds total precip so clipping changes the surface
    # energy flux by a detectable amount.
    gen_data = _with_frozen_precip_exceeding_total(gen_data)
    config = AtmosphereCorrectorConfig(
        zero_global_mean_moisture_advection=True,
        moisture_budget_correction="advection_and_precipitation",
        total_energy_budget_correction=EnergyBudgetConfig("constant_temperature"),
        clip_frozen_precipitation=True,
    )
    corrector = config._build(ops, vertical_coord, timestep)
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected

    # the clip is applied
    assert torch.all(
        corrected["total_frozen_precipitation_rate"] <= corrected["PRATEsfc"]
    )

    # energy is conserved with respect to the final, clipped state
    input = AtmosphereData(input_data, vertical_coord)
    corrected_gen = AtmosphereData(corrected | forcing_data, vertical_coord)
    input_gm_energy = ops.area_weighted_mean(input.total_energy_ace2_path)
    corrected_gm_energy = ops.area_weighted_mean(corrected_gen.total_energy_ace2_path)
    predicted_tendency = ops.area_weighted_mean(
        corrected_gen.net_energy_flux_into_atmosphere
    )
    expected_gm_energy = input_gm_energy + predicted_tendency * timestep.total_seconds()
    torch.testing.assert_close(corrected_gm_energy, expected_gm_energy)


def _get_corrector_test_input(
    tensor_shape, requires_grad=False, air_temperature_prefix="air_temperature_"
):
    """Generate test input that has necessary variables for all correctors."""
    # debugging a bit easier with realistic scales for input variables
    # tuples of (name, mean, std) for each variable
    variables = [
        ("PRESsfc", 100000, 1000),
        ("HGTsfc", 500, 50),
        ("SHTFLsfc", 100, 50),
        ("LHTFLsfc", 100, 50),
        ("specific_total_water_0", 0.001, 0.0001),
        ("specific_total_water_1", 0.001, 0.0001),
        (f"{air_temperature_prefix}0", 300, 10),
        (f"{air_temperature_prefix}1", 300, 10),
        ("DSWRFtoa", 500, 100),
        ("USWRFtoa", 500, 100),
        ("ULWRFtoa", 500, 100),
        ("USWRFsfc", 500, 100),
        ("DSWRFsfc", 500, 100),
        ("ULWRFsfc", 500, 100),
        ("DLWRFsfc", 500, 100),
        ("PRATEsfc", 1e-5, 1e-6),
        ("tendency_of_total_water_path_due_to_advection", 1e-5, 1e-6),
    ]
    forcing_names = ["HGTsfc", "DSWRFtoa"]
    non_forcing_names = [name for name, _, _ in variables if name not in forcing_names]
    input_data = {
        name: centering
        + scale * torch.rand(size=tensor_shape, requires_grad=requires_grad)
        for name, centering, scale in variables
    }
    gen_data = {
        name: centering
        + scale * torch.rand(size=tensor_shape, requires_grad=requires_grad)
        for name, centering, scale in variables
        if name in non_forcing_names
    }
    forcing_data = {
        name: centering
        + scale * torch.rand(size=tensor_shape, requires_grad=requires_grad)
        for name, centering, scale in variables
        if name in forcing_names
    }
    vertical_coord = HybridSigmaPressureCoordinate(
        ak=torch.asarray([3.0, 1.0, 0.0], requires_grad=requires_grad),
        bk=torch.asarray([0.0, 0.6, 1.0], requires_grad=requires_grad),
    )
    return input_data, gen_data, forcing_data, vertical_coord


@pytest.mark.parametrize("negative_pressure", [True, False])
def test__force_conserve_total_energy(negative_pressure: bool):
    tensor_shape = (5, 5)

    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    timestep = datetime.timedelta(seconds=3600)
    test_input = _get_corrector_test_input(tensor_shape, requires_grad=True)
    input_data, gen_data, forcing_data, vertical_coord = test_input
    extra_heating = 10.0

    if negative_pressure:
        input_data["PRESsfc"] = -1 * input_data["PRESsfc"]

    corrected_gen_data = _force_conserve_total_energy(
        input_data=input_data,
        gen_data=gen_data,
        forcing_data=forcing_data,
        area_weighted_mean=ops.area_weighted_mean,
        vertical_coordinate=vertical_coord,
        timestep_seconds=timestep.total_seconds(),
        unaccounted_heating=extra_heating,
    )

    # only air temperature is modified; every other field is absent from the
    # returned subset (not merely unchanged).
    for name in gen_data:
        if "air_temperature" in name:
            assert not torch.allclose(
                corrected_gen_data[name], gen_data[name], rtol=1e-6
            )
        else:
            assert name not in corrected_gen_data

    # ensure forcing variables are not in the corrected data
    for name in forcing_data:
        assert name not in corrected_gen_data

    # ensure the corrected global mean MSE path is what we expect; merge the
    # modified temperatures back onto the full state to evaluate it.
    input = AtmosphereData(input_data, vertical_coord)
    corrected_gen = AtmosphereData(
        gen_data | corrected_gen_data | forcing_data, vertical_coord
    )
    input_gm_mse = ops.area_weighted_mean(input.total_energy_ace2_path)
    corrected_gen_gm_mse = ops.area_weighted_mean(corrected_gen.total_energy_ace2_path)
    predicted_mse_tendency = (
        ops.area_weighted_mean(corrected_gen.net_energy_flux_into_atmosphere)
        + extra_heating
    )

    expected_gm_mse = input_gm_mse + predicted_mse_tendency * timestep.total_seconds()
    torch.testing.assert_close(corrected_gen_gm_mse, expected_gm_mse)

    # ensure the temperature correction is constant
    corrected_gen_temperature = corrected_gen_data["air_temperature_1"]
    initial_gen_temperature = gen_data["air_temperature_1"]
    temperature_1_correction = corrected_gen_temperature - initial_gen_temperature
    assert torch.all(torch.eq(temperature_1_correction, temperature_1_correction[0, 0]))
    temperature_correction_0 = (
        corrected_gen_data["air_temperature_0"] - gen_data["air_temperature_0"]
    )
    torch.testing.assert_close(temperature_correction_0, temperature_1_correction)

    # ensure we can backpropagate through the result without anomalies
    with torch.autograd.detect_anomaly():
        # Take the sum to reduce corrected_gen_data to a scalar prior to
        # backpropagation to avoid the need to provide a gradient argument
        # to backward.
        sum(tensor.sum() for tensor in corrected_gen_data.values()).backward()


def test_energy_correction_can_derive_upward_shortwave_from_net():
    """Models predicting net (not upward) surface shortwave, such as E3SM's FSNS,
    can only conserve energy through the opt-in derivation of the upward flux."""
    torch.manual_seed(0)
    tensor_shape = (1, 5, 5)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        tensor_shape
    )
    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    timestep = datetime.timedelta(seconds=3600)
    net_gen_data = dict(gen_data)
    net_gen_data["FSNS"] = net_gen_data["DSWRFsfc"] - net_gen_data.pop("USWRFsfc")

    def _corrected(data, config):
        corrector = AtmosphereCorrectorConfig(
            total_energy_budget_correction=config
        )._build(ops, vertical_coord, timestep)
        return corrector(input_data, data, forcing_data, None).corrected

    with pytest.raises(KeyError):
        _corrected(net_gen_data, EnergyBudgetConfig("constant_temperature"))

    derived = _corrected(
        net_gen_data,
        EnergyBudgetConfig("constant_temperature", surface_upward_sw_from_net=True),
    )
    reference = _corrected(gen_data, EnergyBudgetConfig("constant_temperature"))
    for name in ["air_temperature_0", "air_temperature_1"]:
        torch.testing.assert_close(derived[name], reference[name])
    # the derived flux must not leak into the corrected state
    assert "FSUS" not in derived
    assert "USWRFsfc" not in derived


def test__force_conserve_energy_doesnt_clobber():
    tensor_shape = (5, 5)

    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    timestep = datetime.timedelta(seconds=3600)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        tensor_shape
    )
    # add a prognostic variable to the forcing data
    forcing_data["PRESsfc"] = 10.0 + torch.rand(size=tensor_shape)

    corrected_gen_data = _force_conserve_total_energy(
        input_data=input_data,
        gen_data=gen_data,
        forcing_data=forcing_data,
        area_weighted_mean=ops.area_weighted_mean,
        vertical_coordinate=vertical_coord,
        timestep_seconds=timestep.total_seconds(),
    )
    # PRESsfc is not modified by the energy correction, so it is absent from the
    # returned subset -- the forcing copy cannot leak into the output.
    assert "PRESsfc" not in corrected_gen_data


@pytest.mark.parametrize(
    "air_temperature_prefix",
    [
        "air_temperature_",
        "T_",
    ],
)
def test_corrector_integration(air_temperature_prefix):
    """Ensures that the corrector can be called with all methods active
    but doesn't check results."""
    config = AtmosphereCorrectorConfig(
        conserve_dry_air=True,
        zero_global_mean_moisture_advection=True,
        moisture_budget_correction="advection_and_precipitation",
        force_positive_names=["PRESsfc"],
        total_energy_budget_correction=EnergyBudgetConfig("constant_temperature", 1.0),
    )
    tensor_shape = (5, 5)
    test_input = _get_corrector_test_input(
        tensor_shape, air_temperature_prefix=air_temperature_prefix
    )
    input_data, gen_data, forcing_data, vertical_coord = test_input
    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    timestep = datetime.timedelta(seconds=3600)
    corrector = config._build(ops, vertical_coord, timestep)
    corrector(input_data, gen_data, forcing_data, None)


def _build_conserve_dry_air_corrector(tensor_shape):
    config = AtmosphereCorrectorConfig(conserve_dry_air=True)
    _, _, _, vertical_coord = _get_corrector_test_input(tensor_shape)
    # Uniform area weights so the global mean is just the spatial mean.
    ops = LatLonOperations(
        torch.ones(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    timestep = datetime.timedelta(seconds=3600)
    return config._build(ops, vertical_coord, timestep), vertical_coord


def _global_dry_air_mass(
    data: TensorMapping, vertical_coord: HybridSigmaPressureCoordinate
) -> torch.Tensor:
    atm = AtmosphereData(data, vertical_coord)
    return atm.surface_pressure_due_to_dry_air.to(torch.float64).mean(dim=(-1, -2))


def test_conserve_dry_air_seeds_from_ic_input():
    """The first call with no prior state should seed the reference from
    ``input_data`` (the IC) and shift gen's surface pressure so its global
    dry-air mass equals the IC's global dry-air mass.
    """
    torch.manual_seed(0)
    tensor_shape = (1, 5, 5)
    ic, gen, _, vertical_coord = _get_corrector_test_input(tensor_shape)
    corrector, _ = _build_conserve_dry_air_corrector(tensor_shape)

    ic_dry_air = _global_dry_air_mass(ic, vertical_coord)
    gen_dry_air_before = _global_dry_air_mass(gen, vertical_coord)
    # Sanity: gen and ic differ (otherwise the test is trivial).
    assert not torch.allclose(ic_dry_air, gen_dry_air_before)

    result = corrector(ic, gen, {}, None)
    corrected, state = result.corrected, result.corrector_state
    assert state is not None
    assert state.global_dry_air_mass is not None

    # Reference matches the IC's global dry-air mass.
    torch.testing.assert_close(
        state.global_dry_air_mass.squeeze(-1).squeeze(-1),
        ic_dry_air,
        rtol=1e-6,
        atol=0,
    )
    # And the corrected gen now also matches that reference.
    corrected_dry_air = _global_dry_air_mass(corrected, vertical_coord)
    torch.testing.assert_close(corrected_dry_air, ic_dry_air, rtol=1e-6, atol=0)


def test_conserve_dry_air_persists_across_calls():
    """The reference seeded on the first call must be reused on the second
    call: even when the second call's ``input_data`` has a different global
    dry-air mass, gen is pinned to the *first* call's reference.
    """
    torch.manual_seed(1)
    tensor_shape = (1, 5, 5)
    ic, _, _, vertical_coord = _get_corrector_test_input(tensor_shape)
    corrector, _ = _build_conserve_dry_air_corrector(tensor_shape)

    # First call seeds the reference from `ic`.
    _, gen2, _, _ = _get_corrector_test_input(tensor_shape)
    state_after_1 = corrector(ic, gen2, {}, None).corrector_state
    ic_dry_air = _global_dry_air_mass(ic, vertical_coord)

    # Second call with a *different* input (simulating drift). The reference
    # must remain the IC's value, not be re-seeded from this new input.
    drifted_input, gen3, _, _ = _get_corrector_test_input(tensor_shape)
    # Make the drifted input meaningfully different in dry-air mass.
    drifted_input = {**drifted_input, "PRESsfc": drifted_input["PRESsfc"] + 500.0}
    result = corrector(drifted_input, gen3, {}, state_after_1)
    corrected, state_after_2 = result.corrected, result.corrector_state

    assert state_after_2 is not None
    assert state_after_2.global_dry_air_mass is not None
    # Reference unchanged from call 1.
    torch.testing.assert_close(
        state_after_2.global_dry_air_mass,
        state_after_1.global_dry_air_mass,
    )
    # Corrected gen matches the IC's value, not the drifted input's.
    corrected_dry_air = _global_dry_air_mass(corrected, vertical_coord)
    torch.testing.assert_close(corrected_dry_air, ic_dry_air, rtol=1e-6, atol=0)


def test_conserve_dry_air_requires_vertical_coordinate():
    config = AtmosphereCorrectorConfig(conserve_dry_air=True)
    ops = LatLonOperations(torch.ones(size=(5, 1)).broadcast_to(size=(5, 5)))
    timestep = datetime.timedelta(seconds=3600)
    corrector = config._build(ops, None, timestep)
    with pytest.raises(ValueError, match="vertical coordinate"):
        corrector({}, {}, {}, None)


def _build_full_atmosphere_corrector(tensor_shape):
    """Build an atmosphere corrector with every field-modifying option active,
    along with matching input/gen/forcing data."""
    config = AtmosphereCorrectorConfig(
        conserve_dry_air=True,
        zero_global_mean_moisture_advection=True,
        moisture_budget_correction="advection_and_precipitation",
        force_positive_names=["PRATEsfc"],
        total_energy_budget_correction=EnergyBudgetConfig("constant_temperature", 1.0),
        clip_frozen_precipitation=True,
        learned_flux_forcing=[
            LearnedFluxForcingConfig("HGTsfc", ["USWRFtoa"], reference=500.0)
        ],
        aerosol_radiative_forcing=[
            AerosolRadiativeTermConfig(
                "HGTsfc",
                "scattering",
                reference=500.0,
                insolation_name="DSWRFtoa",
                toa_upward_name="USWRFtoa",
                surface_net_name="USWRFsfc",
                surface_downward_name="DSWRFsfc",
            )
        ],
    )
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        tensor_shape
    )
    # frozen precip exceeds total precip so the moisture budget correction's
    # frozen-precipitation clip has an effect.
    gen_data = _with_frozen_precip_exceeding_total(gen_data)
    ops = LatLonOperations(
        0.5 + torch.rand(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    timestep = datetime.timedelta(seconds=3600)
    corrector = config._build(ops, vertical_coord, timestep)
    return corrector, input_data, gen_data, forcing_data


def test_atmosphere_corrector_config_fields_are_exercised():
    # Staleness guard: the full-corrector builder above enables every
    # field-modifying option. If a new corrector option is added to
    # AtmosphereCorrectorConfig this fails, flagging that the builder and the
    # delta/modified-return tests need to exercise it.
    expected = {
        "conserve_dry_air",
        "zero_global_mean_moisture_advection",
        "moisture_budget_correction",
        "force_positive_names",
        "total_energy_budget_correction",
        "keep_gradient_through_clamps",
        "clip_frozen_precipitation",
        "learned_flux_forcing",
        "aerosol_radiative_forcing",
        "corrector_disabled_epochs",  # inherited epoch-scheduling field
    }
    actual = {f.name for f in dataclasses.fields(AtmosphereCorrectorConfig)}
    assert actual == expected, (
        "AtmosphereCorrectorConfig fields changed; update "
        "_build_full_atmosphere_corrector and the corrector delta tests to "
        f"cover the new option(s): {actual ^ expected}"
    )


def test_atmosphere_corrector_delta_matches_modified_returns():
    torch.manual_seed(0)
    tensor_shape = (2, 5, 5)
    corrector, input_data, gen_data, forcing_data = _build_full_atmosphere_corrector(
        tensor_shape
    )
    result = corrector(input_data, gen_data, forcing_data, None)
    # delta keys are exactly the corrector's modified names
    assert set(result.diagnostics.delta) == set(result.modified_names)
    # and each delta is exactly corrected - input gen_data
    for name, delta in result.diagnostics.delta.items():
        torch.testing.assert_close(delta, result.corrected[name] - gen_data[name])
    # the modified set: surface pressure, advection tendency, precipitation, and
    # every air temperature level (the fields written by the enabled options)
    assert set(result.modified_names) == {
        "PRESsfc",
        "tendency_of_total_water_path_due_to_advection",
        "PRATEsfc",
        "total_frozen_precipitation_rate",
        "air_temperature_0",
        "air_temperature_1",
        "USWRFtoa",
        "USWRFsfc",
        "DSWRFsfc",
    }


def test_atmosphere_corrector_unmodified_fields_pass_through():
    # The modified-set backstop: fields outside the corrector's responsibility
    # are carried through unchanged and absent from the modified-name set.
    torch.manual_seed(0)
    tensor_shape = (2, 5, 5)
    corrector, input_data, gen_data, forcing_data = _build_full_atmosphere_corrector(
        tensor_shape
    )
    result = corrector(input_data, gen_data, forcing_data, None)
    untouched = set(gen_data) - set(result.modified_names)
    assert untouched  # at least one field is not corrected
    for name in untouched:
        torch.testing.assert_close(result.corrected[name], gen_data[name])


def test_atmosphere_corrector_empty_delta_when_nothing_modified():
    # A corrector with no field-modifying option emits an empty delta and an
    # unchanged copy of gen_data.
    torch.manual_seed(0)
    tensor_shape = (2, 5, 5)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        tensor_shape
    )
    ops = LatLonOperations(
        torch.ones(size=(tensor_shape[-2], 1)).broadcast_to(size=tensor_shape)
    )
    corrector = AtmosphereCorrectorConfig()._build(
        ops, vertical_coord, datetime.timedelta(seconds=3600)
    )
    result = corrector(input_data, gen_data, forcing_data, None)
    assert dict(result.diagnostics.delta) == {}
    assert set(result.modified_names) == set()
    for name in gen_data:
        torch.testing.assert_close(result.corrected[name], gen_data[name])


CO2_REF = 3.6e-4


def _co2_heating_case(co2: list[float], tensor_shape=(5, 5)):
    """Corrector inputs in double precision with one global-mean CO2 value per
    sample, plus the vertical coordinate and gridded operations.

    Each sample's CO2 field varies in space but has the given area-weighted
    global mean.
    """
    torch.manual_seed(0)
    shape = (len(co2), *tensor_shape)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        shape
    )
    input_data, gen_data, forcing_data = (
        {k: v.double() for k, v in d.items()}
        for d in (input_data, gen_data, forcing_data)
    )
    vertical_coord = HybridSigmaPressureCoordinate(
        ak=vertical_coord.ak.double(), bk=vertical_coord.bk.double()
    )
    ops = LatLonOperations(
        (0.5 + torch.rand(size=(tensor_shape[-2], 1)))
        .broadcast_to(size=tensor_shape)
        .double()
    )
    pattern = 1.0 + 0.2 * torch.rand(size=shape, dtype=torch.float64)
    pattern = pattern / ops.area_weighted_mean(pattern, keepdim=True)
    forcing_data["global_mean_co2"] = (
        torch.tensor(co2, dtype=torch.float64)[:, None, None] * pattern
    )
    return input_data, gen_data, forcing_data, vertical_coord, ops


def _implied_unaccounted_heating(co2: list[float], config: EnergyBudgetConfig):
    """Per-sample global-mean heating in W/m**2 that the corrected state holds
    beyond the predicted energy flux into the atmosphere."""
    input_data, gen_data, forcing_data, vertical_coord, ops = _co2_heating_case(co2)
    corrector = AtmosphereCorrectorConfig(total_energy_budget_correction=config)._build(
        ops, vertical_coord, TIMESTEP
    )
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    gen = AtmosphereData(gen_data | corrected | forcing_data, vertical_coord)
    input = AtmosphereData(input_data, vertical_coord)
    energy_tendency = (
        ops.area_weighted_mean(gen.total_energy_ace2_path)
        - ops.area_weighted_mean(input.total_energy_ace2_path)
    ) / TIMESTEP.total_seconds()
    return energy_tendency - ops.area_weighted_mean(gen.net_energy_flux_into_atmosphere)


def test_co2_heating_is_the_constant_heating_at_the_reference():
    co2_heating = CO2HeatingConfig(reference_co2=CO2_REF)
    with_co2 = _implied_unaccounted_heating(
        [CO2_REF, CO2_REF],
        EnergyBudgetConfig("constant_temperature", 2.0, co2_heating=co2_heating),
    )
    without = _implied_unaccounted_heating(
        [CO2_REF, CO2_REF], EnergyBudgetConfig("constant_temperature", 2.0)
    )
    torch.testing.assert_close(with_co2, without)
    torch.testing.assert_close(
        with_co2, torch.full_like(with_co2, 2.0), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("forcing_per_ln_co2", [5.35, 10.7, -3.0])
def test_co2_heating_adds_b_ln_ratio_to_the_column_energy_change(
    forcing_per_ln_co2: float,
):
    co2 = [CO2_REF, 2 * CO2_REF, 0.5 * CO2_REF, 1.2 * CO2_REF]
    config = EnergyBudgetConfig(
        "constant_temperature",
        constant_unaccounted_heating=1.5,
        co2_heating=CO2HeatingConfig(
            reference_co2=CO2_REF, forcing_per_ln_co2=forcing_per_ln_co2
        ),
    )
    heating = _implied_unaccounted_heating(co2, config)
    expected = 1.5 + forcing_per_ln_co2 * torch.log(
        torch.tensor(co2, dtype=torch.float64) / CO2_REF
    )
    torch.testing.assert_close(heating, expected, atol=1e-6, rtol=0)
    # doubling adds b ln 2
    torch.testing.assert_close(
        heating[1] - heating[0],
        torch.tensor(forcing_per_ln_co2 * np.log(2.0), dtype=torch.float64),
        atol=1e-6,
        rtol=0,
    )


def test_co2_heating_keeps_the_temperature_correction_uniform():
    input_data, gen_data, forcing_data, vertical_coord, ops = _co2_heating_case(
        [2 * CO2_REF]
    )
    config = EnergyBudgetConfig(
        "constant_temperature", co2_heating=CO2HeatingConfig(reference_co2=CO2_REF)
    )
    corrector = AtmosphereCorrectorConfig(total_energy_budget_correction=config)._build(
        ops, vertical_coord, TIMESTEP
    )
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    deltas = [
        corrected[name] - gen_data[name]
        for name in ["air_temperature_0", "air_temperature_1"]
    ]
    for delta in deltas:
        torch.testing.assert_close(delta, torch.full_like(delta, deltas[0][0, 0, 0]))
    assert "global_mean_co2" not in corrected


def test_co2_heating_requires_the_forcing():
    input_data, gen_data, forcing_data, vertical_coord, ops = _co2_heating_case(
        [CO2_REF]
    )
    del forcing_data["global_mean_co2"]
    config = EnergyBudgetConfig(
        "constant_temperature", co2_heating=CO2HeatingConfig(reference_co2=CO2_REF)
    )
    corrector = AtmosphereCorrectorConfig(total_energy_budget_correction=config)._build(
        ops, vertical_coord, TIMESTEP
    )
    with pytest.raises(ValueError, match="corrector_forcing_names"):
        corrector(input_data, gen_data, forcing_data, None)


@pytest.mark.parametrize("reference_co2", [0.0, -1.0, float("nan"), float("inf")])
def test_co2_heating_rejects_a_non_positive_reference(reference_co2: float):
    with pytest.raises(ValueError, match="reference_co2"):
        CO2HeatingConfig(reference_co2=reference_co2)


def test_energy_budget_config_without_co2_heating_loads_unchanged():
    """Configs written before co2_heating existed (e.g. in checkpoints) load
    with the CO2 heating off."""
    data = {
        "method": "constant_temperature",
        "constant_unaccounted_heating": 1.0,
        "surface_upward_sw_from_net": True,
    }
    config = dacite.from_dict(
        EnergyBudgetConfig, data, config=dacite.Config(strict=True)
    )
    assert config.co2_heating is None
    round_trip = dacite.from_dict(
        EnergyBudgetConfig,
        dataclasses.asdict(
            EnergyBudgetConfig(
                "constant_temperature",
                co2_heating=CO2HeatingConfig(reference_co2=CO2_REF),
            )
        ),
        config=dacite.Config(strict=True),
    )
    assert round_trip.co2_heating == CO2HeatingConfig(reference_co2=CO2_REF)


def _co2_corrected(co2: list[float], co2_heating: CO2HeatingConfig):
    input_data, gen_data, forcing_data, vertical_coord, ops = _co2_heating_case(co2)
    config = EnergyBudgetConfig(
        "constant_temperature",
        constant_unaccounted_heating=1.5,
        co2_heating=co2_heating,
    )
    corrector = AtmosphereCorrectorConfig(total_energy_budget_correction=config)._build(
        ops, vertical_coord, TIMESTEP
    )
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    return {k: v - gen_data[k] for k, v in corrected.items()}


LEVELS = ["air_temperature_0", "air_temperature_1"]


def test_co2_heating_uniform_profile_is_the_uniform_heating():
    co2 = [CO2_REF, 2 * CO2_REF]
    uniform = _co2_corrected(co2, CO2HeatingConfig(CO2_REF))
    profiled = _co2_corrected(
        co2, CO2HeatingConfig(CO2_REF, temperature_profile=[1.0, 1.0])
    )
    for name in LEVELS:
        torch.testing.assert_close(profiled[name], uniform[name])


def test_co2_heating_profile_keeps_the_column_energy_change():
    co2 = [CO2_REF, 2 * CO2_REF, 0.7 * CO2_REF]
    config = EnergyBudgetConfig(
        "constant_temperature",
        constant_unaccounted_heating=1.5,
        co2_heating=CO2HeatingConfig(CO2_REF, temperature_profile=[-0.2, 1.0]),
    )
    heating = _implied_unaccounted_heating(co2, config)
    expected = 1.5 + 5.35 * torch.log(torch.tensor(co2, dtype=torch.float64) / CO2_REF)
    torch.testing.assert_close(heating, expected, atol=1e-6, rtol=0)


def test_co2_heating_profile_shapes_only_the_co2_part():
    """The CO2 part of the temperature correction follows the profile and is
    horizontally uniform; the rest of the correction stays uniform."""
    # the top level of the test coordinate holds most of the column energy
    profile = [-0.2, 1.0]
    config = CO2HeatingConfig(CO2_REF, temperature_profile=profile)
    at_reference = _co2_corrected([CO2_REF, CO2_REF], config)
    doubled = _co2_corrected([CO2_REF, 2 * CO2_REF], config)
    # at the reference the correction is the uniform one
    torch.testing.assert_close(
        at_reference[LEVELS[1]], at_reference[LEVELS[0]], atol=1e-12, rtol=0
    )
    co2_part = [doubled[name] - at_reference[name] for name in LEVELS]
    torch.testing.assert_close(
        co2_part[0][0], torch.zeros_like(co2_part[0][0]), atol=1e-12, rtol=0
    )
    for part, weight in zip(co2_part, profile):
        amplitude = part[1] / weight
        torch.testing.assert_close(
            amplitude, torch.full_like(amplitude, (co2_part[1][1, 0, 0] / profile[1]))
        )
    # warming where the profile is positive, for a positive heating
    assert torch.all(co2_part[1][1] > 0) and torch.all(co2_part[0][1] < 0)


def test_energy_temperature_sensitivity_is_the_energy_change_per_level():
    input_data, _, forcing_data, vertical_coord, _ = _co2_heating_case([CO2_REF])
    data = input_data | forcing_data
    atmosphere = AtmosphereData(data, vertical_coord)
    sensitivity = _energy_temperature_sensitivity(atmosphere, vertical_coord)
    torch.testing.assert_close(
        sensitivity.sum(dim=-1), _energy_correction_factor(atmosphere, vertical_coord)
    )
    for k, name in enumerate(LEVELS):
        warmed = AtmosphereData({**data, name: data[name] + 1.0}, vertical_coord)
        torch.testing.assert_close(
            warmed.total_energy_ace2_path - atmosphere.total_energy_ace2_path,
            sensitivity[..., k],
        )


def test_co2_heating_profile_must_match_the_levels():
    with pytest.raises(ValueError, match="temperature_profile"):
        _co2_corrected(
            [2 * CO2_REF], CO2HeatingConfig(CO2_REF, temperature_profile=[1.0] * 3)
        )


def test_co2_heating_profile_must_add_energy():
    with pytest.raises(ValueError, match="temperature_profile"):
        _co2_corrected(
            [2 * CO2_REF], CO2HeatingConfig(CO2_REF, temperature_profile=[-1.0, 0.0])
        )


@pytest.mark.parametrize("profile", [[0.0, 0.0], [1.0, float("nan")], []])
def test_co2_heating_rejects_a_degenerate_profile(profile: list[float]):
    with pytest.raises(ValueError, match="temperature_profile"):
        CO2HeatingConfig(CO2_REF, temperature_profile=profile)


def _learned_co2_corrector(co2_heating: CO2HeatingConfig, ops, vertical_coord):
    config = EnergyBudgetConfig(
        "constant_temperature",
        constant_unaccounted_heating=1.5,
        co2_heating=co2_heating,
    )
    corrector = AtmosphereCorrectorConfig(total_energy_budget_correction=config)._build(
        ops, vertical_coord, TIMESTEP
    )
    for module in corrector.torch_modules:
        module.double()
    return corrector


def _implied_heating_of(corrector, co2: list[float]) -> torch.Tensor:
    input_data, gen_data, forcing_data, vertical_coord, ops = _co2_heating_case(co2)
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    gen = AtmosphereData(gen_data | corrected | forcing_data, vertical_coord)
    input = AtmosphereData(input_data, vertical_coord)
    energy_tendency = (
        ops.area_weighted_mean(gen.total_energy_ace2_path)
        - ops.area_weighted_mean(input.total_energy_ace2_path)
    ) / TIMESTEP.total_seconds()
    return energy_tendency - ops.area_weighted_mean(gen.net_energy_flux_into_atmosphere)


def _learned_co2_case(co2_heating: CO2HeatingConfig, co2: list[float]):
    _, _, _, vertical_coord, ops = _co2_heating_case(co2)
    corrector = _learned_co2_corrector(co2_heating, ops, vertical_coord)
    (module,) = corrector.torch_modules
    return corrector, module.co2_heating


def test_learned_co2_heating_starts_at_the_configured_heating():
    co2 = [CO2_REF, 2 * CO2_REF]
    fixed = _co2_corrected(
        co2, CO2HeatingConfig(CO2_REF, temperature_profile=[-0.2, 1.0])
    )
    learned = CO2HeatingConfig(
        CO2_REF,
        temperature_profile=[-0.2, 1.0],
        learn_forcing_per_ln_co2=True,
        positive_forcing_per_ln_co2=True,
        learn_temperature_profile=True,
    )
    corrector, _ = _learned_co2_case(learned, co2)
    input_data, gen_data, forcing_data, _, _ = _co2_heating_case(co2)
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    for name in LEVELS:
        torch.testing.assert_close(corrected[name] - gen_data[name], fixed[name])


def test_learned_co2_profile_keeps_the_column_energy_change_and_gets_gradients():
    co2 = [CO2_REF, 2 * CO2_REF, 0.7 * CO2_REF]
    learned = CO2HeatingConfig(
        CO2_REF,
        temperature_profile=[-0.2, 1.0],
        learn_forcing_per_ln_co2=True,
        learn_temperature_profile=True,
    )
    corrector, parameters = _learned_co2_case(learned, co2)
    with torch.no_grad():
        parameters.forcing_per_ln_co2_raw.fill_(2.0)
        parameters.temperature_profile_raw.copy_(torch.tensor([0.3, -0.4]))
    heating = _implied_heating_of(corrector, co2)
    expected = 1.5 + 7.35 * torch.log(torch.tensor(co2, dtype=torch.float64) / CO2_REF)
    torch.testing.assert_close(heating, expected, atol=1e-6, rtol=0)
    input_data, gen_data, forcing_data, _, _ = _co2_heating_case(co2)
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    corrected["air_temperature_0"].sum().backward()
    assert parameters.forcing_per_ln_co2_raw.grad.abs() > 0
    assert torch.all(parameters.temperature_profile_raw.grad.abs() > 0)


def test_learned_co2_profile_floor_keeps_the_correction_finite():
    learned = CO2HeatingConfig(
        CO2_REF, temperature_profile=[-0.2, 1.0], learn_temperature_profile=True
    )
    corrector, parameters = _learned_co2_case(learned, [2 * CO2_REF])
    with torch.no_grad():
        # a profile that removes energy from the column overall
        parameters.temperature_profile_raw.copy_(torch.tensor([-5.0, -1.0]))
    input_data, gen_data, forcing_data, _, _ = _co2_heating_case([2 * CO2_REF])
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    for name in LEVELS:
        assert torch.all(torch.isfinite(corrected[name]))


def test_learned_co2_profile_floor_keeps_the_column_energy_change():
    """When the floor binds, the profile delivers a different energy than asked
    for (even the opposite sign); the uniform correction must make up the
    difference, so the column still gains exactly the configured heating."""
    learned = CO2HeatingConfig(
        CO2_REF, temperature_profile=[-0.2, 1.0], learn_temperature_profile=True
    )
    co2 = [2 * CO2_REF, 0.7 * CO2_REF]
    reference, _ = _learned_co2_case(learned, co2)
    expected = _implied_heating_of(reference, co2)
    corrector, parameters = _learned_co2_case(learned, co2)
    with torch.no_grad():
        # a profile that removes energy from the column overall
        parameters.temperature_profile_raw.copy_(torch.tensor([-5.0, -1.0]))
    heating = _implied_heating_of(corrector, co2)
    torch.testing.assert_close(heating, expected, atol=1e-6, rtol=0)


def test_positive_learned_co2_coefficient_stays_positive():
    learned = CO2HeatingConfig(
        CO2_REF, learn_forcing_per_ln_co2=True, positive_forcing_per_ln_co2=True
    )
    _, parameters = _learned_co2_case(learned, [2 * CO2_REF])
    assert float(parameters.forcing_per_ln_co2().detach()) == pytest.approx(5.35)
    with torch.no_grad():
        parameters.forcing_per_ln_co2_raw.fill_(-100.0)
    assert 0.0 <= float(parameters.forcing_per_ln_co2().detach()) < 1e-6


def test_learned_co2_corrector_state_round_trip():
    learned = CO2HeatingConfig(
        CO2_REF,
        temperature_profile=[-0.2, 1.0],
        learn_forcing_per_ln_co2=True,
        learn_temperature_profile=True,
    )
    corrector, parameters = _learned_co2_case(learned, [2 * CO2_REF])
    with torch.no_grad():
        parameters.forcing_per_ln_co2_raw.fill_(0.5)
        parameters.temperature_profile_raw.fill_(0.1)
    state = corrector.get_state()
    other, other_parameters = _learned_co2_case(learned, [2 * CO2_REF])
    other.load_state(state)
    assert other.learned_values().keys() == corrector.learned_values().keys()
    for name, value in corrector.learned_values().items():
        torch.testing.assert_close(other.learned_values()[name], value)
    assert set(corrector.learned_values()) == {
        "co2_heating/forcing_per_ln_co2",
        "co2_heating/temperature_profile_0",
        "co2_heating/temperature_profile_1",
    }


def test_fixed_co2_heating_has_no_learned_state():
    _, _, _, vertical_coord, ops = _co2_heating_case([CO2_REF])
    corrector = _learned_co2_corrector(CO2HeatingConfig(CO2_REF), ops, vertical_coord)
    assert corrector.torch_modules == []
    assert corrector.get_state() == {}


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"positive_forcing_per_ln_co2": True}, "requires learn_forcing"),
        (
            {
                "learn_forcing_per_ln_co2": True,
                "positive_forcing_per_ln_co2": True,
                "forcing_per_ln_co2": -1.0,
            },
            "positive forcing_per_ln_co2",
        ),
        ({"learn_temperature_profile": True}, "requires temperature_profile"),
        ({"coefficient_scale": 0.0}, "coefficient_scale"),
        ({"profile_scale": float("nan")}, "profile_scale"),
    ],
)
def test_learned_co2_heating_config_is_validated(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        CO2HeatingConfig(CO2_REF, **kwargs)


def _flux_forcing_case(terms: list[LearnedFluxForcingConfig]):
    torch.manual_seed(0)
    shape = (2, 5, 5)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        shape
    )
    forcing_data["AOD"] = 0.1 + 0.05 * torch.rand(size=shape)
    ops = LatLonOperations(torch.ones(shape[-2:]))
    corrector = AtmosphereCorrectorConfig(learned_flux_forcing=terms)._build(
        ops, vertical_coord, TIMESTEP
    )
    return corrector, input_data, gen_data, forcing_data


def test_learned_flux_forcing_starts_at_zero_and_adds_coef_times_field():
    term = LearnedFluxForcingConfig(
        "AOD", ["USWRFsfc", "USWRFtoa"], reference=0.1, scale=0.05
    )
    corrector, input_data, gen_data, forcing_data = _flux_forcing_case([term])
    result = corrector(input_data, gen_data, forcing_data, None)
    for name in ["USWRFsfc", "USWRFtoa"]:
        torch.testing.assert_close(result.corrected[name], gen_data[name])
    (module,) = corrector.torch_modules
    with torch.no_grad():
        module.flux_forcing.coefficients_raw[0].copy_(torch.tensor([-20.0, 5.0]))
    result = corrector(input_data, gen_data, forcing_data, None)
    x = (forcing_data["AOD"] - 0.1) / 0.05
    torch.testing.assert_close(
        result.corrected["USWRFsfc"], gen_data["USWRFsfc"] - 20.0 * x
    )
    torch.testing.assert_close(
        result.corrected["USWRFtoa"], gen_data["USWRFtoa"] + 5.0 * x
    )
    assert corrector.learned_values() == {
        "flux_forcing/AOD/USWRFsfc": pytest.approx(-20.0),
        "flux_forcing/AOD/USWRFtoa": pytest.approx(5.0),
    }


def test_learned_flux_forcing_terms_add_up_and_get_gradients():
    terms = [
        LearnedFluxForcingConfig("AOD", ["USWRFsfc"], coefficient_scale=10.0),
        LearnedFluxForcingConfig(
            "AOD", ["USWRFsfc"], transform="log", reference=0.1, log_offset=0.01
        ),
    ]
    corrector, input_data, gen_data, forcing_data = _flux_forcing_case(terms)
    (module,) = corrector.torch_modules
    with torch.no_grad():
        module.flux_forcing.coefficients_raw[0].fill_(1.0)
        module.flux_forcing.coefficients_raw[1].fill_(2.0)
    corrected = corrector(input_data, gen_data, forcing_data, None).corrected
    aod = forcing_data["AOD"]
    expected = gen_data["USWRFsfc"] + 10.0 * aod + 2.0 * torch.log((aod + 0.01) / 0.11)
    torch.testing.assert_close(corrected["USWRFsfc"], expected)
    corrected["USWRFsfc"].sum().backward()
    for raw in module.flux_forcing.coefficients_raw:
        assert raw.grad is not None and torch.all(raw.grad.abs() > 0)


def test_learned_flux_forcing_runs_before_the_energy_budget():
    """The budget's temperature correction sees the perturbed flux."""
    term = LearnedFluxForcingConfig("AOD", ["USWRFtoa"])
    torch.manual_seed(0)
    shape = (2, 5, 5)
    input_data, gen_data, forcing_data, vertical_coord = _get_corrector_test_input(
        shape
    )
    forcing_data["AOD"] = torch.ones(shape)
    ops = LatLonOperations(torch.ones(shape[-2:]))
    temperatures = []
    for coefficient in [0.0, 10.0]:
        corrector = AtmosphereCorrectorConfig(
            learned_flux_forcing=[term],
            total_energy_budget_correction=EnergyBudgetConfig("constant_temperature"),
        )._build(ops, vertical_coord, TIMESTEP)
        with torch.no_grad():
            corrector.torch_modules[0].flux_forcing.coefficients_raw[0].fill_(
                coefficient
            )
        corrected = corrector(input_data, gen_data, forcing_data, None).corrected
        temperatures.append(corrected["air_temperature_0"])
    # 10 W/m2 more reflected at the top of the atmosphere cools the column
    assert torch.all(temperatures[1] < temperatures[0])


def test_learned_flux_forcing_state_round_trip():
    term = LearnedFluxForcingConfig("AOD", ["USWRFsfc", "USWRFtoa"])
    corrector, *_ = _flux_forcing_case([term])
    with torch.no_grad():
        corrector.torch_modules[0].flux_forcing.coefficients_raw[0].fill_(-3.0)
    other, *_ = _flux_forcing_case([term])
    other.load_state(corrector.get_state())
    assert other.learned_values() == corrector.learned_values()


def test_learned_flux_forcing_requires_the_forcing_and_the_output():
    corrector, input_data, gen_data, forcing_data = _flux_forcing_case(
        [LearnedFluxForcingConfig("missing", ["USWRFsfc"])]
    )
    with pytest.raises(ValueError, match="corrector_forcing_names"):
        corrector(input_data, gen_data, forcing_data, None)
    corrector, input_data, gen_data, forcing_data = _flux_forcing_case(
        [LearnedFluxForcingConfig("AOD", ["not_predicted"])]
    )
    with pytest.raises(ValueError, match="not predicted"):
        corrector(input_data, gen_data, forcing_data, None)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"output_names": []}, "must not be empty"),
        ({"output_names": ["a", "a"]}, "unique"),
        ({"scale": 0.0}, "scale"),
        ({"coefficient_scale": -1.0}, "coefficient_scale"),
        ({"transform": "log", "reference": 0.0}, "log_offset"),
    ],
)
def test_learned_flux_forcing_config_is_validated(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        LearnedFluxForcingConfig(**{"name": "AOD", "output_names": ["a"], **kwargs})


def _term(
    mode: Literal["scattering", "scattering_split", "absorbing"], **kwargs: Any
) -> AerosolRadiativeTermConfig:
    return AerosolRadiativeTermConfig(
        "SO4",
        mode,
        toa_upward_name="USWRFtoa",
        surface_net_name="SWnet",
        surface_downward_name="DSWRFsfc",
        insolation_name="SOLIN",
        **kwargs,
    )


def _aerosol_case(terms, latitudes=None):
    torch.manual_seed(0)
    shape = (2, 4, 6)
    gen_data = {
        "USWRFtoa": 100 + torch.rand(shape),
        "SWnet": 150 + torch.rand(shape),
        "DSWRFsfc": 180 + torch.rand(shape),
    }
    forcing_data = {
        "SOLIN": 300 * torch.rand(shape),
        "SO4": 1e-5 * torch.rand(shape),
    }
    ops = LatLonOperations(torch.ones(shape[-2:]))
    corrector = AtmosphereCorrectorConfig(aerosol_radiative_forcing=terms)._build(
        ops, None, TIMESTEP, latitudes=latitudes
    )
    return corrector, gen_data, forcing_data


def _deltas(corrector, gen_data, forcing_data):
    corrected = corrector({}, gen_data, forcing_data, None).corrected
    return {k: corrected[k] - gen_data[k] for k in gen_data}


def test_aerosol_scattering_reflects_and_keeps_the_column():
    term = _term("scattering", initial_coefficient=0.05, scale=1e-5)
    corrector, gen_data, forcing_data = _aerosol_case([term])
    d = _deltas(corrector, gen_data, forcing_data)
    expected = 0.05 * forcing_data["SOLIN"] * forcing_data["SO4"] / 1e-5
    torch.testing.assert_close(d["USWRFtoa"], expected)
    torch.testing.assert_close(d["SWnet"], -expected)
    torch.testing.assert_close(d["DSWRFsfc"], -expected)
    # net TOA shortwave changes by -dUSWRFtoa, as much as the surface net:
    # the column's absorbed shortwave is unchanged
    torch.testing.assert_close(-d["USWRFtoa"], d["SWnet"])


def test_aerosol_absorbing_keeps_the_toa_and_heats_the_column():
    term = _term("absorbing", initial_coefficient=0.02, scale=1e-5)
    corrector, gen_data, forcing_data = _aerosol_case([term])
    d = _deltas(corrector, gen_data, forcing_data)
    expected = 0.02 * forcing_data["SOLIN"] * forcing_data["SO4"] / 1e-5
    torch.testing.assert_close(d["USWRFtoa"], torch.zeros_like(expected))
    torch.testing.assert_close(d["SWnet"], -expected)
    torch.testing.assert_close(d["DSWRFsfc"], -expected)


def test_aerosol_split_has_separate_toa_and_surface_coefficients():
    term = _term(
        "scattering_split",
        initial_coefficient=0.06,
        initial_surface_coefficient=0.03,
        scale=1e-5,
    )
    corrector, gen_data, forcing_data = _aerosol_case([term])
    d = _deltas(corrector, gen_data, forcing_data)
    sx = forcing_data["SOLIN"] * forcing_data["SO4"] / 1e-5
    torch.testing.assert_close(d["USWRFtoa"], 0.06 * sx)
    torch.testing.assert_close(d["SWnet"], -0.03 * sx)


def test_aerosol_effect_vanishes_at_night():
    term = _term("scattering", scale=1e-5)
    corrector, gen_data, forcing_data = _aerosol_case([term])
    forcing_data["SOLIN"] = torch.zeros_like(forcing_data["SOLIN"])
    for delta in _deltas(corrector, gen_data, forcing_data).values():
        torch.testing.assert_close(delta, torch.zeros_like(delta))


def test_aerosol_reference_map_gives_an_anomaly(tmp_path):
    reference = 5e-6 * torch.rand(4, 6)
    path = tmp_path / "reference.nc"
    xr.Dataset({"SO4": (("lat", "lon"), reference.numpy())}).to_netcdf(path)
    term = _term(
        "scattering", initial_coefficient=0.05, scale=1e-5, reference_path=str(path)
    )
    corrector, gen_data, forcing_data = _aerosol_case([term])
    d = _deltas(corrector, gen_data, forcing_data)
    expected = 0.05 * forcing_data["SOLIN"] * (forcing_data["SO4"] - reference) / 1e-5
    torch.testing.assert_close(d["USWRFtoa"], expected)


def test_aerosol_learned_coefficients_stay_positive_and_get_gradients():
    term = _term("scattering_split", initial_coefficient=0.05, scale=1e-5)
    corrector, gen_data, forcing_data = _aerosol_case([term])
    (module,) = corrector.torch_modules
    parameters = module.aerosol_radiative_forcing
    corrected = corrector({}, gen_data, forcing_data, None).corrected
    (corrected["USWRFtoa"].sum() - corrected["SWnet"].sum()).backward()
    assert torch.all(parameters.raw_0.grad.abs() > 0)
    with torch.no_grad():
        parameters.raw_0.fill_(-100.0)
    assert torch.all(parameters.coefficients(0) >= 0)
    values = corrector.learned_values()
    assert set(values) == {
        "aerosol/SO4/scattering_split/c",
        "aerosol/SO4/scattering_split/c_surface",
    }


def test_aerosol_latitude_modes_shape_the_coefficient():
    latitudes = torch.linspace(-60.0, 60.0, 4)
    term = _term("scattering", initial_coefficient=0.05, scale=1e-5, latitude_modes=2)
    corrector, gen_data, forcing_data = _aerosol_case([term], latitudes)
    parameters = corrector.torch_modules[0].aerosol_radiative_forcing
    with torch.no_grad():
        parameters.phi_0.copy_(torch.tensor([0.5, 0.0]))
    d = _deltas(corrector, gen_data, forcing_data)
    mu = torch.sin(torch.deg2rad(latitudes))
    expected = (
        0.05
        * torch.exp(0.5 * mu)[:, None]
        * forcing_data["SOLIN"]
        * forcing_data["SO4"]
        / 1e-5
    )
    torch.testing.assert_close(d["USWRFtoa"], expected)


def test_aerosol_fixed_terms_have_no_parameters_and_state_round_trips():
    fixed = _term("scattering", learn=False)
    corrector, *_ = _aerosol_case([fixed])
    assert corrector.torch_modules == []
    assert corrector.get_state() == {}
    learned = _term("absorbing")
    corrector, *_ = _aerosol_case([learned])
    with torch.no_grad():
        corrector.torch_modules[0].aerosol_radiative_forcing.raw_0.fill_(0.3)
    other, *_ = _aerosol_case([learned])
    other.load_state(corrector.get_state())
    assert other.learned_values() == corrector.learned_values()


def test_aerosol_requires_insolation_and_outputs():
    term = _term("scattering")
    corrector, gen_data, forcing_data = _aerosol_case([term])
    del forcing_data["SOLIN"]
    with pytest.raises(ValueError, match="corrector_forcing_names"):
        corrector({}, gen_data, forcing_data, None)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"initial_coefficient": 0.0}, "positive"),
        ({"initial_surface_coefficient": 0.1}, "only used by scattering_split"),
        ({"scale": -1.0}, "scale"),
        ({"latitude_modes": -1}, "latitude_modes"),
        ({"transform": "log"}, "log_offset"),
    ],
)
def test_aerosol_term_config_is_validated(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        AerosolRadiativeTermConfig(**{"name": "SO4", "mode": "scattering", **kwargs})


def test_aerosol_linear_and_log_terms_of_one_field_log_separately():
    terms = [
        _term("scattering", scale=1e-5),
        _term("scattering", transform="log", log_offset=1e-6),
    ]
    corrector, *_ = _aerosol_case(terms)
    assert set(corrector.learned_values()) == {
        "aerosol/SO4/scattering/c",
        "aerosol/SO4/scattering/log/c",
    }
