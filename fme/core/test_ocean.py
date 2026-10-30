import datetime

import pytest
import torch

from fme.core.ocean import (
    OceanConfig,
    SlabOceanConfig,
    mixed_layer_temperature_tendency,
)
from fme.core.prescriber import Prescriber

TIMESTEP = datetime.timedelta(hours=6)


def test_ocean_prescribed():
    config = OceanConfig(surface_temperature_name="sst", ocean_fraction_name="of")
    ocean = config.build(in_names=["sst"], out_names=["sst"], timestep=TIMESTEP)
    target_data = {"sst": torch.tensor([22.0, 25.0]), "of": torch.tensor([0.2, 0.8])}
    input_data = {"sst": torch.tensor([20.0, 21.0]), "foo": torch.tensor([1, 2])}
    gen_data = {"sst": torch.tensor([23.0, 26.0]), "foo": torch.tensor([2, 3])}
    output_data = ocean(input_data, gen_data, target_data)
    expected_output = {"sst": torch.tensor([23.0, 25.0]), "foo": torch.tensor([2, 3])}
    assert set(output_data) == set(expected_output)
    for name in output_data:
        torch.testing.assert_close(output_data[name], expected_output[name])


def test_ocean_prescribed_from_separate_sst_field():
    config = OceanConfig(
        surface_temperature_name="ts",
        ocean_fraction_name="of",
        interpolate=True,
        sea_surface_temperature_name="sst",
    )
    ocean = config.build(in_names=["ts"], out_names=["ts"], timestep=TIMESTEP)
    # the SST field is required instead of the target surface temperature
    assert sorted(ocean.forcing_names) == ["of", "sst"]
    target_data = {
        "ts": torch.tensor([10.0, 11.0]),
        "sst": torch.tensor([22.0, 25.0]),
        "of": torch.tensor([0.25, 1.0]),
    }
    input_data = {"ts": torch.tensor([20.0, 21.0])}
    gen_data = {"ts": torch.tensor([23.0, 26.0]), "foo": torch.tensor([2.0, 3.0])}
    expected_ts = torch.tensor([0.25 * 22.0 + 0.75 * 23.0, 25.0])
    output_data = ocean(input_data, gen_data, target_data)
    torch.testing.assert_close(output_data["ts"], expected_ts)
    torch.testing.assert_close(output_data["foo"], gen_data["foo"])
    # prescribe_sst reads the same field
    prescribed = ocean.prescribe_sst(target_data, gen_data, target_data)
    torch.testing.assert_close(prescribed["ts"], expected_ts)


@pytest.mark.parametrize("interpolate", [False, True])
def test_ocean_prescribe_sst_without_sst_field_matches_prescriber(interpolate):
    """Without sea_surface_temperature_name, prescribe_sst is the prescriber
    applied to the target surface temperature, as before the option existed."""
    config = OceanConfig(
        surface_temperature_name="ts", ocean_fraction_name="of", interpolate=interpolate
    )
    ocean = config.build(in_names=["ts"], out_names=["ts"], timestep=TIMESTEP)
    assert sorted(ocean.forcing_names) == ["of", "ts"]
    prescriber = Prescriber(
        prescribed_name="ts", mask_name="of", mask_value=1, interpolate=interpolate
    )
    target_data = {"ts": torch.rand(4, 5), "of": torch.rand(4, 5)}
    gen_data = {"ts": torch.rand(4, 5), "foo": torch.rand(4, 5)}
    prescribed = ocean.prescribe_sst(target_data, gen_data, target_data)
    expected = prescriber(target_data, gen_data, target_data)
    assert set(prescribed) == set(expected)
    for name in expected:
        torch.testing.assert_close(prescribed[name], expected[name], rtol=0, atol=0)


def test_ocean_config_sst_field_must_differ_from_surface_temperature():
    with pytest.raises(ValueError, match="must differ"):
        OceanConfig(
            surface_temperature_name="ts",
            ocean_fraction_name="of",
            sea_surface_temperature_name="ts",
        )


def test_ocean_config_sst_field_rejected_with_slab():
    with pytest.raises(ValueError, match="slab"):
        OceanConfig(
            surface_temperature_name="ts",
            ocean_fraction_name="of",
            slab=SlabOceanConfig(mixed_layer_depth_name="mld", q_flux_name="qf"),
            sea_surface_temperature_name="sst",
        )


def test_ocean_config_sst_field_must_not_be_an_output():
    config = OceanConfig(
        surface_temperature_name="ts",
        ocean_fraction_name="of",
        sea_surface_temperature_name="sst",
    )
    with pytest.raises(ValueError, match="out_names"):
        config.build(in_names=["ts"], out_names=["ts", "sst"], timestep=TIMESTEP)


def test_ocean_slab():
    config = OceanConfig(
        surface_temperature_name="sst",
        ocean_fraction_name="of",
        slab=SlabOceanConfig(
            mixed_layer_depth_name="mld",
            q_flux_name="qf",
        ),
    )
    names_for_net_surface_energy_flux = [
        "DLWRFsfc",
        "ULWRFsfc",
        "DSWRFsfc",
        "USWRFsfc",
        "LHTFLsfc",
        "SHTFLsfc",
    ]
    fluxes = {k: torch.tensor([2.0]) for k in names_for_net_surface_energy_flux}
    expected_net_surface_energy_flux = torch.tensor([-4.0])
    ocean = config.build(in_names=["sst"], out_names=["sst"], timestep=TIMESTEP)
    target_data = {
        "mld": torch.tensor([25.0]),
        "of": torch.tensor([0.8]),
        "qf": torch.tensor([40.0]),
    }
    input_data = {"sst": torch.tensor([20.0])}
    gen_data = {**fluxes, "sst": torch.tensor([25.0])}
    output_data = ocean(input_data, gen_data, target_data)
    expected_sst_tendency = mixed_layer_temperature_tendency(
        expected_net_surface_energy_flux, target_data["qf"], target_data["mld"]
    )
    timestep_seconds = TIMESTEP / datetime.timedelta(seconds=1)
    expected_sst = input_data["sst"] + timestep_seconds * expected_sst_tendency
    expected_output = {**fluxes, "sst": expected_sst}
    assert set(output_data) == set(expected_output)
    for name in output_data:
        torch.testing.assert_close(output_data[name], expected_output[name])


def test_mixed_layer_temperature_tendency():
    f_net = torch.tensor([10.0])
    q_flux = torch.tensor([5.0])
    depth = torch.tensor([100.0])
    result = mixed_layer_temperature_tendency(
        f_net, q_flux, depth, density=5.0, specific_heat=3.0
    )
    expected_result = (f_net + q_flux) / (5 * 3 * depth)
    torch.testing.assert_close(result, expected_result)
