import pytest
import torch

from fme.core.spatial_mask_provider import SpatialMaskProvider
from fme.core.surface_fractions import (
    compute_surface_fractions,
    compute_surface_fractions_from_ocean,
    ocean_fields_for_atmosphere,
    zero_off_mask,
)


def test_zero_off_mask_uses_each_fields_own_mask():
    mask_2d = torch.tensor([[1.0, 0.0, 1.0]])
    mask_sst = torch.tensor([[1.0, 1.0, 0.0]])
    masks = SpatialMaskProvider({"mask_2d": mask_2d, "mask_sst": mask_sst})
    fields = {
        "sst": torch.full((2, 1, 3), float("nan")),
        "ice": torch.ones(2, 1, 3),
    }
    filled = zero_off_mask(fields, masks)
    assert torch.equal(filled["ice"], mask_2d.expand(2, 1, 3))
    assert torch.all(filled["sst"][..., 2] == 0)
    assert torch.isnan(filled["sst"][..., :2]).all()
    assert torch.isnan(fields["sst"]).all()  # the input is not changed
    unmasked = zero_off_mask(fields, SpatialMaskProvider())
    assert unmasked["ice"] is fields["ice"]


def _ocean_fields(land_off_ocean_mask: bool):
    torch.manual_seed(0)
    mask = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
    fields = {
        "ocean_sea_ice_fraction": torch.rand(2, 1, 4),
        "sst": torch.rand(2, 1, 4),
    }
    for tensor in fields.values():
        tensor[..., 1] = float("nan")
    land = torch.rand(2, 1, 4)
    result = ocean_fields_for_atmosphere(
        fields,
        land,
        SpatialMaskProvider({"mask_2d": mask}),
        sea_ice_fraction_name="ocean_sea_ice_fraction",
        land_fraction_name="LANDFRAC",
        ocean_fraction_name="OCNFRAC",
        sea_ice_fraction_name_in_atmosphere="ICEFRAC",
        sea_surface_temperature_name="sst",
        land_off_ocean_mask=land_off_ocean_mask,
    )
    return fields, land, mask, result


def test_ocean_fields_for_atmosphere_land_off_ocean_mask():
    fields, land, mask, result = _ocean_fields(land_off_ocean_mask=True)
    assert set(result) == {
        "ocean_sea_ice_fraction",
        "sst",
        "LANDFRAC",
        "OCNFRAC",
        "ICEFRAC",
    }
    expected = compute_surface_fractions(
        land, ocean_sea_ice_fraction=fields["ocean_sea_ice_fraction"], ocean_mask=mask
    )
    assert torch.equal(result["LANDFRAC"], expected.land)
    assert torch.equal(result["OCNFRAC"], expected.ocean)
    assert torch.equal(result["ICEFRAC"], expected.sea_ice)
    for name in ("sst", "ocean_sea_ice_fraction"):
        assert torch.all(result[name][..., 1] == 0)
        assert torch.equal(result[name][..., 0], fields[name][..., 0])


def test_ocean_fields_for_atmosphere_without_land_off_ocean_mask():
    """The behaviour of earlier checkpoints: the land fraction is not returned
    and the fractions are zeroed off the mask like the other fields."""
    fields, land, _, result = _ocean_fields(land_off_ocean_mask=False)
    assert "LANDFRAC" not in result
    expected = compute_surface_fractions(
        land, ocean_sea_ice_fraction=fields["ocean_sea_ice_fraction"]
    )
    assert torch.all(result["OCNFRAC"][..., 1] == 0)
    assert torch.equal(result["OCNFRAC"][..., 0], expected.ocean[..., 0])
    assert torch.equal(result["ICEFRAC"][..., 2:], expected.sea_ice[..., 2:])


def test_compute_surface_fractions_from_ocean_reads_the_registered_kind():
    land = torch.tensor([0.5])
    ice = torch.tensor([0.4])
    cell = compute_surface_fractions_from_ocean(land, ice, "sea_ice_fraction")
    torch.testing.assert_close(cell.sea_ice, ice)
    concentration = compute_surface_fractions_from_ocean(
        land, ice, "ocean_sea_ice_fraction"
    )
    torch.testing.assert_close(concentration.sea_ice, ice * (1 - land))
    with pytest.raises(ValueError, match="not registered"):
        compute_surface_fractions_from_ocean(land, ice, "ICEFRAC")


def test_partition_sums_to_one_with_mask():
    torch.manual_seed(0)
    land = torch.rand(3, 4, 5)
    concentration = torch.rand(3, 4, 5)
    mask = (torch.rand(4, 5) > 0.3).float()
    concentration[:, mask == 0] = float("nan")  # the ocean has no value off-mask
    fractions = compute_surface_fractions(
        land, ocean_sea_ice_fraction=concentration, ocean_mask=mask
    )
    total = fractions.land + fractions.ocean + fractions.sea_ice
    torch.testing.assert_close(total, torch.ones_like(total))
    off = mask.expand_as(land) == 0
    assert torch.all(fractions.land[off] == 1)
    assert torch.all(fractions.ocean[off] == 0)
    assert torch.all(fractions.sea_ice[off] == 0)
    on = ~off
    torch.testing.assert_close(fractions.land[on], land[on])
    torch.testing.assert_close(fractions.sea_ice[on], (concentration * (1 - land))[on])


def test_cell_sea_ice_fraction_without_mask_matches_previous_coupler_arithmetic():
    land = torch.tensor([0.0, 0.5, 0.9])
    sea_ice = torch.tensor([0.2, 0.6, float("nan")])
    fractions = compute_surface_fractions(land, sea_ice_fraction=sea_ice)
    torch.testing.assert_close(fractions.land, land)
    torch.testing.assert_close(fractions.sea_ice, torch.tensor([0.2, 0.6, 0.0]))
    # ocean fraction is clipped at 0 where land + sea ice exceed 1
    torch.testing.assert_close(fractions.ocean, torch.tensor([0.8, 0.0, 0.1]))


def test_requires_exactly_one_sea_ice_input():
    land = torch.zeros(2)
    with pytest.raises(ValueError):
        compute_surface_fractions(land)
    with pytest.raises(ValueError):
        compute_surface_fractions(
            land, sea_ice_fraction=land, ocean_sea_ice_fraction=land
        )
