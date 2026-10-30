import pytest
import torch

from fme.core.surface_fractions import compute_surface_fractions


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
