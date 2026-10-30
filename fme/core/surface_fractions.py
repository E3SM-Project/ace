"""Surface fractions shared by the coupler and standalone training.

The coupler owns the land / ocean / sea-ice partition of each atmosphere grid
cell: it is computed here from one static land fraction and the ocean's sea ice,
and every component that needs the partition (the atmosphere's fraction inputs
and its surface-temperature prescriber) gets it from this function, in coupled
runs and in standalone training alike.
"""

import dataclasses

import torch


@dataclasses.dataclass
class SurfaceFractions:
    """Land, open-ocean and sea-ice fractions of each grid cell."""

    land: torch.Tensor
    ocean: torch.Tensor
    sea_ice: torch.Tensor


def compute_surface_fractions(
    land_fraction: torch.Tensor,
    *,
    sea_ice_fraction: torch.Tensor | None = None,
    ocean_sea_ice_fraction: torch.Tensor | None = None,
    ocean_mask: torch.Tensor | None = None,
) -> SurfaceFractions:
    """Partition each grid cell into land, open ocean and sea ice.

    Exactly one of ``sea_ice_fraction`` (sea ice as a fraction of the grid cell)
    and ``ocean_sea_ice_fraction`` (sea ice as a fraction of the sea surface, i.e.
    a concentration) must be given. NaN sea ice (outside the ocean model's grid)
    counts as no sea ice.

    If ``ocean_mask`` is given (nonzero where the ocean model has a wet surface
    cell), cells outside it count as land: the ocean model can supply neither SST
    nor sea ice there, so the returned land fraction is 1 and the ocean and sea-ice
    fractions are 0. With a mask, land + ocean + sea_ice == 1 on every cell where
    the sea-ice fraction does not exceed the sea surface.

    Args:
        land_fraction: Static land fraction of each grid cell.
        sea_ice_fraction: Sea-ice fraction of each grid cell.
        ocean_sea_ice_fraction: Sea-ice fraction of the sea surface.
        ocean_mask: The ocean model's surface mask, broadcastable to
            ``land_fraction``.

    Returns:
        The land, open-ocean and sea-ice fractions. The open-ocean fraction is
        clipped at zero.
    """
    if (sea_ice_fraction is None) == (ocean_sea_ice_fraction is None):
        raise ValueError(
            "Exactly one of sea_ice_fraction and ocean_sea_ice_fraction must be given."
        )
    land = land_fraction
    if ocean_mask is not None:
        land = torch.where(ocean_mask == 0, torch.ones_like(land), land)
    if sea_ice_fraction is not None:
        sea_ice = torch.nan_to_num(sea_ice_fraction)
    else:
        assert ocean_sea_ice_fraction is not None
        sea_ice = torch.nan_to_num(ocean_sea_ice_fraction) * (1 - land)
    if ocean_mask is not None:
        sea_ice = torch.where(ocean_mask == 0, torch.zeros_like(sea_ice), sea_ice)
    ocean = torch.clip(1 - land - sea_ice, min=0)
    return SurfaceFractions(land=land, ocean=ocean, sea_ice=sea_ice)
