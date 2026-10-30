"""Surface fractions shared by the coupler and standalone training.

The coupler owns the land / ocean / sea-ice partition of each atmosphere grid
cell: it is computed here from one static land fraction and the ocean's sea ice,
and every component that needs the partition (the atmosphere's fraction inputs
and its surface-temperature prescriber) gets it from this function, in coupled
runs and in standalone training alike.
"""

import dataclasses
from typing import Literal, Protocol

import torch

from fme.core.ocean_data import OCEAN_FIELD_NAME_PREFIXES
from fme.core.typing_ import TensorDict, TensorMapping

SeaIceFractionKind = Literal["sea_ice_fraction", "ocean_sea_ice_fraction"]


class HasMaskTensors(Protocol):
    def get_mask_tensor_for(self, name: str) -> torch.Tensor | None: ...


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


def get_sea_ice_fraction_kind(name: str) -> SeaIceFractionKind | None:
    """Whether the sea-ice field ``name`` is a fraction of the grid cell
    ("sea_ice_fraction") or of the sea surface ("ocean_sea_ice_fraction"), as
    registered in OCEAN_FIELD_NAME_PREFIXES; None if it is registered as
    neither.
    """
    if name in OCEAN_FIELD_NAME_PREFIXES["sea_ice_fraction"]:
        return "sea_ice_fraction"
    if name in OCEAN_FIELD_NAME_PREFIXES["ocean_sea_ice_fraction"]:
        return "ocean_sea_ice_fraction"
    return None


def compute_surface_fractions_from_ocean(
    land_fraction: torch.Tensor,
    sea_ice: torch.Tensor,
    sea_ice_name: str,
    ocean_mask: torch.Tensor | None = None,
) -> SurfaceFractions:
    """Partition each grid cell from the ocean model's sea-ice field
    ``sea_ice_name``, read as a cell or sea-surface fraction according to its
    registration in OCEAN_FIELD_NAME_PREFIXES (see compute_surface_fractions).
    """
    kind = get_sea_ice_fraction_kind(sea_ice_name)
    if kind is None:
        raise ValueError(
            f"{sea_ice_name} is not registered in OCEAN_FIELD_NAME_PREFIXES as a "
            "sea ice fraction."
        )
    if kind == "sea_ice_fraction":
        return compute_surface_fractions(
            land_fraction, sea_ice_fraction=sea_ice, ocean_mask=ocean_mask
        )
    return compute_surface_fractions(
        land_fraction, ocean_sea_ice_fraction=sea_ice, ocean_mask=ocean_mask
    )


def zero_off_mask(fields: TensorMapping, masks: HasMaskTensors) -> TensorDict:
    """Set each field to 0 where its mask (looked up by the field's name) is
    0, as the coupler fills the fields the ocean supplies to the atmosphere.
    Fields without a mask are returned unchanged.
    """
    result = dict(fields)
    for name, tensor in fields.items():
        mask = masks.get_mask_tensor_for(name)
        if mask is not None:
            result[name] = tensor.where(mask.expand(tensor.shape) != 0, 0)
    return result


def ocean_fields_for_atmosphere(
    fields_from_ocean: TensorMapping,
    land_fraction: torch.Tensor,
    masks: HasMaskTensors,
    *,
    sea_ice_fraction_name: str,
    land_fraction_name: str,
    ocean_fraction_name: str,
    sea_ice_fraction_name_in_atmosphere: str,
    sea_surface_temperature_name: str,
    land_off_ocean_mask: bool,
) -> TensorDict:
    """The ocean fields and the surface partition the coupler hands the
    atmosphere, used by the coupler and by standalone atmosphere training alike.

    The partition is computed from ``land_fraction`` and the ocean's sea ice
    ``fields_from_ocean[sea_ice_fraction_name]``. The other fields are set to 0
    off their masks (``zero_off_mask``).

    Args:
        fields_from_ocean: The ocean fields passed to the atmosphere, including
            the sea ice.
        land_fraction: The atmosphere's land fraction.
        masks: The ocean model's spatial masks.
        sea_ice_fraction_name: Name of the ocean's sea-ice field, registered in
            OCEAN_FIELD_NAME_PREFIXES as a cell or sea-surface fraction.
        land_fraction_name: Name of the atmosphere's land fraction.
        ocean_fraction_name: Name of the atmosphere's open-ocean fraction.
        sea_ice_fraction_name_in_atmosphere: Name of the atmosphere's sea-ice
            fraction (of the grid cell). If it equals sea_ice_fraction_name, it
            replaces the ocean's field.
        sea_surface_temperature_name: Name of the ocean's SST; its mask is the
            ocean's surface mask.
        land_off_ocean_mask: If True, cells outside the ocean's surface mask
            count as land (see compute_surface_fractions), the returned
            fractions are not zeroed again, and the land fraction is returned
            too. If False, the land fraction is not returned and the ocean and
            sea-ice fractions are zeroed off their masks like every other field.

    Returns:
        The fields from the ocean, filled off their masks, with the open-ocean
        and sea-ice fractions and, if land_off_ocean_mask, the land fraction.
    """
    ocean_mask = (
        masks.get_mask_tensor_for(sea_surface_temperature_name)
        if land_off_ocean_mask
        else None
    )
    fractions = compute_surface_fractions_from_ocean(
        land_fraction,
        fields_from_ocean[sea_ice_fraction_name],
        sea_ice_fraction_name,
        ocean_mask=ocean_mask,
    )
    fields = dict(fields_from_ocean)
    fields[sea_ice_fraction_name_in_atmosphere] = fractions.sea_ice
    fields[ocean_fraction_name] = fractions.ocean
    if not land_off_ocean_mask:
        return zero_off_mask(fields, masks)
    # the partition is already consistent with the mask; zeroing it would zero
    # the land fraction
    partition = {
        land_fraction_name: fractions.land,
        sea_ice_fraction_name_in_atmosphere: fields.pop(
            sea_ice_fraction_name_in_atmosphere
        ),
        ocean_fraction_name: fields.pop(ocean_fraction_name),
    }
    return {**zero_off_mask(fields, masks), **partition}
