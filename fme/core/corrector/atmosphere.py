import dataclasses
import datetime
import logging
import math
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol

import torch
from torch import nn

import fme
from fme.core.atmosphere_data import (
    AtmosphereData,
    HasAtmosphereVerticalIntegral,
    compute_layer_thickness,
)
from fme.core.constants import GRAVITY, SPECIFIC_HEAT_OF_DRY_AIR_CONST_VOLUME
from fme.core.corrector.registry import (
    Correction,
    CorrectionSequence,
    CorrectorConfigABC,
)
from fme.core.corrector.state import CorrectorState
from fme.core.corrector.utils import ForcePositive
from fme.core.dataset_info import DatasetInfo
from fme.core.gridded_ops import GriddedOperations
from fme.core.registry.corrector import CorrectorSelector
from fme.core.typing_ import TensorDict, TensorMapping


class AreaWeightedMean(Protocol):
    def __call__(
        self, data: torch.Tensor, keepdim: bool = False, name: str | None = None
    ) -> torch.Tensor: ...


@dataclasses.dataclass
class CO2HeatingConfig:
    """Column heating that depends on the logarithm of a CO2 forcing.

    Adds ``H_co2 = forcing_per_ln_co2 * ln(C / reference_co2)`` in W/m**2 to
    the unaccounted heating of the total energy budget correction, where ``C``
    is the area-weighted global mean of the forcing ``name``. This lets a model
    that does not take CO2 as a network input feel it through its energy
    budget. ``H_co2`` is zero at ``C = reference_co2`` and changes by
    ``forcing_per_ln_co2 * ln(2)`` per doubling.

    ``C`` is read from the corrector's forcing data, which holds the forcings at
    the step's output time (the end of the step), the same time as the
    ``DSWRFtoa`` the budget uses. ``name`` must be an input of the step, e.g.
    one of its ``corrector_forcing_names``, so it is loaded without being a
    network input.

    By default ``H_co2`` is part of the vertically and horizontally uniform
    temperature correction. With ``temperature_profile`` (one weight ``w_k``
    per level, top first, as ``air_temperature_0`` is the top level) the CO2
    part of the correction is instead ``a * w_k`` at level ``k``, uniform in
    the horizontal, with ``a`` set so that the global-mean column energy
    changes by ``H_co2`` times the timestep; the rest of the correction stays
    uniform. The weights are a relative temperature-change shape: negative
    weights cool a level (e.g. the stratosphere) while the column gains
    ``H_co2``. Their energy-weighted sum must be positive, i.e. the shape must
    warm the column overall.

    Parameters:
        reference_co2: The concentration ``C_ref`` at which the heating is zero,
            in the units of the forcing ``name``. Must be positive.
        forcing_per_ln_co2: The heating per unit of ``ln(C / C_ref)`` in W/m**2.
            The default 5.35 is the simplified CO2 radiative forcing
            coefficient of Myhre et al. (1998).
        name: The name of the CO2 forcing variable.
        temperature_profile: Optional relative temperature change of each
            vertical level, top first, that distributes the CO2 heating.
            Defaults to None (the CO2 heating is vertically uniform).
        learn_forcing_per_ln_co2: If True, ``forcing_per_ln_co2`` is only the
            initial value of a trainable coefficient, optimized, checkpointed
            and averaged by the EMA with the network weights.
        positive_forcing_per_ln_co2: If True, keep the trainable coefficient
            positive with a softplus (``forcing_per_ln_co2`` must then be
            positive).
        learn_temperature_profile: If True, ``temperature_profile`` (which
            must be given) is only the initial value of trainable weights. The
            heating still changes the column energy by ``H_co2``; to keep the
            normalization finite, the energy-weighted sum of the weights is
            floored at a tenth of the energy-weighted sum of their magnitudes.
        coefficient_scale: Change of the trainable coefficient (in W/m**2, or
            of its softplus argument) per unit change of its raw parameter.
            With Adam, the coefficient moves by up to about the learning rate
            times this per step.
        profile_scale: The same for each trainable profile weight.
    """

    reference_co2: float
    forcing_per_ln_co2: float = 5.35
    name: str = "global_mean_co2"
    temperature_profile: list[float] | None = None
    learn_forcing_per_ln_co2: bool = False
    positive_forcing_per_ln_co2: bool = False
    learn_temperature_profile: bool = False
    coefficient_scale: float = 1.0
    profile_scale: float = 1.0

    def __post_init__(self):
        if not (math.isfinite(self.reference_co2) and self.reference_co2 > 0):
            raise ValueError(
                f"reference_co2 must be positive and finite, got {self.reference_co2}"
            )
        if not math.isfinite(self.forcing_per_ln_co2):
            raise ValueError(
                f"forcing_per_ln_co2 must be finite, got {self.forcing_per_ln_co2}"
            )
        if self.temperature_profile is not None and (
            not all(math.isfinite(w) for w in self.temperature_profile)
            or not any(w != 0.0 for w in self.temperature_profile)
        ):
            raise ValueError(
                "temperature_profile must be finite and not all zero, got "
                f"{self.temperature_profile}"
            )
        if self.positive_forcing_per_ln_co2 and not self.learn_forcing_per_ln_co2:
            raise ValueError(
                "positive_forcing_per_ln_co2 requires learn_forcing_per_ln_co2"
            )
        if self.positive_forcing_per_ln_co2 and not self.forcing_per_ln_co2 > 0:
            raise ValueError(
                "positive_forcing_per_ln_co2 requires a positive "
                f"forcing_per_ln_co2, got {self.forcing_per_ln_co2}"
            )
        if self.learn_temperature_profile and self.temperature_profile is None:
            raise ValueError("learn_temperature_profile requires temperature_profile")
        for name in ("coefficient_scale", "profile_scale"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")

    @property
    def is_learned(self) -> bool:
        return self.learn_forcing_per_ln_co2 or self.learn_temperature_profile

    def heating(
        self,
        forcing_data: TensorMapping,
        area_weighted_mean: AreaWeightedMean,
        forcing_per_ln_co2: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The CO2 heating in W/m**2, with singleton horizontal dimensions.

        ``forcing_per_ln_co2`` overrides the configured coefficient (e.g. with
        a trainable one).
        """
        if self.name not in forcing_data:
            raise ValueError(
                f"CO2 heating needs the forcing '{self.name}' in the corrector's "
                "forcing data; add it to the step's corrector_forcing_names."
            )
        if forcing_per_ln_co2 is None:
            forcing_per_ln_co2 = self.forcing_per_ln_co2
        co2 = area_weighted_mean(forcing_data[self.name], keepdim=True)
        return forcing_per_ln_co2 * torch.log(co2 / self.reference_co2)


def _inverse_softplus(x: float) -> float:
    return x + math.log(-math.expm1(-x))


class CO2HeatingParameters(nn.Module):
    """The CO2 heating's coefficient and temperature profile, as trainable
    parameters where ``CO2HeatingConfig`` asks for them and as the configured
    constants otherwise.

    The raw parameters start at zero, so the initial values are the
    configured ones.
    """

    def __init__(self, config: CO2HeatingConfig):
        super().__init__()
        self._config = config
        if config.learn_forcing_per_ln_co2:
            self.forcing_per_ln_co2_raw = nn.Parameter(torch.zeros(()))
        if config.learn_temperature_profile:
            assert config.temperature_profile is not None
            self.register_buffer(
                "_initial_profile",
                torch.tensor(config.temperature_profile),
                persistent=False,
            )
            self.temperature_profile_raw = nn.Parameter(
                torch.zeros(len(config.temperature_profile))
            )

    def forcing_per_ln_co2(self) -> float | torch.Tensor:
        if not self._config.learn_forcing_per_ln_co2:
            return self._config.forcing_per_ln_co2
        return self._learned_forcing_per_ln_co2()

    def temperature_profile(self) -> list[float] | torch.Tensor | None:
        if not self._config.learn_temperature_profile:
            return self._config.temperature_profile
        return self._learned_temperature_profile()

    def _learned_forcing_per_ln_co2(self) -> torch.Tensor:
        config = self._config
        delta = config.coefficient_scale * self.forcing_per_ln_co2_raw
        if config.positive_forcing_per_ln_co2:
            return nn.functional.softplus(
                _inverse_softplus(config.forcing_per_ln_co2) + delta
            )
        return config.forcing_per_ln_co2 + delta

    def _learned_temperature_profile(self) -> torch.Tensor:
        return (
            self._initial_profile
            + self._config.profile_scale * self.temperature_profile_raw
        )

    def learned_values(self) -> dict[str, torch.Tensor]:
        """The current values of the trainable quantities, by name."""
        result: dict[str, torch.Tensor] = {}
        if self._config.learn_forcing_per_ln_co2:
            result["co2_heating/forcing_per_ln_co2"] = (
                self._learned_forcing_per_ln_co2().detach()
            )
        if self._config.learn_temperature_profile:
            profile = self._learned_temperature_profile().detach()
            for k, w in enumerate(profile):
                result[f"co2_heating/temperature_profile_{k}"] = w
        return result


@dataclasses.dataclass
class EnergyBudgetConfig:
    """Configuration for total energy budget correction.

    Parameters:
        method: Method to use for total energy budget correction. The available option
            is "constant_temperature", which enforces conservation of total energy by
            imposing a vertically and horizontally uniform air temperature correction.
        constant_unaccounted_heating: Column-integrated heating in W/m**2 to be added
            to the energy flux into the atmosphere when conserving total energy.
            This can be useful for correcting errors in energy budget in target data.
            The same additional heating is imposed at all time steps and grid cells.
        surface_upward_sw_from_net: If True, compute the upward surface shortwave
            flux in the energy budget as downward minus net surface shortwave, for
            models that predict the net flux (E3SM's ``FSNS``) rather than the
            upward one. Defaults to False, which requires the upward flux.
        co2_heating: If given, add a heating that depends on the logarithm of
            a CO2 forcing to ``constant_unaccounted_heating`` (see
            ``CO2HeatingConfig``). Defaults to None (no CO2 heating).
    """

    method: Literal["constant_temperature"]
    constant_unaccounted_heating: float = 0.0
    surface_upward_sw_from_net: bool = False
    co2_heating: CO2HeatingConfig | None = None


@dataclasses.dataclass
class LearnedFluxForcingConfig:
    """A learned local flux forcing: ``coef_j * x`` added to each output
    ``j`` in ``output_names`` before the other corrections, where ``x`` is a
    transform of the forcing ``name`` at the step's output time, cell by cell.

    ``x = (field - reference) / scale`` for ``transform: linear`` and
    ``x = log((field + log_offset) / (reference + log_offset))`` for
    ``transform: log``. The coefficients (W/m**2, or the output's units, per
    unit of ``x``) are trainable, start at zero so a warm start is unchanged,
    and are optimized, checkpointed and averaged by the EMA with the network.
    Because the forcing is applied before the energy-budget correction, the
    budget sees the perturbed fluxes, and so does a coupled ocean.

    ``name`` must be an input of the step, e.g. one of its
    ``corrector_forcing_names``.

    Parameters:
        name: The forcing variable, e.g. an aerosol optical depth or burden.
        output_names: The predicted variables it perturbs, e.g. surface and
            top-of-atmosphere shortwave fluxes.
        transform: ``linear`` or ``log``.
        reference: The forcing value at which ``x`` is zero.
        scale: Forcing units per unit of ``x`` (``linear`` only). Must be
            positive.
        log_offset: Added to the forcing and reference before the log
            (``log`` only); ``reference + log_offset`` must be positive.
        coefficient_scale: Change of a coefficient per unit change of its raw
            parameter; with Adam, a coefficient moves by up to about the
            learning rate times this per step. Must be positive.
    """

    name: str
    output_names: list[str]
    transform: Literal["linear", "log"] = "linear"
    reference: float = 0.0
    scale: float = 1.0
    log_offset: float = 0.0
    coefficient_scale: float = 1.0

    def __post_init__(self):
        if len(self.output_names) == 0:
            raise ValueError("output_names must not be empty")
        if len(set(self.output_names)) != len(self.output_names):
            raise ValueError(f"output_names must be unique, got {self.output_names}")
        for name in ("scale", "coefficient_scale"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        if self.transform == "log" and not self.reference + self.log_offset > 0:
            raise ValueError(
                "the log transform requires reference + log_offset > 0, got "
                f"{self.reference} + {self.log_offset}"
            )

    def transformed(self, field: torch.Tensor) -> torch.Tensor:
        if self.transform == "log":
            return torch.log(
                (field + self.log_offset) / (self.reference + self.log_offset)
            )
        return (field - self.reference) / self.scale


class LearnedFluxForcingParameters(nn.Module):
    """One zero-initialized coefficient per (forcing term, output)."""

    def __init__(self, terms: list[LearnedFluxForcingConfig]):
        super().__init__()
        self._terms = terms
        self.coefficients_raw = nn.ParameterList(
            [nn.Parameter(torch.zeros(len(term.output_names))) for term in terms]
        )

    def coefficients(self, i: int) -> torch.Tensor:
        return self._terms[i].coefficient_scale * self.coefficients_raw[i]

    def learned_values(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for i, term in enumerate(self._terms):
            for j, output in enumerate(term.output_names):
                result[f"flux_forcing/{term.name}/{output}"] = self.coefficients(i)[
                    j
                ].detach()
        return result


@dataclasses.dataclass
class LearnedFluxForcing:
    """Correction that adds the learned flux forcings to their outputs."""

    terms: list[LearnedFluxForcingConfig]
    parameters: LearnedFluxForcingParameters

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the perturbed outputs.
        """
        modified: TensorDict = {}
        for i, term in enumerate(self.terms):
            if term.name not in forcing_data:
                raise ValueError(
                    f"The learned flux forcing needs '{term.name}' in the "
                    "corrector's forcing data; add it to the step's "
                    "corrector_forcing_names."
                )
            x = term.transformed(forcing_data[term.name])
            coefficients = self.parameters.coefficients(i)
            for j, output in enumerate(term.output_names):
                if output not in gen_data:
                    raise ValueError(
                        f"The learned flux forcing output '{output}' is not "
                        "predicted."
                    )
                current = modified.get(output, gen_data[output])
                modified[output] = current + coefficients[j] * x
        return modified, corrector_state


@dataclasses.dataclass
class AerosolRadiativeTermConfig:
    """An insolation-scaled aerosol shortwave effect with a physically fixed
    partition between the top of the atmosphere and the surface.

    With ``S`` the insolation (forcing ``insolation_name`` at the step's output
    time) and ``x`` a transform of the forcing ``name`` (e.g. an aerosol burden
    or optical depth, cell by cell), the effect is, for each mode:

    - ``scattering``: ``dFSUTOA = +c S x``, ``dFSNS = dFSDS = -c S x``: reflected
      sunlight, the column's absorbed shortwave unchanged.
    - ``scattering_split``: ``dFSUTOA = +c S x``, ``dFSNS = dFSDS = -c_s S x``,
      with separate TOA and surface coefficients.
    - ``absorbing``: ``dFSNS = dFSDS = -c S x`` and no TOA change: the column
      absorbs what the surface loses (the energy-budget correction then heats
      the atmosphere).

    The coefficients are dimensionless (a reflectance or absorptance per unit
    of ``x``) and positive (softplus), optionally learned. They start at the
    configured values. With ``latitude_modes`` = K > 0 each coefficient is
    multiplied by ``exp(sum_k phi_k P_k(sin(lat)))`` (Legendre polynomials,
    k = 1..K, learned ``phi_k`` starting at zero), a smooth regional pattern.

    ``x = (field - reference) / scale`` (``linear``) or ``x = log((field +
    log_offset) / (reference + log_offset))`` (``log``, e.g. a Twomey-like
    cloud-brightening term ``log(1 + burden / b0)`` with ``log_offset = b0`` and
    ``reference = 0``). With ``reference_path``, the reference is a per-cell map
    (the variable ``name`` of that NetCDF file, dims lat and lon) instead of
    the scalar ``reference``, so ``x`` is an anomaly from e.g. a base period.

    Parameters:
        name: The forcing variable (an input of the step, e.g. one of its
            ``corrector_forcing_names``).
        mode: ``scattering``, ``scattering_split`` or ``absorbing``.
        initial_coefficient: Initial ``c`` (TOA coefficient for the scattering
            modes, surface coefficient for ``absorbing``). Must be positive.
        initial_surface_coefficient: Initial ``c_s`` (``scattering_split``
            only); defaults to ``initial_coefficient``.
        learn: Whether the coefficients (and latitude modes) are trained.
        coefficient_scale: Change of a coefficient's softplus argument (and of
            each ``phi_k``) per unit change of its raw parameter.
        latitude_modes: Number of Legendre modes in the latitude pattern.
        transform: ``linear`` or ``log``.
        reference: Scalar reference of the field.
        reference_path: NetCDF file with a per-cell reference map.
        scale: Field units per unit of ``x`` (``linear`` only).
        log_offset: Offset in the ``log`` transform.
        insolation_name: The insolation forcing.
        toa_upward_name: Predicted TOA upward shortwave.
        surface_net_name: Predicted net surface shortwave.
        surface_downward_name: Predicted downward surface shortwave.
    """

    name: str
    mode: Literal["scattering", "scattering_split", "absorbing"]
    initial_coefficient: float = 0.01
    initial_surface_coefficient: float | None = None
    learn: bool = True
    coefficient_scale: float = 1.0
    latitude_modes: int = 0
    transform: Literal["linear", "log"] = "linear"
    reference: float = 0.0
    reference_path: str | None = None
    scale: float = 1.0
    log_offset: float = 0.0
    insolation_name: str = "SOLIN"
    toa_upward_name: str = "FSUTOA"
    surface_net_name: str = "FSNS"
    surface_downward_name: str = "FSDS"

    def __post_init__(self):
        coefficients = [self.initial_coefficient]
        if self.initial_surface_coefficient is not None:
            if self.mode != "scattering_split":
                raise ValueError(
                    "initial_surface_coefficient is only used by scattering_split"
                )
            coefficients.append(self.initial_surface_coefficient)
        for value in coefficients:
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"initial coefficients must be positive, got {value}")
        for name in ("coefficient_scale", "scale"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, got {value}")
        if self.latitude_modes < 0:
            raise ValueError(f"latitude_modes must be >= 0, got {self.latitude_modes}")
        if (
            self.transform == "log"
            and self.reference_path is None
            and not self.reference + self.log_offset > 0
        ):
            raise ValueError(
                "the log transform requires reference + log_offset > 0, got "
                f"{self.reference} + {self.log_offset}"
            )

    @property
    def n_coefficients(self) -> int:
        return 2 if self.mode == "scattering_split" else 1

    @property
    def output_names(self) -> list[str]:
        names = [self.surface_net_name, self.surface_downward_name]
        if self.mode != "absorbing":
            names.append(self.toa_upward_name)
        return names


def _legendre(mu: torch.Tensor, n_modes: int) -> torch.Tensor:
    """Legendre polynomials P_1..P_n of mu, stacked last."""
    polys = [torch.ones_like(mu), mu]
    for k in range(1, n_modes):
        polys.append(((2 * k + 1) * mu * polys[k] - k * polys[k - 1]) / (k + 1))
    return torch.stack(polys[1 : n_modes + 1], dim=-1)


class AerosolRadiativeParameters(nn.Module):
    """Positive coefficients (and latitude patterns) of the aerosol terms."""

    def __init__(
        self,
        terms: list[AerosolRadiativeTermConfig],
        latitudes: torch.Tensor | None = None,
    ):
        super().__init__()
        self._terms = terms
        initial = []
        for term in terms:
            values = [term.initial_coefficient]
            if term.mode == "scattering_split":
                values.append(
                    term.initial_surface_coefficient
                    if term.initial_surface_coefficient is not None
                    else term.initial_coefficient
                )
            initial.append(torch.tensor([_inverse_softplus(v) for v in values]))
        for i, (term, init) in enumerate(zip(terms, initial)):
            self.register_buffer(f"_initial_{i}", init, persistent=False)
            if term.learn:
                self.register_parameter(
                    f"raw_{i}", nn.Parameter(torch.zeros(term.n_coefficients))
                )
                if term.latitude_modes > 0:
                    self.register_parameter(
                        f"phi_{i}", nn.Parameter(torch.zeros(term.latitude_modes))
                    )
        max_modes = max((t.latitude_modes for t in terms), default=0)
        if max_modes > 0:
            if latitudes is None:
                raise ValueError("latitude_modes need the grid latitudes")
            mu = torch.sin(torch.deg2rad(latitudes.to(torch.float32)))
            self.register_buffer(
                "_legendre", _legendre(mu, max_modes), persistent=False
            )

    def coefficients(self, i: int) -> torch.Tensor:
        """The term's coefficients, shape [n_coefficients]."""
        term = self._terms[i]
        argument = getattr(self, f"_initial_{i}")
        if term.learn:
            argument = argument + term.coefficient_scale * getattr(self, f"raw_{i}")
        return nn.functional.softplus(argument)

    def pattern(self, i: int) -> torch.Tensor | None:
        """The latitude multiplier, shape [n_lat, 1], or None."""
        term = self._terms[i]
        if term.latitude_modes == 0 or not term.learn:
            return None
        phi = term.coefficient_scale * getattr(self, f"phi_{i}")
        exponent = self._legendre[:, : term.latitude_modes] @ phi
        return torch.exp(exponent).unsqueeze(-1)

    def learned_values(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for i, term in enumerate(self._terms):
            if not term.learn:
                continue
            c = self.coefficients(i).detach()
            # a log term (e.g. Twomey-like) may share its field and mode with a
            # linear one, so its transform is part of the key
            key = f"aerosol/{term.name}/{term.mode}"
            if term.transform == "log":
                key += "/log"
            result[f"{key}/c"] = c[0]
            if term.n_coefficients == 2:
                result[f"{key}/c_surface"] = c[1]
            if term.latitude_modes > 0:
                phi = term.coefficient_scale * getattr(self, f"phi_{i}").detach()
                for k, value in enumerate(phi):
                    result[f"{key}/phi_{k + 1}"] = value
        return result


@dataclasses.dataclass
class AerosolRadiativeForcing:
    """Correction that adds the insolation-scaled aerosol shortwave effects."""

    terms: list[AerosolRadiativeTermConfig]
    parameters: AerosolRadiativeParameters
    references: list[float | torch.Tensor]

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the perturbed outputs.
        """
        modified: TensorDict = {}

        def add(name: str, delta: torch.Tensor):
            if name not in gen_data:
                raise ValueError(
                    f"The aerosol forcing output '{name}' is not predicted."
                )
            modified[name] = modified.get(name, gen_data[name]) + delta

        for i, term in enumerate(self.terms):
            for needed in (term.name, term.insolation_name):
                if needed not in forcing_data:
                    raise ValueError(
                        f"The aerosol forcing needs '{needed}' in the corrector's "
                        "forcing data; add it to the step's corrector_forcing_names."
                    )
            field = forcing_data[term.name]
            reference = self.references[i]
            if term.transform == "log":
                x = torch.log((field + term.log_offset) / (reference + term.log_offset))
            else:
                x = (field - reference) / term.scale
            sx = forcing_data[term.insolation_name] * x
            pattern = self.parameters.pattern(i)
            if pattern is not None:
                sx = sx * pattern
            c = self.parameters.coefficients(i)
            surface = c[-1] if term.mode == "scattering_split" else c[0]
            add(term.surface_net_name, -surface * sx)
            add(term.surface_downward_name, -surface * sx)
            if term.mode != "absorbing":
                add(term.toa_upward_name, c[0] * sx)
        return modified, corrector_state


def _load_reference_map(term: AerosolRadiativeTermConfig) -> float | torch.Tensor:
    if term.reference_path is None:
        return term.reference
    import xarray as xr

    with xr.open_dataset(term.reference_path) as ds:
        values = ds[term.name].values
    if values.ndim != 2:
        raise ValueError(
            f"reference map {term.name} in {term.reference_path} must be 2D (lat, lon)"
        )
    reference = torch.as_tensor(values, dtype=torch.float32, device=fme.get_device())
    if term.transform == "log" and not bool(torch.all(reference + term.log_offset > 0)):
        raise ValueError("the log transform requires reference + log_offset > 0")
    return reference


@dataclasses.dataclass
class ConserveDryAir:
    """Correction that pins the global-mean dry-air mass to its IC value.

    Bundles the operators needed to apply the dry-air conservation step. The
    reference dry-air mass is seeded from ``input_data`` the first time it runs
    and carried across steps via ``corrector_state``.
    """

    area_weighted_mean: AreaWeightedMean
    vertical_coordinate: HasAtmosphereVerticalIntegral | None
    precision: torch.dtype

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the fields modified by
            this correction (the surface pressure adjusted to conserve dry air).
        """
        if self.vertical_coordinate is None:
            raise ValueError(
                "conserve_dry_air is set to True, but no vertical coordinate is "
                "available."
            )
        corrector_state = _seed_global_dry_air_mass(
            input_data=input_data,
            corrector_state=corrector_state,
            area_weighted_mean=self.area_weighted_mean,
            vertical_coordinate=self.vertical_coordinate,
            precision=self.precision,
        )
        assert corrector_state.global_dry_air_mass is not None
        corrected = _adjust_gen_dry_air_to_target(
            gen_data,
            target_global_dry_air=corrector_state.global_dry_air_mass,
            area_weighted_mean=self.area_weighted_mean,
            vertical_coordinate=self.vertical_coordinate,
            precision=self.precision,
        )
        return corrected, corrector_state


@dataclasses.dataclass
class ZeroGlobalMeanMoistureAdvection:
    """Correction that forces zero global-mean moisture advection."""

    area_weighted_mean: AreaWeightedMean

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the field modified by this
            correction (the moisture advection tendency).
        """
        corrected = _force_zero_global_mean_moisture_advection(
            gen_data=gen_data,
            area_weighted_mean=self.area_weighted_mean,
        )
        return corrected, corrector_state


@dataclasses.dataclass
class MoistureBudgetCorrection:
    """Correction that closes the moisture budget via the configured terms.

    When ``clip_frozen_precipitation`` is True, after closing the moisture budget
    the frozen precipitation rate (``total_frozen_precipitation_rate``) is clipped
    to the -- possibly corrected -- total precipitation rate when frozen
    precipitation is predicted, since frozen precipitation is a component of total
    precipitation and cannot exceed it.
    """

    area_weighted_mean: AreaWeightedMean
    vertical_coordinate: HasAtmosphereVerticalIntegral | None
    timestep_seconds: float
    terms_to_modify: Literal[
        "precipitation",
        "evaporation",
        "advection_and_precipitation",
        "advection_and_evaporation",
    ]
    clip_frozen_precipitation: bool = False

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the fields modified by
            this correction.
        """
        if self.vertical_coordinate is None:
            raise ValueError(
                "Moisture budget correction is turned on, but no vertical "
                "coordinate is available."
            )
        corrected = _force_conserve_moisture(
            input_data=input_data,
            gen_data=gen_data,
            area_weighted_mean=self.area_weighted_mean,
            vertical_coordinate=self.vertical_coordinate,
            timestep_seconds=self.timestep_seconds,
            terms_to_modify=self.terms_to_modify,
        )
        if self.clip_frozen_precipitation:
            # Clip frozen precipitation against the (possibly corrected) total
            # precipitation rate. Done here, after the budget correction, so the
            # ceiling is the final precipitation rate.
            frozen_clip = _clip_frozen_precipitation({**gen_data, **corrected})
            corrected = {**corrected, **frozen_clip}
        return corrected, corrector_state


@dataclasses.dataclass
class TotalEnergyBudgetCorrection:
    """Correction that conserves an idealized total energy budget."""

    area_weighted_mean: AreaWeightedMean
    vertical_coordinate: HasAtmosphereVerticalIntegral | None
    timestep_seconds: float
    method: Literal["constant_temperature"]
    unaccounted_heating: float
    surface_upward_sw_from_net: bool = False
    co2_heating: CO2HeatingConfig | None = None
    co2_parameters: CO2HeatingParameters | None = None
    _profile_checked: bool = dataclasses.field(default=False, init=False)

    def __post_init__(self):
        if self.co2_heating is not None and self.co2_parameters is None:
            self.co2_parameters = CO2HeatingParameters(self.co2_heating)

    def __call__(
        self,
        input_data: TensorMapping,
        gen_data: TensorMapping,
        forcing_data: TensorMapping,
        corrector_state: CorrectorState | None,
    ) -> tuple[TensorDict, CorrectorState | None]:
        """
        Returns:
            A tuple whose ``TensorDict`` contains only the fields modified by
            this correction (the air temperature at every vertical level).
        """
        if self.vertical_coordinate is None:
            raise ValueError(
                "Energy budget correction is turned on, but no vertical coordinate"
                " is available."
            )
        unaccounted_heating: float | torch.Tensor = self.unaccounted_heating
        profiled_heating: _ProfiledHeating | None = None
        if self.co2_heating is not None:
            assert self.co2_parameters is not None  # set in __post_init__
            co2_heating = self.co2_heating.heating(
                forcing_data,
                self.area_weighted_mean,
                self.co2_parameters.forcing_per_ln_co2(),
            )
            temperature_profile = self.co2_parameters.temperature_profile()
            if temperature_profile is None:
                unaccounted_heating = unaccounted_heating + co2_heating
            else:
                profiled_heating = _ProfiledHeating(
                    co2_heating,
                    temperature_profile,
                    # checking syncs the device, so only check the first call;
                    # a trainable profile is floored instead of checked
                    check=not self._profile_checked,
                    floor=self.co2_heating.learn_temperature_profile,
                )
                self._profile_checked = True
        corrected = _force_conserve_total_energy(
            input_data=input_data,
            gen_data=gen_data,
            forcing_data=forcing_data,
            area_weighted_mean=self.area_weighted_mean,
            vertical_coordinate=self.vertical_coordinate,
            timestep_seconds=self.timestep_seconds,
            method=self.method,
            unaccounted_heating=unaccounted_heating,
            surface_upward_sw_from_net=self.surface_upward_sw_from_net,
            profiled_heating=profiled_heating,
        )
        return corrected, corrector_state


@CorrectorSelector.register("atmosphere_corrector")
@dataclasses.dataclass
class AtmosphereCorrectorConfig(CorrectorConfigABC):
    r"""
    Configuration for the post-step state corrector.

    ``conserve_dry_air`` enforces the constraint that:

    .. math::

        global\_dry\_air = global\_mean(ps -
        sum_k((ak\_diff + bk\_diff \* ps) \* wat_k))

    in the generated data is equal to its value at the initial condition. The
    reference is captured the first time the corrector runs (using the
    ``input_data`` it sees, which is the IC during the first step of inference
    or training rollout) and threaded across step calls via ``CorrectorState``.
    The correction is applied by adding a globally-constant offset to the
    surface pressure in each column. As per-mass values such as mixing ratios
    of water are unchanged, this can cause changes in total water or energy.
    Note all global means here are area-weighted.

    ``zero_global_mean_moisture_advection`` enforces the constraint that:

    .. math::

        global\_mean(tendency\_of\_total\_water\_path\_due\_to\_advection) = 0

    in the generated data. This is done by adding a globally-constant correction
    to the moisture advection tendency in each column.

    ``moisture_budget_correction`` enforces closure of the moisture budget equation:

    .. math::

        tendency\_of\_total\_water\_path = (evaporation\_rate - precipitation\_rate
        \\\\ + tendency\_of\_total\_water\_path\_due\_to\_advection)

    in the generated data, where ``tendency_of_total_water_path`` is the difference
    between the total water path at the current timestep and the previous
    timestep divided by the time difference. This is done by modifying the
    precipitation, evaporation, and/or moisture advection tendency fields as
    described in the ``moisture_budget_correction`` attribute. When
    advection tendency is modified, this budget equation is enforced in each
    column, while when only precipitation or evaporation are modified, only
    the global mean of the budget equation is enforced.

    When enforcing moisture budget closure, we assume the global mean moisture
    advection is zero. Therefore ``zero_global_mean_moisture_advection`` must be
    True if using a ``moisture_budget_correction`` option other than ``None``.

    Parameters:
        conserve_dry_air: If True, pin the global-mean dry-air mass of the
            generated data to its value at the initial condition. The reference
            is captured the first time the corrector runs (from ``input_data``,
            which is the IC during the first step of an inference or training
            rollout) and threaded across step calls via ``CorrectorState``.
            The correction is applied by adding a globally-constant offset to
            the dry-air pressure of each column and solving for the consistent
            surface pressure. As per-mass values such as mixing ratios of water
            are unchanged, this can cause changes in total water or energy.
        zero_global_mean_moisture_advection: If True, force the generated data to
            have zero global mean moisture advection by subtracting a constant
            offset from the moisture advection tendency of each column.
        moisture_budget_correction: If not "None", force the generated data to
            conserve global or column-local moisture by modifying budget fields.
            Options are:

            - ``precipitation``: multiply precipitation by a scale factor
              to close the global moisture budget.
            - ``evaporation``: multiply evaporation by a scale factor
              to close the global moisture budget.
            - ``advection_and_precipitation``: after applying the "precipitation"
              global-mean correction above, recompute the column-integrated
              advective tendency as the budget residual,
              ensuring column budget closure.
            - ``advection_and_evaporation``: after applying the "evaporation"
              global-mean correction above, recompute the column-integrated
              advective tendency as the budget residual,
              ensuring column budget closure.

        force_positive_names: Names of fields that should be forced to be greater
            than or equal to zero. This is useful for fields like precipitation.
        total_energy_budget_correction: If not None, force the generated data to
            conserve an idealized version of total energy using the provided
            configuration.
        keep_gradient_through_clamps: If True, apply the ``force_positive_names``
            clamp with a straight-through estimator: the forward value is still
            clamped to be non-negative, but gradient flows as if the clamp had
            not happened, so clamped-negative cells still get a learning signal.
        clip_frozen_precipitation: If True, and ``moisture_budget_correction`` is
            enabled and the frozen precipitation rate
            (``total_frozen_precipitation_rate``) is predicted, clip it to be less
            than or equal to the -- possibly corrected -- total precipitation rate
            (``PRATEsfc``) in each grid cell, since frozen precipitation is a
            component of total precipitation. The clip runs as part of the
            moisture budget correction, before any ``total_energy_budget_correction``,
            since frozen precipitation contributes to the surface energy flux via
            the latent heat of freezing. Defaults to False so that previously
            trained checkpoints, which did not apply this clip, are unaffected.
        learned_flux_forcing: Learned local flux forcings (see
            ``LearnedFluxForcingConfig``), applied before every other
            correction. Defaults to none.
        aerosol_radiative_forcing: Insolation-scaled aerosol shortwave terms
            with a fixed TOA/surface partition (see
            ``AerosolRadiativeTermConfig``), applied after the learned flux
            forcings and before every other correction. Defaults to none.
    """

    @classmethod
    def remove_deprecated_keys(cls, state: Mapping[str, Any]) -> dict[str, Any]:
        return dict(state)

    conserve_dry_air: bool = False
    zero_global_mean_moisture_advection: bool = False
    moisture_budget_correction: (
        Literal[
            "precipitation",
            "evaporation",
            "advection_and_precipitation",
            "advection_and_evaporation",
        ]
        | None
    ) = None
    force_positive_names: list[str] = dataclasses.field(default_factory=list)
    total_energy_budget_correction: EnergyBudgetConfig | None = None
    keep_gradient_through_clamps: bool = False
    clip_frozen_precipitation: bool = False
    learned_flux_forcing: list[LearnedFluxForcingConfig] = dataclasses.field(
        default_factory=list
    )
    aerosol_radiative_forcing: list[AerosolRadiativeTermConfig] = dataclasses.field(
        default_factory=list
    )

    def _get_corrector(
        self,
        dataset_info: DatasetInfo,
    ) -> "AtmosphereCorrector":
        latitudes = None
        if any(t.latitude_modes > 0 for t in self.aerosol_radiative_forcing):
            latitudes = dataset_info.lat_1d
        return self._build(
            dataset_info.gridded_operations,
            dataset_info.atmosphere_vertical_coordinate,
            dataset_info.timestep,
            latitudes=latitudes,
        )

    def _build(
        self,
        gridded_operations: GriddedOperations,
        vertical_coordinate: HasAtmosphereVerticalIntegral | None,
        timestep: datetime.timedelta,
        latitudes: torch.Tensor | None = None,
    ) -> "AtmosphereCorrector":
        area_weighted_mean = gridded_operations.area_weighted_mean
        timestep_seconds = timestep.total_seconds()
        corrections: list[Correction] = []
        learnable = nn.ModuleDict()
        if len(self.learned_flux_forcing) > 0:
            # first, so positivity and the budgets see the perturbed fluxes
            flux_parameters = LearnedFluxForcingParameters(
                self.learned_flux_forcing
            ).to(fme.get_device())
            learnable["flux_forcing"] = flux_parameters
            corrections.append(
                LearnedFluxForcing(self.learned_flux_forcing, flux_parameters)
            )
        if len(self.aerosol_radiative_forcing) > 0:
            terms = self.aerosol_radiative_forcing
            aerosol_parameters = AerosolRadiativeParameters(terms, latitudes).to(
                fme.get_device()
            )
            learnable["aerosol_radiative_forcing"] = aerosol_parameters
            corrections.append(
                AerosolRadiativeForcing(
                    terms,
                    aerosol_parameters,
                    [_load_reference_map(term) for term in terms],
                )
            )
        if len(self.force_positive_names) > 0:
            # do this step before imposing other conservation correctors, since
            # otherwise it could end up creating violations of those constraints.
            corrections.append(
                ForcePositive(
                    self.force_positive_names,
                    keep_gradient=self.keep_gradient_through_clamps,
                )
            )
        if self.conserve_dry_air:
            if fme.get_device() == torch.device("mps", 0):
                precision = torch.float32
            else:
                precision = torch.float64
            corrections.append(
                ConserveDryAir(area_weighted_mean, vertical_coordinate, precision)
            )
        if self.zero_global_mean_moisture_advection:
            corrections.append(ZeroGlobalMeanMoistureAdvection(area_weighted_mean))
        if self.moisture_budget_correction is not None:
            corrections.append(
                MoistureBudgetCorrection(
                    area_weighted_mean,
                    vertical_coordinate,
                    timestep_seconds,
                    self.moisture_budget_correction,
                    clip_frozen_precipitation=self.clip_frozen_precipitation,
                )
            )
        if self.total_energy_budget_correction is not None:
            co2_heating = self.total_energy_budget_correction.co2_heating
            co2_parameters = None
            if co2_heating is not None:
                co2_parameters = CO2HeatingParameters(co2_heating).to(fme.get_device())
                if co2_heating.is_learned:
                    learnable["co2_heating"] = co2_parameters
            corrections.append(
                TotalEnergyBudgetCorrection(
                    area_weighted_mean,
                    vertical_coordinate,
                    timestep_seconds,
                    self.total_energy_budget_correction.method,
                    self.total_energy_budget_correction.constant_unaccounted_heating,
                    self.total_energy_budget_correction.surface_upward_sw_from_net,
                    co2_heating,
                    co2_parameters,
                )
            )
        return AtmosphereCorrector(corrections, learnable)


class AtmosphereCorrector(CorrectionSequence):
    """The atmosphere corrections, with the trainable parameters some of them
    hold (e.g. a learned CO2 heating coefficient).

    The parameters are exposed as ``torch_modules`` so the step trains them
    with its network, and they are saved in and loaded from the corrector
    state.
    """

    def __init__(
        self, corrections: list[Correction], learnable: nn.ModuleDict | None = None
    ):
        super().__init__(corrections)
        self._learnable = learnable if learnable is not None else nn.ModuleDict()

    @property
    def torch_modules(self) -> list[nn.Module]:
        if len(list(self._learnable.parameters())) == 0:
            return []
        return [self._learnable]

    def learned_values(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for module in self._learnable.values():
            result.update(module.learned_values())
        return result

    def set_epoch(self, epoch: int) -> None:
        values = self.learned_values()
        if len(values) > 0:
            formatted = ", ".join(f"{k}={float(v):.5g}" for k, v in values.items())
            logging.info(
                f"Learned corrector parameters at the start of epoch {epoch}: "
                f"{formatted}"
            )

    def get_state(self) -> dict[str, Any]:
        if len(self.torch_modules) == 0:
            return {}
        return {"learnable": self._learnable.state_dict()}

    def load_state(self, state: dict[str, Any]) -> None:
        if len(self.torch_modules) == 0:
            return
        if "learnable" not in state:
            logging.warning(
                "The corrector state has no learned parameters; keeping their "
                "configured initial values."
            )
            return
        self._learnable.load_state_dict(state["learnable"])


def _seed_global_dry_air_mass(
    input_data: TensorMapping,
    corrector_state: CorrectorState | None,
    area_weighted_mean: AreaWeightedMean,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    precision: torch.dtype,
) -> CorrectorState:
    """Return a CorrectorState whose ``global_dry_air_mass`` field is set.

    If ``corrector_state`` already carries a non-None ``global_dry_air_mass``
    (e.g. seeded by a prior step's call), it is returned unchanged. Otherwise
    the reference is computed from ``input_data`` — during the first step of
    a rollout this is the initial condition.
    """
    if corrector_state is not None and corrector_state.global_dry_air_mass is not None:
        return corrector_state
    ic = AtmosphereData(input_data, vertical_coordinate)
    if ic.surface_pressure is None:
        raise ValueError("surface_pressure is required to pin the global dry-air mass")
    target = area_weighted_mean(
        ic.surface_pressure_due_to_dry_air.to(precision),
        keepdim=True,
    )
    return CorrectorState(global_dry_air_mass=target)


def _adjust_gen_dry_air_to_target(
    gen_data: TensorMapping,
    target_global_dry_air: torch.Tensor,
    area_weighted_mean: AreaWeightedMean,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    precision: torch.dtype,
) -> TensorDict:
    """Adjust gen_data's surface pressure so its global mean dry-air mass
    matches ``target_global_dry_air``.

    Adds a globally-constant correction to the dry air pressure of each column
    and then solves for the surface pressure consistent with that adjusted
    dry-air pressure given gen_data's specific total water:

        dry_air = ps - sum_k((ak_diff + bk_diff * ps) * wat_k)
        ps = (dry_air + sum_k(ak_diff * wat_k)) / (1 - sum_k(bk_diff * wat_k))
    """
    gen = AtmosphereData(gen_data, vertical_coordinate)
    if gen.surface_pressure is None:
        raise ValueError("surface_pressure is required to force dry air conservation")
    gen_dry_air = gen.surface_pressure_due_to_dry_air
    global_gen_dry_air = area_weighted_mean(gen_dry_air.to(precision), keepdim=True)
    error = global_gen_dry_air - target_global_dry_air.to(precision)
    new_gen_dry_air = gen_dry_air.to(precision) - error
    try:
        wat = gen.specific_total_water.to(precision)
    except KeyError:
        raise ValueError("specific_total_water is required for conservation")
    ak_diff = vertical_coordinate.get_ak().diff().to(precision)
    bk_diff = vertical_coordinate.get_bk().diff().to(precision)
    new_pressure = (new_gen_dry_air + (ak_diff * wat).sum(-1)) / (
        1 - (bk_diff * wat).sum(-1)
    )
    gen.set_surface_pressure(new_pressure.to(dtype=gen.surface_pressure.dtype))
    return gen.modified_data


def _force_zero_global_mean_moisture_advection(
    gen_data: TensorMapping,
    area_weighted_mean: Callable[[torch.Tensor], torch.Tensor],
) -> TensorDict:
    """
    Update the generated data so advection conserves moisture.

    Does so by adding a constant offset to the moisture advective tendency.

    Args:
        gen_data: The generated data.
        area_weighted_mean: Computes an area-weighted mean,
            removing horizontal dimensions.
    """
    gen = AtmosphereData(gen_data)

    mean_moisture_advection = area_weighted_mean(
        gen.tendency_of_total_water_path_due_to_advection,
    )
    gen.set_tendency_of_total_water_path_due_to_advection(
        gen.tendency_of_total_water_path_due_to_advection
        - mean_moisture_advection[..., None, None]
    )
    return gen.modified_data


def _clip_frozen_precipitation(gen_data: TensorMapping) -> TensorDict:
    """
    Clip the frozen precipitation rate to be at most the total precipitation rate.

    Frozen precipitation is a component of total precipitation, so its rate cannot
    physically exceed the total precipitation rate. This clips
    ``total_frozen_precipitation_rate`` to ``min(total_frozen_precipitation_rate,
    PRATEsfc)`` in each grid cell.

    If the frozen precipitation rate is not among the generated fields (i.e. it is
    not predicted), this is a no-op and returns an empty mapping.

    Args:
        gen_data: The generated data, which must contain the total precipitation
            rate when the frozen precipitation rate is predicted.
    """
    if "total_frozen_precipitation_rate" not in gen_data:
        return {}
    gen = AtmosphereData(gen_data)
    gen.set_frozen_precipitation_rate(
        torch.minimum(gen.frozen_precipitation_rate, gen.precipitation_rate)
    )
    return gen.modified_data


def _force_conserve_moisture(
    input_data: TensorMapping,
    gen_data: TensorMapping,
    area_weighted_mean: AreaWeightedMean,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    timestep_seconds: float,
    terms_to_modify: Literal[
        "precipitation",
        "evaporation",
        "advection_and_precipitation",
        "advection_and_evaporation",
    ],
) -> TensorDict:
    """
    Update the generated data to conserve moisture.

    Does so while conserving total dry air in each column.

    Assumes the global mean advective tendency of moisture is zero. This assumption
    means any existing global mean advective tendency will be set to zero
    if the advective tendency is re-computed.

    Args:
        input_data: The input data.
        gen_data: The generated data one timestep after the input data.
        area_weighted_mean: Computes an area-weighted mean,
            removing horizontal dimensions.
        vertical_coordinate: The sigma coordinates.
        timestep_seconds: Timestep of the model in seconds.
        terms_to_modify: Which terms to modify, in addition to modifying surface
            pressure to conserve dry air mass. One of:
            - "precipitation": modify precipitation only
            - "evaporation": modify evaporation only
            - "advection_and_precipitation": modify advection and precipitation
            - "advection_and_evaporation": modify advection and evaporation
    """
    input = AtmosphereData(input_data, vertical_coordinate)
    gen = AtmosphereData(gen_data, vertical_coordinate)

    gen_total_water_path = gen.total_water_path
    twp_total_tendency = (
        gen_total_water_path - input.total_water_path
    ) / timestep_seconds
    twp_tendency_global_mean = area_weighted_mean(twp_total_tendency, keepdim=True)
    evaporation_global_mean = area_weighted_mean(gen.evaporation_rate, keepdim=True)
    precipitation_global_mean = area_weighted_mean(gen.precipitation_rate, keepdim=True)
    if terms_to_modify.endswith("precipitation"):
        # We want to achieve
        #     global_mean(twp_total_tendency) = (
        #         global_mean(evaporation_rate)
        #         - global_mean(precipitation_rate)
        #     )
        # so we modify precipitation_rate to achieve this. Note we have
        # assumed the global mean advection tendency is zero.
        # First, we find the required global-mean precipitation rate
        #     new_global_precip_rate = (
        #         global_mean(evaporation_rate)
        #         - global_mean(twp_total_tendency)
        #     )
        new_precipitation_global_mean = (
            evaporation_global_mean - twp_tendency_global_mean
        )
        # Because scalar multiplication commutes with summation, we can
        # achieve this by multiplying each gridcell's precipitation rate
        # by the ratio of the new global mean to the current global mean.
        #    new_precip_rate = (
        #        new_global_precip_rate / current_global_precip_rate
        #    ) * current_precip_rate
        gen.set_precipitation_rate(
            gen.precipitation_rate
            * (new_precipitation_global_mean / precipitation_global_mean)
        )
    elif terms_to_modify.endswith("evaporation"):
        # Derived similarly as for "precipitation" case.
        new_evaporation_global_mean = (
            twp_tendency_global_mean + precipitation_global_mean
        )
        gen.set_evaporation_rate(
            gen.evaporation_rate
            * (new_evaporation_global_mean / evaporation_global_mean)
        )
    if terms_to_modify.startswith("advection"):
        # Having already corrected the global-mean budget, we recompute
        # advection based on assumption that the columnwise
        # moisture budget closes. Correcting the global mean budget first
        # is important to ensure the resulting advection has zero global mean.
        new_advection = twp_total_tendency - (
            gen.evaporation_rate - gen.precipitation_rate
        )
        gen.set_tendency_of_total_water_path_due_to_advection(new_advection)
    return gen.modified_data


@dataclasses.dataclass
class _ProfiledHeating:
    """A heating in W/m**2 (singleton horizontal dimensions) applied as a
    temperature change with the given relative vertical profile, top first.
    """

    heating: torch.Tensor
    temperature_profile: list[float] | torch.Tensor
    check: bool = True
    floor: bool = False


def _force_conserve_total_energy(
    input_data: TensorMapping,
    gen_data: TensorMapping,
    forcing_data: TensorMapping,
    area_weighted_mean: AreaWeightedMean,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    timestep_seconds: float,
    method: Literal["constant_temperature"] = "constant_temperature",
    unaccounted_heating: float | torch.Tensor = 0.0,
    surface_upward_sw_from_net: bool = False,
    profiled_heating: _ProfiledHeating | None = None,
) -> TensorDict:
    """Apply a correction to the generated data to conserve total energy.

    The unaccounted heating in W/m**2 is added to the global-mean energy flux
    into the atmosphere; a tensor must broadcast against the global means,
    which keep singleton horizontal dimensions. A profiled heating is added
    too, but its part of the temperature correction follows its vertical
    profile instead of being uniform.
    """
    if method != "constant_temperature":
        raise NotImplementedError(
            f"Method {method} not implemented for total energy conservation"
        )
    input = AtmosphereData(input_data, vertical_coordinate)
    forcing = AtmosphereData(forcing_data)
    required_forcing = {
        "DSWRFtoa": forcing.toa_down_sw_radiative_flux,
        "HGTsfc": forcing.surface_height,
    }
    atmosphere_data = dict(gen_data)
    for name, tensor in required_forcing.items():
        atmosphere_data[name] = tensor
    if surface_upward_sw_from_net:
        atmosphere_data["FSUS"] = (
            AtmosphereData(gen_data).sfc_down_sw_radiative_flux - gen_data["FSNS"]
        )
    gen = AtmosphereData(atmosphere_data, vertical_coordinate)

    gen_energy_path = gen.total_energy_ace2_path
    input_energy_path = input.total_energy_ace2_path
    predicted_energy_flux_into_atmosphere = gen.net_energy_flux_into_atmosphere

    gen_energy_path_global_mean = area_weighted_mean(gen_energy_path, keepdim=True)
    input_energy_path_global_mean = area_weighted_mean(input_energy_path, keepdim=True)
    energy_flux_global_mean = area_weighted_mean(
        predicted_energy_flux_into_atmosphere, keepdim=True
    )

    desired_energy_path_global_mean = (
        input_energy_path_global_mean
        + (energy_flux_global_mean + unaccounted_heating) * timestep_seconds
    )
    profiled_energy: float | torch.Tensor = 0.0
    if profiled_heating is not None:
        profiled_energy = profiled_heating.heating * timestep_seconds
        desired_energy_path_global_mean = (
            desired_energy_path_global_mean + profiled_energy
        )

    energy_correction = desired_energy_path_global_mean - gen_energy_path_global_mean
    energy_to_temperature_factor = _energy_correction_factor(gen, vertical_coordinate)
    # take global mean to impose a spatially uniform temperature correction
    energy_to_temp_factor_gm = area_weighted_mean(energy_to_temperature_factor, True)

    air_temperature_names = gen.get_all_vertical_level_names("air_temperature")
    if profiled_heating is None:
        # apply same temperature correction to all vertical layers
        temperature_correction = energy_correction / energy_to_temp_factor_gm
        return {
            name: gen.data[name] + temperature_correction
            for name in air_temperature_names
        }
    profile_correction, delivered_energy = _profiled_temperature_correction(
        gen,
        vertical_coordinate,
        area_weighted_mean,
        profiled_energy,
        profiled_heating.temperature_profile,
        check=profiled_heating.check and not profiled_heating.floor,
        floor=profiled_heating.floor,
    )
    # the uniform part supplies whatever the profile does not (all of the
    # energy budget except the profile's own contribution)
    temperature_correction = (
        energy_correction - delivered_energy
    ) / energy_to_temp_factor_gm
    return {
        name: gen.data[name] + temperature_correction + profile_correction[..., k]
        for k, name in enumerate(air_temperature_names)
    }


def _profiled_temperature_correction(
    gen: AtmosphereData,
    vertical_coordinate: HasAtmosphereVerticalIntegral,
    area_weighted_mean: AreaWeightedMean,
    energy: torch.Tensor,
    temperature_profile: list[float] | torch.Tensor,
    check: bool = True,
    floor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The horizontally uniform temperature change ``a * w_k`` of each level
    that changes the global-mean column energy by ``energy`` (J/m**2).

    With ``check``, raise if the profile does not warm the column overall
    (this synchronizes the device). With ``floor``, the column energy per unit
    amplitude is floored at a tenth of its value for the weights' magnitudes,
    which keeps the amplitude finite for any weights (e.g. trainable ones).
    Where the floor binds, the change no longer adds ``energy`` (it may add
    less, or remove energy), so the energy it does add is returned for the
    caller to balance.

    Returns:
        The temperature change, a tensor with singleton horizontal dimensions
        and the levels last, and the global-mean column energy (J/m**2) it
        adds: ``energy`` itself unless ``floor``.
    """
    sensitivity = _energy_temperature_sensitivity(gen, vertical_coordinate)
    if len(temperature_profile) != sensitivity.shape[-1]:
        raise ValueError(
            f"temperature_profile has {len(temperature_profile)} weights, but "
            f"there are {sensitivity.shape[-1]} vertical levels"
        )
    weights = torch.as_tensor(
        temperature_profile, dtype=sensitivity.dtype, device=sensitivity.device
    )
    energy_per_amplitude = area_weighted_mean(
        (sensitivity * weights).sum(dim=-1), keepdim=True
    )
    delivered_per_amplitude = energy_per_amplitude
    if floor:
        gross = area_weighted_mean(
            (sensitivity * weights.abs()).sum(dim=-1), keepdim=True
        )
        energy_per_amplitude = torch.maximum(energy_per_amplitude, 0.1 * gross)
    if check and not bool(torch.all(energy_per_amplitude > 0)):
        raise ValueError(
            "temperature_profile must warm the column overall (a positive "
            f"energy-weighted sum), got {temperature_profile}"
        )
    amplitude = energy / energy_per_amplitude
    delivered = amplitude * delivered_per_amplitude if floor else energy
    return amplitude.unsqueeze(-1) * weights, delivered


def _energy_temperature_sensitivity(
    gen: AtmosphereData, vertical_coordinate: HasAtmosphereVerticalIntegral
) -> torch.Tensor:
    """The change of the column total energy (J/m**2) per kelvin of warming of
    each level alone, levels last; its sum over levels is
    ``_energy_correction_factor``.

    Warming level ``j`` raises its internal energy and thickens it, which
    lifts its own mass by half the thickening and all the mass above it by the
    full thickening.
    """
    interface_pressure = vertical_coordinate.interface_pressure(gen.surface_pressure)
    mass = interface_pressure.diff(dim=-1) / GRAVITY
    q_times_dlogp = (
        compute_layer_thickness(
            interface_pressure, gen.air_temperature, gen.specific_total_water
        )
        * GRAVITY
        / gen.air_temperature
    )
    mass_above = torch.cumsum(mass, dim=-1) - mass
    return (
        mass * (SPECIFIC_HEAT_OF_DRY_AIR_CONST_VOLUME + 0.5 * q_times_dlogp)
        + q_times_dlogp * mass_above
    )


def _energy_correction_factor(
    gen: AtmosphereData, vertical_coordinate: HasAtmosphereVerticalIntegral
) -> torch.Tensor:
    """
    Compute the factor to get a vertically-uniform temperature correction that
    will lead to a desired change in the globally-averaged total energy.

    See https://www.overleaf.com/read/dqjjcvzxnfvn#d525aa.
    """
    interface_pressure = vertical_coordinate.interface_pressure(gen.surface_pressure)
    q_times_dlogp = (
        compute_layer_thickness(
            interface_pressure, gen.air_temperature, gen.specific_total_water
        )
        * GRAVITY
        / gen.air_temperature
    )
    cumulative = torch.cumsum(q_times_dlogp.flip(dims=(-1,)), dim=-1).flip(dims=(-1,))
    total_integrand = (
        SPECIFIC_HEAT_OF_DRY_AIR_CONST_VOLUME - 0.5 * q_times_dlogp + cumulative
    )
    correction_factor = vertical_coordinate.vertical_integral(
        total_integrand, gen.surface_pressure
    )
    return correction_factor
