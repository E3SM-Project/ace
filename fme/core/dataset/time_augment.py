"""Add fields from a dataset with a different time step to another dataset.

This joins two datasets the way the coupler joins two components that step at
different time steps. A *base* dataset defines the samples (their times, length,
subsets and spatial masks). A *source* dataset at a different time step is
looked up by the times of each base sample, and the named source fields are
reduced onto those times:

- ``window_mean``: the value at base time ``T`` is the mean of the source
  records stamped in ``(T - base_timestep, T]``. This is what the coupler hands
  the ocean for a next-step forcing: ``_get_ocean_forcings`` in
  ``fme/coupled/stepper.py`` averages the atmosphere outputs stamped
  ``L_i + dt, ..., L_{i+1}`` and places the mean at the ocean time ``L_{i+1}``.
  (It places the mean of a forcing that is not a next-step forcing at ``L_i``
  instead, which this mode does not reproduce.)
- ``hold``: the value at base time ``t`` is the source record with the latest
  time ``<= t``. This is the ocean state the coupler holds for the atmosphere
  window that starts at that record's time.

Both modes take source times as the ends of the intervals the records
describe (E3SM history files and the MPAS 5-day streams are end-stamped). This
is checked against the ``time`` bounds variable of the first file where one
exists.
"""

import dataclasses
import logging
from collections.abc import Sequence
from typing import Literal

import cftime
import numpy as np
import torch
import xarray as xr

from fme.core.dataset.cdf5 import get_xarray_engine
from fme.core.dataset.concat import ConcatDatasetConfig
from fme.core.dataset.config import DatasetConfigABC
from fme.core.dataset.dataset import DatasetABC, DatasetItem
from fme.core.dataset.merged import (
    MergeDatasetConfig,
    MergedXarrayDataset,
    MergeNoConcatDatasetConfig,
    _infer_available_variables,
    get_per_dataset_names,
)
from fme.core.dataset.properties import DatasetProperties
from fme.core.dataset.schedule import IntSchedule
from fme.core.dataset.xarray import XarrayDataConfig, XarrayDataset, get_raw_paths
from fme.core.typing_ import Slice, TensorDict

logger = logging.getLogger(__name__)

TimeAugmentMode = Literal["window_mean", "hold"]

_SECONDS_UNITS = "seconds since 1850-01-01"
_N_REPORTED_TIMES = 5


def _to_seconds(times, calendar: str) -> np.ndarray:
    """Convert cftime datetimes to integer seconds since a fixed reference."""
    values = cftime.date2num(np.asarray(times), _SECONDS_UNITS, calendar=calendar)
    return np.rint(np.asarray(values, dtype=np.float64)).astype(np.int64)


def _format_seconds(seconds: np.ndarray, calendar: str) -> list[str]:
    return [
        str(t)
        for t in cftime.num2date(
            seconds[:_N_REPORTED_TIMES], _SECONDS_UNITS, calendar=calendar
        )
    ]


class TimeAugmentDataset(DatasetABC):
    """A base dataset with fields added from a source dataset that has a
    different time step.

    Every sample is the base dataset's sample (times, labels, epoch) with the
    added fields reduced onto the base sample's times (see the module docstring
    for the two modes). ``properties`` are the base dataset's, with the added
    variables' metadata. In particular the spatial mask provider is the base
    dataset's only: a model trained on this dataset masks its outputs with
    these masks, and the source's would mask the wrong fields (an MPAS
    ``mask_2d`` NaN-fills every 2D atmosphere output over land). Callers that
    need the source's masks, e.g. to compute surface fractions from the ocean
    model's surface mask, read them from ``source_properties``.

    In ``hold`` mode the coupler gives one atmosphere time two ocean values: the
    time ``L`` that ends one ocean window is the output time of the last
    atmosphere step of that window, prescribed with the old ocean record, and the
    initial condition of the next window, prescribed with the new record labelled
    ``L``. A dataset has one value per time, and ``hold`` takes the new record,
    so the values the atmosphere receives as step inputs match the coupler, and
    only the output-time prescription at that one step per ocean window
    differs. This holds only if no added field is a next-step forcing of the
    atmosphere: the coupler gives a next-step forcing at ``L`` the old record,
    and ``hold`` gives it the new one.

    Parameters:
        base: Dataset defining the samples.
        source: Dataset to read the added fields from, indexable by time
            (its ``all_times`` and ``get_sample_by_time_slice`` must work).
        names: Names of the added fields; they must be loaded by ``source``
            and must not be returned by ``base``.
        mode: How source records are reduced onto base times.
        coverage_n_times: If given, check at construction that the source
            covers every time of every base sample of this length, and raise
            otherwise. Without it, an uncovered time raises when it is read.
    """

    def __init__(
        self,
        base: DatasetABC,
        source: DatasetABC,
        names: Sequence[str],
        mode: TimeAugmentMode,
        coverage_n_times: int | None = None,
    ):
        if mode not in ("window_mean", "hold"):
            raise ValueError(f"Unknown time augment mode '{mode}'.")
        self._base = base
        self._source = source
        self._names = list(names)
        self._mode = mode
        base_properties = base.properties
        self._source_properties = source.properties
        if base_properties.timestep is None or self._source_properties.timestep is None:
            raise ValueError(
                "TimeAugmentDataset needs the timesteps of both datasets; set "
                "infer_timestep: true on both."
            )
        if (
            base_properties.horizontal_coordinates
            != self._source_properties.horizontal_coordinates
        ):
            raise ValueError(
                "The source dataset's horizontal coordinates differ from the "
                "base dataset's."
            )
        source_times = source.all_times
        base_start_times = base.sample_start_times
        if len(base_start_times) > 0 and (
            type(base_start_times[0]) is not source_times.date_type
        ):
            raise ValueError(
                "The base and source datasets use different calendars: "
                f"{base_start_times[0].calendar} and {source_times.calendar}."
            )
        self._calendar = source_times.calendar
        self._source_seconds = _to_seconds(source_times.values, self._calendar)
        self._source_timestep_seconds = int(
            self._source_properties.timestep.total_seconds()
        )
        self._base_timestep_seconds = int(base_properties.timestep.total_seconds())
        if mode == "window_mean":
            n_per_window, remainder = divmod(
                self._base_timestep_seconds, self._source_timestep_seconds
            )
            if remainder != 0 or n_per_window < 1:
                raise ValueError(
                    "window_mean needs a base timestep that is a whole multiple "
                    f"of the source timestep, got {base_properties.timestep} and "
                    f"{self._source_properties.timestep}."
                )
            self._n_per_window = n_per_window
        properties = base_properties.copy()
        for name in self._names:
            properties.variable_metadata[name] = (
                self._source_properties.variable_metadata[name]
            )
        self._properties = properties
        if coverage_n_times is not None:
            self._check_coverage(coverage_n_times)

    @property
    def source_properties(self) -> DatasetProperties:
        """Properties of the source dataset, including its spatial masks."""
        return self._source_properties

    def _check_coverage(self, n_times: int):
        starts = _to_seconds(self._base.sample_start_times.values, self._calendar)
        offsets = np.arange(n_times, dtype=np.int64) * self._base_timestep_seconds
        times = np.unique(starts[:, None] + offsets[None, :])
        self._source_indices(times)

    def _source_indices(self, times: np.ndarray) -> np.ndarray:
        """For each base time (seconds), the index of the source record that
        ends its window (window_mean) or that is held at it (hold).

        Raises if the source does not cover a time.
        """
        source = self._source_seconds
        if self._mode == "window_mean":
            indices = np.searchsorted(source, times, side="left")
            found = indices < len(source)
            found[found] = source[indices[found]] == times[found]
            covered = found & (indices - self._n_per_window + 1 >= 0)
            requirement = (
                f"window_mean needs the {self._n_per_window} source records "
                "stamped in (t - base timestep, t] for each base time t"
            )
        else:
            indices = np.searchsorted(source, times, side="right") - 1
            covered = (indices >= 0) & (
                times < source[-1] + self._source_timestep_seconds
            )
            requirement = (
                "hold needs a source record stamped in (t - source timestep, t] "
                "for each base time t"
            )
        if not np.all(covered):
            uncovered = times[~covered]
            raise ValueError(
                f"The source dataset does not cover {len(uncovered)} base "
                f"time(s), starting with {_format_seconds(uncovered, self._calendar)}"
                f"; {requirement}. The source runs from "
                f"{_format_seconds(source[:1], self._calendar)[0]} to "
                f"{_format_seconds(source[-1:], self._calendar)[0]}."
            )
        return indices

    def _read_added(self, time: xr.DataArray) -> tuple[TensorDict, frozenset[str]]:
        indices = self._source_indices(_to_seconds(time.values, self._calendar))
        missing: set[str] = set()
        if self._mode == "window_mean":
            # One contiguous read per window keeps the raw records of a single
            # window in memory at a time.
            means: dict[str, list[torch.Tensor]] = {name: [] for name in self._names}
            for end in indices:
                tensors, _, _, _, source_missing = (
                    self._source.get_sample_by_time_slice(
                        slice(end - self._n_per_window + 1, end + 1)
                    )
                )
                missing.update(source_missing or ())
                for name in self._names:
                    means[name].append(tensors[name].mean(dim=0, keepdim=True))
            added = {name: torch.cat(means[name]) for name in self._names}
        else:
            # Base times increase, so the held records are one contiguous run.
            first = int(indices[0])
            tensors, _, _, _, source_missing = self._source.get_sample_by_time_slice(
                slice(first, int(indices[-1]) + 1)
            )
            missing.update(source_missing or ())
            selection = torch.as_tensor(indices - first)
            added = {name: tensors[name][selection] for name in self._names}
        return added, frozenset(missing)

    def _augment(self, item: DatasetItem) -> DatasetItem:
        tensors, time, labels, epoch, missing = item
        added, added_missing = self._read_added(time)
        tensors = {**tensors, **added}
        if added_missing:
            missing = (missing or frozenset()).union(added_missing)
        return tensors, time, labels, epoch, missing

    def __getitem__(self, idx: int) -> DatasetItem:
        return self._augment(self._base[idx])

    def get_sample_by_time_slice(self, time_slice: slice) -> DatasetItem:
        return self._augment(self._base.get_sample_by_time_slice(time_slice))

    @property
    def sample_start_times(self) -> xr.CFTimeIndex:
        return self._base.sample_start_times

    @property
    def all_times(self) -> xr.CFTimeIndex:
        return self._base.all_times

    @property
    def sample_n_times(self) -> int:
        return self._base.sample_n_times

    @property
    def properties(self) -> DatasetProperties:
        return self._properties

    def validate_inference_length(self, max_start_index: int, max_window_len: int):
        self._base.validate_inference_length(max_start_index, max_window_len)

    def enable_shared_memory(self):
        self._base.enable_shared_memory()

    def set_global_epoch_tensor(self, tensor):
        self._base.set_global_epoch_tensor(tensor)

    def set_epoch(self, epoch: int):
        self._base.set_epoch(epoch)


def _xarray_members(
    config: XarrayDataConfig
    | ConcatDatasetConfig
    | MergeDatasetConfig
    | MergeNoConcatDatasetConfig,
) -> list[XarrayDataConfig]:
    if isinstance(config, XarrayDataConfig):
        return [config]
    if isinstance(config, ConcatDatasetConfig):
        return list(config.concat)
    members: list[XarrayDataConfig] = []
    for member in config.merge:
        members.extend(_xarray_members(member))
    return members


def _has_concat(
    config: XarrayDataConfig
    | ConcatDatasetConfig
    | MergeDatasetConfig
    | MergeNoConcatDatasetConfig,
) -> bool:
    if isinstance(config, XarrayDataConfig):
        return False
    if isinstance(config, ConcatDatasetConfig):
        return True
    return any(_has_concat(member) for member in config.merge)


def _build_time_indexed(
    config: XarrayDataConfig | MergeDatasetConfig | MergeNoConcatDatasetConfig,
    names: Sequence[str],
    n_timesteps: IntSchedule,
    allow_missing_variables: bool,
) -> XarrayDataset | MergedXarrayDataset:
    """Build a dataset that can be read by time slice, ignoring subsets."""
    if isinstance(config, XarrayDataConfig):
        return XarrayDataset(
            config,
            names,
            n_timesteps,
            allow_missing_variables=allow_missing_variables,
        )
    if _has_concat(config):
        raise ValueError("A dataset read by time slice cannot be concatenated.")
    xarray_members = _xarray_members(config)
    per_member_names = get_per_dataset_names(config, names)
    return MergedXarrayDataset(
        datasets=[
            XarrayDataset(
                member,
                member_names,
                n_timesteps,
                allow_missing_variables=allow_missing_variables,
            )
            for member, member_names in zip(xarray_members, per_member_names)
        ]
    )


def _check_end_stamped(config: XarrayDataConfig):
    """Check that the first file's times are the ends of their time bounds."""
    path = get_raw_paths(config.data_path, config.file_pattern)[0]
    with xr.open_dataset(
        path,
        decode_times=False,
        decode_timedelta=False,
        engine=get_xarray_engine(config.engine),
        chunks=None,
    ) as ds:
        time = ds["time"]
        bounds_name = time.attrs.get("bounds", "time_bnds")
        if bounds_name not in ds.variables:
            logger.info(
                f"{path} has no time bounds; taking its times to be the ends of "
                "the intervals its records describe."
            )
            return
        ends = ds[bounds_name].values[:, -1]
        if not np.array_equal(time.values, ends):
            raise ValueError(
                f"The times in {path} are not the ends of their bounds "
                f"'{bounds_name}' (first time {time.values[0]}, bounds "
                f"{ds[bounds_name].values[0].tolist()}). TimeAugmentDatasetConfig "
                "takes every time as the end of the interval its record describes."
            )


@dataclasses.dataclass
class TimeAugmentDatasetConfig(DatasetConfigABC):
    """
    Configuration for adding fields from a dataset with a different time step.

    The ``base`` dataset defines the samples, their times, the timestep and the
    spatial masks. The fields in ``names`` are read from ``source`` and reduced
    onto each base time ``t`` according to ``mode``:

    - ``window_mean``: the mean of the source records stamped in
      ``(t - base timestep, t]``, which must be exactly
      ``base timestep / source timestep`` records. This is what the coupler gives
      the ocean for a next-step forcing (e.g. base: the 5-day ocean dataset,
      source: the 6-hourly atmosphere dataset), so the added names should be
      next-step forcings of the model. The first time of a sample, which the
      coupler leaves NaN for a next-step forcing, gets its window mean too.
    - ``hold``: the source record with the latest time ``<= t``. This is the
      ocean state the coupler holds for an atmosphere window (e.g. base: the
      6-hourly atmosphere dataset, source: the 5-day ocean dataset). At a time
      that ends an ocean window it is the new window's record, which is what the
      coupler uses for the next window's initial condition. This matches the
      coupler only if no added name is a next-step forcing of the model: the
      coupler gives a next-step forcing at that time the old record.

    Times are taken to be the ends of the intervals the records describe, as
    in E3SM history files; this is checked against the time bounds of the
    first file of each dataset, where present. Every base time of every sample
    must be covered by the source; construction raises otherwise.

    The base may not be concatenated, not even as a member of a merge: there
    is one source per configuration, so the members of a concatenated ensemble
    would all read their added fields from that one source.

    Parameters:
        base: Dataset defining the samples. It may not be concatenated.
        source: Dataset the added fields are read from. Its records are looked
            up by time, so it may not be subset.
        names: Names of the added fields, as named by ``source`` (after its
            ``rename``). The base dataset may not have variables of these names.
        mode: How source records are reduced onto base times, "window_mean" or
            "hold".
    """

    base: MergeDatasetConfig | XarrayDataConfig
    source: XarrayDataConfig | MergeNoConcatDatasetConfig
    names: list[str]
    mode: TimeAugmentMode

    def __post_init__(self):
        if len(self.names) == 0:
            raise ValueError("TimeAugmentDatasetConfig.names may not be empty.")
        duplicates = sorted({n for n in self.names if self.names.count(n) > 1})
        if duplicates:
            raise ValueError(
                f"TimeAugmentDatasetConfig.names has duplicates: {duplicates}."
            )
        if self.mode not in ("window_mean", "hold"):
            raise ValueError(
                f"TimeAugmentDatasetConfig.mode must be 'window_mean' or 'hold', "
                f"got '{self.mode}'."
            )
        if _has_concat(self.base):
            raise ValueError(
                "TimeAugmentDatasetConfig.base may not be concatenated: the "
                "added fields of every member would be read from the one "
                "source, which pairs each member with another member's fields "
                "if the members are an ensemble."
            )
        for member in _xarray_members(self.source):
            if member.subset != Slice(None, None, None):
                raise ValueError(
                    "TimeAugmentDatasetConfig.source may not be subset: its "
                    "records are looked up by the base dataset's times."
                )
        for field, config in (("base", self.base), ("source", self.source)):
            for member in _xarray_members(config):
                if not member.infer_timestep:
                    raise ValueError(
                        f"TimeAugmentDatasetConfig.{field} must have "
                        "infer_timestep: true."
                    )

    @property
    def zarr_engine_used(self) -> bool:
        return self.base.zarr_engine_used or any(
            member.engine == "zarr" for member in _xarray_members(self.source)
        )

    @property
    def available_labels(self) -> set[str] | None:
        return self.base.available_labels

    def validate_inference(self):
        """Raise if this configuration cannot be used for inference."""
        for member in _xarray_members(self.base):
            if member.subset != Slice(None, None, None):
                raise ValueError("Inference data may not be subset.")

    def _check_base_names(self):
        base_variables: set[str] = set()
        for member in _xarray_members(self.base):
            base_variables |= _infer_available_variables(member)
        collisions = sorted(set(self.names) & base_variables)
        if collisions:
            raise ValueError(
                f"TimeAugmentDatasetConfig.names {collisions} are also variables "
                "of the base dataset; rename them in the source so that each "
                "name has one meaning."
            )

    def _check_end_stamped(self):
        # Both modes need it of both datasets: a start-stamped base would shift
        # a held record by one base step at every source time.
        for config in _xarray_members(self.base) + _xarray_members(self.source):
            _check_end_stamped(config)

    def _build_source(
        self, names: Sequence[str]
    ) -> XarrayDataset | MergedXarrayDataset:
        # The added names are required even with allow_missing_variables: a
        # merged source drops a name no member has instead of NaN-filling it.
        source = _build_time_indexed(
            self.source,
            names,
            IntSchedule.from_constant(1),
            allow_missing_variables=False,
        )
        not_found = sorted(set(names) - set(source.properties.variable_metadata))
        if not_found:
            raise ValueError(
                f"TimeAugmentDatasetConfig.names {not_found} were not found in "
                "the source dataset."
            )
        return source

    def _split_names(self, names: Sequence[str]) -> tuple[list[str], list[str]]:
        added = [name for name in names if name in self.names]
        base_names = [name for name in names if name not in self.names]
        return base_names, added

    def build(
        self,
        names: Sequence[str],
        n_timesteps: IntSchedule,
        allow_missing_variables: bool = False,
    ) -> tuple[DatasetABC, DatasetProperties]:
        base_names, added = self._split_names(names)
        base, base_properties = self.base.build(
            base_names, n_timesteps, allow_missing_variables=allow_missing_variables
        )
        if len(added) == 0:
            return base, base_properties
        source = self._build_source(added)
        self._check_base_names()
        self._check_end_stamped()
        dataset = TimeAugmentDataset(
            base,
            source,
            added,
            self.mode,
            coverage_n_times=n_timesteps.max_value,
        )
        return dataset, dataset.properties

    def build_inference_dataset(
        self,
        names: Sequence[str],
        n_timesteps: IntSchedule,
        allow_missing_variables: bool = False,
    ) -> DatasetABC:
        """Build a dataset that can be read by time slice, for inference.

        The source's coverage is checked as each window is read, since only
        the inference windows need to be covered.
        """
        self.validate_inference()
        base_names, added = self._split_names(names)
        base = _build_time_indexed(
            self.base,
            base_names,
            n_timesteps,
            allow_missing_variables=allow_missing_variables,
        )
        if len(added) == 0:
            return base
        source = self._build_source(added)
        self._check_base_names()
        self._check_end_stamped()
        return TimeAugmentDataset(
            base,
            source,
            added,
            self.mode,
        )
