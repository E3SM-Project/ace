import dataclasses
import pathlib
import typing
from typing import Self

import cftime
import numpy as np
import torch
import xarray as xr

from fme.core.coordinates import LatLonCoordinates, NullVerticalCoordinate
from fme.core.dataset.data_typing import VariableMetadata
from fme.core.dataset.dataset import DatasetABC, DatasetItem
from fme.core.dataset.properties import DatasetProperties
from fme.core.dataset.xarray import XarrayDataConfig
from fme.core.spatial_mask_provider import SpatialMaskProvider
from fme.core.typing_ import TensorMapping

_DATASET_ITEM_FIELDS = ("data", "time", "labels", "epoch", "missing_names")


def assert_dataset_item_length(item: DatasetItem):
    n_type_args = len(typing.get_args(DatasetItem))
    if len(item) != n_type_args:
        raise AssertionError(
            f"DatasetItem has {n_type_args} type args but item has "
            f"{len(item)} elements."
        )
    if len(item) != len(_DATASET_ITEM_FIELDS):
        raise AssertionError(
            f"DatasetItem now has {len(item)} elements but "
            f"_DATASET_ITEM_FIELDS only covers {len(_DATASET_ITEM_FIELDS)}. "
            f"Update _DATASET_ITEM_FIELDS and the tests that use it."
        )


class MockDataset(DatasetABC):
    START_DATE = "2000-01-01"
    START_DATE_CF = cftime.DatetimeGregorian(2000, 1, 1)
    CALENDAR = "gregorian"

    @classmethod
    def time_to_int(cls, time: cftime.DatetimeGregorian) -> int:
        """Convert a cftime index to integer representation (days since START_DATE)."""
        ref = cls.START_DATE_CF
        delta = time - ref
        return delta.days

    def __init__(
        self,
        time: xr.CFTimeIndex,
        data: TensorMapping,
        sample_n_times: int,
        labels: set[str] | None = None,
        properties: DatasetProperties | None = None,
        initial_epoch: int | None = None,
        missing_names: frozenset[str] | None = None,
    ):
        self.labels = labels
        self.time = time
        self.data = data
        self._sample_n_times = sample_n_times
        self.missing_names = missing_names
        if properties is not None:
            self._properties = properties
        else:
            self._properties = DatasetProperties(
                variable_metadata={
                    name: VariableMetadata(units="", long_name="")
                    for name in data.keys()
                },
                vertical_coordinate=NullVerticalCoordinate(),
                horizontal_coordinates=LatLonCoordinates(
                    lon=torch.arange(0, 1), lat=torch.arange(0, 1)
                ),
                spatial_mask_provider=SpatialMaskProvider(),
                timestep=None,
                is_remote=False,
                all_labels=self.labels,
            )
        self.epoch = initial_epoch

    @classmethod
    def new(
        cls,
        n_times: int,
        varnames: list[str],
        sample_n_times: int,
        labels: set[str] | None = None,
        properties: DatasetProperties | None = None,
        initial_epoch: int | None = None,
        missing_names: frozenset[str] | None = None,
    ) -> Self:
        time = xr.date_range(
            cls.START_DATE,
            periods=n_times,
            freq="D",
            calendar=cls.CALENDAR,
            use_cftime=True,
        )
        data = {varname: torch.arange(n_times) for varname in varnames}
        return cls(
            time=time,
            data=data,
            sample_n_times=sample_n_times,
            labels=labels,
            properties=properties,
            initial_epoch=initial_epoch,
            missing_names=missing_names,
        )

    def __getitem__(self, index) -> DatasetItem:
        time_slice = slice(index, index + self._sample_n_times)
        return self.get_sample_by_time_slice(time_slice)

    @property
    def all_times(self) -> xr.CFTimeIndex:
        return self.time

    @property
    def sample_start_times(self) -> xr.CFTimeIndex:
        return self.time[: len(self.time) - self._sample_n_times + 1]

    @property
    def sample_n_times(self) -> int:
        """The length of the time dimension of each sample."""
        return self._sample_n_times

    def get_sample_by_time_slice(self, time_slice: slice) -> DatasetItem:
        data = {k: v[time_slice] for k, v in self.data.items()}
        time = xr.DataArray(self.time[time_slice], dims=["time"])
        return data, time, self.labels, self.epoch, self.missing_names

    @property
    def properties(self) -> DatasetProperties:
        return self._properties

    def validate_inference_length(self, max_start_index: int, max_window_len: int):
        """
        Validate that this dataset supports inference, and that the
        number of forward steps is valid for the dataset.
        Raises a ValueError if the number of forward steps is not valid or
        if the dataset does not support inference.

        Parameters:
            max_start_index: The maximum valid start index for inference.
            max_window_len: The maximum window length including the
                start index for inference.
        """
        if max_start_index + max_window_len > len(self):
            raise ValueError("Inference length exceeds dataset length.")

    def enable_shared_memory(self):
        pass

    def set_global_epoch_tensor(self, tensor):
        pass

    def set_epoch(self, epoch: int):
        self.epoch = epoch


END_STAMPED_UNITS = "hours since 2000-01-01"
END_STAMPED_CALENDAR = "noleap"


@dataclasses.dataclass
class EndStampedData:
    """Data written by write_end_stamped_netcdfs."""

    config: XarrayDataConfig
    hours: np.ndarray  # time of each record, in END_STAMPED_UNITS
    data: dict[str, np.ndarray]  # [time, lat, lon]

    def held(self, name: str, hours: int) -> np.ndarray:
        """The record with the latest time at or before ``hours``."""
        return self.data[name][np.flatnonzero(self.hours <= hours)[-1]]

    def window_mean(self, name: str, hours: int, window_hours: int) -> np.ndarray:
        """The mean of the records stamped in (hours - window_hours, hours]."""
        in_window = (self.hours > hours - window_hours) & (self.hours <= hours)
        return self.data[name][in_window].mean(axis=0)


def write_end_stamped_netcdfs(
    directory: pathlib.Path,
    names: list[str],
    timestep_hours: int,
    n_records: int,
    first_end_hours: int | None = None,
    records_per_file: int | None = None,
    mask: np.ndarray | None = None,
    stamp: typing.Literal["end", "start"] = "end",
    n_lat: int = 4,
    n_lon: int = 8,
) -> EndStampedData:
    """Write random lat-lon fields whose records are stamped at the ends of
    their time bounds, like E3SM history files: record i describes
    (t_i - timestep, t_i]. With stamp="start", times are the starts of the
    bounds instead.
    """
    directory.mkdir()
    if first_end_hours is None:
        first_end_hours = timestep_hours
    hours = first_end_hours + timestep_hours * np.arange(n_records)
    bounds = np.stack([hours - timestep_hours, hours], axis=-1)
    rng = np.random.default_rng(len(names) * 1000 + n_records)
    data = {
        name: rng.normal(size=(n_records, n_lat, n_lon)).astype(np.float32)
        for name in names
    }
    stamped = hours if stamp == "end" else bounds[:, 0]
    records_per_file = records_per_file or n_records
    for i, start in enumerate(range(0, n_records, records_per_file)):
        selection = slice(start, start + records_per_file)
        ds = xr.Dataset(
            {
                **{
                    name: (("time", "lat", "lon"), values[selection])
                    for name, values in data.items()
                },
                "time_bnds": (("time", "nbnd"), bounds[selection]),
            },
            coords={
                "time": (
                    "time",
                    stamped[selection],
                    {
                        "units": END_STAMPED_UNITS,
                        "calendar": END_STAMPED_CALENDAR,
                        "bounds": "time_bnds",
                    },
                ),
                "lat": np.linspace(-60, 60, n_lat),
                "lon": np.arange(n_lon) * 360.0 / n_lon,
            },
        )
        if mask is not None:
            ds["mask_2d"] = (("lat", "lon"), mask)
        ds.to_netcdf(directory / f"data_{i:03d}.nc")
    return EndStampedData(XarrayDataConfig(data_path=str(directory)), hours, data)


def end_stamped_hours(time: xr.DataArray) -> np.ndarray:
    """Convert the times of a sample to END_STAMPED_UNITS."""
    values = cftime.date2num(
        time.values, END_STAMPED_UNITS, calendar=END_STAMPED_CALENDAR
    )
    return np.rint(np.asarray(values, dtype=np.float64)).astype(np.int64)
