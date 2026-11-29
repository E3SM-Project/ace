import os

import pytest
import torch

import fme
from fme.core.device import force_cpu, get_device


def test_device_is_defined():
    assert isinstance(fme.get_device(), torch.device)


def test_force_cpu():
    device_before = get_device()
    if device_before.type == "cpu":
        pytest.skip("Device is already CPU, cannot test force_cpu.")
    with force_cpu():
        device = get_device()
        assert device.type == "cpu"
    device_after = get_device()
    assert device_after.type == device_before.type


def test_configure_gpu_kernels_deterministic(monkeypatch):
    import fme.core.device as device

    monkeypatch.setattr(device, "using_gpu", lambda: True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    previous = (
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    try:
        device.configure_gpu_kernels(deterministic=True)
        assert not torch.backends.cudnn.benchmark
        assert torch.backends.cudnn.deterministic
        assert torch.are_deterministic_algorithms_enabled()
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        device.configure_gpu_kernels(deterministic=False)
        assert torch.backends.cudnn.benchmark
    finally:
        torch.backends.cudnn.benchmark = previous[0]
        torch.backends.cudnn.deterministic = previous[1]
        torch.use_deterministic_algorithms(previous[2], warn_only=previous[3])


def test_configure_gpu_kernels_noop_without_gpu(monkeypatch):
    import fme.core.device as device

    monkeypatch.setattr(device, "using_gpu", lambda: False)
    before = torch.backends.cudnn.benchmark
    device.configure_gpu_kernels(deterministic=True)
    assert torch.backends.cudnn.benchmark == before
    assert not torch.are_deterministic_algorithms_enabled()
