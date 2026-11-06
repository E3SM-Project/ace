import unittest.mock

import pytest
import torch
from torch_harmonics import InverseRealSHT

from fme.ace.registry.stochastic_sfno import (
    NoiseConditionedSFNO,
    NoiseConditionedSFNOBuilder,
    isotropic_noise,
    set_noise_scale,
)
from fme.core.device import get_device
from fme.core.models.conditional_sfno.layers import Context


@pytest.mark.parametrize("nlat, nlon", [(8, 16), (64, 128)])
def test_isotropic_noise(nlat: int, nlon: int):
    torch.manual_seed(0)
    n_batch = 1000
    embed_dim = 4
    leading_shape = (n_batch, embed_dim)
    isht = InverseRealSHT(nlat, nlon, grid="legendre-gauss")
    lmax = isht.lmax
    mmax = isht.mmax
    noise = isotropic_noise(leading_shape, lmax, mmax, isht, device=get_device())
    assert noise.shape == (n_batch, embed_dim, nlat, nlon)
    assert noise.dtype == torch.float32
    torch.testing.assert_close(
        noise.mean(), torch.tensor(0.0, device=noise.device), atol=2e-3, rtol=0.0
    )
    torch.testing.assert_close(
        noise.std(), torch.tensor(1.0, device=noise.device), atol=5e-3, rtol=0.0
    )


def test_noise_conditioned_sfno_conditioning():
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (32, 64)
    n_noise = 16
    n_pos = 8
    n_labels = 4
    label_embed_dim = 3
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno,
        img_shape=img_shape,
        embed_dim_noise=n_noise,
        embed_dim_pos=n_pos,
        n_labels=n_labels,
        label_embed_dim=label_embed_dim,
    )
    batch_size = 2
    x = torch.randn(batch_size, 3, img_shape[0], img_shape[1])
    labels = torch.randn(batch_size, n_labels)
    _ = model(x, labels=labels)
    mock_sfno.assert_called()
    args, _ = mock_sfno.call_args
    conditioned_x = args[0]
    assert conditioned_x.shape == (batch_size, 3, img_shape[0], img_shape[1])
    context = args[1]
    assert isinstance(context, Context)
    assert context.embedding_scalar is None
    assert context.embedding_pos is not None
    assert context.labels is not None
    assert context.noise is not None
    assert context.embedding_pos.shape == (
        batch_size,
        n_pos,
        img_shape[0],
        img_shape[1],
    )
    assert context.labels.shape == (batch_size, label_embed_dim)
    assert context.noise.shape == (batch_size, n_noise, img_shape[0], img_shape[1])


def test_noise_conditioned_sfno_onehot_labels():
    """When label_embed_dim=0, one-hot labels pass through directly."""
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (32, 64)
    n_labels = 4
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno,
        img_shape=img_shape,
        embed_dim_noise=8,
        embed_dim_pos=4,
        n_labels=n_labels,
        label_embed_dim=0,
    )
    batch_size = 2
    x = torch.randn(batch_size, 3, img_shape[0], img_shape[1])
    labels = torch.randn(batch_size, n_labels)
    _ = model(x, labels=labels)
    args, _ = mock_sfno.call_args
    context = args[1]
    assert context.labels.shape == (batch_size, n_labels)


def _noise_seen_by_wrapped_module(noise_scale: float | None, seed: int) -> torch.Tensor:
    mock_sfno = unittest.mock.MagicMock()
    img_shape = (8, 16)
    kwargs = {} if noise_scale is None else {"noise_scale": noise_scale}
    model = NoiseConditionedSFNO(
        conditional_model=mock_sfno, img_shape=img_shape, embed_dim_noise=4, **kwargs
    )
    torch.manual_seed(seed)
    model(torch.randn(2, 3, *img_shape))
    args, _ = mock_sfno.call_args
    return args[1].noise


@pytest.mark.parametrize("noise_scale", [0.0, 1.5, 2.0])
def test_noise_scale_multiplies_noise(noise_scale: float):
    default = _noise_seen_by_wrapped_module(None, seed=0)
    unit = _noise_seen_by_wrapped_module(1.0, seed=0)
    scaled = _noise_seen_by_wrapped_module(noise_scale, seed=0)
    torch.testing.assert_close(unit, default, rtol=0, atol=0)
    torch.testing.assert_close(scaled, noise_scale * default, rtol=0, atol=0)


def test_set_noise_scale_updates_nested_models():
    img_shape = (8, 16)
    inner = NoiseConditionedSFNO(
        conditional_model=unittest.mock.MagicMock(), img_shape=img_shape
    )
    container = torch.nn.ModuleList([torch.nn.Sequential(inner), torch.nn.Linear(1, 1)])
    assert set_noise_scale(container, 1.5) == 1
    assert inner.noise_scale == 1.5
    assert set_noise_scale(torch.nn.Linear(1, 1), 1.5) == 0


def test_builder_rejects_negative_noise_scale():
    with pytest.raises(ValueError, match="noise_scale"):
        NoiseConditionedSFNOBuilder(noise_scale=-1.0)
