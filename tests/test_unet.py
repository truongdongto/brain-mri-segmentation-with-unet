import pytest
import torch

from brainseg.models import build_model, count_parameters
from brainseg.models.unet import UNet


def test_output_keeps_the_input_size():
    model = UNet(base_channels=8).eval()
    with torch.no_grad():
        for size in (64, 70):  # 70 is not divisible by 16: the decoder pads to match
            assert model(torch.randn(2, 3, size, size)).shape == (2, 1, size, size)


def test_default_config_builds_the_baseline(make_cfg):
    model = build_model(make_cfg()).eval()
    assert 7_000_000 < count_parameters(model) < 8_500_000  # base 32, depth 4
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 256, 256)).shape == (1, 1, 256, 256)


def test_prior_initialisation_starts_at_the_tumour_rate():
    model = UNet(base_channels=8, output_prior=0.01)
    assert torch.sigmoid(model.head.bias).item() == pytest.approx(0.01)


def test_gradients_reach_the_first_layer():
    model = UNet(base_channels=4, depth=2)
    model(torch.randn(2, 3, 32, 32)).mean().backward()
    assert model.inc[0].weight.grad.abs().sum() > 0


def test_unknown_model_is_rejected(make_cfg):
    with pytest.raises(ValueError, match="Unknown model"):
        build_model(make_cfg("model.name=resnet"))


def test_smp_unet_builds_with_prior_and_keeps_the_input_size(make_cfg):
    pytest.importorskip("segmentation_models_pytorch")
    cfg = make_cfg("model.name=smp_unet", "model.encoder=resnet18", "model.encoder_weights=null")
    model = build_model(cfg).eval()
    assert torch.sigmoid(model.segmentation_head[0].bias).item() == pytest.approx(0.01)
    with torch.no_grad():
        assert model(torch.randn(2, 3, 64, 64)).shape == (2, 1, 64, 64)


def test_smp_unetplusplus_builds(make_cfg):
    pytest.importorskip("segmentation_models_pytorch")
    cfg = make_cfg(
        "model.name=smp_unetplusplus", "model.encoder=resnet18", "model.encoder_weights=null"
    )
    with torch.no_grad():
        assert build_model(cfg).eval()(torch.randn(1, 3, 64, 64)).shape == (1, 1, 64, 64)
