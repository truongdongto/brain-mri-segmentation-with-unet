import numpy as np
import torch

from brainseg.utils import create_run_dir, get_device, seed_everything


def test_seed_everything_is_reproducible():
    seed_everything(123)
    a_torch, a_np = torch.rand(3), np.random.rand(3)
    seed_everything(123)
    b_torch, b_np = torch.rand(3), np.random.rand(3)
    assert torch.equal(a_torch, b_torch)
    np.testing.assert_array_equal(a_np, b_np)


def test_get_device_explicit_cpu():
    assert get_device("cpu").type == "cpu"


def test_get_device_auto_returns_known_device():
    assert get_device("auto").type in {"cpu", "cuda", "mps"}


def test_create_run_dir(tmp_path):
    run_dir = create_run_dir(tmp_path / "outputs", "unet-baseline")
    assert run_dir.is_dir()
    assert run_dir.parent == tmp_path / "outputs"
    assert run_dir.name.endswith("_unet-baseline")
