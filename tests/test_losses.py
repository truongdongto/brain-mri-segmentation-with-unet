import pytest
import torch
import torch.nn.functional as F

from brainseg.losses import (
    BCEDiceLoss,
    BCELoss,
    DiceLoss,
    FocalTverskyLoss,
    build_loss,
    soft_dice_loss,
)

BIG = 20.0  # a logit that saturates the sigmoid


def _logits(pred: torch.Tensor) -> torch.Tensor:
    """Confident logits for a {0, 1} prediction."""
    return (2 * pred - 1) * BIG


def _mask() -> torch.Tensor:
    mask = torch.zeros(2, 1, 8, 8)
    mask[0, 0, 2:6, 2:6] = 1  # 16 tumour pixels; the second slice is empty
    return mask


def test_dice_loss_is_zero_when_perfect_and_one_when_opposite():
    mask = _mask()
    assert soft_dice_loss(_logits(mask), mask).item() == pytest.approx(0, abs=1e-3)
    assert soft_dice_loss(_logits(1 - mask), mask).item() == pytest.approx(1, abs=1e-2)


def test_empty_batch_with_empty_prediction_has_no_dice_loss():
    empty = torch.zeros(2, 1, 8, 8)
    assert soft_dice_loss(_logits(empty), empty).item() == pytest.approx(0, abs=1e-3)


def test_bce_matches_pytorch_and_bce_dice_adds_both_terms():
    logits, mask = torch.randn(2, 1, 8, 8), _mask()
    bce = BCELoss()(logits, mask).item()
    assert bce == pytest.approx(F.binary_cross_entropy_with_logits(logits, mask).item())
    combined = BCEDiceLoss(bce_weight=0.5, dice_weight=2.0)(logits, mask).item()
    assert combined == pytest.approx(0.5 * bce + 2.0 * DiceLoss()(logits, mask).item(), rel=1e-5)


def test_focal_tversky_penalises_missed_tumour_more_than_false_alarms():
    mask = _mask()
    missed = mask.clone()
    missed[0, 0, 2, 2:6] = 0  # 4 tumour pixels missed
    extra = mask.clone()
    extra[0, 0, 0, 0:4] = 1  # 4 background pixels flagged
    loss = FocalTverskyLoss(alpha=0.7, beta=0.3)
    assert loss(_logits(missed), mask) > loss(_logits(extra), mask)
    assert loss(_logits(mask), mask).item() == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize("name", ["bce", "dice", "bce_dice", "focal_tversky"])
def test_every_loss_accepts_float16_logits(make_cfg, name):
    loss = build_loss(make_cfg(f"train.loss={name}"))(torch.randn(2, 1, 8, 8).half(), _mask())
    assert loss.dtype == torch.float32 and torch.isfinite(loss)


def test_unknown_loss_is_rejected(make_cfg):
    with pytest.raises(ValueError, match="Unknown loss"):
        build_loss(make_cfg("train.loss=hinge"))
