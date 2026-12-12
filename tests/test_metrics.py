import pytest
import torch

from brainseg.metrics import SegmentationMeter

BIG = 20.0


def _logits(pred: torch.Tensor) -> torch.Tensor:
    return (2 * pred.float() - 1) * BIG


def test_dice_and_iou_from_known_counts():
    target = torch.zeros(1, 1, 10, 10)
    target[0, 0, :, :5] = 1  # 50 tumour pixels
    pred = torch.zeros_like(target)
    pred[0, 0, :, :4] = 1  # 40 found, 10 missed
    pred[0, 0, 0, 9] = 1  # 1 false alarm
    meter = SegmentationMeter()
    meter.update(_logits(pred), target, ["P1"], [1])
    row = meter.slice_table().iloc[0]
    assert (row.tp, row.fp, row.fn) == (40, 1, 10)
    assert row.dice == pytest.approx(80 / 91)
    assert row.iou == pytest.approx(40 / 51)


def test_empty_prediction_on_an_empty_slice_is_perfect():
    empty = torch.zeros(1, 1, 8, 8)
    meter = SegmentationMeter()
    meter.update(_logits(empty), empty, ["P1"], [1])
    assert meter.slice_table().dice.iloc[0] == 1.0
    assert meter.compute()["empty_fp_rate"] == 0.0


def test_patient_dice_pools_slices_instead_of_averaging_them():
    target1 = torch.zeros(1, 1, 20, 20)
    target1[0, 0, :10, :10] = 1  # 100 px
    pred1 = target1.clone()
    pred1[0, 0, 9, :] = 0  # 90 found, 10 missed
    target2 = torch.zeros(1, 1, 20, 20)
    target2[0, 0, 0, :10] = 1  # a 10 px tumour, missed entirely
    meter = SegmentationMeter()
    meter.update(
        _logits(torch.cat([pred1, torch.zeros_like(target2)])),
        torch.cat([target1, target2]),
        ["P1", "P1"],
        torch.tensor([1, 2]),
    )
    metrics = meter.compute()
    assert metrics["dice_tumour_slices"] == pytest.approx((180 / 190 + 0) / 2)
    assert metrics["dice_3d"] == pytest.approx(180 / 200)  # 2*90 / (2*90 + 0 + 20)


def test_every_patient_counts_equally():
    big = torch.zeros(1, 1, 20, 20)
    big[0, 0, :15, :15] = 1  # P1: large tumour, perfect
    small = torch.zeros(1, 1, 20, 20)
    small[0, 0, 0, :4] = 1  # P2: small tumour, half found
    small_pred = torch.zeros_like(small)
    small_pred[0, 0, 0, :2] = 1
    meter = SegmentationMeter()
    meter.update(
        _logits(torch.cat([big, small_pred])), torch.cat([big, small]), ["P1", "P2"], [1, 1]
    )
    assert meter.compute()["dice_3d"] == pytest.approx((1.0 + 4 / 6) / 2)


def test_threshold_and_empty_slice_false_alarms():
    empty = torch.zeros(2, 1, 8, 8)
    undecided = torch.zeros(2, 1, 8, 8)  # probability exactly 0.5 everywhere
    loose, strict = SegmentationMeter(threshold=0.5), SegmentationMeter(threshold=0.6)
    for meter in (loose, strict):
        meter.update(undecided, empty, ["P1", "P2"], [1, 1])
    assert loose.compute()["empty_fp_rate"] == 1.0
    assert strict.compute()["empty_fp_rate"] == 0.0


def test_compute_needs_at_least_one_batch():
    with pytest.raises(ValueError, match="No batches"):
        SegmentationMeter().compute()


def test_binary_update_matches_the_logit_update():
    target = torch.zeros(2, 1, 8, 8)
    target[0, 0, 2:6, 2:6] = 1
    pred = torch.zeros_like(target)
    pred[0, 0, 3:7, 3:7] = 1
    pred[1, 0, 0, 0] = 1  # a false alarm on the empty slice
    from_logits, from_binary = SegmentationMeter(), SegmentationMeter()
    from_logits.update(_logits(pred), target, ["P1", "P1"], [1, 2])
    from_binary.update_binary(pred.bool(), target, ["P1", "P1"], [1, 2])
    assert from_binary.compute() == from_logits.compute()
