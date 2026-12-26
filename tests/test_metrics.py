import numpy as np
import pytest

from src.evaluation.metrics import APAccumulator, interpolated_ap, pairwise_box_iou


def test_perfect_detection_is_perfect_ap():
    metric = APAccumulator(("Fusion", "Chr17", "HER2"))

    truth = np.array([[1, 2, 10, 12]], dtype=float)
    scores = np.array([0.99])
    classes = np.array([0])

    metric.update(scores, classes, classes, pairwise_box_iou(truth, truth))
    result = metric.summarize()

    assert result["classes"][0]["tp"] == 1
    assert result["classes"][0]["fp"] == 0
    assert result["classes"][0]["fn"] == 0
    assert result["classes"][0]["ap50"] == pytest.approx(1.0)
    assert result["classes"][0]["map50_95"] == pytest.approx(1.0)
    assert result["macro"]["ap50"] == pytest.approx(1.0)


def test_greedy_matching_cannot_claim_one_ground_truth_twice():
    metric = APAccumulator(("Fusion",), fixed_conf=0.25)
    same = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)

    metric.update(np.array([0.9, 0.8]), np.array([0, 0]), np.array([0]),
                  pairwise_box_iou(same, same[:1]))
    result = metric.summarize()["classes"][0]

    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1.0)


def test_absent_predictions_and_boxes():
    iou = pairwise_box_iou(np.zeros((0, 4)), np.zeros((2, 4)))
    assert iou.shape == (0, 2)

    metric = APAccumulator(("Fusion",))
    metric.update(np.array([]), np.array([], dtype=int), np.array([0]),
                  np.zeros((0, 1)))
    row = metric.summarize()["classes"][0]
    assert row["fn"] == 1
    assert row["ap50"] == 0.0


def test_exact_yolo_101_point_interpolation():
    assert interpolated_ap(np.array([True, False]), 1) == pytest.approx(1.0)
    assert interpolated_ap(np.array([False, True]), 1) == pytest.approx(0.5)
