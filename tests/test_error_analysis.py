import numpy as np

from experiments.experiment_03_diagnostics.error_analysis import classify_predictions, nms_indices, summarize_counts


def test_greedy_errors_and_misses():
    gt = np.array([[0,0,10,10], [20,20,30,30], [40,40,50,50], [60,60,70,70]])
    boxes = np.array([[0,0,10,10], [0,0,10,10], [20,20,30,30],
                      [40,40,46,46], [80,80,90,90], [60,60,66,66]])
    scores = np.array([.99,.9,.8,.7,.6,.5])
    classes = np.array([0,0,1,0,0,1])
    rows, missed = classify_predictions(boxes, scores, classes, gt, np.zeros(4, dtype=int))
    assert [r["error"] for r in rows] == [
        "tp", "duplicate", "classification", "localization", "background",
        "class_and_localization"]
    assert missed == [1,2,3]


def test_nms_is_class_aware_and_stable():
    boxes = np.tile([0,0,10,10], (4,1))
    scores = np.array([.9,.9,.8,.7])
    assert nms_indices(boxes,scores,np.array([0,0,1,1]),.5).tolist() == [0,2]
    assert nms_indices(np.empty((0,4)),np.empty(0),np.empty(0),.5).size == 0


def test_empty_crop_and_counts():
    rows, missed = classify_predictions(np.array([[0,0,1,1]]), np.array([.8]),
                                        np.array([0]), np.empty((0,4)), np.empty(0))
    assert rows[0]["error"] == "background" and missed == []
    result = summarize_counts([{"gt":1,"predicted":3,"error_count":2},
                               {"gt":2,"predicted":1,"error_count":-1}])
    assert result["mae"] == 1.5 and result["bias"] == .5
