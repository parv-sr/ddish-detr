import numpy as np

from experiments.experiment_06_point_p2.nms_sweep import suppress


def test_nms_class_awareness():
    boxes = np.array([[0.,0.,10.,10.], [0.,0.,10.,10.], [0.,0.,10.,10.], [20.,20.,30.,30.]])
    scores = np.array([.9,.8,.7,.6])
    labels = np.array([0,0,1,0])
    for kind, threshold in (("iou", .5), ("centre", 2.)):
        assert suppress(boxes, scores, labels, (kind, threshold, False)).tolist() == [0,2,3]
        assert suppress(boxes, scores, labels, (kind, threshold, True)).tolist() == [0,3]
    assert suppress(boxes, scores, labels, ("none", 0., False)).tolist() == [0,1,2,3]
