from PIL import Image

from src.data.augment import orient


def test_flip_and_quarter_turn_keep_boxes_aligned():
    image = Image.new("RGB", (10, 10))
    original = [{"bbox": [1, 2, 3, 2], "category_id": 0}]

    _, flipped = orient(image, original, k=0, flip=True)
    assert flipped[0]["bbox"] == [6, 2, 3, 2]

    _, rotated = orient(image, original, k=1, flip=False)
    assert rotated[0]["bbox"] == [2, 6, 2, 3]
    assert rotated[0]["area"] == 6

    assert original[0]["bbox"] == [1, 2, 3, 2]
