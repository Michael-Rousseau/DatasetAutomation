import cv2
import numpy as np
import pytest

from dataset_automation.survey.image_quality import (
    ImageQuality,
    explain,
    measure_quality,
    rank_correlation,
    survey_medians,
    weaker_link_inliers,
)
from tests.features.textures import textured_image


def test_blur_lowers_sharpness_and_texture() -> None:
    image = textured_image(240, 320)
    blurred = cv2.GaussianBlur(image, (0, 0), 4)

    sharp, soft = measure_quality(image), measure_quality(blurred)

    assert soft.sharpness < 0.2 * sharp.sharpness
    assert soft.texture < sharp.texture


def test_a_uniform_image_has_no_texture_and_no_contrast() -> None:
    quality = measure_quality(np.full((120, 160), 90, np.uint8))

    assert quality.texture == 0
    assert quality.contrast == 0
    assert quality.brightness == pytest.approx(90)


def test_explains_a_stretch_by_what_it_lacks() -> None:
    typical = ImageQuality(sharpness=100, brightness=100, contrast=20, texture=10)
    hazy = ImageQuality(sharpness=40, brightness=100, contrast=10, texture=10)
    qualities = dict.fromkeys(range(10), typical) | {4: hazy, 5: hazy}
    medians = survey_medians(list(qualities.values()))

    assert explain([4, 5], qualities, medians) == [
        "blurred (×0.40)",
        "hazy, little contrast (×0.50)",
    ]
    assert explain([0, 1], qualities, medians) == []


def test_an_image_is_as_strong_as_its_weaker_link() -> None:
    assert weaker_link_inliers({0: 500, 1: 40, 2: 300}, 4).tolist() == [
        500,
        40,
        40,
        300,
    ]


def test_rank_correlation_ignores_the_scale() -> None:
    assert rank_correlation([1, 2, 3, 4], [10, 200, 3000, 40000]) == pytest.approx(1.0)
    assert rank_correlation([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
