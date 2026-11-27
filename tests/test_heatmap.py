import numpy as np
import pytest

from rgb2biomech.heatmap import FIT_FALLBACK, LOW_CONFIDENCE, MULTI_PEAK, OK, HeatmapSettings, decode_with_uncertainty
from rgb2biomech.hrnet import HEATMAP_SIZE, box_to_crop, crop_affine, heatmap_affine

H, W = HEATMAP_SIZE[1], HEATMAP_SIZE[0]
YS, XS = np.mgrid[0:H, 0:W]


# Gaussian heatmap blob
def blob(mean, cov, amplitude=0.9):
    d = np.stack([XS - mean[0], YS - mean[1]], -1)
    return amplitude * np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d))


@pytest.mark.parametrize("loc", [np.array([[4.0, 1.5], [1.5, 2.0]]), np.array([[1.0, -0.3], [-0.3, 6.0]])])
def test_location_covariance_is_recovered(loc):
    hm = blob([30.3, 50.7], 9 * np.eye(2) + loc)[None].astype(np.float32)
    r = decode_with_uncertainty(hm, HeatmapSettings())
    assert r["status"][0] == OK and np.allclose(r["cov"][0], loc, atol=1e-3) and np.allclose(r["xy"][0], [30.3, 50.7], atol=0.05)


def test_exceptions():
    s = HeatmapSettings()
    hm = np.stack([blob([20, 30], 9 * np.eye(2), 0.1), blob([20, 30], 9 * np.eye(2)) + blob([50, 70], 9 * np.eye(2), 0.7),
                   np.zeros((H, W)), blob([40, 40], 9 * np.eye(2))]).astype(np.float32)
    r = decode_with_uncertainty(hm, s)
    assert r["status"][0] == LOW_CONFIDENCE and np.isnan(r["cov"][0]).all()
    assert r["status"][1] == MULTI_PEAK and np.linalg.eigvalsh(r["cov"][1])[1] > 100
    assert r["status"][2] == LOW_CONFIDENCE
    assert r["status"][3] in (OK, FIT_FALLBACK) and np.allclose(r["cov"][3], s.min_sigma ** 2 * np.eye(2))
    r = decode_with_uncertainty(hm[1:2], HeatmapSettings(multi_peak="drop"))
    assert np.isnan(r["cov"][0]).all()


def test_heatmap_affine_inverts_the_crop():
    centre, size = box_to_crop(np.array([700.0, 200.0, 1000.0, 900.0]))
    to_input, to_image = crop_affine(centre, size), heatmap_affine(centre, size)
    p_hm = np.array([36.0, 48.0, 1.0])
    p_img = to_image @ p_hm
    assert np.allclose(to_input @ np.r_[p_img, 1], p_hm[:2] * 4, atol=1e-6)
