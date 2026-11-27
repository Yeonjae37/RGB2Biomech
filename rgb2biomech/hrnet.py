# HRNet-W48 + DARK, COCO-WholeBody 384x288 (mmpose checkpoint used by OpenCap), with heatmap uncertainty

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .heatmap import HeatmapSettings, decode_with_uncertainty

WEIGHTS_URL = ("https://download.openmmlab.com/mmpose/top_down/hrnet/"
               "hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth")
CACHE_DIR = Path.home() / ".cache" / "rgb2biomech"
INPUT_SIZE = (288, 384)          # (w, h)
HEATMAP_SIZE = (72, 96)
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
CHANNELS = list(range(23))       # COCO-WholeBody body (0-16) and feet (17-22), see detect.KEYPOINTS
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]


def _conv_bn(cin, cout, stride=1, kernel=3, relu=True):
    layers = [nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(cout)]
    return nn.Sequential(*layers, nn.ReLU(inplace=True)) if relu else nn.Sequential(*layers)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, c, downsample=None):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(cin, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.conv2, self.bn2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.downsample, self.relu = downsample, nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + (x if self.downsample is None else self.downsample(x)))


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, cin, c, downsample=None):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(cin, c, 1, bias=False), nn.BatchNorm2d(c)
        self.conv2, self.bn2 = nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        self.conv3, self.bn3 = nn.Conv2d(c, c * 4, 1, bias=False), nn.BatchNorm2d(c * 4)
        self.downsample, self.relu = downsample, nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + (x if self.downsample is None else self.downsample(x)))


class HRModule(nn.Module):
    def __init__(self, channels, blocks, multiscale_output=True):
        super().__init__()
        n = len(channels)
        self.branches = nn.ModuleList(nn.Sequential(*[BasicBlock(c, c) for _ in range(blocks)]) for c in channels)
        self.fuse_layers = nn.ModuleList()
        for i in range(n if multiscale_output else 1):
            row = nn.ModuleList()
            for j in range(n):
                if j > i:
                    row.append(nn.Sequential(nn.Conv2d(channels[j], channels[i], 1, bias=False), nn.BatchNorm2d(channels[i]),
                                             nn.Upsample(scale_factor=2 ** (j - i), mode="nearest")))
                elif j == i:
                    row.append(None)
                else:
                    row.append(nn.Sequential(*[_conv_bn(channels[j], channels[i] if k == i - j - 1 else channels[j], 2,
                                                        relu=k != i - j - 1) for k in range(i - j)]))
            self.fuse_layers.append(row)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, xs):
        xs = [b(x) for b, x in zip(self.branches, xs)]
        return [self.relu(sum(x if f is None else f(x) for f, x in zip(row, xs))) for row in self.fuse_layers]


class HRNetW48(nn.Module):
    def __init__(self, num_keypoints=133):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64)
        self.conv2, self.bn2 = nn.Conv2d(64, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        down = nn.Sequential(nn.Conv2d(64, 256, 1, bias=False), nn.BatchNorm2d(256))
        self.layer1 = nn.Sequential(Bottleneck(64, 64, down), *[Bottleneck(256, 64) for _ in range(3)])
        widths = [48, 96, 192, 384]
        self.transition1 = nn.ModuleList([_conv_bn(256, 48), nn.Sequential(_conv_bn(256, 96, 2))])
        self.stage2 = nn.Sequential(HRModule(widths[:2], 4))
        self.transition2 = nn.ModuleList([None, None, nn.Sequential(_conv_bn(96, 192, 2))])
        self.stage3 = nn.Sequential(*[HRModule(widths[:3], 4) for _ in range(4)])
        self.transition3 = nn.ModuleList([None, None, None, nn.Sequential(_conv_bn(192, 384, 2))])
        self.stage4 = nn.Sequential(*[HRModule(widths, 4, multiscale_output=i < 2) for i in range(3)])
        self.final_layer = nn.Conv2d(48, num_keypoints, 1)

    def forward(self, x):
        x = self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))))
        x = self.layer1(x)
        xs = [t(x) for t in self.transition1]
        xs = self.stage2(xs)
        xs = [t(xs[-1]) if t is not None else xs[i] for i, t in enumerate(self.transition2)]
        xs = self.stage3(xs)
        xs = [t(xs[-1]) if t is not None else xs[i] for i, t in enumerate(self.transition3)]
        return self.final_layer(self.stage4(xs)[0])


# download the checkpoint once and load it (mmpose names -> this module)
def load_model(device: str = "cuda") -> HRNetW48:
    path = CACHE_DIR / Path(WEIGHTS_URL).name
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    state = {k.replace("backbone.", "").replace("keypoint_head.", ""): v for k, v in state.items()}
    model = HRNetW48()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


# mmpose _box2cs: box (x1, y1, x2, y2) -> centre and crop size [px] with the model aspect ratio and 1.25 padding
def box_to_crop(box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1 + 1, y2 - y1 + 1
    centre = np.array([x1 + 0.5 * w, y1 + 0.5 * h])
    aspect = INPUT_SIZE[0] / INPUT_SIZE[1]
    w, h = (w, w / aspect) if w > aspect * h else (h * aspect, h)
    return centre, np.array([w, h]) * 1.25


# image -> network input affine (mmpose get_affine_transform, no rotation)
def crop_affine(centre: np.ndarray, size: np.ndarray) -> np.ndarray:
    s = INPUT_SIZE[0] / size[0]
    return np.array([[s, 0, INPUT_SIZE[0] / 2 - s * centre[0]], [0, s, INPUT_SIZE[1] / 2 - s * centre[1]]])


# heatmap -> image affine (mmpose transform_preds)
def heatmap_affine(centre: np.ndarray, size: np.ndarray) -> np.ndarray:
    sx, sy = size[0] / HEATMAP_SIZE[0], size[1] / HEATMAP_SIZE[1]
    return np.array([[sx, 0, centre[0] - 0.5 * size[0]], [0, sy, centre[1] - 0.5 * size[1]]])


class HRNetPose:
    def __init__(self, device: str = "cuda", settings: HeatmapSettings | None = None):
        self.device = device
        self.model = load_model(device)
        self.settings = settings or HeatmapSettings()

    # flip-averaged heatmaps (23, 96, 72) of one person box, as in mmpose (flip_test, shift_heatmap)
    @torch.no_grad()
    def heatmaps(self, rgb: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        centre, size = box_to_crop(box)
        crop = cv2.warpAffine(rgb, crop_affine(centre, size), INPUT_SIZE, flags=cv2.INTER_LINEAR)
        x = torch.from_numpy(((crop / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]).float().to(self.device)
        out = self.model(torch.cat([x, x.flip(3)]))[:, CHANNELS]
        flipped = out[1].flip(2)
        order = list(range(len(CHANNELS)))
        for a, b in FLIP_PAIRS:
            order[a], order[b] = b, a
        flipped = flipped[order]
        flipped[:, :, 1:] = flipped[:, :, :-1].clone()
        return ((out[0] + flipped) * 0.5).cpu().numpy(), heatmap_affine(centre, size)

    # keypoints [px], confidence, covariance [px^2] and status in the original image; optionally the raw heatmaps
    def __call__(self, rgb: np.ndarray, box: np.ndarray, return_heatmaps: bool = False) -> dict:
        hm, M = self.heatmaps(rgb, box)
        r = decode_with_uncertainty(hm, self.settings)
        A = M[:, :2]
        r["xy"] = r["xy"] @ A.T + M[:, 2]
        r["cov"] = A @ r["cov"] @ A.T
        r["fitted_cov"] = A @ r["fitted_cov"] @ A.T
        r["affine"] = M
        if return_heatmaps:
            r["heatmaps"] = hm
        return r
