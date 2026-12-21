"""磨损图像的预处理约定。

原始显微图是 3100×1000 的宽幅照片，刃口亮线大致落在画面 62%~72% 高度处，
亮线以下是均匀的背景。训练与推理必须用同一套裁剪和缩放参数，否则线上
精度会莫名其妙地掉下来，所以这里把 ROI 裁剪、目标尺寸、归一化集中在一处，
训练脚本和推理服务都从这里取。

ROI 的定位靠垂直方向的梯度：刃口亮线是画面里最显著的一条横向强边，
取梯度最大的一行即可，实测在绝大多数样本上稳定落在 0.65 附近。
"""
import numpy as np
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def detect_edge_ratio(img: Image.Image) -> float:
    """返回刃口亮线所在的相对高度（0~1）。"""
    g = np.asarray(img.convert("L").resize((620, 200)), dtype=np.float32)
    gy = np.abs(np.diff(g, axis=0)).mean(axis=1)
    lo, hi = int(0.35 * len(gy)), int(0.92 * len(gy))
    if hi <= lo:
        return 0.66
    return float((lo + int(np.argmax(gy[lo:hi]))) / len(gy))


def crop_edge_band(img: Image.Image, above=0.38, below=0.08) -> Image.Image:
    """以刃口线为中心上下取一段，切掉顶部无关区域与下方的纯背景。"""
    r = detect_edge_ratio(img)
    h = img.height
    top = max(0, int((r - above) * h))
    bot = min(h, int((r + below) * h))
    if bot - top < 32:
        return img
    return img.crop((0, top, img.width, bot))


class RoiCrop:
    """可放进 transforms.Compose 的 ROI 步骤；roi='none' 时原样返回。"""

    def __init__(self, roi="band"):
        self.roi = roi

    def __call__(self, img):
        if self.roi in (None, "", "none", "full"):
            return img
        return crop_edge_band(img)


def eval_transform(size=(224, 224), roi="none"):
    """size 按 (高, 宽) 给；宽幅输入可传 (224, 672) 以保留刃口横向细节。"""
    from torchvision import transforms
    return transforms.Compose([
        RoiCrop(roi),
        transforms.Resize(tuple(size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(size=(224, 224), roi="none", strong=False):
    from torchvision import transforms
    ops = [RoiCrop(roi)]
    if strong:
        # 显微图是同一台设备拍的，增强只需覆盖对焦、曝光和轻微位移这类现场波动
        ops += [
            transforms.RandomResizedCrop(tuple(size), scale=(0.65, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=8, translate=(0.03, 0.05)),
            transforms.ColorJitter(brightness=0.35, contrast=0.3),
            transforms.GaussianBlur(3, sigma=(0.1, 1.2)),
        ]
    else:
        ops += [
            transforms.Resize(tuple(size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)
