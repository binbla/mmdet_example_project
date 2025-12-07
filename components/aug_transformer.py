from typing import Optional, Tuple, Union
import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from numpy import random
import math
from mmdet.registry import TRANSFORMS
from scipy.ndimage import gaussian_filter


@TRANSFORMS.register_module()
class Blur(BaseTransform):
    """Randomly apply Gaussian blur to the image.

    Args:
        sigma (Tuple[float, float]): The range for random sampling the Gaussian blur sigma. 
            The blur will be applied with a random sigma sampled from this range. Defaults to (0.1, 2.0).
    """

    def __init__(self, sigma: Tuple[float, float] = (0.1, 2.0)) -> None:
        assert isinstance(sigma, tuple) and len(sigma) == 2, \
            f'sigma should be a tuple with two values, got {sigma}.'
        self.sigma = sigma

    def _apply_blur(self, img: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur to the image with the given sigma value."""
        sigma_value = random.uniform(self.sigma[0], self.sigma[1])
        if img.dtype == np.uint8:
            img = img.astype(np.float32)
            img = gaussian_filter(img, sigma=sigma_value)
            img = np.clip(img, 0, 255).astype(np.uint8)
        else:
            img = gaussian_filter(img, sigma=sigma_value)
        return img

    def transform(self, results: dict) -> dict:
        """Apply random Gaussian blur to the image."""
        img = results['img']
        results['img'] = self._apply_blur(img)
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(sigma={self.sigma}, '
        repr_str += f'seed={self.seed})'
        return repr_str


@TRANSFORMS.register_module()
class SCGTransform(BaseTransform):
    """
    Spectral Causal Generation (SCG) 图像增强模块。
    在频域（DCT）上对图像进行随机扰动，
    保留低频结构，扰动中高频细节，提升模型鲁棒性。

    Args:
        v1_scale (float): 低频-中频分界比例 (默认 0.005)
        v2_scale (float): 中频-高频分界比例 (默认 0.7)
        seed (int | None): 固定随机扰动模式，None 表示每次随机
    """

    def __init__(self, v1_scale: float = 0.005, v2_scale: float = 0.7, seed: Optional[int] = None):
        """
        Args:
            v1_scale (float): 低频-中频分界比例 (默认 0.005)
            v2_scale (float): 中频-高频分界比例 (默认 0.7)
            seed (int | None): 固定随机扰动模式，None 表示每次随机
        """
        super().__init__()
        self.v1_scale = v1_scale
        self.v2_scale = v2_scale
        self.seed = seed

    def _apply_scg(self, img: np.ndarray) -> np.ndarray:
        """
        执行 SCG 频域变换。
        
        Args:
            img (np.ndarray): 输入图像 (H, W, C)
        
        Returns:
            np.ndarray: 变换后的图像 (H, W, C)
        """
        try:
            h, w = img.shape[:2]

            # 确保尺寸为偶数
            if h % 2 != 0 or w % 2 != 0:
                img = cv2.resize(img, (w - w % 2, h - h % 2), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]

            # --- Step 1. DCT ---
            img_dct = np.zeros((h, w, 3), dtype=np.float32)
            for i in range(3):
                img_dct[:, :, i] = cv2.dct(img[:, :, i].astype(np.float32))

            # --- Step 2. 构建频率掩码 ---
            v1 = int(min(h, w) * self.v1_scale)
            v2 = int(min(h, w) * self.v2_scale)
            v3 = min(h, w)

            x_idx, y_idx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
            max_xy = np.maximum(x_idx, y_idx)

            mask = np.zeros((h, w, 3), dtype=np.float32)
            for c in range(3):
                cond1 = max_xy <= v1
                mask[:, :, c][cond1] = 1 - max_xy[cond1] / v1 * 0.95
                cond2 = (max_xy > v1) & (max_xy <= v2)
                mask[:, :, c][cond2] = 0.01
                cond3 = (max_xy > v2) & (max_xy <= v3)
                mask[:, :, c][cond3] = (max_xy[cond3] - v2) / (v3 - v2) * 0.3
                cond4 = max_xy > v3
                mask[:, :, c][cond4] = 0.5

            # --- Step 3. 拆分因果与非因果部分 ---
            n_mask = 1 - mask
            non_dct = img_dct * mask
            cal_dct = img_dct * n_mask

            # --- Step 4. 随机扰动 ---
            np.random.seed(self.seed)
            ref_dct = np.zeros_like(non_dct)
            for c in range(3):
                ref_dct[:, :, c] = non_dct[:, :, c] * (1 + np.random.randn())

            # --- Step 5. 逆 DCT ---
            img_fc = ref_dct + cal_dct
            img_out = np.zeros_like(img_fc)
            for i in range(3):
                img_out[:, :, i] = cv2.idct(img_fc[:, :, i]).clip(0, 255)

            return img_out.astype(np.uint8)

        except Exception as e:
            print(f"SCGTransform failed: {e}")
            return img

    def transform(self, results: dict) -> dict:
        """
        执行图像增强过程，并将增强后的图像保存在结果字典中。

        Args:
            results (dict): 结果字典，包含 'img' 键，表示原始图像。
        
        Returns:
            dict: 更新后的结果字典，包含变换后的图像。
        """
        img = results['img']
        img_out = self._apply_scg(img)
        results['img'] = img_out
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(v1_scale={self.v1_scale}, '
        repr_str += f'v2_scale={self.v2_scale}, '
        repr_str += f'seed={self.seed})'
        return repr_str


@TRANSFORMS.register_module()
class MAGTransform(BaseTransform):
    """
    Spectral Causal Generation (SCG) 图像增强模块。
    在频域（FFT）上对图像进行随机扰动，
    保留低频结构，扰动中高频细节，提升模型鲁棒性。

    Args:
        v1_scale (float): 低频-中频分界比例 (默认 0.005)
        v2_scale (float): 中频-高频分界比例 (默认 0.7)
        seed (int | None): 固定随机扰动模式，None 表示每次随机
    """

    def __init__(self, v1_scale: float = 0.005, v2_scale: float = 0.7, seed: Optional[int] = None):
        """
        Args:
            v1_scale (float): 低频-中频分界比例 (默认 0.005)
            v2_scale (float): 中频-高频分界比例 (默认 0.7)
            seed (int | None): 固定随机扰动模式，None 表示每次随机
        """
        super().__init__()
        self.v1_scale = v1_scale
        self.v2_scale = v2_scale
        self.seed = seed

    def _apply_scg(self, img: np.ndarray) -> np.ndarray:
        """
        执行基于 FFT 频域变换（仅作用在幅度谱）。
        
        Args:
            img (np.ndarray): 输入图像 (H, W, C)
        
        Returns:
            np.ndarray: 变换后的图像 (H, W, C)
        """
        try:
            h, w = img.shape[:2]

            # --- Step 1. FFT -> 得到幅度和相位 ---
            fft_img = np.zeros((h, w, 3), dtype=np.complex64)
            amp = np.zeros((h, w, 3), dtype=np.float32)
            phase = np.zeros((h, w, 3), dtype=np.float32)

            for c in range(3):
                f = np.fft.fft2(img[:, :, c])
                fshift = np.fft.fftshift(f)  # 将低频移到中心
                fft_img[:, :, c] = fshift
                amp[:, :, c] = np.abs(fshift)  # 幅度谱
                phase[:, :, c] = np.angle(fshift)  # 相位谱

            # --- Step 2. 构建频率掩码 ---
            v1 = int(min(h, w) * self.v1_scale)
            v2 = int(min(h, w) * self.v2_scale)
            v3 = min(h, w)

            x_idx, y_idx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
            max_xy = np.maximum(x_idx, y_idx)

            mask = np.zeros((h, w, 3), dtype=np.float32)
            for c in range(3):
                cond1 = max_xy <= v1
                mask[:, :, c][cond1] = 1 - max_xy[cond1] / v1 * 0.95
                cond2 = (max_xy > v1) & (max_xy <= v2)
                mask[:, :, c][cond2] = 0.01
                cond3 = (max_xy > v2) & (max_xy <= v3)
                mask[:, :, c][cond3] = (max_xy[cond3] - v2) / (v3 - v2) * 0.3
                cond4 = max_xy > v3
                mask[:, :, c][cond4] = 0.5

            # --- Step 3. 拆分因果 / 非因果部分（仅作用在幅度上） ---
            n_mask = 1 - mask
            non_amp = amp * mask  # 需要扰动的部分
            cal_amp = amp * n_mask  # 保持不动的部分

            # --- Step 4. 随机扰动（幅度域） ---
            np.random.seed(self.seed)
            ref_amp = np.zeros_like(non_amp)
            for c in range(3):
                ref_amp[:, :, c] = non_amp[:, :, c] * (1 + np.random.randn())

            # --- Step 5. 用幅度与原相位重建 FFT ---
            final_amp = ref_amp + cal_amp

            out_img = np.zeros((h, w, 3), dtype=np.float32)
            for c in range(3):
                # 合成新的频域信号
                new_fft = final_amp[:, :, c] * np.exp(1j * phase[:, :, c])

                # shift 回去
                new_fft = np.fft.ifftshift(new_fft)

                # IFFT 重建空间域
                img_rec = np.fft.ifft2(new_fft).real
                out_img[:, :, c] = np.clip(img_rec, 0, 255)

            return out_img.astype(np.uint8)

        except Exception as e:
            print(f"SCGTransform FFT failed: {e}")
            return img

    def transform(self, results: dict) -> dict:
        """
        执行图像增强过程，并将增强后的图像保存在结果字典中。

        Args:
            results (dict): 结果字典，包含 'img' 键，表示原始图像。
        
        Returns:
            dict: 更新后的结果字典，包含变换后的图像。
        """
        img = results['img']
        img_out = self._apply_scg(img)
        results['img'] = img_out
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(v1_scale={self.v1_scale}, '
        repr_str += f'v2_scale={self.v2_scale}, '
        repr_str += f'seed={self.seed})'
        return repr_str


@TRANSFORMS.register_module()
class FFTMagnitudeTransform(BaseTransform):

    def __init__(self, A=1.2, B=0.5, C=0.5):
        self.A = A
        self.B = B if B != 0 else 1e-6
        self.C = C

    def _calc(self, d_n: np.ndarray) -> np.ndarray:
        """归一化距离 -> 权重函数"""
        # 你可以换成任意函数，这里示例用线性变换 + C
        return (self.A * d_n) / (self.B + d_n) + self.C

    def _apply_mag(self, img: np.ndarray) -> np.ndarray:
        h, w, c = img.shape
        img_out = np.zeros_like(img, dtype=np.uint8)

        # 图像中心
        cy, cx = h // 2, w // 2

        # 计算每个像素到中心距离
        Y, X = np.ogrid[:h, :w]
        d = np.sqrt((X - cx)**2 + (Y - cy)**2)

        # 最大半径
        r_max = max(h / 2, w / 2)

        # 归一化距离
        d_n = d / r_max

        # 计算权重矩阵
        w_2d = self._calc(d_n)

        # 对每个通道独立处理
        for i in range(c):
            f = np.fft.fft2(img[:, :, i].astype(np.float32))
            fshift = np.fft.fftshift(f)
            mag = np.abs(fshift)
            phase = np.angle(fshift)

            # 幅度乘权重
            mag_new = mag * w_2d

            # 重建复数频域
            fshift_new = mag_new * np.exp(1j * phase)
            img_back = np.fft.ifft2(np.fft.ifftshift(fshift_new))
            img_back = np.real(img_back)

            # 归一化到 [0,255]
            img_back -= img_back.min()
            img_back /= img_back.max()
            img_out[:, :, i] = (img_back * 255).astype(np.uint8)

        return img_out

    def transform(self, results: dict) -> dict:
        img = results["img"]
        results["img"] = self._apply_mag(img)
        return results

    def __repr__(self):
        return f"{self.__class__.__name__}(A={self.A}, B={self.B}, C={self.C})"


# 按道理这个应该要继承自ColorTransform，但是本身实现简单，就直接写了
@TRANSFORMS.register_module()
class Saturation(BaseTransform):
    """Randomly adjusts the saturation of an RGB image.
    
    Args:
        min_mag (float): Minimum saturation adjustment factor. Defaults to 0.1.
        max_mag (float): Maximum saturation adjustment factor. Defaults to 1.9.
    """

    def __init__(self, min_mag: float = 0.1, max_mag: float = 1.9) -> None:
        assert 0. <= min_mag <= 2.0, \
            f'min_mag for RandomSaturation should be in range [0, 2], got {min_mag}.'
        assert 0. <= max_mag <= 2.0, \
            f'max_mag for RandomSaturation should be in range [0, 2], got {max_mag}.'
        self.min_mag = min_mag
        self.max_mag = max_mag

    def _apply_blend(self, img: np.ndarray, grayscale: np.ndarray, weight: float) -> np.ndarray:
        """Blend the original image with its grayscale version based on the weight."""
        if img.dtype == np.uint8:
            img = img.astype(np.float32)
            img = grayscale * (1 - weight) + img * weight
            img = np.clip(img, 0, 255).astype(np.uint8)
            return img
        else:
            return grayscale * (1 - weight) + img * weight

    def _apply_saturation(self, img: np.ndarray) -> np.ndarray:
        """Apply random saturation adjustment to image."""
        assert img.shape[-1] == 3, "RandomSaturation only works on RGB images"
        w = np.random.uniform(self.min_mag, self.max_mag)
        grayscale = img.dot([0.299, 0.587, 0.114])[:, :, np.newaxis]
        img_out = self._apply_blend(img, grayscale, w)
        return img_out

    def transform(self, results: dict) -> dict:
        img = results['img']
        results['img'] = self._apply_saturation(img)
        return results


# 随机抹除（与mmdet的不同，这个是填充的随机值）
@TRANSFORMS.register_module()
class RandomEraseTransform(BaseTransform):
    """
    Random Erasing operation adapted from Detectron2/Torchvision style.

    Random Erasing randomly selects a rectangle region in an image
    and erases its pixels with random values.

    Args:
        sl (float): Minimum proportion of erased area against input image. Default: 0.02.
        sh (float): Maximum proportion of erased area against input image. Default: 0.4.
        r1 (float): Minimum aspect ratio of the erased area. Default: 0.3.
        r2 (float): Maximum aspect ratio of the erased area. Default: 3.3.
        value (str or float): Value to use for erasure. If 'random', it assigns random values.
                              If float or tuple/list, it will use that value for all channels.
    """

    def __init__(self,
                 sl: float = 0.02,
                 sh: float = 0.4,
                 r1: float = 0.3,
                 r2: float = 3.3,
                 value: Union[str, float] = "random") -> None:
        super().__init__()
        self.sl = sl
        self.sh = sh
        self.r1 = r1
        self.r2 = r2
        self.value = value

    def _apply_erase(self, img: np.ndarray) -> np.ndarray:
        was_int = False
        if img.dtype == np.uint8:
            was_int = True
            img = img.astype(np.float32)

        for attempt in range(100):
            imgh, imgw, c, = img.shape
            area = imgw * imgh
            target_area = random.uniform(self.sl, self.sh) * area
            aspect_ratio = random.uniform(self.r1, self.r2)
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w > 1 and h > 1 and w < imgw and h < imgh:
                # print(f"imgh-h-1 = {imgh - h - 1}")
                h0 = random.randint(0, imgh - h)  # aldi的实现似乎存在bug多减一个1,可能导致randint(0,0)
                w0 = random.randint(0, imgw - w)  # 为什么在aldi里面没有遇到这个报错，反而mm框架下面遇到了？？？
                if self.value == "random":
                    img[h0:h0 + h, w0:w0 + w, :] = np.random.rand(h, w, c)
                else:
                    img[h0:h0 + h, w0:w0 + w, :] = self.value
                break
        if was_int:
            img[h0:h0 + h, w0:w0 + w, :] *= 255  # put mask values in range [0,255]
            return np.clip(img, 0, 255).astype(np.uint8)
        else:
            return img

    def transform(self, results: dict) -> dict:
        """Apply random erasing to the image stored in results['img']."""
        img = results['img']
        results['img'] = self._apply_erase(img)
        return results

    def __repr__(self):
        return (f"{self.__class__.__name__}(sl={self.sl}, sh={self.sh}, "
                f"r1={self.r1}, r2={self.r2}, value={self.value})")


# https://arxiv.org/pdf/2212.01322
# MIC：面向上下文增强领域自适应的掩码图像一致性方法
@TRANSFORMS.register_module()
class MICTransform(BaseTransform):
    """
    MIC (Masked Image Completion) Transform for MMDetection.

    This transform randomly masks out patches in the image based on a given ratio
    and block size. The masked image is then used for training.

    Args:
        ratio (float): The probability of a block being erased. Should be in range [0, 1].
        block_size (int): Size of the blocks to be used for masking (height and width).
    """

    def __init__(self, ratio: float, block_size: int) -> None:
        super().__init__()
        self.ratio = ratio
        self.block_size = block_size

    def _apply_mic(self, img: np.ndarray) -> np.ndarray:
        """Apply MIC transformation to the image."""
        H, W, C = img.shape
        mh, mw = round(H / self.block_size), round(W / self.block_size)
        input_mask = np.random.rand(mh, mw)
        input_mask = input_mask > self.ratio
        input_mask = cv2.resize(np.asarray(input_mask, dtype="uint8"), (W, H),
                                interpolation=cv2.INTER_NEAREST)
        masked_img = img * np.repeat(input_mask[..., np.newaxis], C, axis=-1)
        return masked_img

    def transform(self, results: dict) -> dict:
        """Main transform function to apply MIC transformation."""
        img = results['img']
        results['img'] = self._apply_mic(img)
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(ratio={self.ratio}, block_size={self.block_size})'


@TRANSFORMS.register_module()
class KeepGTOnly(BaseTransform):
    """Keep only the GT regions; mask out the rest with black.

    This transform replaces all pixels outside GT bboxes with zeros.
    """

    def __init__(self) -> None:
        pass

    def _mask_background(self, img: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
        """Zero out everything outside GT boxes."""
        h, w = img.shape[:2]

        # 全黑图
        masked = np.zeros_like(img)
        boxes = bboxes.tensor.cpu().numpy()

        # 遍历所有 bbox
        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)

            # 保留 GT 区域
            # 注意 clamp 避免越界
            x1 = np.clip(x1, 0, w - 1)
            y1 = np.clip(y1, 0, h - 1)
            x2 = np.clip(x2, 1, w)
            y2 = np.clip(y2, 1, h)

            masked[y1:y2, x1:x2] = img[y1:y2, x1:x2]

        return masked

    def transform(self, results: dict) -> dict:
        """Apply mask so that only GT areas remain."""
        img = results['img']

        # mmdet 中 bbox 是 float
        bboxes = results.get('gt_bboxes', None)
        if bboxes is None or len(bboxes) == 0:
            # 没有目标则直接全黑
            results['img'] = np.zeros_like(img)
            return results

        results['img'] = self._mask_background(img, bboxes)

        return results

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}()'
