"""
PhytoMedic Image Quality Engine - Heuristic Pre-Filter
======================================================
Fast, lightweight mathematical checks for image quality (runs in < 2ms).
Rejects:
- Images smaller than 100x100 pixels
- Completely black or solid white images
- Severely blurred / out-of-focus images using Laplacian variance
"""

import numpy as np
from PIL import Image, ImageOps
from typing import Tuple

class ImageQualityChecker:
    """
    Fast, lightweight mathematical checks for image quality (runs in < 2ms).
    Rejects:
    - Images smaller than 100x100 pixels
    - Completely black or solid white images
    - Severely blurred / out-of-focus images using Laplacian variance
    """
    MIN_DIMENSION = 100
    BLUR_THRESHOLD = 30.0  # Laplacian variance threshold

    @classmethod
    def compute_laplacian_variance(cls, img_gray: Image.Image) -> float:
        """
        Computes the variance of the Laplacian filter using numpy kernel convolution.
        Higher variance = sharper image. Very low variance (< 30) = severely blurred/uniform.
        """
        arr = np.array(img_gray, dtype=np.float32)
        # 3x3 Discrete Laplacian Kernel
        kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
        
        # Fast 2D convolution via slicing
        pad_arr = np.pad(arr, pad_width=1, mode='edge')
        laplacian = (
            pad_arr[0:-2, 1:-1] * kernel[0, 1] +
            pad_arr[1:-1, 0:-2] * kernel[1, 0] +
            pad_arr[1:-1, 1:-1] * kernel[1, 1] +
            pad_arr[1:-1, 2:]   * kernel[1, 2] +
            pad_arr[2:, 1:-1]   * kernel[2, 1]
        )
        return float(np.var(laplacian))

    @classmethod
    def check(cls, image: Image.Image) -> Tuple[bool, str, str]:
        """
        Runs quality checks on a PIL Image.
        Returns:
            (is_acceptable: bool, rejection_code: str, human_readable_message: str)
        """
        w, h = image.size
        # 1. Resolution check
        if w < cls.MIN_DIMENSION or h < cls.MIN_DIMENSION:
            return False, "low_resolution", f"Image resolution ({w}x{h}) is too small. Minimum required is 100x100 pixels."

        # Convert to grayscale for illumination & blur checks
        gray = ImageOps.grayscale(image)
        arr_gray = np.array(gray)

        # 2. Blank / Solid color check
        std_dev = float(np.std(arr_gray))
        if std_dev < 5.0:
            mean_val = float(np.mean(arr_gray))
            if mean_val < 30:
                return False, "underexposed", "Image is completely black or underexposed. Please capture a well-lit leaf."
            elif mean_val > 225:
                return False, "overexposed", "Image is completely white or overexposed. Please upload a valid leaf image."
            else:
                return False, "solid_color", "Image has no visible texture or detail. Please upload a clear photo."

        # 3. Blur / Sharpness check via Laplacian Variance
        lap_var = cls.compute_laplacian_variance(gray)
        if lap_var < cls.BLUR_THRESHOLD:
            return False, "blurry_image", f"Image appears severely out of focus or blurred (Sharpness Score: {lap_var:.1f}). Please upload a sharp, focused photo."

        return True, "ok", "Image quality passed."
