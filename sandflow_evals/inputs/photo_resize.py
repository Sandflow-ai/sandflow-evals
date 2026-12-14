"""Photo-only Qwen spatial rounding, capped at 512 squared pixels."""
import math

PHOTO_MAX_PIXELS = 512 * 512


def photo_size(width, height):
    """Return (width, height), Qwen smart_resize with factor 32."""
    factor = 32
    if min(width, height) <= 0 or max(width, height) / min(width, height) > 200:
        raise ValueError("unsupported photo aspect ratio")
    w = max(factor, round(width / factor) * factor)
    h = max(factor, round(height / factor) * factor)
    if w * h > PHOTO_MAX_PIXELS:
        beta = math.sqrt(width * height / PHOTO_MAX_PIXELS)
        w = max(factor, math.floor(width / beta / factor) * factor)
        h = max(factor, math.floor(height / beta / factor) * factor)
    return w, h


def resize_photo(image):
    from PIL import Image
    return image.resize(photo_size(*image.size), Image.Resampling.LANCZOS)
