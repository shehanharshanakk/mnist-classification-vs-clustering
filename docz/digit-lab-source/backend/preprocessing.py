from base64 import b64decode, b64encode
from binascii import Error
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

PNG_PREFIX = "data:image/png;base64,"
MAX_PNG = 4 * 1024 * 1024
MAX_DATA_URL = len(PNG_PREFIX) + 4 * ((MAX_PNG + 2) // 3)
MAX_DIMENSION = 2048


class InvalidDrawing(ValueError):
    pass


def decode_png(data_url: str) -> Image.Image:
    if not data_url.startswith(PNG_PREFIX) or len(data_url) > MAX_DATA_URL:
        raise InvalidDrawing("Use a PNG data URL up to 4 MiB.")
    try:
        raw = b64decode(data_url[len(PNG_PREFIX):], validate=True)
        if len(raw) > MAX_PNG:
            raise InvalidDrawing("PNG exceeds 4 MiB.")
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            if max(image.size) > MAX_DIMENSION:
                raise InvalidDrawing("PNG dimensions must be at most 2048 by 2048.")
            if getattr(image, "is_animated", False):
                raise InvalidDrawing("Use a single-frame PNG.")
            image.verify()
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            return image.convert("RGBA")
    except (Error, OSError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise InvalidDrawing("The PNG data is invalid or damaged.") from exc


def preprocess(data_url: str, *, trace=None) -> np.ndarray:
    rgba = decode_png(data_url)
    # Use the opaque border to infer the background. Transparent PNGs with
    # transparent borders are interpreted as ink on white paper.
    gray = np.asarray(rgba.convert("L"), dtype=np.float32)
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255
    edge_gray = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    edge_alpha = np.concatenate((alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]))
    background = float(np.median(edge_gray[edge_alpha >= .95])) if np.median(edge_alpha) >= .95 else 255
    ink = (gray if background < 128 else 255 - gray) * alpha
    # Remove the estimated background level while retaining graded edges.
    baseline = background if background < 128 else 255 - background
    ink = np.clip((ink - baseline * alpha) * 255 / (255 - baseline), 0, 255)
    ys, xs = np.where(ink >= 16)
    if not xs.size:
        raise InvalidDrawing("No handwriting detected. Draw a digit or upload a clearer image.")
    left, top = max(0, xs.min() - 1), max(0, ys.min() - 1)
    crop = ink[top:ys.max() + 2, left:xs.max() + 2]
    height, width = crop.shape
    scale = 20 / max(height, width)
    resized = Image.fromarray(crop.round().astype(np.uint8)).resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.Resampling.LANCZOS,
    )
    centered = Image.new("L", (28, 28))
    centered.paste(resized, ((28 - resized.width) // 2, (28 - resized.height) // 2))
    if trace is not None:
        trace.update(
            size=list(rgba.size), mask=preview_url((ink >= 16).astype(np.float32)),
            box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            crop=preview_url(crop / 255), crop_size=[width, height],
            resized=preview_url(np.asarray(resized) / 255), resized_size=list(resized.size),
            offset=[(28 - resized.width) // 2, (28 - resized.height) // 2],
        )
    return np.asarray(centered, dtype=np.float32) / 255


def preview_url(pixels: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(buffer, format="PNG")
    return PNG_PREFIX + b64encode(buffer.getvalue()).decode("ascii")
