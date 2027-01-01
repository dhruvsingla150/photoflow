"""Image decoding, metadata, hashing and thumbnail utilities."""
from __future__ import annotations

import hashlib
import io
import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageOps

from ..config import (
    AUDIO_EXTENSIONS,
    CACHE_DIR,
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS,
    PREVIEW_DIR,
    THUMB_DIR,
    VIDEO_EXTENSIONS,
)

log = logging.getLogger("photoflow.images")
Image.MAX_IMAGE_PIXELS = None

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover
    HEIF_OK = False

FILENAME_DATE_RE = re.compile(
    r"(?P<y>20\d{2})[-_]?(?P<m>\d{2})[-_]?(?P<d>\d{2})[-_ T]?(?P<H>\d{2})[-_.:]?(?P<M>\d{2})[-_.:]?(?P<S>\d{2})"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sniff_image_kind(header: bytes) -> str | None:
    if len(header) < 12:
        return None
    if header[:3] == b"\xff\xd8\xff":
        return "jpg"
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if header[:4] in (b"GIF8",):
        return "gif"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    if header[:2] == b"BM":
        return "bmp"
    if header[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heim", b"heis"):
            return "heic"
        if brand == b"avif" or brand == b"avis":
            return "avif"
    return None


def sniff_non_image_reason(path: Path, header: bytes) -> tuple[str, str]:
    ext = path.suffix.lower()
    if ext in VIDEO_EXTENSIONS or (header[4:8] == b"ftyp" and header[8:12] not in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"avif")):
        return "videos", "video"
    if ext in DOCUMENT_EXTENSIONS or header[:4] == b"%PDF":
        return "documents", "document"
    if ext in AUDIO_EXTENSIONS or header[:4] in (b"OggS", b"ID3\x03", b"ID3\x04") or header[:5] == b"#!AMR":
        return "audio", "audio"
    return "other", "other"


def _exif_date(exif) -> str | None:
    candidates = []
    try:
        ifd = exif.get_ifd(0x8769)
        for tag in (36867, 36868, 36869):
            if tag in ifd:
                candidates.append(ifd[tag])
    except Exception:
        pass
    for tag in (36867, 36868, 306):
        try:
            if tag in exif:
                candidates.append(exif.get(tag))
        except Exception:
            pass
    for raw in candidates:
        if not raw:
            continue
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "ignore")
        raw = str(raw).strip().replace("\x00", "")
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d", "%Y-%m-%d"):
            try:
                return datetime.strptime(raw[:19], fmt).strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                continue
    return None


def filename_date(name: str) -> str | None:
    match = FILENAME_DATE_RE.search(name)
    if not match:
        return None
    try:
        dt = datetime(
            int(match.group("y")), int(match.group("m")), int(match.group("d")),
            int(match.group("H")), int(match.group("M")), int(match.group("S")),
        )
        return dt.strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None


def _to_srgb(img: Image.Image) -> Image.Image:
    icc = img.info.get("icc_profile")
    if icc:
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            dst = ImageCms.createProfile("sRGB")
            return ImageCms.profileToProfile(img, src, dst, outputMode="RGB")
        except Exception:
            pass
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def load_pil(path: Path, draft_side: int | None = None) -> Image.Image:
    img = Image.open(path)
    if draft_side and img.format == "JPEG":
        img.draft("RGB", (draft_side, draft_side))
    img = ImageOps.exif_transpose(img)
    return img


def load_image_rgb(path: Path, max_side: int | None = None) -> Image.Image:
    img = load_pil(path, draft_side=max_side)
    img = _to_srgb(img)
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.BILINEAR)
    return img


def load_face_bgr(
    path: Path,
    max_side: int | None = None,
    known_size: tuple[int | None, int | None] | None = None,
) -> tuple[np.ndarray, float]:
    """Decode an image directly to BGR with EXIF orientation, optionally capping max_side."""
    import cv2

    arr = None
    ext = path.suffix.lower()
    if ext not in {".gif", ".webp", ".heic", ".heif", ".avif"}:
        flag = cv2.IMREAD_COLOR
        if max_side and ext in {".jpg", ".jpeg", ".jpe", ".jfif"} and known_size:
            kw, kh = known_size
            if kw and kh:
                long_known = max(int(kw), int(kh))
                if long_known >= max_side * 4:
                    flag = cv2.IMREAD_REDUCED_COLOR_4
                elif long_known >= max(1600, int(max_side * 1.25)):
                    flag = cv2.IMREAD_REDUCED_COLOR_2
        arr = cv2.imread(str(path), flag)
        if arr is None and flag != cv2.IMREAD_COLOR:
            arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if arr is None:
        img_rgb = load_image_rgb(path, max_side=max_side)
        arr = cv2.cvtColor(np.asarray(img_rgb), cv2.COLOR_RGB2BGR)
        img_rgb.close()
        h, w = arr.shape[:2]
        if known_size and known_size[0] and known_size[1]:
            orig_long = max(int(known_size[0]), int(known_size[1]))
            return arr, float(max(w, h)) / float(orig_long) if orig_long else 1.0
        return arr, 1.0

    h, w = arr.shape[:2]
    orig_long = max(int(known_size[0]), int(known_size[1])) if (known_size and known_size[0] and known_size[1]) else max(w, h)
    if max_side and max(w, h) > max_side:
        s = float(max_side) / float(max(w, h))
        arr = cv2.resize(
            arr,
            (max(1, int(round(w * s))), max(1, int(round(h * s)))),
            interpolation=cv2.INTER_LINEAR,
        )
        h, w = arr.shape[:2]
    scale = float(max(w, h)) / float(orig_long) if orig_long > 0 else 1.0
    if scale > 1.0:
        scale = 1.0
    return arr, scale


def make_thumbnail(img: Image.Image, size: int, quality: int = 82) -> Image.Image:
    img = _to_srgb(img)
    img.thumbnail((size, size), Image.LANCZOS)
    return img


def save_jpeg(
    img: Image.Image,
    dest: Path,
    quality: int = 82,
    optimize: bool = False,
    progressive: bool = False,
) -> None:
    import os
    import threading

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    img.save(tmp, "JPEG", quality=quality, optimize=optimize, progressive=progressive)
    tmp.replace(dest)


def thumb_path(sha: str, size: int) -> Path:
    return THUMB_DIR / str(size) / sha[:2] / f"{sha}.jpg"


def thumb_by_id_path(photo_id: int, size: int) -> Path:
    return THUMB_DIR / str(size) / "by_id" / str(photo_id // 1000) / f"{photo_id}.jpg"


def generate_thumb_fast(path: Path, dest: Path, size: int = 128, quality: int = 72) -> Path:
    """Fast thumbnail path for Past mode without computing sha256, 512px, sharpness, or pHash."""
    img = load_pil(path, draft_side=size * 2)
    icc = img.info.get("icc_profile")
    rgb = _to_srgb(img) if icc else (img.convert("RGB") if img.mode != "RGB" else img)
    rgb.thumbnail((size, size), Image.BILINEAR)
    save_jpeg(rgb, dest, quality=quality)
    img.close()
    return dest


def preview_path(sha: str) -> Path:
    return PREVIEW_DIR / sha[:2] / f"{sha}.jpg"


def generate_cache_images(path: Path, sha: str, thumb_quality: int = 82, draft_side: int = 512) -> dict:
    img = load_pil(path, draft_side=draft_side * 2)
    icc = img.info.get("icc_profile")
    rgb = _to_srgb(img) if icc else (img.convert("RGB") if img.mode != "RGB" else img)
    out = {}
    for size, q, key in ((512, thumb_quality, "thumb_512"), (128, 70, "thumb_128")):
        dest = thumb_path(sha, size)
        if not dest.is_file():
            t = rgb.copy()
            t.thumbnail((size, size), Image.LANCZOS)
            save_jpeg(t, dest, q)
        out[key] = str(dest.relative_to(CACHE_DIR))
    gray_small = rgb.convert("L")
    gray_small.thumbnail((256, 256), Image.BILINEAR)
    arr = np.asarray(gray_small, dtype=np.uint8)
    out["sharpness"] = float(np.var(np.gradient(arr.astype(np.float32))[0]) + np.var(np.gradient(arr.astype(np.float32))[1]))
    out["brightness"] = float(np.mean(arr))
    out["phash"] = compute_phash(rgb)
    img.close()
    return out


def compute_phash(img: Image.Image) -> str:
    import cv2

    gray = img.convert("L").resize((32, 32), Image.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    dct = cv2.dct(arr)
    low = dct[:8, :8].flatten()
    median = float(np.median(low[1:]))
    value = 0
    for bit in low > median:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def ensure_preview(photo_path: Path, sha: str) -> Path:
    dest = preview_path(sha)
    if dest.exists():
        return dest
    img = load_pil(photo_path, draft_side=1600)
    img = make_thumbnail(img, 1600, quality=88)
    save_jpeg(img, dest, quality=88)
    img.close()
    return dest


def read_header(path: Path, size: int = 64) -> bytes:
    with open(path, "rb") as fh:
        return fh.read(size)


def summarize_image_meta(path: Path) -> dict:
    """Cheap metadata read: dimensions + EXIF without fully decoding pixels."""
    info: dict = {"width": None, "height": None, "taken_at": None, "camera": None}
    try:
        with Image.open(path) as img:
            width, height = img.size
            orientation = 1
            exif = None
            try:
                exif = img.getexif()
                orientation = int(exif.get(274, 1) or 1)
            except Exception:
                pass
            if orientation in (5, 6, 7, 8):
                width, height = height, width
            info["width"] = width
            info["height"] = height
            if exif is not None:
                info["taken_at"] = _exif_date(exif)
                make = str(exif.get(271) or "").strip()
                model = str(exif.get(272) or "").strip()
                camera = " ".join(x for x in (make, model) if x)
                info["camera"] = camera or None
    except Exception as exc:
        info["error"] = str(exc)[:300]
    if not info.get("taken_at"):
        info["taken_at"] = filename_date(path.name)
    if not info.get("taken_at"):
        try:
            info["taken_at"] = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")
        except Exception:
            info["taken_at"] = None
    return info


def classify_file(path: Path) -> tuple[str, str | None]:
    """Returns (kind, reason). kind is 'image' or 'ignored'."""
    ext = path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return "image", None
    try:
        header = read_header(path)
    except Exception:
        return "ignored", "unreadable"
    sniffed = sniff_image_kind(header)
    if sniffed:
        return "image", None
    category, reason = sniff_non_image_reason(path, header)
    return "ignored", reason
