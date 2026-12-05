"""Metadata inspection (EXIF / XMP / PNG text chunks).

Important framing: metadata is *not* forensic proof. EXIF and XMP fields are
trivially editable, and every major social platform strips them. A missing
camera block is normal for screenshots and for most generative tools; a
"Midjourney" string is a hint, not a verdict.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from PIL import ExifTags, Image

# Guard against decompression bombs (huge dimensions encoded in a tiny file).
Image.MAX_IMAGE_PIXELS = 60_000_000

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}

# Lowercase substrings that often appear in generator/editor metadata.
GENERATOR_KEYWORDS: tuple[str, ...] = (
    "midjourney",
    "stable diffusion",
    "stable-diffusion",
    "sdxl",
    "comfyui",
    "automatic1111",
    "invokeai",
    "novelai",
    "dall-e",
    "dalle",
    "adobe firefly",
    "firefly",
    "flux.1",
    "imagen",
    "generative fill",
    "generative expand",
)

INTERESTING_EXIF_TAGS: set[str] = {
    "Make",
    "Model",
    "LensModel",
    "Software",
    "ProcessingSoftware",
    "DateTime",
    "DateTimeOriginal",
    "DateTimeDigitized",
    "Artist",
    "Copyright",
    "ImageDescription",
    "HostComputer",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "FocalLength",
    "Flash",
    "Orientation",
}

_TEXT_FIELDS: tuple[str, ...] = (
    "Software",
    "Artist",
    "ImageDescription",
    "Description",
    "Comment",
    "Title",
    "Author",
    "parameters",  # AUTOMATIC1111 / ComfyUI PNG workflow
    "prompt",
    "workflow",
    "generator",
    "xmp",
)


class InvalidImageError(ValueError):
    """Uploaded bytes are not a decodable, supported image."""


@dataclass(frozen=True)
class MetadataHint:
    field: str
    keyword: str
    value: str


@dataclass(frozen=True)
class ImageMetadata:
    format: str
    width: int
    height: int
    mode: str
    size_bytes: int
    sha256: str
    has_exif: bool
    gps_present: bool
    has_icc_profile: bool
    exif: dict[str, str] = field(default_factory=dict)
    hints: tuple[MetadataHint, ...] = ()
    observations: tuple[str, ...] = ()


def inspect_image(path: str | Path) -> ImageMetadata:
    """Validate the image and extract a conservative metadata summary."""
    image_path = Path(path)
    try:
        with Image.open(image_path) as image:
            image_format = (image.format or "").upper()
            if image_format not in ALLOWED_FORMATS:
                raise InvalidImageError(
                    f"Unsupported image format {image_format or 'unknown'}. "
                    f"Allowed: {', '.join(sorted(ALLOWED_FORMATS))}."
                )
            image.load()  # force a full decode so truncated files fail here

            width, height = image.size
            mode = image.mode
            exif_values, gps_present, has_exif = _read_exif(image)
            text_fields = _collect_text_fields(image, exif_values)
            hints = _scan_for_generator_hints(text_fields)
            has_icc = bool(image.info.get("icc_profile"))
            quantization = getattr(image, "quantization", None)
    except InvalidImageError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        # Keep the client message generic: Pillow's text embeds the temp file path.
        raise InvalidImageError(
            "Could not decode the uploaded file as an image. "
            f"Allowed formats: {', '.join(sorted(ALLOWED_FORMATS))}."
        ) from exc

    observations = _build_observations(
        image_format, width, height, has_exif, has_icc, quantization, hints, exif_values
    )
    return ImageMetadata(
        format=image_format,
        width=width,
        height=height,
        mode=mode,
        size_bytes=image_path.stat().st_size,
        sha256=sha256_file(image_path),
        has_exif=has_exif,
        gps_present=gps_present,
        has_icc_profile=has_icc,
        exif=exif_values,
        hints=hints,
        observations=observations,
    )


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _read_exif(image: Image.Image) -> tuple[dict[str, str], bool, bool]:
    values: dict[str, str] = {}
    gps_present = False
    has_exif = False

    try:
        exif = image.getexif()
        if exif:
            has_exif = True
            for tag_id, raw_value in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name == "GPSInfo":
                    gps_present = True
                    continue
                if tag_name in INTERESTING_EXIF_TAGS:
                    values[tag_name] = _to_text(raw_value)

            try:
                exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
            except Exception:  # malformed IFD: keep the top-level tags
                exif_ifd = {}
            for tag_id, raw_value in exif_ifd.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name in INTERESTING_EXIF_TAGS and tag_name not in values:
                    values[tag_name] = _to_text(raw_value)

            try:
                gps_present = gps_present or bool(exif.get_ifd(ExifTags.IFD.GPSInfo))
            except Exception:
                pass
    except Exception:  # EXIF parsing must never fail an upload
        pass

    return values, gps_present, has_exif


def _collect_text_fields(image: Image.Image, exif_values: dict[str, str]) -> dict[str, str]:
    fields: dict[str, str] = {}

    # PNG text chunks (ComfyUI/A1111 write "parameters"/"workflow" here).
    png_text = getattr(image, "text", None)
    if isinstance(png_text, dict):
        for key, value in png_text.items():
            fields[str(key)] = _to_text(value)

    for key in _TEXT_FIELDS:
        value = image.info.get(key)
        if value is not None:
            fields.setdefault(key, _to_text(value))

    xmp = image.info.get("xmp")
    if isinstance(xmp, (bytes, str)):
        fields.setdefault("xmp", _to_text(xmp))

    if "Software" in exif_values:
        fields.setdefault("EXIF.Software", exif_values["Software"])
    return fields


def _scan_for_generator_hints(fields: dict[str, str]) -> tuple[MetadataHint, ...]:
    hints: dict[tuple[str, str], MetadataHint] = {}
    for field_name, value in fields.items():
        haystack = value.lower()
        for keyword in GENERATOR_KEYWORDS:
            if keyword in haystack and (field_name, keyword) not in hints:
                hints[(field_name, keyword)] = MetadataHint(
                    field=field_name,
                    keyword=keyword,
                    value=value[:200],
                )
    return tuple(hints.values())


def _build_observations(
    image_format: str,
    width: int,
    height: int,
    has_exif: bool,
    has_icc: bool,
    quantization: object,
    hints: tuple[MetadataHint, ...],
    exif_values: dict[str, str],
) -> tuple[str, ...]:
    observations: list[str] = [
        f"Decoded as {image_format} at {width}x{height}px.",
    ]

    if has_exif:
        camera = " ".join(
            part for part in (exif_values.get("Make"), exif_values.get("Model")) if part
        )
        observations.append(
            f"EXIF metadata present{f' (camera: {camera})' if camera else ''}."
        )
    else:
        observations.append(
            "No EXIF metadata. Common for screenshots, messaging apps and many "
            "generative tools; absence alone is not suspicious."
        )

    if "Software" in exif_values:
        observations.append(f"EXIF Software field reports: {exif_values['Software']}.")

    if hints:
        observations.append(
            "Generator/editor keywords found in metadata (weak signal, editable): "
            + ", ".join(sorted({hint.keyword for hint in hints}))
            + "."
        )

    if quantization:
        observations.append(
            "JPEG quantization tables are present; re-encoding can alter them, so this "
            "does not indicate manipulation."
        )
    if has_icc:
        observations.append("Embedded ICC color profile present.")

    return tuple(observations)


def _to_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[:400]
    if isinstance(value, (tuple, list)):
        return ", ".join(_to_text(item) for item in value)[:400]
    text = str(value).strip()
    return text[:400]
