"""Read a local HDR+ burst without invoking an automatic display pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import struct

import cv2
import numpy as np
import tifffile

from .pipeline import Capture
from .sensor import offsets

_PAYLOAD = re.compile(r"payload_N(\d+)\.dng", re.I)
_MAP = re.compile(r"lens_shading_map_N(\d+)\.tiff?", re.I)
_RGB = [0, 1, 1, 2]


@dataclass
class _Header:
    file: str
    frame: int
    model: str
    shape: tuple
    active: tuple
    cfa: str
    black: list
    white: float
    exposure_s: float
    iso: float
    wb: list | None
    profile: list | None
    opcodes: list
    color_matrices: dict
    orientation: int
    bits_per_sample: int
    compression: int
    default_crop_xywh: tuple
    plane_colors: list
    tag_sources: dict


def _raw_ifd(tif):
    """A DNG can put a JPEG thumbnail in IFD0 and CFA samples in a SubIFD."""
    choices = []
    for root in tif.pages:
        for page in (root, *(root.pages or [])):
            if int(page.photometric) == 32803 and len(page.shape) == 2:
                choices.append(page)
    if not choices:
        raise ValueError("Missing two-dimensional Bayer CFA IFD")
    return max(choices, key=lambda p: p.shape[0] * p.shape[1])


def _numeric(value, rational=False):
    if isinstance(value, bytes):
        value = list(value)
    x = np.asarray(value, dtype=np.float64).reshape(-1)
    if rational:
        if x.size % 2 or np.any(x[1::2] == 0):
            raise ValueError("Malformed DNG rational number")
        x = x[::2] / x[1::2]
    if not np.isfinite(x).all():
        raise ValueError("Non-finite DNG metadata")
    return x


def _header(path, frame):
    with tifffile.TiffFile(path) as tif:
        page = _raw_ifd(tif)
        root = tif.pages[0]
        raw, main = page.tags, root.tags
        exif = main[34665].value if 34665 in main else {}

        def tag(code):
            return raw.get(code) if code in raw else main.get(code)

        def read(code, default=None):
            t = tag(code)
            if t is not None:
                return _numeric(t.value, int(t.dtype) in (5, 10))
            if default is None:
                raise ValueError(f"Missing DNG tag {code} ({tifffile.TIFF.TAGS.get(code)})")
            return _numeric(default)

        sources = {}
        for code, label in ((50829, "ActiveArea"), (50714, "BlackLevel"),
                            (50717, "WhiteLevel"), (50710, "CFAPlaneColor"),
                            (50719, "DefaultCropOrigin"), (50720, "DefaultCropSize"),
                            (274, "Orientation")):
            sources[label] = "DNG" if tag(code) is not None else "DNG default"

        def field(code, *names):
            if tag(code) is not None:
                values = read(code)
                sources[names[0]] = "IFD"
            else:
                name = next((k for k in names if k in exif), None)
                if name is None:
                    raise ValueError(f"Missing EXIF {names[0]}")
                item = exif[name]
                sources[names[0]] = f"EXIF/{name}"
                values = _numeric(item, code == 33434 and np.size(item) == 2)
            if len(values) != 1 or values[0] <= 0:
                raise ValueError(f"Invalid EXIF {names[0]}")
            return float(values[0])

        if tag(50706) is None:
            raise ValueError("Missing DNGVersion")
        if any(tag(c) is not None for c in (50712, 50715, 50716)):
            raise ValueError("Unsupported linearisation or spatial black level variation")
        if tuple(read(33421)) != (2, 2) or tuple(read(50711, 1)) != (1,):
            raise ValueError("Only rectangular 2x2 Bayer arrays are supported")
        colors = read(50710, [0, 1, 2]).astype(int).tolist()
        if sorted(colors) != [0, 1, 2]:
            raise ValueError("Expected three RGB colour planes")
        pattern = read(33422).astype(int)
        if len(pattern) != 4 or np.any((pattern < 0) | (pattern >= 3)):
            raise ValueError("Invalid CFAPattern")
        # CFAPattern already stores colour codes. CFAPlaneColor orders the
        # model parameters (neutral, profile) and must not permute the mosaic.
        cfa = "".join("RGB"[i] for i in pattern)
        phases = offsets(cfa)
        shape = tuple(int(x) for x in page.shape)
        h, w = shape
        active = tuple(map(int, read(50829, (0, 0, h, w))))
        top, left, bottom, right = active
        if not (0 <= top < bottom <= h and 0 <= left < right <= w):
            raise ValueError("Invalid ActiveArea")
        # DNG DefaultCrop is a preferred framing relative to ActiveArea.
        # Preserve it for audit, without silently changing sensor coordinates.
        crop_origin = read(50719, (0, 0))
        crop_size = read(50720, (right-left, bottom-top))
        if crop_origin.size != 2 or crop_size.size != 2 or np.any(crop_size <= 0):
            raise ValueError("Invalid DefaultCropOrigin or DefaultCropSize")
        default_crop = tuple(map(float, (*crop_origin, *crop_size)))
        orientation = int(read(274, 1)[0])
        if orientation not in range(1, 9):
            raise ValueError("Invalid TIFF orientation")
        if h * w > 50_000_000:
            raise ValueError("Input exceeds the 50 MP decode guard")
        black = read(50714, 0)
        if black.size == 4 and tuple(read(50713, [2, 2])) == (2, 2):
            black = np.array([black[2 * y + x] for y, x in phases])
        elif black.size == 1:
            black = np.repeat(black, 4)
        else:
            raise ValueError("Unsupported BlackLevelRepeatDim")
        white = read(50717, 2 ** int(page.bitspersample) - 1)
        if white.size != 1 or np.any(white[0] <= black) or white[0] > 65535:
            raise ValueError("Invalid WhiteLevel for single-sample RAW")
        plane_order = [colors.index(i) for i in (0, 1, 2)]
        wb = None
        if tag(50728) is not None:
            neutral = read(50728)
            if neutral.size != 3 or np.any(neutral <= 0):
                raise ValueError("Invalid AsShotNeutral")
            wb = (1. / neutral[plane_order]).tolist()
        profile = None
        if tag(51041) is not None:
            data = read(51041)
            if data.size == 2:
                profile = np.tile(data, (4, 1)).tolist()
            elif data.size == 6:
                profile = data.reshape(3, 2)[plane_order][_RGB].tolist()
            if profile is not None and np.min(profile) < 0:
                profile = None
        matrices = {}
        for code in (50721, 50722):
            if tag(code) is not None:
                matrices[tifffile.TIFF.TAGS.get(code)] = read(code).tolist()
        camera = tag(50708) or tag(272)
        model = str(camera.value) if camera is not None else ""
        return _Header(
            path.name, frame, model, shape, active, cfa, black.tolist(), float(white[0]),
            field(33434, "ExposureTime"),
            field(34855, "ISOSpeedRatings", "PhotographicSensitivity", "ISOSpeed"),
            wb, profile, [i for i in (51008, 51009, 51022) if tag(i) is not None],
            matrices, orientation, int(page.bitspersample), int(page.compression),
            default_crop, colors, sources,
        )


def _difference(h, base):
    reasons = []
    for field in ("model", "shape", "active", "cfa", "orientation", "default_crop_xywh"):
        if getattr(h, field) != getattr(base, field):
            reasons.append(field)
    if abs(h.iso / base.iso - 1) > .02:
        reasons.append("ISO")
    if abs(h.exposure_s / base.exposure_s - 1) > .02:
        reasons.append("long exposure" if h.exposure_s > base.exposure_s else "short exposure")
    return ", ".join(reasons)


def _crop(active, roi):
    t, l, b, r = active
    full_w, full_h = r - l, b - t
    if roi is None:
        w, h = min(768, full_w // 2 * 2), min(512, full_h // 2 * 2)
        roi = ((full_w - w) // 2, (full_h - h) // 2, w, h)
    if len(roi) != 4 or any(not isinstance(k, (int, np.integer)) for k in roi):
        raise ValueError("ROI requires integer (x, y, width, height)")
    x, y, w, h = map(int, roi)
    if min(x, y) < 0 or min(w, h) < 2 or w % 2 or h % 2 or x+w > full_w or y+h > full_h:
        raise ValueError("ROI must be inside ActiveArea with positive, even width and height")
    return (x, y, w, h)


def _decode(path, info, roi):
    x, y, w, h = roi
    top, left = info.active[:2]
    crop = np.s_[top + y:top + y + h, left + x:left + x + w]
    with tifffile.TiffFile(path) as tif:
        page = _raw_ifd(tif)
        try:
            # TIFF strips contain the original DN. No DNG opcodes, gain,
            # auto-exposure, colour matrix or white balance are run here.
            data = page.asarray(maxworkers=1)
        except (ValueError, NotImplementedError, KeyError):
            data = None  # Some packed/lossless codecs need LibRaw.
        if data is not None:
            if data.dtype.kind != "u" or data.itemsize > 2:
                raise ValueError(f"{info.file}: expected unsigned integer RAW")
            return data[crop].astype(np.uint16, copy=True), "tifffile"
    import rawpy
    with rawpy.imread(str(path)) as raw:
        if raw.raw_image.shape != info.shape:
            raise ValueError(f"{info.file}: LibRaw dimensions disagree with the raw IFD")
        decoded_cfa = "".join(chr(raw.color_desc[raw.raw_color(top + dy, left + dx)])
                              for dy in range(2) for dx in range(2))
        if decoded_cfa != info.cfa:
            raise ValueError(f"{info.file}: LibRaw CFA disagrees with the active-area tags")
        return raw.raw_image[crop].copy(), "rawpy"


def _embedded_gain_delta(dng_path, info, table):
    """Compare the four common Android OpcodeList2 GainMap payloads only.

    The comparison checks sampled values and colour phase, not the spatial
    interpolation convention. No opcode is executed on image pixels.
    """
    if 51009 not in info.opcodes:
        return None
    with tifffile.TiffFile(dng_path) as tif:
        tag = _raw_ifd(tif).tags.get(51009) or tif.pages[0].tags.get(51009)
        if tag is None or tag.count > 16_000_000:
            return None
        raw = tag.value
    if not isinstance(raw, bytes) or len(raw) < 4:
        return None
    count = int.from_bytes(raw[:4], "big")
    if count != 4:
        return None
    start = 4
    # OpcodeList uses a big-endian stream, even in a little-endian TIFF.
    phases = offsets(info.cfa)
    matched = {}
    rows, cols = table.shape[:2]
    for _ in range(count):
        if start + 16 > len(raw):
            return None
        opcode, _, _, length = struct.unpack_from(">4I", raw, start)
        start += 16
        if opcode != 9 or length != 76 + rows*cols*4 or start + length > len(raw):
            return None
        header = struct.unpack_from(">10I4dI", raw, start)
        top, left = header[0:2]
        if (header[4:10] != (0, 1, 2, 2, rows, cols)
                or header[-1] != 1 or (top, left) not in phases):
            return None
        channel = phases.index((top, left))
        values = np.frombuffer(raw, dtype=">f4", count=rows*cols,
                               offset=start+76).reshape(rows, cols)
        if not np.isfinite(values).all():
            raise ValueError(f"{info.file}: invalid embedded gain samples")
        matched[channel] = float(np.max(np.abs(values-table[..., channel])))
        start += length
    if start != len(raw) or len(matched) != 4:
        return None
    return [matched[k] for k in range(4)]


def _gains(path, info, roi, *, audit=None):
    """Use each colour's full-resolution location, even for an odd ROI origin."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if len(page.shape) != 3 or np.prod(page.shape) > 4_000_000:
            raise ValueError(f"{path.name}: expected a low-resolution four-channel gain map")
        table = page.asarray(maxworkers=1)
        if page.planarconfig == 2:
            table = np.moveaxis(table, 0, -1)
    if (table.shape[-1] != 4 or table.dtype.kind != "f"
            or not np.isfinite(table).all() or np.min(table) <= 0):
        raise ValueError(f"{path.name}: expected positive float R,Gr,Gb,B gains")
    delta = _embedded_gain_delta(path.parent / info.file, info, table)
    if delta is not None and max(delta) > 1e-5:
        raise ValueError(f"{info.file}: sidecar and embedded gains disagree by channel {delta}")
    if audit is not None:
        audit.append(dict(file=info.file, shape=list(table.shape),
                          min_by_channel=table.min(axis=(0, 1)).tolist(),
                          max_by_channel=table.max(axis=(0, 1)).tolist(),
                          embedded_max_abs_by_channel=delta))
    x, y, w, h = roi
    t, l, b, r = info.active
    height, width = table.shape[:2]
    gains = np.empty((h // 2, w // 2, 4), np.float32)
    yy, xx = np.indices(gains.shape[:2], dtype=np.float32)
    for k, (row, col) in enumerate(offsets(info.cfa, (y, x))):
        map_x = (2 * xx + x + col) * (width - 1) / (r - l - 1)
        map_y = (2 * yy + y + row) * (height - 1) / (b - t - 1)
        gains[..., k] = cv2.remap(table[..., k].astype(np.float32), map_x, map_y,
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return gains


def _indexed_files(folder, regex):
    indexed = {}
    for p in folder.iterdir():
        m = regex.fullmatch(p.name)
        if m and p.is_file():
            number = int(m.group(1))
            if number in indexed:
                raise ValueError(f"Duplicate frame number in {p.name} and {indexed[number].name}")
            indexed[number] = p
    return dict(sorted(indexed.items()))


def _select(root):
    """A single eligibility rule shared by the read-only audit and decoder."""
    files = _indexed_files(root, _PAYLOAD)
    if not files:
        raise FileNotFoundError(f"No payload_N*.dng under {root}")
    excluded, headers = [], []
    for index, path in files.items():
        try:
            headers.append(_header(path, index))
        except (ValueError, TypeError, KeyError, OSError, IndexError) as exc:
            excluded.append(dict(file=path.name, reason=str(exc)))
    if not headers:
        return [], excluded
    # Largest same-capture cluster. Chronological order breaks ties, so an
    # unrelated long exposure at the end cannot become a reference by accident.
    base = max(headers, key=lambda h: sum(not _difference(o, h) for o in headers))
    selected = []
    for h in headers:
        reason = _difference(h, base)
        if reason:
            excluded.append(dict(file=h.file, reason=reason, exposure_s=h.exposure_s,
                                 iso=h.iso, frame=h.frame))
        else:
            selected.append(h)
    return selected, excluded


def audit_burst(folder):
    """Inspect frame eligibility, sensor metadata and sidecar presence without reading pixels.

    The selected files are capture-compatible. Noise and gain availability are
    checked separately so callers can exclude uncalibrated scenes before fitting.
    This does not validate sidecar contents or guarantee successful decoding.
    """
    root = Path(folder)
    selected, excluded = _select(root)
    maps = _indexed_files(root, _MAP)
    ref = (len(selected) - 1) // 2 if selected else None
    return dict(files=[h.file for h in selected], frames=[asdict(h) for h in selected],
                excluded=excluded, ref=ref,
                reference_file=selected[ref].file if selected else None,
                missing_noise=[h.file for h in selected if h.profile is None],
                missing_gain=[h.file for h in selected if h.frame not in maps],
                missing_wb=[h.file for h in selected if h.wb is None],
                has_matrix=(root / "rgb2rgb.txt").is_file())


def load_burst(folder, roi=None, noise=None, shading="auto") -> Capture:
    """Load local payload_N*.dng. ROI is (x,y,w,h) relative to ActiveArea.

    Missing NoiseProfile requires a user-supplied (a,b) in normalised units.
    Sidecar maps must be present for every frame, or disabled for the burst.
    """
    if shading not in ("auto", "off", "required"):
        raise ValueError("shading must be auto, off or required")
    root = Path(folder)
    selected, excluded = _select(root)
    if not selected:
        raise ValueError(f"No usable RAW frames: {excluded}")
    warnings = []
    ref = (len(selected) - 1) // 2
    reference = selected[ref]
    x, y, width, height = crop = _crop(reference.active, roi)
    if len(selected) * width * height > 12_000_000:
        raise ValueError("ROI would exceed the burst memory guard. Use a smaller window.")
    if len(selected) == 1:
        warnings.append("Only one eligible frame. The result cannot demonstrate multi-frame denoising.")
    if not reference.model:
        warnings.append("No camera model tag. Camera identity could not be verified.")
    if noise is None:
        missing = [h.file for h in selected if h.profile is None]
        if missing:
            raise ValueError(f"Missing or unsupported NoiseProfile in {missing}. Supply noise=(a,b).")
        profiles = np.array([h.profile for h in selected], np.float32)
    else:
        values = np.asarray(noise, np.float32)
        if values.shape != (2,) or not np.isfinite(values).all() or np.min(values) < 0:
            raise ValueError("noise must be a finite nonnegative pair (a,b)")
        profiles = np.tile(values, (len(selected), 4, 1))
        warnings.append("Using manually supplied noise coefficients for the entire burst.")

    wb = reference.wb
    if wb is None:
        wb = [1., 1., 1.]
        warnings.append("AsShotNeutral missing. Unity white balance is for inspection only.")
    sidecar = root / "rgb2rgb.txt"
    ccm = None
    if sidecar.is_file():
        entries = sidecar.read_text(encoding="utf-8-sig").replace(",", " ").split()
        ccm = np.array(entries, np.float32).reshape(3, 3)
        if not np.isfinite(ccm).all() or np.linalg.matrix_rank(ccm) != 3:
            raise ValueError("Invalid rgb2rgb.txt")
    else:
        warnings.append("rgb2rgb.txt missing. Preview remains in white-balanced camera RGB.")
    maps = _indexed_files(root, _MAP) if shading != "off" else {}
    use_maps = shading != "off" and all(h.frame in maps for h in selected)
    if not use_maps and shading == "required":
        raise ValueError("Lens-shading maps are required for every eligible frame")
    if not use_maps:
        warnings.append("Shading disabled by request." if shading == "off" else
                        "Incomplete shading maps. No gain maps applied to any frame.")
    if any(h.opcodes for h in selected):
        warnings.append("DNG opcode lists recorded but not explicitly executed. Only selected sidecar gains apply.")
    data, decoders = [], []
    for h in selected:
        pixels, decoder = _decode(root / h.file, h, crop)
        data.append(pixels)
        decoders.append(decoder)
    if "rawpy" in decoders and any(h.opcodes for h in selected) and use_maps:
        # Avoid assuming a LibRaw build ignored all embedded gain instructions.
        if shading == "required":
            raise ValueError("Cannot verify embedded gain processing in LibRaw. Refusing double shading.")
        use_maps = False
        warnings.append("LibRaw and embedded opcodes detected. External shading skipped to avoid double correction.")
    checks = []
    gains = np.stack([_gains(maps[h.frame], h, crop, audit=checks)
                      for h in selected]) if use_maps else None
    metadata = dict(
        source="dng", files=[h.file for h in selected], excluded=excluded, roi=list(crop),
        reference_file=reference.file, frames=[asdict(h) for h in selected], warnings=warnings,
        noise_source="manual" if noise is not None else "NoiseProfile",
        noise_override=None if noise is None else values.tolist(),
        gain_files=[maps[h.frame].name for h in selected] if use_maps else [],
        white_balance=wb, matrix_source="rgb2rgb.txt" if ccm is not None else None,
        ccm=ccm.tolist() if ccm is not None else None, decoders=decoders,
        gain_checks=checks, frame_numbers=[h.frame for h in selected],
        orientation=reference.orientation, ref=ref,
    )
    return Capture(dn=np.stack(data), ref=ref, cfa=reference.cfa, origin=(y, x),
                   black=np.array([h.black for h in selected], np.float32),
                   white=np.repeat(np.array([h.white for h in selected], np.float32)[:, None], 4, axis=1),
                   a=profiles[..., 0], b=profiles[..., 1], wb=tuple(wb), ccm=ccm, gains=gains,
                   metadata=metadata)
