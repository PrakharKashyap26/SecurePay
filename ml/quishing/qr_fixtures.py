"""Generate ephemeral synthetic QR PNG fixtures from held-out URL strings.

Fixtures are test inputs only. They are not a real-photo or field benchmark.
The small encoder uses QR versions 1-5, error correction level L, byte mode.
"""
from __future__ import annotations

from io import BytesIO
from typing import Iterable
from urllib.parse import urlsplit, quote

from PIL import Image, ImageFilter
import pandas as pd

DATA_WORDS = {1: 19, 2: 34, 3: 55, 4: 80, 5: 108}
ECC_WORDS = {1: 7, 2: 10, 3: 15, 4: 20, 5: 26}


def _gf_mul(x: int, y: int) -> int:
    z = 0
    for _ in range(8):
        if y & 1:
            z ^= x
        y >>= 1
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    return z


def _rs_remainder(data: list[int], degree: int) -> list[int]:
    generator = [1]
    root = 1
    for _ in range(degree):
        nxt = [0] * (len(generator) + 1)
        for i, coef in enumerate(generator):
            nxt[i] ^= coef
            nxt[i + 1] ^= _gf_mul(coef, root)
        generator = nxt
        root = _gf_mul(root, 2)
    result = [0] * degree
    for value in data:
        factor = value ^ result.pop(0)
        result.append(0)
        for i, coef in enumerate(generator[1:]):
            result[i] ^= _gf_mul(coef, factor)
    return result


def _bits(value: int, width: int) -> list[int]:
    return [(value >> i) & 1 for i in range(width - 1, -1, -1)]


def _qr_matrix(payload: str) -> list[list[bool]]:
    raw = payload.encode("utf-8")
    version = next((v for v, n in DATA_WORDS.items() if 12 + len(raw) * 8 <= n * 8), None)
    if version is None:
        raise ValueError("Fixture payload is too long for the local QR encoder (max 106 UTF-8 bytes)")
    capacity = DATA_WORDS[version]
    stream = _bits(0b0100, 4) + _bits(len(raw), 8)
    for byte in raw:
        stream.extend(_bits(byte, 8))
    stream.extend([0] * min(4, capacity * 8 - len(stream)))
    while len(stream) % 8:
        stream.append(0)
    data = [sum(stream[i + j] << (7 - j) for j in range(8)) for i in range(0, len(stream), 8)]
    pad = (0xEC, 0x11)
    while len(data) < capacity:
        data.append(pad[(len(data) - ((len(stream) + 7) // 8)) % 2])
    codewords = data + _rs_remainder(data, ECC_WORDS[version])
    size = 17 + 4 * version
    matrix: list[list[bool | None]] = [[None] * size for _ in range(size)]

    def set_cell(x: int, y: int, value: bool) -> None:
        if 0 <= x < size and 0 <= y < size:
            matrix[y][x] = value

    def finder(cx: int, cy: int) -> None:
        for dy in range(-1, 8):
            for dx in range(-1, 8):
                x, y = cx + dx, cy + dy
                if 0 <= x < size and 0 <= y < size:
                    on = 0 <= dx <= 6 and 0 <= dy <= 6 and (dx in (0, 6) or dy in (0, 6) or (2 <= dx <= 4 and 2 <= dy <= 4))
                    set_cell(x, y, on)

    finder(0, 0); finder(size - 7, 0); finder(0, size - 7)
    for i in range(size):
        if matrix[6][i] is None: set_cell(i, 6, i % 2 == 0)
        if matrix[i][6] is None: set_cell(6, i, i % 2 == 0)
    if version >= 2:
        center = size - 7
        for cx, cy in ((center, center), (center, 6), (6, center)):
            if matrix[cy][cx] is not None:
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    set_cell(cx + dx, cy + dy, max(abs(dx), abs(dy)) != 1)

    # Reserve format-information modules before placing data.
    fmt_a = [(8, i) for i in range(6)] + [(8, 7), (8, 8), (7, 8)] + [(14 - i, 8) for i in range(9, 15)]
    fmt_b = [(size - 1 - i, 8) for i in range(8)] + [(8, size - 15 + i) for i in range(8, 15)]
    for x, y in fmt_a + fmt_b: set_cell(x, y, False)
    set_cell(8, size - 8, True)

    data_bits = [bit for word in codewords for bit in _bits(word, 8)]
    idx, right, upward = 0, size - 1, True
    while right > 0:
        if right == 6: right -= 1
        for step in range(size):
            y = size - 1 - step if upward else step
            for x in (right, right - 1):
                if matrix[y][x] is None:
                    bit = data_bits[idx] if idx < len(data_bits) else 0
                    idx += 1
                    matrix[y][x] = bool(bit ^ int((x + y) % 2 == 0))  # mask 0
        right -= 2
        upward = not upward

    # Error correction level L (01), mask 0; BCH format code with fixed mask.
    data_fmt = (0b01 << 3) | 0
    rem = data_fmt
    for _ in range(10): rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    format_bits = ((data_fmt << 10) | rem) ^ 0x5412
    fb = _bits(format_bits, 15)
    for i, (x, y) in enumerate(fmt_a): set_cell(x, y, bool(fb[i]))
    for i, (x, y) in enumerate(fmt_b): set_cell(x, y, bool(fb[i]))
    return [[bool(cell) for cell in row] for row in matrix]


def _png(payload: str, scale: int = 5, blur: float = 0.0, resize: int | None = None, jpeg: bool = False) -> bytes:
    matrix = _qr_matrix(payload)
    border = 4
    size = (len(matrix) + border * 2) * scale
    image = Image.new("L", (size, size), 255)
    pixels = image.load()
    for y, row in enumerate(matrix):
        for x, dark in enumerate(row):
            if dark:
                for py in range((y + border) * scale, (y + border + 1) * scale):
                    for px in range((x + border) * scale, (x + border + 1) * scale): pixels[px, py] = 0
    if resize:
        image = image.resize((resize, resize), Image.Resampling.BILINEAR)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    output = BytesIO()
    if jpeg:
        compressed = BytesIO()
        image.save(compressed, format="JPEG", quality=45)
        compressed.seek(0)
        image = Image.open(compressed).convert("L")
    image.save(output, format="PNG", optimize=True, compress_level=9)
    return output.getvalue()


def generate_fixtures(heldout_urls: Iterable[str]) -> dict[str, bytes]:
    """Return ephemeral clean/perturbed/lookalike/mismatch QR image bytes."""
    candidates = []
    for url in heldout_urls:
        parts = urlsplit(str(url) if "://" in str(url) else "https://" + str(url))
        host = parts.hostname or ""
        if host:
            candidate = "https://" + host
            if len(candidate.encode("utf-8")) <= 90:
                candidates.append(candidate)
    if not candidates:
        raise ValueError("Need at least one short held-out URL with a parseable hostname")
    clean_url = candidates[0]
    host = urlsplit(clean_url).hostname or "example.invalid"
    labels = host.split(".")
    lookalike_host = "secure-" + labels[0] + ("." + ".".join(labels[1:]) if len(labels) > 1 else ".invalid")
    lookalike = "http://" + lookalike_host
    upi_payload = "upi://pay?pa=secure%40upi&pn=Test%20Merchant&am=25&cu=INR"
    return {
        "clean": _png(clean_url), "blur": _png(clean_url, blur=1.0),
        "resize": _png(clean_url, scale=4, resize=116), "compression": _png(clean_url, jpeg=True),
        "lookalike_domain": _png(lookalike), "mismatched_amount_payee": _png(upi_payload),
    }


def fixture_source(heldout_urls: Iterable[str]) -> str:
    for url in heldout_urls:
        parts = urlsplit(str(url) if "://" in str(url) else "https://" + str(url))
        if parts.hostname:
            return "https://" + parts.hostname
    raise ValueError("No usable URL found")


def generate_heldout_fixtures(dataset_path, output_dir, seed: int = 42) -> dict[str, str]:
    """Select URL text from the fixed grouped test domains and write test-only PNGs."""
    from pathlib import Path
    from ml.quishing.url_model import grouped_splits, registrable_domain

    source = pd.read_csv(dataset_path, usecols=["URL", "label"]).dropna(subset=["URL", "label"])
    urls = source["URL"].astype(str).reset_index(drop=True)
    groups = urls.map(registrable_domain).to_numpy(dtype=object)
    test_indices = grouped_splits(groups, seed)["test"]
    content = generate_fixtures(urls.iloc[test_indices].tolist())
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, data in content.items():
        path = target / f"{name}.png"
        path.write_bytes(data)
        paths[name] = str(path)
    return paths
