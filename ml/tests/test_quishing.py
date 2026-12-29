from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image

from ml.quishing.qr_fixtures import generate_fixtures
from ml.quishing.qr_parser import MAX_IMAGE_BYTES, parse_payment_payload, parse_qr_image
from ml.quishing.url_model import FORBIDDEN_SOURCE_COLUMNS, grouped_splits, load_dataset, registrable_domain


def test_phiusiil_label_inversion_and_zero_html_feature_leakage(tmp_path: Path) -> None:
    path = tmp_path / "toy.csv"
    pd.DataFrame({
        "URL": ["https://good.example.org", "http://bad.example.net"],
        "label": [1, 0],
        "FILENAME": ["not-used", "not-used"],
        "URLSimilarityIndex": [99, 0],
        "Title": ["good title", "bad title"],
        "LineOfCode": [1, 900],
    }).to_csv(path, index=False)
    X, y_phishing, groups = load_dataset(path)
    assert y_phishing.tolist() == [0, 1]  # source 0=phishing -> target 1
    assert FORBIDDEN_SOURCE_COLUMNS.isdisjoint(X.columns)
    assert not {"Title", "LineOfCode", "DomainTitleMatchScore", "NoOfJS"} & set(X.columns)
    assert groups.tolist() == ["example.org", "example.net"]


def test_domain_grouped_splits_have_no_registrable_domain_overlap() -> None:
    urls = [f"https://a{i}.site{i}.co.uk/path" for i in range(30)]
    urls += [f"https://b{i}.else{i}.com/login" for i in range(30)]
    groups = [registrable_domain(url) for url in urls]
    # repeated subdomains at one registrable domain must remain one group
    groups[1] = groups[0]
    split = grouped_splits(pd.Series(groups, dtype=object).to_numpy(), seed=11)
    sets = {k: set(groups[i] for i in idx) for k, idx in split.items()}
    assert not sets["train"] & sets["calibration"]
    assert not sets["train"] & sets["test"]
    assert not sets["calibration"] & sets["test"]
    assert registrable_domain("https://a.b.example.co.uk/path") == "example.co.uk"


def test_qr_payment_mismatch_and_malformed_params_are_explicit() -> None:
    payload = "upi://pay?pa=shop%40upi&pn=Corner%20Shop&am=25&cu=INR&am=250"
    parsed = parse_payment_payload(payload, {"payee": "My Store", "amount": "25", "upi_id": "shop@upi"})
    assert parsed["qrStatus"] == "MISMATCH"
    assert parsed["payloadMismatch"] is True
    assert parsed["mismatchFlags"]["payee"] is True
    assert parsed["mismatchFlags"]["amount"] is True  # duplicate `am` resolves to last value
    assert "am" in parsed["urlDetails"]["duplicate_params"]

    malformed = parse_payment_payload("https://shop.example/pay?amount&payee=x")
    assert malformed["urlDetails"]["malformed_params"] == ["amount"]


def test_qr_image_rejects_oversized_and_invalid_file() -> None:
    too_large = parse_qr_image(b"x" * (MAX_IMAGE_BYTES + 1))
    bad_type = parse_qr_image(b"not an image")
    assert too_large["qrStatus"] == "INVALID_FILE"
    assert bad_type["qrStatus"] == "INVALID_FILE"

    image = Image.new("RGB", (5000, 5000), "white")
    data = BytesIO(); image.save(data, format="PNG")
    too_wide = parse_qr_image(data.getvalue())
    assert too_wide["qrStatus"] == "INVALID_FILE"


def test_offline_qr_fixtures_are_png_and_test_only() -> None:
    fixtures = generate_fixtures(["https://www.example.org/safe/path"])
    assert set(fixtures) == {"clean", "blur", "resize", "compression", "lookalike_domain", "mismatched_amount_payee"}
    for content in fixtures.values():
        assert content.startswith(b"\x89PNG\r\n\x1a\n") or content.startswith(b"\xff\xd8")
        with Image.open(BytesIO(content)) as image:
            assert image.width > 0 and image.height > 0

