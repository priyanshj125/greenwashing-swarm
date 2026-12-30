from app.pii import mask_pii


def test_masks_global_and_india_pii():
    raw = (
        "Contact Person: Rajesh Verma | Email: rajesh@example.com | Phone: +91 98765-43210 | "
        "PAN: ABCDE1234F | Aadhaar: 2345 6789 0123 | SSN: 123-45-6789 | API: sk-abcdefghijklmnop1234"
    )
    res = mask_pii(raw, enabled=True)
    assert res.report.masking_applied is True
    assert res.report.total_redactions >= 6
    assert "rajesh@example.com" not in res.masked_text
    assert "ABCDE1234F" not in res.masked_text
    assert "123-45-6789" not in res.masked_text
    assert "sk-abcdefghijklmnop1234" not in res.masked_text
    assert "Rajesh Verma" not in res.masked_text
    assert "EMAIL" in res.report.entity_counts
    assert "PAN" in res.report.entity_counts
    assert "SSN" in res.report.entity_counts
    assert "API_KEY" in res.report.entity_counts


def test_pii_masking_preserves_dates_and_plain_numbers():
    raw = "FY2025-26 report dated 2026-09-20 shows 19% renewable energy."
    res = mask_pii(raw, enabled=True)
    assert res.report.total_redactions == 0
    assert "2026-09-20" in res.masked_text
    assert "19%" in res.masked_text


def test_pii_masking_disabled_leaves_text():
    raw = "Email: user@example.com"
    res = mask_pii(raw, enabled=False)
    assert res.report.masking_applied is False
    assert res.masked_text == raw
