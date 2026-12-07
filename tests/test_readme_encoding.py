from pathlib import Path


def test_readme_is_utf8_without_utf16_nuls_or_nonbreaking_spaces():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    raw = readme.read_bytes()

    decoded = raw.decode("utf-8")
    assert "\x00" not in decoded
    assert "\ufeff" not in decoded
    assert "\u00a0" not in decoded
    assert "\u202f" not in decoded
