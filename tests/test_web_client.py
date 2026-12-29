from pathlib import Path


def test_browser_client_sanitizes_non_displayable_control_characters() -> None:
    html = (Path(__file__).parents[1] / "simba_core" / "web" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "function cleanDisplayText(value)" in html
    assert r"\\u0000-\\u0008" in html
    assert 'output.textContent+=cleanDisplayText(' in html


def test_browser_client_identifies_random_tiny_fixture() -> None:
    html = (Path(__file__).parents[1] / "simba_core" / "web" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "test model (untrained)" in html
