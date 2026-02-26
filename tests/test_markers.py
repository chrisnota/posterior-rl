import pytest


@pytest.mark.unit
def test_unit_marker() -> None:
    assert 2 + 2 == 4


@pytest.mark.integration
def test_integration_marker() -> None:
    assert "posterior".upper() == "POSTERIOR"
