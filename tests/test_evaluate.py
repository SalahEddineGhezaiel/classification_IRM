import pytest

from src.evaluate import chance_level


def test_chance_level_matches_theory():
    """4 equal classes, random guesses: recall, precision and so F1 are all about 1/4."""
    result = chance_level([1000] * 4, draws=2000)
    assert result["accuracy"] == pytest.approx(0.25, abs=0.005)
    assert result["macro_f1"] == pytest.approx(0.25, abs=0.005)
    assert result["low"] < 0.25 < result["high"]
