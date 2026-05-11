from __future__ import annotations

from core.config import load_settings
from core.indicators import calculate_indicators


def test_paper_bullish_scenario(sample_ohlcv_bullish):
    settings = load_settings()
    result = calculate_indicators(sample_ohlcv_bullish, settings)
    assert result.snapshot['trend'] == 'bullish'


def test_paper_bearish_scenario(sample_ohlcv_bearish):
    settings = load_settings()
    result = calculate_indicators(sample_ohlcv_bearish, settings)
    assert result.snapshot['trend'] == 'bearish'


def test_paper_choppy_scenario(sample_ohlcv_choppy):
    settings = load_settings()
    result = calculate_indicators(sample_ohlcv_choppy, settings)
    assert result.snapshot['trend'] in {'sideways', 'bullish', 'bearish'}
