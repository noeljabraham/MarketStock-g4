from __future__ import annotations

from core.config import load_settings
from core.indicators import calculate_indicators


def test_calculate_indicators_adds_expected_columns(sample_ohlcv_bullish):
    settings = load_settings()
    result = calculate_indicators(sample_ohlcv_bullish, settings)

    for col in [
        "ema20",
        "ema50",
        "rsi14",
        "macd_line",
        "macd_signal",
        "macd_hist",
        "atr14",
        "volume_sma20",
        "relative_volume",
        "support_20",
        "resistance_20",
        "trend",
    ]:
        assert col in result.dataframe.columns


def test_trend_classifier_bullish(sample_ohlcv_bullish):
    settings = load_settings()
    result = calculate_indicators(sample_ohlcv_bullish, settings)
    assert result.snapshot["trend"] == "bullish"


def test_trend_classifier_bearish(sample_ohlcv_bearish):
    settings = load_settings()
    result = calculate_indicators(sample_ohlcv_bearish, settings)
    assert result.snapshot["trend"] == "bearish"
