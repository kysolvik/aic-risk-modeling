"""Operational cutoff table: windows end at each source's cutoff, never past the issue date."""

import datetime

import pytest

from aic_risk_modeling.preprocess import cutoff


def _set_sources():
    return [s for s, m in cutoff.LAST_MONTH.items() if m is not None]


@pytest.mark.parametrize("target_year", [2013, 2024, 2025, 2027])
def test_every_cutoff_precedes_the_issue_date(target_year):
    for source in _set_sources():
        assert cutoff.cutoff_date(source, target_year) < cutoff.issue_date(target_year)


def test_month_window_is_12_consecutive_months_ending_at_the_cutoff():
    win = cutoff.month_window("era5_land", 2027)  # Aug cutoff
    assert len(win) == 12
    assert win[0] == (2025, 9) and win[-1] == (2026, 8)
    months = [y * 12 + m for y, m in win]
    assert months == list(range(months[0], months[0] + 12))


def test_index_window_spans_120_months():
    win = cutoff.month_window("tna", 2027, n_months=120)  # Jul cutoff
    assert len(win) == 120 and win[-1] == (2026, 7) and win[0] == (2016, 8)


def test_cutoff_doy_handles_leap_years():
    # Sep 30 = DOY 273 in a common year, 274 in a leap year
    assert cutoff.cutoff_doy("agera5", 2026) == 273   # Y-1 = 2025
    assert cutoff.cutoff_doy("agera5", 2025) == 274   # Y-1 = 2024 (leap)
    assert cutoff.cutoff_doy("mcd64a1", 2027) == 212  # Jul 31, 2026


def test_unset_cutoff_raises_instead_of_guessing():
    unset = [s for s, m in cutoff.LAST_MONTH.items() if m is None]
    for source in unset:
        with pytest.raises(ValueError, match="cutoff not set"):
            cutoff.cutoff_date(source, 2027)


def test_annual_lags():
    assert cutoff.annual_year("landscan", 2027) == 2024
    assert cutoff.annual_year("mapbiomas_amazonia", 2027) == cutoff.MAPBIOMAS_AMAZONIA_LAST_YEAR
    assert cutoff.issue_date(2027) == datetime.date(2026, 10, 31)
