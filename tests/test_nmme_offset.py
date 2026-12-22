"""eval.year_offset form="nmme_nino4" on a synthetic panel."""

import numpy as np
import pandas as pd
import pytest

from aic_risk_modeling.eval import year_offset as fyo


def _toy(tmp_path):
    """Six chips, 2002-2020, logit burn = chip level + 0.5 * forecast anomaly."""
    rng, years = np.random.default_rng(0), np.arange(1991, 2022)
    anom = pd.Series(rng.normal(size=len(years)), years)
    csv = tmp_path / "nmme.csv"
    pd.concat([pd.DataFrame({"model": m, "year": years, "sst": base + anom.values})
               for m, base in (("a", 300.0), ("b", 302.0))]).to_csv(csv, index=False)
    rows = [(c, y, fyo.CHIP_PIXELS / (1 + np.exp(-(-3 + 0.2 * c + 0.5 * anom[y]))))
            for c in range(6) for y in range(2002, 2021)]
    panel = tmp_path / "panel.parquet"
    pd.DataFrame(rows, columns=["md_id", "year", "burn_bd"]).to_parquet(panel)
    return panel, csv, anom


def test_nmme_form_recovers_the_slope_and_ignores_later_burn(tmp_path):
    panel, csv, anom = _toy(tmp_path)

    def offsets():
        d = fyo.load_target_panel(panel, emit_through=2021, form="nmme_nino4", nmme_csv=csv)
        beta, _ = fyo.fit_final(d, range(2002, 2015), terms=fyo.CLIM, weighting="burn")
        return fyo.build_offsets(d, beta, terms=fyo.CLIM, center_years=range(2010, 2015))[0]

    got = offsets()
    assert sorted(got) == list(range(2002, 2022))
    want = 0.5 * (anom - anom.loc[2010:2014].mean())
    np.testing.assert_allclose([got[y] for y in got], want.loc[2002:2021], atol=2e-3)
    p = pd.read_parquet(panel)
    p.loc[p.year >= 2015, "burn_bd"] *= 0.1
    p.to_parquet(panel)
    np.testing.assert_allclose(list(offsets().values()), list(got.values()), atol=1e-12)


def test_nmme_form_rejects_a_year_without_a_forecast(tmp_path):
    panel, csv, _ = _toy(tmp_path)
    with pytest.raises(ValueError, match="2022"):
        fyo.load_target_panel(panel, emit_through=2022, form="nmme_nino4", nmme_csv=csv)
