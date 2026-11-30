"""op_make_folds / op_score_folds: issue-date guards and variant comparison of the operational backtest."""

import copy
import json
import os

import numpy as np
import pandas as pd
import pytest

import op_make_folds as op
import op_score_folds as sc

BASE = {"batch_size": 2, "steps_per_epoch": 16614, "checkpoint_metric": "last", "epochs": 25,
        "data_dirs": [op.data_dir(y) for y in range(2013, 2026)],
        "stats_path": "gs://x/stats.json", "model_output_path": "gs://x/final.pt", "seed": 54,
        "input_features": {}, "output_features": {"feature_names": []},
        "decoder_config": {"year_group": "md_year", "year_offset": {"coeffs_path": "gs://x/g.json",
                                                                    "terms": ["nino4_jas_y1"]}}}


def _fold(y=2025):
    s = op.fold_spec(y)
    paths = op.fold_paths("arch", s["fold_id"])
    return s, paths, op.make_config(BASE, s, paths)


def _gamma(s, **over):
    last = max(s["train"])
    doc = {"fit": {"fit_years": list(range(2002, last + 1)), "form": "nino4_cut"},
           "centering": {"center_years": s["train"]}, "coeffs": {"b_clim": 0.3},
           "per_year_offset": {str(y): 0.0 for y in range(2002, 2026)}}
    doc.update(over)
    return doc


def test_fold_years_match_issue_date():
    specs = op.fold_specs()
    assert [s["forecast_year"] for s in specs] == list(range(2019, 2026))
    for s in specs:
        y = s["forecast_year"]
        assert s["train"] == list(range(2013, y - 1)) and s["eval"] == [y - 1, y]
        assert op.spec_errors(s) == []


def test_spec_guard_rejects_unavailable_label():
    s = op.fold_spec(2025)
    s["train"] = s["train"] + [2024]
    assert any("newest label" in e for e in op.spec_errors(s))
    assert any("overlap" in e for e in op.spec_errors(s))


def test_config_applies_only_allowed_changes():
    s, paths, cfg = _fold()
    assert op.config_errors(cfg, BASE, s, paths) == []
    assert cfg["steps_per_epoch"] == 11 * 1278 == 14058
    assert cfg["data_dirs"][-1].endswith("allpreds_2023/")
    assert cfg["decoder_config"]["year_offset"]["coeffs_path"] == paths["gamma_gs"]
    assert BASE["data_dirs"][-1].endswith("allpreds_2025/")


@pytest.mark.parametrize("key, value, msg", [("learning_rate", 1.0, "differs from final_2027"),
                                             ("val_data_dirs", ["d"], "no-val"),
                                             ("checkpoint_metric", "pr_auc", "checkpoint_metric")])
def test_config_guard_catches_drift(key, value, msg):
    s, paths, cfg = _fold()
    cfg[key] = value
    assert any(msg in e for e in op.config_errors(cfg, BASE, s, paths))


def test_config_guard_catches_decoder_and_year_drift():
    s, paths, cfg = _fold()
    bad = copy.deepcopy(cfg)
    bad["decoder_config"]["local_kernel"] = 9
    assert any("decoder_config" in e for e in op.config_errors(bad, BASE, s, paths))
    bad = copy.deepcopy(cfg)
    bad["data_dirs"].append(op.data_dir(2024))
    assert any("data_dirs" in e for e in op.config_errors(bad, BASE, s, paths))


def test_gamma_guard():
    s = op.fold_spec(2021)
    assert op.gamma_errors(_gamma(s), s) == []
    assert op.gamma_errors(_gamma(s, coeffs={"b_clim": -0.1}), s)
    leak = _gamma(s)
    leak["fit"]["fit_years"] = list(range(2002, 2021))
    assert any("fit years" in e for e in op.gamma_errors(leak, s))
    leak = _gamma(s)
    leak["centering"]["center_years"] = list(range(2013, 2026))
    assert any("center" in e for e in op.gamma_errors(leak, s))
    gap = _gamma(s)
    del gap["per_year_offset"]["2021"]
    assert any("no offset" in e for e in op.gamma_errors(gap, s))


def test_paths_never_touch_final_or_paper():
    p = op.fold_paths("factored_v5cut_nocwd_yeargain", "cut_2025")
    assert "/operational/cv/" in p["model_gs"] and "final_2027" not in p["model_gs"]
    assert p["predict_root"].startswith("out/operational/cv/")
    assert op.PROTOCOL != op.mk.PROTOCOL_CSV


def _scores(d_skill):
    rows = []
    for i, y in enumerate(range(2019, 2022)):
        for arch, s in ((sc.CWD, 0.2 + d_skill[i]), (sc.NOCWD, 0.2)):
            rows.append({"arch": arch, "year": y, "lead": 2, "pr_auc_skill": s, "logbias": 0.1})
            rows.append({"arch": arch, "year": y - 1, "lead": 1, "pr_auc_skill": 0.9, "logbias": 0.9})
    return pd.DataFrame(rows)


def test_variant_table_uses_lead2_and_tolerance():
    t, v = sc.variant_table(_scores([0.01, 0.01, -0.01]))
    assert list(t.index) == [2019, 2020, 2021] and v["verdict"] == "tie"
    assert v["same_sign_years"] == 2 and np.isclose(v["mean_dskill"], 0.01 / 3)
    assert sc.variant_table(_scores([0.05, 0.03, 0.01]))[1]["verdict"] == "cwd"
    assert sc.variant_table(_scores([-0.05, -0.03, -0.01]))[1]["verdict"] == "nocwd"


def test_label_diffs(tmp_path):
    rio = pytest.importorskip("rasterio")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    arr = np.zeros((4, 4), dtype=np.uint8)
    arr[0, 0] = 1
    kw = dict(driver="GTiff", height=4, width=4, count=1, dtype="uint8")
    for d, data in ((a, arr), (b, np.roll(arr, 1, axis=0))):
        with rio.open(d / "label_2020.tif", "w", **kw) as s:
            s.write(data, 1)
    df = sc.label_diffs(str(a), str(b), [2020, 2021])
    assert df.loc[0, "diff"] == 2 and df.loc[1, "note"] == "missing"


def test_link_lead_points_at_forecast_year(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "REPO", str(tmp_path))
    rows = [{"arch": "a", "eval_years": "2023;2024", "predict_root": "preds/cut_2024"},
            {"arch": "other", "eval_years": "2023;2024", "predict_root": "preds/other"}]
    (tmp_path / "preds/cut_2024/2024/chips").mkdir(parents=True)
    root, years = sc.link_lead("a", rows, root=str(tmp_path / "by_year"))
    assert years == ["2024"] and os.path.realpath(f"{root}/2024").endswith("cut_2024/2024/chips")
    assert sc.link_lead("a", rows, root=root)[1] == ["2024"]    # rerun replaces the link
    (tmp_path / "preds/cut_2024/2023/chips").mkdir(parents=True)
    root1, years1 = sc.link_lead("a", rows, lead=1, root=str(tmp_path / "by_year_lead1"))
    assert years1 == ["2023"] and os.path.realpath(f"{root1}/2023").endswith("cut_2024/2023/chips")


def test_gamma_cli_reproduces_operational_fit(tmp_path):
    ref = os.path.join(op.REPO, "out/operational/gamma_nino4cut_burn_2002_2025.json")
    if not (os.path.exists(ref) and os.path.exists(os.path.join(op.REPO, op.PANEL))):
        pytest.skip("needs the local operational gamma and v5 target panel")
    out = tmp_path / "g.json"
    op.fit_gamma(op.fold_spec(2025), str(out), fit_end=2025)
    got = json.load(open(out))["per_year_offset"]
    want = json.load(open(ref))["per_year_offset"]
    assert set(got) <= set(want)
    assert max(abs(got[y] - want[y]) for y in got) < 1e-9
