#!/usr/bin/env python
"""Generate the operational backtest: configs, gammas, manifest and launch scripts. Launches nothing.

cut_<Y> trains 2013..Y-2 (newest complete label at an Oct 31 issue for Y) with the final_2027
recipe, and predicts Y (lead 2, the operational score) and Y-1 (lead 1, diagnostic).
Paper manifest and gates (cv_make_folds) are not touched.
Usage: op_make_folds.py [--check]"""

import argparse
import copy
import csv
import json
import os
import stat
import subprocess
import sys

import cv_make_folds as mk

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO, "out", "operational", "cv")
GAMMA_DIR = os.path.join(OUT_DIR, "gamma")
PROTOCOL = os.path.join(OUT_DIR, "protocol.csv")
FIT_YEAR_OFFSET = os.path.join(REPO, "scripts", "analysis", "fit_year_offset.py")
PANEL = "out/target_panel_v5/panel.parquet"

GS = "gs://aic-amazon"
DATA_ROOT = f"{GS}/data/fullgrid_v5/merged"
BASES = {"factored_v5cut_yeargain": "configs/operational/factored_v5cut_yeargain_final_2027.json",
         "factored_v5cut_nocwd_yeargain": "configs/operational/factored_v5cut_nocwd_yeargain_final_2027.json"}

FIRST_YEAR, GAMMA_FIT_START = 2013, 2002
FORECAST_YEARS = tuple(range(2019, 2026))
CHIPS_PER_YEAR = 2556
# Budget keys are the base's own; only these may differ from final_2027.
ALLOWED_DIFF = {"data_dirs", "stats_path", "model_output_path", "steps_per_epoch"}


def fold_spec(y):
    return {"fold_id": f"cut_{y}", "forecast_year": y, "train": list(range(FIRST_YEAR, y - 1)),
            "eval": [y - 1, y]}


def fold_specs():
    return [fold_spec(y) for y in FORECAST_YEARS]


def spec_errors(s):
    """Issue-date violations of one fold spec (empty = clean)."""
    y, tr, ev = s["forecast_year"], set(s["train"]), set(s["eval"])
    errs = []
    if max(tr) != y - 2:
        errs.append(f"train ends {max(tr)}, newest label at issue is {y - 2}")
    if tr & ev:
        errs.append(f"train/eval overlap {sorted(tr & ev)}")
    return errs


def data_dir(y):
    return f"{DATA_ROOT}/allpreds_{y}/"


def stats_gs(fold):
    return f"{DATA_ROOT}/stats_cv/{fold}.json"


def gamma_name(fold):
    return f"gamma_nino4cut_burn_{fold}.json"


def fold_paths(arch, fold):
    return {"config_local": f"configs/operational/cv/{arch}/{fold}.json",
            "config_gs": f"{GS}/configs/operational/cv/{arch}/{fold}.json",
            "model_gs": f"{GS}/models/operational/cv/{arch}/{fold}.pt",
            "predict_root": f"out/operational/cv/preds/{arch}/{fold}",
            "gamma_local": f"out/operational/cv/gamma/{gamma_name(fold)}",
            "gamma_gs": f"{GS}/configs/operational/cv/{gamma_name(fold)}",
            "stats_gs": stats_gs(fold)}


def make_config(base, spec, paths):
    """final_2027 base -> fold config; the budget stays the base's, steps scale with train years."""
    cfg = copy.deepcopy(base)
    cfg["data_dirs"] = [data_dir(y) for y in spec["train"]]
    cfg["stats_path"] = paths["stats_gs"]
    cfg["model_output_path"] = paths["model_gs"]
    cfg["steps_per_epoch"] = mk.fold_steps_per_epoch(spec["train"], CHIPS_PER_YEAR, cfg["batch_size"])
    cfg["decoder_config"]["year_offset"]["coeffs_path"] = paths["gamma_gs"]
    return cfg


def config_errors(cfg, base, spec, paths):
    """Guards on the config that will actually run (empty = clean)."""
    errs = mk.config_guard_errors(cfg)
    diff = {k for k in set(cfg) | set(base) if cfg.get(k) != base.get(k)} - {"decoder_config"}
    if diff - ALLOWED_DIFF:
        errs.append(f"differs from final_2027 in {sorted(diff - ALLOWED_DIFF)}")
    dc, bdc = copy.deepcopy(cfg["decoder_config"]), copy.deepcopy(base["decoder_config"])
    dc["year_offset"].pop("coeffs_path"), bdc["year_offset"].pop("coeffs_path")
    if dc != bdc:
        errs.append("decoder_config differs beyond year_offset.coeffs_path")
    if sorted(int(d.rstrip("/").rsplit("_", 1)[1]) for d in cfg["data_dirs"]) != spec["train"]:
        errs.append("data_dirs disagree with the fold's train years")
    errs += [f"no-val job still sets {k}" for k in mk.NO_VAL_DROP if k in cfg]
    if cfg.get("checkpoint_metric") != "last":
        errs.append(f"checkpoint_metric {cfg.get('checkpoint_metric')!r}, recipe is 'last'")
    if cfg["decoder_config"]["year_offset"]["coeffs_path"] != paths["gamma_gs"]:
        errs.append("coeffs_path disagrees with the manifest")
    return errs


def gamma_errors(doc, spec):
    """A fold's gamma must not see its held-out years (empty = clean)."""
    last = max(spec["train"])
    errs = []
    if doc["fit"]["fit_years"] != list(range(GAMMA_FIT_START, last + 1)):
        errs.append(f"fit years {doc['fit']['fit_years'][0]}..{doc['fit']['fit_years'][-1]}")
    if doc["centering"]["center_years"] != spec["train"]:
        errs.append("center years are not the train years")
    if doc["fit"].get("form") != "nino4_cut":
        errs.append(f"form {doc['fit'].get('form')!r}")
    if doc["coeffs"]["b_clim"] <= 0:
        errs.append(f"b_clim {doc['coeffs']['b_clim']:+.3f} has the wrong sign")
    missing = [y for y in spec["train"] + spec["eval"] if str(y) not in doc["per_year_offset"]]
    if missing:
        errs.append(f"no offset for {missing}")
    return errs


def fit_gamma(spec, out, panel=PANEL, fit_end=None):
    """Run the operational gamma fit (same CLI as final_2027) for one fold's years."""
    last = fit_end or max(spec["train"])
    subprocess.run([sys.executable, FIT_YEAR_OFFSET, "--panel_kind", "target", "--panel", panel,
                    "--target", "bd", "--weighting", "burn", "--form", "nino4_cut",
                    "--fit_years", f"{GAMMA_FIT_START}-{last}",
                    "--center_years", f"{FIRST_YEAR}-{last}", "--out", out],
                   check=True, cwd=REPO, stdout=subprocess.DEVNULL)


def manifest_row(arch, base, spec, paths, cfg):
    """Columns the docker scripts and cv_collect_results read; stage=folds selects their fold path."""
    return {"arch": arch, "fold_id": spec["fold_id"], "stage": "folds",
            "steps_per_epoch": cfg["steps_per_epoch"], "train_years": mk.years_str(spec["train"]),
            "n_train_years": len(spec["train"]), "val_years": "",
            "eval_years": mk.years_str(spec["eval"]), "seed": cfg["seed"], "base_fold": "", "probe": "",
            **paths, "stats_name": spec["fold_id"], "gamma_name": spec["fold_id"],
            "loss_function": base["loss_function"], "pos_weight": base["pos_weight"]}


def _write_exec(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IRWXU)


def write_scripts(rows):
    head = ["#!/usr/bin/env bash", "set -euo pipefail", f'cd "{REPO}"']

    # Pooled from per-year pbtxt, not data_stats: streaming drops robust_scale (AgERA5 IQR fix).
    lines = head + ['POOL=".venv/bin/python scripts/preprocessing/pool_stats_pbtxt.py"']
    for s in fold_specs():
        out, dirs = stats_gs(s["fold_id"]), " ".join(data_dir(y) for y in s["train"])
        lines.append(f'if gsutil -q stat {out}; then echo "[stats] {s["fold_id"]} exists, skip"; else '
                     f'echo "[stats] {s["fold_id"]}"; $POOL --data_dirs {dirs} --output {out}; fi')
    _write_exec(os.path.join(OUT_DIR, "run_stats.sh"), "\n".join(lines) + "\n")

    lines = head[:1] + ["# LAUNCHES VERTEX JOBS. Usage: [FOLDS='cut_2024 cut_2025'] run_train.sh <arch>",
                        "# A job still running has no model yet: exclude it from FOLDS or it is submitted twice."] + head[1:]
    lines += ['ARCH="$1"; FOLDS="${FOLDS:-' + " ".join(s["fold_id"] for s in fold_specs()) + '}"',
              'selected() { [[ " $FOLDS " == *" $1 "* ]]; }',
              f'gsutil -q stat {GS}/python_packages/aic_risk_modeling-0.3.7.tar.gz',
              "n=0"]
    for r in rows:
        lines += [f'if [ "$ARCH" = "{r["arch"]}" ] && selected {r["fold_id"]}; then',
                  f'  n=$((n + 1))',
                  f'  gsutil -q stat {r["stats_gs"]} || {{ echo "MISSING stats {r["stats_gs"]}" >&2; exit 1; }}',
                  f'  if gsutil -q stat {r["model_gs"]}; then echo "[train] {r["model_gs"]} exists, refusing to overwrite, skip" >&2; else',
                  f'    echo "[train] {r["arch"]} {r["fold_id"]}"',
                  f'    gsutil cp {r["config_local"]} {r["config_gs"]}',
                  f'    gsutil cp {r["gamma_local"]} {r["gamma_gs"]}',
                  f'    .venv/bin/python scripts/train/train_vertex.py {r["config_gs"]} op_{r["arch"]}_{r["fold_id"]}',
                  "  fi", "fi"]
    lines.append('[ "$n" -gt 0 ] || { echo "no folds matched arch=$ARCH FOLDS=$FOLDS" >&2; exit 1; }')
    _write_exec(os.path.join(OUT_DIR, "run_train.sh"), "\n".join(lines) + "\n")


def generate():
    """Write everything; returns manifest rows. Any guard failure stops before the manifest is written."""
    os.makedirs(GAMMA_DIR, exist_ok=True)
    rows, errs = [], []
    gammas = {}
    for s in fold_specs():
        errs += [f"{s['fold_id']}: {e}" for e in spec_errors(s)]
        out = os.path.join(GAMMA_DIR, gamma_name(s["fold_id"]))
        fit_gamma(s, out)
        with open(out) as f:
            gammas[s["fold_id"]] = json.load(f)
        errs += [f"{s['fold_id']} gamma: {e}" for e in gamma_errors(gammas[s["fold_id"]], s)]
    for arch, base_path in BASES.items():
        with open(os.path.join(REPO, base_path)) as f:
            base = json.load(f)
        for s in fold_specs():
            paths = fold_paths(arch, s["fold_id"])
            cfg = make_config(base, s, paths)
            errs += [f"{arch}/{s['fold_id']}: {e}" for e in config_errors(cfg, base, s, paths)]
            path = os.path.join(REPO, paths["config_local"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(cfg, f, indent=2)
            rows.append(manifest_row(arch, base, s, paths, cfg))
    if len({r["model_gs"] for r in rows}) != len(rows):
        errs.append("model_output_path collision")
    if errs:
        raise SystemExit("[op_folds] guards failed:\n  " + "\n  ".join(errs))
    with open(PROTOCOL, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_scripts(rows)
    for s in fold_specs():
        g = gammas[s["fold_id"]]
        off = g["per_year_offset"]
        print(f"  {s['fold_id']}: train {s['train'][0]}-{s['train'][-1]}, "
              f"steps {mk.fold_steps_per_epoch(s['train'], CHIPS_PER_YEAR, 2)}, "
              f"b_clim {g['coeffs']['b_clim']:+.3f}, gamma({s['eval'][0]}) {off[str(s['eval'][0])]:+.3f}, "
              f"gamma({s['eval'][1]}) {off[str(s['eval'][1])]:+.3f}")
    print(f"[op_folds] {len(rows)} jobs -> {os.path.relpath(PROTOCOL, REPO)}, run_stats.sh, run_train.sh")
    return rows


def check():
    """Re-derive the guards from the files on disk."""
    errs = []
    rows = list(csv.DictReader(open(PROTOCOL)))
    if len(rows) != len(BASES) * len(FORECAST_YEARS):
        errs.append(f"{len(rows)} manifest rows")
    by_id = {s["fold_id"]: s for s in fold_specs()}
    for r in rows:
        s, tag = by_id[r["fold_id"]], f"{r['arch']}/{r['fold_id']}"
        with open(os.path.join(REPO, BASES[r["arch"]])) as f:
            base = json.load(f)
        with open(os.path.join(REPO, r["config_local"])) as f:
            cfg = json.load(f)
        with open(os.path.join(REPO, r["gamma_local"])) as f:
            gamma = json.load(f)
        errs += [f"{tag}: {e}" for e in config_errors(cfg, base, s, r) + gamma_errors(gamma, s)]
        if cfg["model_output_path"] != r["model_gs"] or cfg["stats_path"] != r["stats_gs"]:
            errs.append(f"{tag}: model/stats path disagrees with the manifest")
    print("\n".join(errs) if errs else f"[op_folds] {len(rows)} jobs clean")
    return not errs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify files on disk; writes nothing")
    if ap.parse_args().check:
        sys.exit(0 if check() else 1)
    generate()


if __name__ == "__main__":
    main()
