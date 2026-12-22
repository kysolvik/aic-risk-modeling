"""build_jan10_year: right source band in each slot, new bands added, everything else untouched."""

import os

import numpy as np
import pytest
import tensorflow as tf
from google.protobuf import text_format
from tensorflow_metadata.proto.v0 import schema_pb2

import build_jan10_year as b
import patch_features as pf
import pool_stats_pbtxt as pool

WIDTH, IDS, YEAR = 16, [7, 3, 11, 5], 2020


def _write(directory, records, shards=2):
    os.makedirs(directory, exist_ok=True)
    for s, part in enumerate(np.array_split(np.arange(len(records)), shards)):
        with tf.io.TFRecordWriter(os.path.join(directory, f"p-{s}.tfrecord.gz"), "GZIP") as w:
            for k in part:
                feats = {n: tf.train.Feature(int64_list=tf.train.Int64List(value=v)) if v.dtype.kind == "i"
                         else tf.train.Feature(float_list=tf.train.FloatList(value=v))
                         for n, v in records[k].items()}
                w.write(tf.train.Example(features=tf.train.Features(feature=feats)).SerializeToString())


def _records(names, seed, order, xy=True):
    out = []
    for i in order:
        rng = np.random.default_rng([seed, i])
        r = {n: rng.random(WIDTH).astype("f4") for n in names}
        r["md_id"] = np.array([i])
        if xy:
            r.update(md_x=np.array([-6e6 + i], "f4"), md_y=np.array([1e6 + i], "f4"))
        out.append(r)
    return out


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "climate_constants", lambda y: {n: list(np.arange(120) / 100) for n in b.INDICES})
    monthly = [b.TEMPERATURE] + [f"im_{v}_monthly_{-k}" for v in ("NDVI", "EVI") for k in range(1, 13)]
    nights = [f"im_{v}_-2" for v in ("maximum", "median_masked", "cf_cvg")]
    paper = _records([*b.OPERATIONAL, *nights, *monthly, "im_viirs_snpp_0"], 0, IDS)
    operational = _records([*b.OPERATIONAL, "im_NDVI_-1"], 1, IDS[::-1])
    for p, o in zip(paper, operational[::-1]):    # the same calendar years, as in the real exports
        p.update({old: o[new] for new, old in b.SAME.items()})
        p["im_Population_Density"] = o["im_Population_Density"] * 0.98
        for v in ("NDVI", "EVI"):
            year = [p[f"im_{v}_monthly_{-k}"] for k in range(1, 13)]
            for month in year:
                month += 10 * p["im_forest_-9"]    # a spatial pattern the months share
            p[f"im_{v}_-1"] = np.mean(year, 0)
    paper[0]["im_NDVI_monthly_-5"][:] = 0    # a month with no data
    paper[0]["im_NDVI_monthly_-6"][:] = np.nan
    for r, old in ((operational[-1], "im_water_-2"), (paper[0], "im_water_-5")):    # outside the source's coverage
        r[old] = np.where(np.arange(WIDTH) < 2, np.nan, r[old]).astype("f4")
    data = {
        "paper/allpreds_2020": paper,
        "operational/allpreds_2020": operational,
        "static": [{n: v * 0.9 if n.startswith("im_loss") else v for n, v in r.items()}
                   for r in _records([f"im_lossfrac_{k:02d}" for k in range(1, 26)], 2, sorted(IDS))],
        "nmme/allpreds_2020": _records(b.NMME, 3, IDS, xy=False),
        "eco": [{"md_id": np.array([i]), "im_ecoregion": np.full(WIDTH, i)} for i in IDS],
    }
    for d, records in data.items():
        _write(tmp_path / d, records)
    src = tmp_path / "paper/allpreds_2020"
    schema = schema_pb2.Schema()
    for n, v in paper[0].items():
        f = schema.feature.add()
        f.name, f.type = n, schema_pb2.INT if v.dtype.kind == "i" else schema_pb2.FLOAT
        f.shape.dim.add().size = len(v)
    (src / "schema.pbtxt").write_text(text_format.MessageToString(schema))
    sl = pf.statistics_pb2.DatasetFeatureStatisticsList()
    sl.datasets.add().features.add().CopyFrom(
        pf.feature_stats_proto("im_NDVI_-1", np.zeros((4, WIDTH)), "float_list", 4, WIDTH))
    (src / "stats.pbtxt").write_text(text_format.MessageToString(sl))

    def run(*extra, workers=1):
        b.main(["--year", str(YEAR), "--work_dir", str(tmp_path / "work"), "--workers", str(workers),
                "--paper_root", str(tmp_path / "paper"), "--operational_root", str(tmp_path / "operational"),
                "--static_dir", str(tmp_path / "static"), "--nmme_root", str(tmp_path / "nmme"),
                "--ecoregion_dir", str(tmp_path / "eco"), "--output_root", str(tmp_path / "out"), *extra])
        return tmp_path / "out/allpreds_2020"
    by_id = {d: {int(r["md_id"][0]): r for r in records} for d, records in data.items()}
    return tmp_path, by_id, run


def _read(directory):
    out = {}
    for shard in pf._list_shards(str(directory)):
        for ex in pf._examples(shard):
            f = {k: np.asarray(pf._feature_values(v)[1]) for k, v in ex.features.feature.items()}
            out[int(f["md_id"][0])] = f
    return out


def test_every_band_comes_from_its_source(world):
    root, data, run = world
    out = run(workers=2)
    got = _read(out)
    assert sorted(got) == sorted(IDS)
    for i, g in got.items():
        paper = data["paper/allpreds_2020"][i]
        for band in b.OPERATIONAL:
            np.testing.assert_array_equal(g[band], data["operational/allpreds_2020"][i][band], band)
        for k in range(1, 12):    # true years: -1 is 2019, -11 is 2009
            np.testing.assert_array_equal(g[f"im_lossfrac_{-k}"], data["static"][i][f"im_lossfrac_{20 - k:02d}"])
        np.testing.assert_array_equal(g["im_nmme_temp_anom_9"], data["nmme/allpreds_2020"][i]["im_nmme_temp_anom_9"])
        assert (g["im_ecoregion"] == i).all() and len(g["md_oni_v6"]) == 120
        months = [paper[f"im_NDVI_monthly_{-k}"] for k in range(12, 1, -1)]
        if i == IDS[0]:
            months = months[:6] + months[8:]    # the empty months (-6, -5) do not pull the mean down
        np.testing.assert_allclose(g["im_NDVI_-1"], np.mean(months, 0), rtol=1e-5)
        changed = {*(c for cols in b.source_columns(YEAR).values() for c in cols), *b.INDICES}
        assert set(g) == set(paper) | changed
        for same in set(paper) - changed:
            np.testing.assert_array_equal(g[same], paper[same], same)
    schema = text_format.Parse((out / "schema.pbtxt").read_text(), schema_pb2.Schema())
    sizes = {f.name: (f.type, f.shape.dim[0].size) for f in schema.feature}
    assert sizes["im_ecoregion"] == (schema_pb2.INT, WIDTH) and sizes["md_soi_cpc"] == (schema_pb2.FLOAT, 120)
    stats = pool.pool_stats([str(out)])["features"]
    assert np.isclose(stats["md_soi_cpc"]["mean"], 0.595)
    assert np.isclose(stats["im_NDVI_-1"]["mean"], np.mean([g["im_NDVI_-1"] for g in got.values()]))
    assert not os.listdir(root / "work"), "scratch is removed"
    with pytest.raises(SystemExit, match="already finished"):
        run()


@pytest.mark.parametrize("problem", ["missing chip", "moved chip", "fraction over 1",
                                     "wrong year", "flipped pixels", "swapped classes", "masked loss"])
def test_bad_source_stops_before_writing(world, problem):
    root, data, run = world
    if problem == "masked loss":    # the bug: a pixel with any loss reads 1
        _write(root / "static", [{n: np.ceil(v) if n.startswith("im_loss") else v for n, v in r.items()}
                                 for r in data["static"].values()])
    records = [dict(r) for r in data["operational/allpreds_2020"].values()]
    if problem == "missing chip":
        records = records[:-1]
    elif problem == "moved chip":
        records[0]["md_x"] = records[0]["md_x"] + 463
    elif problem == "fraction over 1":
        records[0]["im_forest_-3"] = records[0]["im_forest_-3"] + 1
    elif problem != "masked loss":
        for r in records:
            old = dict(r)
            for k in range(1, 10 if problem == "wrong year" else 11):
                r[f"im_forest_{-k}"] = {"wrong year": old[f"im_forest_{-k - 1}"] if k < 10 else None,
                                        "flipped pixels": old[f"im_forest_{-k}"][::-1],
                                        "swapped classes": old[f"im_pasture_{-k}"]}[problem]
    _write(root / "operational/allpreds_2020", records)
    with pytest.raises(ValueError):
        run()
    assert not os.listdir(root / "out") and not os.listdir(root / "work")


def test_dry_run_writes_nothing(world):
    root, _, run = world
    run("--dry_run")
    assert not (root / "out").exists()
