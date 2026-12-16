"""Restored MTSViT decoder: routing, output contract, frozen gamma, checkpoint round trip."""

import pytest
import torch

from aic_risk_modeling.train import models, trainer

H = W = 32
OFFSETS = {2019: -0.10, 2020: 0.25, 2021: -0.15}
DC = dict(embed_dim=32, patch_size=4, temporal_depth=1, spatial_depth=1, num_heads=4,
          transformer_out_channels=16, branch_norm="groupnorm", spatial_in_encoder=True,
          context_dropout=0.2, year_group="md_year", year_offset={"offsets": OFFSETS})


def _branches():
    return [
        models.get_identity([3, H, W, 4], "im_annual"),
        models.get_pixel_mlp([H, W, 12], "im_annual_px", out_channels=8),
        models.get_unet_lite([H, W, 5], "im_single_cnn"),
        models.get_coord_fourier([1, 2], "md_single", patch_size=H),
        models.get_identity([12, 5], "md_monthly"),
        models.get_identity([1, 1], "md_year"),
    ]


def _inputs(year=2020, batch=2):
    return {"im_annual": torch.randn(batch, 3, H, W, 4), "im_annual_px": torch.randn(batch, H, W, 12),
            "im_single_cnn": torch.randn(batch, H, W, 5), "md_single": torch.randn(batch, 1, 2),
            "md_monthly": torch.randn(batch, 12, 5), "md_year": torch.full((batch, 1, 1), float(year))}


def _model(**kw):
    torch.manual_seed(0)
    return models.decoder_mtsvit(_branches(), **{**DC, **kw}).eval()


def test_routing_and_output_contract():
    m = _model()
    assert m.temporal_names == ["im_annual"] and m.context_names == ["md_monthly"]
    assert [b.input_name for b in m.spatial_branches] == ["im_annual_px", "im_single_cnn", "md_single"]
    with torch.no_grad():
        y = m(_inputs())
    assert y.shape == (2, H, W) and torch.all((y > 0) & (y < 1))


def test_gamma_is_an_additive_logit_shift():
    m, x = _model(), _inputs(2019)
    with torch.no_grad():
        lo = torch.logit(m(x).double())
        x["md_year"].fill_(2020.0)
        hi = torch.logit(m(x).double())
    assert torch.allclose(hi - lo, torch.full_like(lo, 0.35), atol=1e-4)


def test_unknown_year_raises():
    with pytest.raises(KeyError):
        _model()(_inputs(2030))


def test_patch_size_must_divide_tile():
    with pytest.raises(ValueError):
        _model(patch_size=5)


def test_checkpoint_round_trip(tmp_path):
    cfg = {"decoder": "mtsvit", "decoder_config": DC, "input_features": {
        "im_annual": {"model_type": "identity", "timesteps": [-3, -2, -1], "stack_timesteps": True,
                      "shape": [H, W], "feature_names": list("abcd")},
        "md_monthly": {"model_type": "identity", "timesteps": [], "shape": [12],
                       "feature_names": list("abcde")},
        "md_year": {"model_type": "identity", "timesteps": [], "shape": [1], "feature_names": ["md_year"]},
    }}
    torch.manual_seed(0)
    m = trainer.build_decoder("mtsvit", trainer.build_all_models(cfg["input_features"]),
                              cfg["decoder_config"]).eval()
    x = {k: v for k, v in _inputs().items() if k in cfg["input_features"]}
    path = str(tmp_path / "m.pt")
    trainer.save_model(m, cfg, path)
    with torch.no_grad():
        assert torch.equal(m(x), trainer.load_model(path)(x))
