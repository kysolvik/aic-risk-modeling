"""Write the factored model's additive log-odds terms as separate raster bands.

`predict.py` writes only the combined sigmoid. FactoredFireModel is additive in
log-odds --

    logit(x, t) = gamma(t) + gamma(t)*g_res(x) + m(x, t) + s(x, t) + c(x, t)
                  \\_______ climate (year) ______/   region    ignition   neighbourhood
                                                  (coarse)  (own px)   (spread analogy)

-- and exposes `forward_terms` (src/aic_risk_modeling/train/factored.py). This
script runs that instead of `forward` and emits one band per term (terms_<x>-<y>.tif,
band descriptions = TERM_BANDS) plus the usual mask_<x>-<y>.tif label.

The bands are LOG-ODDS contributions (except `prob`). `s` and `c` are fit against the
same single burn label, so `c` is a neighbourhood association, not a mechanistic spread
probability. `m` is conditioned on the md_monthly climate indices as context, so it is
"regional intensity", not purely spatial.

Restored from bf1d6bc^ (deleted 10/1) and ported to aic_risk_modeling.predict.core;
`gamma` and `year_gain` are now separate bands.
"""

import argparse
import os

import torch
from tqdm import tqdm

from aic_risk_modeling.predict import core
from aic_risk_modeling.train import trainer

DEFAULT_PROFILE_TEMPLATE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, 'assets', 'example_v3.tif')

# `prob` is the only non-log-odds band; it must reproduce predict.py's output (identity check).
TERM_BANDS = ['ignition_s', 'spread_c', 'coarse_m', 'gamma', 'year_gain', 'logit_total', 'prob']


def assemble_terms(model, inputs):
    """(B, H, W, K) tensor of TERM_BANDS; per-chip scalars are broadcast to planes."""
    t = model.forward_terms(inputs)
    s = t['s']
    plane = lambda v: v.expand_as(s)
    logit = t['gamma'] + t['year_gain'] + t['m'] + t['s'] + t['c']
    prob = torch.sigmoid(logit.float())
    stack = torch.cat([s, t['c'], plane(t['m']), plane(t['gamma']), plane(t['year_gain']),
                       logit, prob], dim=1)
    return stack.permute(0, 2, 3, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    core.add_common_args(parser, DEFAULT_PROFILE_TEMPLATE)
    parser.add_argument('--check_identity', action='store_true',
                        help='also run model(inputs) and assert the prob band matches it (<1e-4)')
    args = parser.parse_args()

    config = trainer.load_config(args.config_path)
    stats_path = core.resolve_stats_path(args.stats_path, config, args.data_dir)
    print(f'[predict_terms] normalizing with stats: {stats_path}', flush=True)
    config = core.add_md_sidecar(config)
    ds = core.build_dataset(config, args.data_dir, stats_path, args.tfrecord_pattern,
                            args.batch_size, args.seed)
    model, device = core.load_for_inference(args.checkpoint)
    model.eval()
    if not hasattr(model, 'forward_terms'):
        raise TypeError(
            f'{args.checkpoint} loaded a {type(model).__name__}, which has no forward_terms; '
            'predict_terms only applies to FactoredFireModel.')

    os.makedirs(args.output_dir, exist_ok=True)
    profile = core.load_profile(args.profile_template)
    base_transform = profile['transform']

    n_chips, max_err = 0, 0.0
    with torch.no_grad():
        # No autocast: the additive head is read in fp32 (matches attribute.py).
        for inputs, labels in tqdm(trainer._torch_batches(ds, device),
                                   desc='Predicting terms', unit='batch'):
            stack = assemble_terms(model, inputs)
            if args.check_identity:
                ref = model(inputs)
                prob = stack[..., TERM_BANDS.index('prob')]
                max_err = max(max_err, float((prob - ref).abs().max()))
            xs, ys = core.sidecar_xy(inputs)
            core.write_batch(stack.float().cpu().numpy(), labels.cpu().numpy(), xs, ys,
                             base_transform, profile, args.output_dir, args.edge_crop,
                             band_names=TERM_BANDS, out_prefix='terms')
            n_chips += int(labels.shape[0])
            if args.max_chips and n_chips >= args.max_chips:
                break

    if args.check_identity:
        print(f'[predict_terms] max |prob band - model(inputs)| = {max_err:.2e}', flush=True)
        assert max_err < 1e-4, 'assembled prob band does not match model forward'
    print(f'[predict_terms] wrote {n_chips} chips to {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
