"""Build tf.data datasets from TFRecord exports and split them into (inputs, label)."""

from __future__ import annotations

import datetime
import os
import logging
import math
from typing import List, Dict,  Optional, Callable

import tensorflow as tf
from tensorflow_metadata.proto.v0 import schema_pb2
from google.protobuf import text_format
from google.protobuf.json_format import MessageToDict

from aic_risk_modeling.train import region_mask, transforms

logger = logging.getLogger(__name__)


def _gcs_join(base: str, name: str) -> str:
    return base.rstrip("/") + "/" + name


def load_schema_from_gcs(gcs_dir: str) -> schema_pb2.Schema:
    """Load `schema.pbtxt` from a Dataflow results dir (local or gs://)."""
    schema_path = _gcs_join(gcs_dir, "schema.pbtxt")
    schema = schema_pb2.Schema()

    if tf.io.gfile.exists(schema_path):
        logger.info("Loading schema from %s", schema_path)
        with tf.io.gfile.GFile(schema_path, "r") as f:
            return text_format.Parse(f.read(), schema)

    raise FileNotFoundError(
        f"Could not find schema.pbtxt in {gcs_dir}")


DEFAULT_PATCH_SIZE = 128  # fullgrid v2/v3 chips; used when the schema has no shape


def image_side(feature: schema_pb2.Feature) -> int:
    """Side of a square `im_` feature from its schema shape (flattened length).

    tfdv's infer_schema records the length of fixed-length features, so the chip
    size travels with the data (128 at 463 m, 64 at 1 km). Falls back to
    DEFAULT_PATCH_SIZE when the schema carries no shape.
    """
    if not feature.shape.dim:
        return DEFAULT_PATCH_SIZE
    n = int(feature.shape.dim[0].size)
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f'{feature.name}: length {n} is not a square image')
    return side


def schema_to_feature_spec(
    schema: schema_pb2.Schema,
    non_img_features: Optional[List[str]] = None,
    patch_size: Optional[int] = None
) -> Dict[str, tf.io.FixedLenFeature]:
    """Schema -> parse spec: im_* floats are (patch_size, patch_size), others use the schema dim."""
    feature_spec = {}
    for feature in schema.feature:
        if feature.name.startswith('im_'):
            side = patch_size or image_side(feature)
            tf_size = [side, side]
        else:
            feature_size = int(MessageToDict(feature)['shape']['dim'][0]['size'])
            if feature_size > 0:
                tf_size = [feature_size]
            else:
                tf_size = []
        if feature.type == schema_pb2.FeatureType.BYTES:
            feature_spec[feature.name] = tf.io.FixedLenFeature(tf_size, tf.string)
        elif feature.type == schema_pb2.FeatureType.INT:
            feature_spec[feature.name] = tf.io.FixedLenFeature(tf_size, tf.int64)
        elif feature.type == schema_pb2.FeatureType.FLOAT:
                feature_spec[feature.name] = tf.io.FixedLenFeature(tf_size, tf.float32)
        else:
            # Fallback to a scalar float
            feature_spec[feature.name] = tf.io.FixedLenFeature([], tf.float32)
    return feature_spec


def _apply_single_transform(result, feature_name, transform_fn):
    if callable(transform_fn):
        result[feature_name] = transform_fn(result[feature_name])
    elif isinstance(transform_fn, str):
        try:
            callable_fn = transforms.transform_registry[transform_fn]
            return callable_fn(result[feature_name])
        except KeyError:
            raise ValueError(
                f"Transform '{transform_fn}' for feature '{feature_name}' not found in registry\n."
                "Existing transforms: " + str(transforms.transform_registry.keys()))
    else:
        raise ValueError(
            f"Transform for feature '{feature_name}' must be a callable or a string key in the registry."
            )

def apply_transforms(
    example: Dict,
    transform_dict: Optional[Dict[str, Callable]] = None,
    timesteps: Optional[List[int]] = None,
) -> Dict:
    """Apply per-feature transforms; a bare name also applies to its `_<timestep>` variants.

    An exact-name transform (e.g. BurnDate_2024) overrides the bare-name one for that feature."""
    if transform_dict is None or len(transform_dict)==0:
        return example

    result = example.copy()
    done_list = []
    for feature_name, transform_fn in transform_dict.items():
        if feature_name not in done_list and feature_name in result:
            result[feature_name] = _apply_single_transform(result, feature_name, transform_fn)
            done_list.append(feature_name)
        if timesteps is not None and len(timesteps) > 0:
            for ts in timesteps:
                feature_name_wyear = f"{feature_name}_{ts}"
                if feature_name_wyear not in done_list and feature_name_wyear in result:
                    result[feature_name_wyear] = _apply_single_transform(
                        result, feature_name_wyear, transform_fn)
    return result


def dataset_from_dir(
    dir: str,
    tfrecord_pattern: str = "*.tfrecord.gz",
    feature_spec: Optional[Dict[str, tf.io.FixedLenFeature] | None] = None,
    batch_size: int = 8,
    shuffle: bool = False,
    compression: Optional[str] = "GZIP",
    shuffle_buffer: int = 512,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """Batched dataset of feature dicts from TFRecords in `dir`; `seed` makes the order deterministic."""
    full_path_pattern = os.path.join(dir, tfrecord_pattern)
    files = tf.io.gfile.glob(full_path_pattern)
    if not files:
        raise FileNotFoundError(f"No TFRecord files found for pattern {full_path_pattern}")

    ds = tf.data.Dataset.list_files(full_path_pattern, seed=seed)

    @tf.autograph.experimental.do_not_convert
    def interleave_fn(x):
        return tf.data.TFRecordDataset(x, compression_type=compression)

    ds = ds.interleave(interleave_fn,
                       cycle_length=tf.data.AUTOTUNE,
                       num_parallel_calls=tf.data.AUTOTUNE,
                       deterministic=True if seed is not None else None)

    if feature_spec is None:
        schema = load_schema_from_gcs(dir)
        feature_spec = schema_to_feature_spec(schema)

    @tf.autograph.experimental.do_not_convert
    def parse_fn(x):
        return tf.io.parse_single_example(x, feature_spec)

    ds = ds.map(parse_fn, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(shuffle_buffer, seed=seed)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

def make_date_cutoff_fn(cutoffs):
    """tf.data map fn for BATCHED raw feature dicts: zero day-of-year bands after a calendar date.

    cutoffs maps a past-year band to "MM-DD", e.g. {"im_BurnDate_-1": "11-30"}; the `_<lag>` suffix
    says which year its dates belong to (md_year + lag), so leap years get the right day number.
    A yearly band holds each pixel's LAST date, so a pixel that also burned before the cutoff is lost."""
    rules = []
    for name, month_day in cutoffs.items():
        month, day = (int(v) for v in month_day.split("-"))
        lag = int(name.rsplit("_", 1)[1])
        if lag >= 0:
            raise ValueError(f"date_cutoffs: {name!r} is not a past-year band (the label must stay whole)")
        rules.append((name, lag, datetime.date(2001, month, day).timetuple().tm_yday, month > 2))

    @tf.autograph.experimental.do_not_convert
    def cut(features):
        features = dict(features)
        target = tf.cast(tf.round(tf.cast(features["md_year"], tf.float64)), tf.int64)
        for name, lag, last_day, after_feb in rules:
            x = features[name]
            year = tf.reshape(target, [-1] + [1] * (x.shape.rank - 1)) + lag
            leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
            limit = tf.cast(last_day + tf.cast(leap & after_feb, tf.int64), x.dtype)
            features[name] = tf.where(x > limit, tf.zeros_like(x), x)
        return features

    return cut


def apply_date_cutoffs(dataset, config):
    """Apply config["date_cutoffs"] (see make_date_cutoff_fn); must run BEFORE normalization."""
    cutoffs = config.get("date_cutoffs")
    if not cutoffs:
        return dataset
    return dataset.map(make_date_cutoff_fn(cutoffs), num_parallel_calls=tf.data.AUTOTUNE)


def _stack_time_series(features, input_keys, years):
    grouped_tensors = []
    for year in years:
        year_keys = [k for k in input_keys if k.endswith(f"_{year}")]
        year_tensor = _stack_vars(features, year_keys)
        grouped_tensors.append(year_tensor)

    timeseries_tensor = tf.stack(grouped_tensors, axis=1)
    return timeseries_tensor


def _stack_vars(features, input_keys):
    return tf.stack([features[k] for k in input_keys], axis=-1)


def _combine_output_bands(stacked):
    """Union of the stacked label bands (last axis) into one binary target."""
    combined = tf.reduce_any(tf.cast(stacked, tf.bool), axis=-1)
    return tf.cast(combined, stacked.dtype)


def _single_feature_group_prep(
        example,
        feature_config
):
    example = apply_transforms(example,
                               feature_config['transforms'],
                               feature_config['timesteps']
                               )

    if feature_config['timesteps'] is None or len(feature_config['timesteps']) == 0:
        inputs_w_time = feature_config['feature_names']
    else:
        inputs_w_time = [f"{k}_{ts}" for k in feature_config['feature_names'] for ts in feature_config['timesteps']]
    all_inputs = {name: example[name] for name in inputs_w_time}

    if feature_config['stack_timesteps']:
        all_inputs = _stack_time_series(all_inputs, inputs_w_time, feature_config['timesteps'])
    else:
        all_inputs = _stack_vars(all_inputs, inputs_w_time)

    return all_inputs


def _to_tuple_transform(
    example: Dict,
    input_feature_config: dict,
    output_feature_config: dict,
    label_mask_key: Optional[str] = None,
):
    inputs = {}
    for feat_group in input_feature_config.keys():
        inputs[feat_group] = _single_feature_group_prep(
            example,
            input_feature_config[feat_group]
        )
    outputs = _combine_output_bands(
        _single_feature_group_prep(example, output_feature_config))
    if label_mask_key is not None:
        outputs = region_mask.apply_to_labels(outputs, example[label_mask_key])
    return inputs, outputs

def select_bands_transform(
    dataset: tf.data.Dataset,
    input_feature_config: dict,
    output_feature_config: dict,
    label_mask_key: Optional[str] = None,
) -> tf.data.Dataset:
    """Map feature dicts to (inputs_dict, label) using the input/output feature configs.

    label_mask_key: feature holding a region mask; labels outside it become region_mask.IGNORE."""
    def select_fn(example):
        return _to_tuple_transform(example, input_feature_config, output_feature_config,
                                   label_mask_key=label_mask_key)

    return dataset.map(select_fn, num_parallel_calls=tf.data.AUTOTUNE)


def _remove_unshared_features(datasets):
    """Restrict every dataset to the feature keys they all share."""
    if not datasets:
        return datasets

    shared_keys = None
    for ds in datasets:
        batch_keys = set(ds.element_spec.keys())
        if shared_keys is None:
            shared_keys = batch_keys
        else:
            shared_keys = shared_keys.intersection(batch_keys)

    if shared_keys is None:
        raise ValueError("Could not determine feature keys from datasets")

    filtered_datasets = []
    for ds in datasets:
        def filter_features(features):
            return {k: v for k, v in features.items() if k in shared_keys}
        filtered_ds = ds.map(filter_features, num_parallel_calls=tf.data.AUTOTUNE)
        filtered_datasets.append(filtered_ds)

    return filtered_datasets

def merge_datasets(
    datasets: List[tf.data.Dataset],
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """Sample examples across datasets (shared features only), seeded if `seed` is set."""
    if not datasets:
        raise ValueError("Must provide at least one dataset to merge")
    datasets = _remove_unshared_features(datasets)
    return tf.data.Dataset.sample_from_datasets(datasets, seed=seed)


def build_merged_dataset(
        data_dirs,
        tfrecord_pattern,
        shuffle=True,
        batch_size=4,
        seed=None,
        ):
    datasets = []
    for data_dir in data_dirs:
        ds = dataset_from_dir(
            data_dir,
            tfrecord_pattern=tfrecord_pattern,
            batch_size=batch_size,
            shuffle=False, # Shuffling will occur with overall dataset
            seed=seed,
        )
        datasets.append(ds)

    merged = merge_datasets(datasets, seed=seed)

    if shuffle:
        merged = merged.shuffle(buffer_size=128, seed=seed)

    return merged

