"""Check how current every input source is, to set the per-source cutoff table.

Read-only: lists image dates / years per Earth Engine source and the last
published month of each NOAA climate index. Run it when choosing cutoffs and
again right before an operational export (issue date Oct 31 of Y-1).

    python scripts/preprocessing/check_source_lag.py [--since 2025-01-01] [--out out/lag_check.json]

For time series sources it reports the last image start/end and the months of
the window that have no image at all (gaps), so a missing month inside the
cutoff window is visible before an export crashes on it.
"""

import argparse
import datetime
import json
import os

import ee

from aic_risk_modeling.preprocess import download_clim_indices

EE_PROJECT_ID = 'tropics-woodwell'

# name -> asset. Cadence only shapes the report.
TIME_SERIES = {
    'mcd64a1': ('MODIS/061/MCD64A1', 'monthly'),
    'vnp64a1': ('NASA/VIIRS/002/VNP64A1', 'monthly'),
    'viirs_snpp': ('projects/mmacedo-reservoirid/assets/viirs_snpp_archive_msgrid', 'archive'),
    'viirs_noaa20': ('projects/mmacedo-reservoirid/assets/viirs_noaa20_archive_msgrid', 'archive'),
    'mod14': ('projects/mmacedo-reservoirid/assets/mod14_archive_msgrid', 'archive'),
    'mod14_aqua': ('projects/mmacedo-reservoirid/assets/mod14_aqua_archive_msgrid', 'archive'),
    'mod14_terra': ('projects/mmacedo-reservoirid/assets/mod14_terra_archive_msgrid', 'archive'),
    'mod13a2': ('MODIS/061/MOD13A2', '16-day'),
    'myd13a2': ('MODIS/061/MYD13A2', '16-day'),
    'agera5': ('projects/climate-engine-pro/assets/ce-ag-era5-v2/daily', 'daily'),
    'era5_land': ('ECMWF/ERA5_LAND/MONTHLY_AGGR', 'monthly'),
    'chirps_cwd_amz': ('projects/mmacedo-reservoirid/assets/chirps_amazon_cwd', 'monthly'),
    'chirps_cwd_crd': ('projects/mmacedo-reservoirid/assets/chirps_cerrado_cwd', 'monthly'),
}

ANNUAL = {
    'alphaearth': 'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL',
    'nightlights_v22': 'NOAA/VIIRS/DNB/ANNUAL_V22',
    'landscan': 'projects/sat-io/open-datasets/ORNL/LANDSCAN_GLOBAL',
}

MAPBIOMAS_COUNTRIES = ['brazil', 'peru', 'bolivia', 'colombia', 'ecuador', 'venezuela']
MAPBIOMAS_COUNTRY = 'projects/mapbiomas-public/assets/{}/lulc/v1'
# Country products not (yet) in the EE catalog under MAPBIOMAS_COUNTRY: probed as an Image
# with classification_<year> bands
MAPBIOMAS_ALTERNATES = {
    'colombia': 'projects/mapbiomas-colombia/assets/LULC/COLECCION3/INTEGRACION/COLOMBIA-1',
}
# Annual DOY archives: one image per year, so recency is read from the pixel values
ARCHIVE_REGION = [-80.0, -20.0, -44.0, 10.0]  # lon/lat box around the RAISG Amazon
ARCHIVE_SCALE_M = 5000
MAPBIOMAS_AMAZONIA = ('projects/mapbiomas-public/assets/amazon/lulc/collection6/'
                      'mapbiomas_collection60_integration_v1')
HANSEN_FOLDER = 'projects/earthengine-public/assets/UMD/hansen'

INDICES = ['soi_cpc', 'nino34', 'nino4', 'amo', 'mei', 'tna', 'soi', 'oni']


def _date(ms):
    return datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone.utc).date().isoformat()


def check_time_series(asset, since, today):
    col = ee.ImageCollection(asset).filterDate(since, today.isoformat())
    starts, ends = ee.List([
        col.aggregate_array('system:time_start'),
        col.aggregate_array('system:time_end'),
    ]).getInfo()
    if not starts:
        return {'n_images': 0, 'last_start': None, 'last_end': None, 'missing_months': None}
    months = {_date(s)[:7] for s in starts}
    first = datetime.date.fromisoformat(since)
    wanted, y, m = [], first.year, first.month
    while (y, m) < (today.year, today.month):
        wanted.append(f'{y}-{m:02d}')
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    ends = [e for e in ends if e is not None]
    return {
        'n_images': len(starts),
        'last_start': _date(max(starts)),
        'last_end': _date(max(ends)) if ends else None,
        # Months between `since` and the current month with no image starting in them
        'missing_months': [w for w in wanted if w not in months],
    }


def check_archive(asset, year):
    """Update time and latest day-of-year present in an annual DOY archive's image for `year`."""
    col = ee.ImageCollection(asset).filter(ee.Filter.calendarRange(year, year, 'year'))
    img_id = col.first().get('system:id').getInfo()
    if img_id is None:
        return {'year': year, 'image': None}
    meta = ee.data.getAsset(img_id)
    region = ee.Geometry.Rectangle(ARCHIVE_REGION)
    stats = (ee.Image(img_id).reduceRegion(ee.Reducer.max(), region, ARCHIVE_SCALE_M,
                                           maxPixels=1e10, bestEffort=True).getInfo())
    max_doy = max((v for v in stats.values() if v is not None), default=None)
    latest = (datetime.date(year, 1, 1) + datetime.timedelta(days=int(max_doy) - 1)).isoformat() \
        if max_doy else None
    return {'year': year, 'image': img_id, 'update_time': meta.get('updateTime'),
            'max_doy': max_doy, 'latest_burn_date': latest}


def check_mapbiomas_image(asset):
    bands = ee.Image(asset).bandNames().getInfo()
    years = [int(b.split('_')[-1]) for b in bands if b.split('_')[-1].isdigit()]
    return {'asset': asset, 'max_year': max(years) if years else None}


def check_annual(asset):
    years = ee.ImageCollection(asset).aggregate_array('system:time_start').getInfo()
    return {'years': sorted({int(_date(t)[:4]) for t in years})[-4:]}


def check_mapbiomas_country(country):
    col = ee.ImageCollection(MAPBIOMAS_COUNTRY.format(country))
    info = ee.Dictionary({
        'max_year': col.aggregate_max('year'),
        'collection_ids': col.aggregate_array('collection_id').distinct(),
        'versions': col.aggregate_array('version').distinct(),
    }).getInfo()
    return info


def check_mapbiomas_amazonia():
    bands = ee.Image(MAPBIOMAS_AMAZONIA).bandNames().getInfo()
    return {'max_year': max(int(b.split('_')[-1]) for b in bands)}


def check_hansen():
    assets = ee.data.listAssets({'parent': HANSEN_FOLDER}).get('assets', [])
    return {'versions': sorted(a['id'] for a in assets if 'global_forest_change' in a['id'])[-3:]}


def check_index(name, year):
    """Last month of `year` that download_clim_indices returns without raising."""
    for month in range(12, 0, -1):
        try:
            download_clim_indices(name, year_start=year - 1, year_end=year, last_month=month)
            return {'last_month': f'{year}-{month:02d}'}
        except ValueError:
            continue
    return {'last_month': None}


def _guard(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # report and keep checking the other sources
        return {'error': f'{type(e).__name__}: {e}'[:300]}


def main():
    today = datetime.date.today()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--since', default=f'{today.year - 1}-01-01',
                    help='start of the window checked for gaps (default: Jan 1 of last year)')
    ap.add_argument('--out', default=f'out/lag_check_{today.isoformat()}.json')
    args = ap.parse_args()

    ee.Initialize(project=EE_PROJECT_ID)
    report = {'run_date': today.isoformat(), 'since': args.since,
              'time_series': {}, 'annual': {}, 'mapbiomas': {}, 'indices': {}}

    for name, (asset, cadence) in TIME_SERIES.items():
        if cadence == 'archive':
            r = _guard(check_archive, asset, today.year)
            report['time_series'][name] = {'asset': asset, 'cadence': cadence, **r}
            print(f"{name:<16}{cadence:<9}{r}")
            continue
        r = _guard(check_time_series, asset, args.since, today)
        report['time_series'][name] = {'asset': asset, 'cadence': cadence, **r}
        print(f"{name:<16}{cadence:<9}last start {r.get('last_start')}  last end {r.get('last_end')}  "
              f"missing {r.get('missing_months', r.get('error'))}")

    for name, asset in ANNUAL.items():
        r = _guard(check_annual, asset)
        report['annual'][name] = {'asset': asset, **r}
        print(f"{name:<16}annual   {r}")
    r = _guard(check_hansen)
    report['annual']['hansen'] = r
    print(f"{'hansen':<16}annual   {r}")

    for country in MAPBIOMAS_COUNTRIES:
        r = _guard(check_mapbiomas_country, country)
        report['mapbiomas'][country] = r
        print(f"mapbiomas {country:<10}{r}")
    for country, asset in MAPBIOMAS_ALTERNATES.items():
        r = _guard(check_mapbiomas_image, asset)
        report['mapbiomas'][f'{country}_alt'] = r
        print(f"mapbiomas {country + '_alt':<10}{r}")
    r = _guard(check_mapbiomas_amazonia)
    report['mapbiomas']['amazonia_col6'] = r
    print(f"mapbiomas {'amazonia':<10}{r}")

    for name in INDICES:
        r = _guard(check_index, name, today.year)
        report['indices'][name] = r
        print(f"index {name:<10}{r}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
