"""Operational targets-only export: full-year burn bands with the EARLIEST burn DOY, for the gamma panel.

Same bands and names as geebeam_targets_only.py (<prefix>_<year>), on the v3 grid shared
with geebeam_cutoff_463m.py (same chips and md_ids). The old export kept the LATEST DOY,
so a pixel burned before and after a cutoff looked post-cutoff; with the earliest DOY,
`0 < DOY <= cutoff.cutoff_doy(source, y + 1)` is exactly the burn known at issue for
target y + 1. As a burned/unburned mask this equals `> 0` of the dynamic export's cut
`_-1` bands (cut before a max there); the DOY values themselves differ.

    python geebeam_targets_cutoff_463m.py [beam/dataflow args]
"""

import logging

import ee
import google

import geebeam

DF_PROJECT_ID = google.auth.default()[1]
EE_PROJECT_ID = 'tropics-woodwell'

# Grid: v3 (and geebeam_cutoff_463m.py / geebeam_static_463m.py)
PIXEL_M = 463.312716528
PATCH_SIZE = 128
ALIGN_TRANSFORM = [PIXEL_M, 0.0, -20015109.354, 0.0, -PIXEL_M, 10007554.677]

LAST_YEAR = 2025

ee.Initialize(project=EE_PROJECT_ID)


# prefix -> (asset, band to select or None, first year); as geebeam_targets_only.py
SOURCES = {
    'BurnDate': ('MODIS/061/MCD64A1', 'BurnDate', 2000),
    'viirs_snpp': ('projects/mmacedo-reservoirid/assets/viirs_snpp_archive_msgrid', None, 2013),
    'viirs_noaa20': ('projects/mmacedo-reservoirid/assets/viirs_noaa20_archive_msgrid', None, 2018),
    'mod14': ('projects/mmacedo-reservoirid/assets/mod14_archive_msgrid', None, 2002),
    'aqua': ('projects/mmacedo-reservoirid/assets/mod14_aqua_archive_msgrid', None, 2002),
    'terra': ('projects/mmacedo-reservoirid/assets/mod14_terra_archive_msgrid', None, 2000),
    'BurnDate_viirs': ('NASA/VIIRS/002/VNP64A1', 'Burn_Date', 2013),
}


def burn_year(asset, band, y):
    """Annual earliest burn DOY (0 = no burn); non-positive values masked so they can't win the min."""
    col = ee.ImageCollection(asset)
    if band is not None:
        col = col.select(band)
    col = col.filter(ee.Filter.calendarRange(y, y, 'year'))
    return col.map(lambda im: im.updateMask(im.gt(0))).min().unmask()


im_list = [burn_year(asset, band, y).rename(f'{prefix}_{y}')
           for prefix, (asset, band, start) in SOURCES.items()
           for y in range(start, LAST_YEAR + 1)]


if __name__ == '__main__':
    logging.getLogger().setLevel(logging.INFO)
    geebeam.grid_and_run_pipeline(
        image_list=im_list,
        project=EE_PROJECT_ID,
        dataflow_project=DF_PROJECT_ID,
        crs="SR-ORG:6974",
        align_transform=ALIGN_TRANSFORM,
        patch_size=PATCH_SIZE,  # Pixel dimensions in each direction
        stride=PATCH_SIZE,
        tile_coverage='intersect',
        validation_ratio=0.0,  # Fraction to select as validation data
        output_type='tfrecord',
        output_path='gs://woodwell-aic-fire-risk/data/fullgrid_v5/targets_only',
        sampling_region='../data/Limites_RAISG_2025/Lim_Raisg.shp',
#         output_type='tiff',
#         output_path='./local_test/targets_only/',
#         sampling_region='../data/municipios/santarem_PA_BR.shp',
    )
