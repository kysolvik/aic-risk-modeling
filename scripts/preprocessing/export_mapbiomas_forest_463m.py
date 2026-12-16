"""Export MapBiomas Amazonia (collection 6) forest fraction per year on the 463 m label grid.

Same forest definition as the model input band im_forest_* (geebeam_ali_inputs.py): class < 10,
reduceResolution mean to the MODIS sinusoidal grid. One GeoTIFF per year, uint8 percent forest
(0-100), 255 = outside MapBiomas coverage. Grid = out/label_mosaics_v3p_union4/label_*.tif exactly
(8704 x 7424 px), so the rasters drop onto the label / prediction mosaics without resampling.
Needs an environment with earthengine-api (e.g. the geebeam one).
Usage: python export_mapbiomas_forest_463m.py [--years 2012-2023] [--bucket B --prefix P] [--dry_run]
Then:  gsutil -m cp gs://<bucket>/<prefix>/forest_*.tif out/forest_mapbiomas_463m/tiles/
       python scripts/preprocessing/merge_forest_tiles.py out/forest_mapbiomas_463m/tiles
(EE splits each year into forest_<year><row>-<col>.tif tiles despite fileDimensions.)"""

import argparse

import ee

EE_PROJECT_ID = 'tropics-woodwell'
MAPBIOMAS = 'projects/mapbiomas-public/assets/amazon/lulc/collection6/mapbiomas_collection60_integration_v1'
CRS = 'SR-ORG:6974'
# transform + size of out/label_mosaics_v3p_union4/label_2024.tif
CRS_TRANSFORM = [463.31271652799256, 0.0, -8842323.0, 0.0, -463.31271652799256, 1126313.25]
WIDTH, HEIGHT = 8704, 7424
NODATA = 255


def years_arg(s):
    lo, _, hi = s.partition('-')
    return list(range(int(lo), int(hi or lo) + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--years', type=years_arg, default=years_arg('2012-2023'),
                    help='MapBiomas years (collection 6 ends at 2023)')
    ap.add_argument('--bucket', default='woodwell-aic-fire-risk')
    ap.add_argument('--prefix', default='data/forest_mapbiomas_463m')
    ap.add_argument('--dry_run', action='store_true', help='print the tasks, start nothing')
    a = ap.parse_args()

    ee.Initialize(project=EE_PROJECT_ID)
    lulc = ee.Image(MAPBIOMAS)
    region = ee.Geometry.Rectangle(
        [CRS_TRANSFORM[2], CRS_TRANSFORM[5] + HEIGHT * CRS_TRANSFORM[4],
         CRS_TRANSFORM[2] + WIDTH * CRS_TRANSFORM[0], CRS_TRANSFORM[5]],
        proj=CRS, geodesic=False)
    for y in a.years:
        frac = lulc.select(f'classification_{y}').lt(10).reduceResolution('mean', maxPixels=400)
        img = frac.multiply(100).round().toUint8().unmask(NODATA).rename(f'forest_{y}')
        name = f'forest_{y}'
        task = ee.batch.Export.image.toCloudStorage(
            image=img, description=f'mapbiomas_{name}_463m', bucket=a.bucket,
            fileNamePrefix=f'{a.prefix}/{name}', region=region, crs=CRS,
            crsTransform=CRS_TRANSFORM, maxPixels=1e10, fileFormat='GeoTIFF',
            fileDimensions=[WIDTH, HEIGHT])    # one file per year (both multiples of 256)
        print(f'gs://{a.bucket}/{a.prefix}/{name}.tif')
        if not a.dry_run:
            task.start()
            print(f'  started task {task.id}')


if __name__ == '__main__':
    main()
