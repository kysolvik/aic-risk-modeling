"""Export a cloud-masked Landsat 8/9 true-colour composite for a few chips, on the chip grid.

For figure underlays (make_factored_terms_figure.py --chips_only --rgb_dir): one GeoTIFF per
chip, rgb_<x>-<y>.tif, bands SR_B4/SR_B3/SR_B2 (red, green, blue) as surface reflectance x 1e4
(int16, 0 = no data), in the MODIS sinusoidal CRS at 463.3127/16 = 28.96 m, so each 128-px chip
is exactly 2048 x 2048 px and overlays the label/term rasters without resampling.
Chip centres are the <x>-<y> in the terms_/mask_ file names (centre, as predict.core writes them).
Needs an environment with earthengine-api (e.g. the geebeam one).

Usage: python export_chip_rgb.py --chips " -7982415.0,-801067.6875" " -7092854.5,800141.0625" \
           [--start 2024-06-01 --end 2024-09-30] [--bucket B --prefix P] [--dry_run]
       (leading space keeps argparse from reading a negative coordinate as a flag)
Then:  gsutil cp gs://<bucket>/<prefix>/rgb_*.tif out/chip_rgb/2024/
"""

import argparse

import ee

EE_PROJECT_ID = 'tropics-woodwell'
CRS = 'SR-ORG:6974'
PX = 463.31271652799256        # label-grid pixel (out/label_mosaics_v3p_union4/label_*.tif)
CHIP_PX = 128
SUB = 16                       # Landsat-scale subdivision of a label pixel
LANDSAT = ['LANDSAT/LC08/C02/T1_L2', 'LANDSAT/LC09/C02/T1_L2']


def landsat_rgb(start, end, region):
    def prep(img):
        qa = img.select('QA_PIXEL')
        # bits 1 dilated cloud, 3 cloud, 4 cloud shadow, 5 snow
        clear = qa.bitwiseAnd(0b111010).eq(0)
        sr = img.select(['SR_B4', 'SR_B3', 'SR_B2']).multiply(2.75e-5).add(-0.2)
        return sr.updateMask(clear)
    col = ee.ImageCollection(LANDSAT[0]).merge(ee.ImageCollection(LANDSAT[1]))
    col = col.filterDate(start, end).filterBounds(region).map(prep)
    return col, col.median().multiply(1e4).round().clamp(1, 32767).toInt16().unmask(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--chips', nargs='+', required=True, help="'x,y' chip centres (sinusoidal m)")
    ap.add_argument('--start', default='2024-06-01', help='composite window start (inclusive)')
    ap.add_argument('--end', default='2024-09-30', help='composite window end (exclusive)')
    ap.add_argument('--bucket', default='woodwell-aic-fire-risk')
    ap.add_argument('--prefix', default='data/chip_rgb/2024')
    ap.add_argument('--dry_run', action='store_true', help='print the tasks, start nothing')
    a = ap.parse_args()

    ee.Initialize(project=EE_PROJECT_ID)
    s = PX / SUB
    n = CHIP_PX * SUB
    for spec in a.chips:
        x, y = (float(v) for v in spec.split(','))
        x0, y1 = x - CHIP_PX / 2 * PX, y + CHIP_PX / 2 * PX      # top-left corner
        region = ee.Geometry.Rectangle([x0, y1 - CHIP_PX * PX, x0 + CHIP_PX * PX, y1],
                                       proj=CRS, geodesic=False)
        col, img = landsat_rgb(a.start, a.end, region)
        name = f'rgb_{spec.strip().replace(",", "-")}'
        print(f'{name}: {col.size().getInfo()} Landsat scenes {a.start}..{a.end} '
              f'-> gs://{a.bucket}/{a.prefix}/{name}.tif ({n}x{n})')
        task = ee.batch.Export.image.toCloudStorage(
            image=img, description=f'chip_{name}'.replace('.', '_')[:100], bucket=a.bucket,
            fileNamePrefix=f'{a.prefix}/{name}', region=region, crs=CRS,
            crsTransform=[s, 0, x0, 0, -s, y1], maxPixels=1e9, fileFormat='GeoTIFF')
        if not a.dry_run:
            task.start()
            print(f'  started task {task.id}')


if __name__ == '__main__':
    main()
