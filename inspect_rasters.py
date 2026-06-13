#!/usr/bin/env python3
"""
Quick inspector: what does boundaries.tif actually contain?
Checks band count, value range, and saves a full village-level view.
"""
import sys
from pathlib import Path
import numpy as np
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(exist_ok=True)

def main(village_dir='data/malatavadi_kolhapur'):
    bnd_path = Path(village_dir) / 'boundaries.tif'
    img_path = Path(village_dir) / 'imagery.tif'

    print('=== boundaries.tif ===')
    with rasterio.open(bnd_path) as src:
        print(f'  CRS     : {src.crs}')
        print(f'  Shape   : {src.height} x {src.width}')
        print(f'  Bands   : {src.count}')
        print(f'  Res     : {src.res}')
        print(f'  Dtype   : {src.dtypes}')
        for b in range(1, src.count + 1):
            d = src.read(b)
            print(f'  Band {b}  : min={d.min():.4f}  max={d.max():.4f}  '
                  f'mean={d.mean():.4f}  nonzero={np.count_nonzero(d)}/'
                  f'{d.size}  ({100*np.count_nonzero(d)/d.size:.1f}%)')
        # Save overview
        d = src.read(1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(d, cmap='hot')
        axes[0].set_title(f'boundaries.tif band 1\n(full village, {src.width}×{src.height})')
        axes[0].axis('off')
        # histogram
        axes[1].hist(d.ravel()[d.ravel() > 0], bins=50, color='coral')
        axes[1].set_title('Value distribution (non-zero pixels)')
        axes[1].set_xlabel('Pixel value')
        axes[1].set_ylabel('Count')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / '06_boundary_raster_overview.png', dpi=100)
        plt.close()
        print(f'\n  Saved overview → output/06_boundary_raster_overview.png')

    print('\n=== imagery.tif ===')
    with rasterio.open(img_path) as src:
        print(f'  CRS     : {src.crs}')
        print(f'  Shape   : {src.height} x {src.width}')
        print(f'  Bands   : {src.count}')
        print(f'  Res     : {src.res}')
        print(f'  Dtype   : {src.dtypes}')

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data/malatavadi_kolhapur')
