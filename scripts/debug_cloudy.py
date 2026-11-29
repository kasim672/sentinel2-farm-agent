"""Debug the ALL_CLOUDY failure for demo_pivot_01.

Prints, for each test date: the chosen STAC item id and cloud cover, the UTM
window bounds, the raster CRS and extent, whether the window falls inside the
raster, the SCL histogram over the window, and the valid-pixel fraction.

Run:  PYTHONPATH=. python scripts/debug_cloudy.py
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from tools import core, stac_data

LON, LAT = 38.250, 30.000
DATES = ["2023-05-15", "2023-11-15"]
WINDOW_KM = 2.0


def dayrange(date_str, pad=5):
    d = datetime.strptime(date_str, "%Y-%m-%d")
    return (d - timedelta(days=pad)).strftime("%Y-%m-%d"), (d + timedelta(days=pad)).strftime("%Y-%m-%d")


def inspect(date_str):
    print("=" * 70)
    print(f"DATE {date_str}")
    s, e = dayrange(date_str)
    items = stac_data.search_items(LON, LAT, s, e, 60.0)
    print(f"  search {s}..{e}: {len(items)} items")
    for it in items:
        print(f"    {it.id}  dt={it.datetime.isoformat()}  cloud={it.properties.get('eo:cloud_cover')}")
    if not items:
        print("  NO ITEMS")
        return
    target = datetime.strptime(date_str, "%Y-%m-%d")
    item = min(items, key=lambda it: abs((it.datetime.replace(tzinfo=None) - target).days))
    print(f"  chosen: {item.id}  cloud={item.properties.get('eo:cloud_cover')}")

    import rasterio
    from rasterio.windows import from_bounds

    href = item.assets["SCL"].href
    with rasterio.open(href) as src:
        print(f"  SCL asset: shape={src.shape} crs={src.crs} res={src.res}")
        print(f"  SCL raster bounds: {tuple(round(b, 1) for b in src.bounds)}")
        bounds = stac_data._utm_window_bounds(LON, LAT, WINDOW_KM, src.crs)
        print(f"  window bounds (UTM): {tuple(round(b, 1) for b in bounds)}")
        rb = src.bounds
        inside = (bounds[0] >= rb.left and bounds[1] >= rb.bottom
                  and bounds[2] <= rb.right and bounds[3] <= rb.top)
        print(f"  window fully inside raster? {inside}")
        win = from_bounds(*bounds, transform=src.transform)
        print(f"  window (col_off,row_off,w,h)="
              f"({win.col_off:.1f},{win.row_off:.1f},{win.width:.1f},{win.height:.1f})")
        scl = src.read(1, window=win)
        print(f"  SCL window shape read: {scl.shape}")
        vals, counts = np.unique(scl, return_counts=True)
        hist = {int(v): int(c) for v, c in zip(vals, counts)}
        print(f"  SCL histogram (class:count): {hist}")
        mask = core.scl_valid_mask(scl)
        print(f"  valid fraction (mask classes 3,8,9,10): {core.valid_pixel_fraction(mask):.3f}")
        print(f"  nodata (class 0) fraction: {float((scl == 0).sum()) / scl.size:.3f}")


if __name__ == "__main__":
    for d in DATES:
        inspect(d)
