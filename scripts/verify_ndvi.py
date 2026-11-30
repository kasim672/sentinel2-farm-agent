"""Verify clear-sky-aware selection produces real NDVI numbers for demo_pivot_01.

Writes the NDVIStats + provenance for two dates to docs/ndvi_verified.json.

Run:  PYTHONPATH=. python scripts/verify_ndvi.py
"""

from __future__ import annotations

import json
from pathlib import Path

from agent.schemas import NDVIStats, ToolError
from tools import tools

FARMS = {"aljawf_cand_001": (38.27472, 30.043299), "aljawf_cand_005": (38.289821, 30.04278)}
DATES = ["2023-05-15", "2023-08-15"]
OUT = Path(__file__).resolve().parent.parent / "docs" / "ndvi_verified.json"


def main():
    out = {"source": "data/farm_catalogue/aljawf_candidates_2023.geojson (UNREVIEWED candidates)", "farms": {}}
    for fid, (lon, lat) in FARMS.items():
        out["farms"][fid] = {"lon": lon, "lat": lat, "results": {}}
        for d in DATES:
            entry = {}
            for scope in ("farm", "window"):
                r = tools.calculate_ndvi_statistics(lon, lat, d, scope=scope)
                if isinstance(r, NDVIStats):
                    entry[scope] = {"status": "ok", "ndvi": r.model_dump()}
                    print(fid, d, scope, f"mean={r.mean:.3f} n={r.valid_pixel_count} actual={r.provenance.actual_date}")
                elif isinstance(r, ToolError):
                    entry[scope] = {"status": "error", "code": r.code, "message": r.message}
                    print(fid, d, scope, "ERROR", r.code)
            out["farms"][fid]["results"][d] = entry
    OUT.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
