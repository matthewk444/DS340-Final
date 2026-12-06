"""Builds app/map.svg: a world map with every country grouped into our regions and continents.

Country shapes: Natural Earth 1:110m countries (public domain), downloaded once.
Each country gets the continent of its region in src/regions.py, so the map shows
exactly the grouping the models use (e.g. Russia and Central Asia are in Europe,
because they are in our Eastern Europe region). Countries not in any region stay gray.

The page colors only the top continent, each of its regions shaded by the region's
probability (darkest = most likely), and moves the pin to the most likely region.
map.svg is committed, so the app works offline; re-run only to change the map.

Run (from the repo root):  .venv/bin/python -m app.make_map
"""
import json
import urllib.request
from pathlib import Path

from src.continents import CONTINENTS
from src.regions import REGIONS, region_of

URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
       "geojson/ne_110m_admin_0_countries.geojson")
OUT = Path(__file__).parent / "map.svg"

# Plain longitude/latitude grid, cut at 56°S (no Antarctica) and 84°N
SCALE, TOP, BOTTOM = 2, 84, -56
WIDTH, HEIGHT = 360 * SCALE, (TOP - BOTTOM) * SCALE

# Where the pin goes for each region (longitude, latitude)
PINS = {
    "North America": (-100, 42),
    "Latin America": (-60, -10),
    "Western Europe": (5, 47),
    "Eastern Europe": (38, 54),
    "Middle East & Africa": (20, 6),
    "South Asia": (78, 22),
    "East Asia": (108, 34),
    "Southeast Asia": (113, 2),
    "Oceania": (134, -25),
}

# Natural Earth has no code for these two; use the country they belong to
NO_CODE = {"N. Cyprus": "CY", "Somaliland": "SO"}


def xy(lon, lat):
    return round((lon + 180) * SCALE, 1), round((TOP - lat) * SCALE, 1)


def path(geometry):
    """SVG path for a Polygon or MultiPolygon (outer rings and holes)."""
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    parts = []
    for polygon in polygons:
        for ring in polygon:
            points = [xy(lon, lat) for lon, lat in ring]
            parts.append("M" + "L".join(f"{x:g},{y:g}" for x, y in points) + "Z")
    return "".join(parts)


def main():
    countries = json.load(urllib.request.urlopen(URL))["features"]
    groups = {r: [] for r in REGIONS}   # country paths per region
    groups["none"] = []
    for f in countries:
        p = f["properties"]
        if p["CONTINENT"] == "Antarctica":
            continue
        code = p["ISO_A2_EH"] if p["ISO_A2_EH"] != "-99" else NO_CODE.get(p["NAME"])
        r = region_of(code)
        group = REGIONS[r] if r is not None else "none"
        groups[group].append(f'<path d="{path(f["geometry"])}"><title>{p["NAME"]}</title></path>')
        if group == "none":
            print("not in any region:", p["NAME"], code)

    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}">']
    lines.append(f'<g class="none">{"".join(groups["none"])}</g>')
    for continent, regions in CONTINENTS.items():
        lines.append(f'<g class="continent" data-name="{continent}">')
        for region in regions:
            x, y = xy(*PINS[region])
            lines.append(f'  <g class="region" data-name="{region}" data-pin="{x},{y}">{"".join(groups[region])}</g>')
        lines.append("</g>")
    # the pin: a map marker with its tip at (0, 0); the page moves it to the top region
    lines.append('<g id="pin" style="display:none"><path d="M0,0C-6,-13 -16,-20 -16,-31A16,16 0 1,1 16,-31'
                 'C16,-20 6,-13 0,0Z" fill="#1f1f1f" stroke-width="2"/><circle cy="-31" r="6" fill="#fff"/></g>')
    lines.append("</svg>")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1000:.0f} kB)")


if __name__ == "__main__":
    main()
