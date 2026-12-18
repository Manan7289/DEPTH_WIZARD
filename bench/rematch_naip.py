"""Re-fetch each benchmark site's NAIP photo from the year closest to its LiDAR year.

fetch_site.py takes the newest NAIP and the newest LiDAR independently, which left 3-13 year gaps
(Kansas 2023 photo vs 2010 LiDAR) and made towers, forests and construction disagree with the reference.
This keeps the LiDAR layers as they are and swaps naip.tif for the closest-year photo that covers the box
(ties go to the earlier year). The previous photo is kept as naip_latest.tif and noted in site.json.

  python bench/rematch_naip.py            # all sites
  python bench/rematch_naip.py --dry-run  # only print the choice
"""
import argparse, glob, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(__file__))
import fetch_site as F

ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--sites", default="")
a = ap.parse_args()
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "sites", "*", "site.json"))):
    d = json.load(open(f)); n = d["name"]; folder = os.path.dirname(f)
    if a.sites and n not in a.sites.split(","): continue
    bb = d["bbox"]; ly = int(d["layers"]["lidar_dsm"]["date"][:4])
    if "naip_latest" in d["layers"]:
        print(f"{n}: already matched ({d['layers']['naip']['date'][:4]})"); continue
    cands = F.covering(F.search("naip", bb), bb)
    best = min(cands, key=lambda it: (abs(int(it["properties"]["datetime"][:4]) - ly), it["properties"]["datetime"]))
    cur = d["layers"]["naip"]; ny = int(best["properties"]["datetime"][:4])
    print(f"{n}: lidar {ly}, photo {cur['date'][:4]} -> {ny} ({best['id']})")
    if a.dry_run or best["id"] == cur["item"]: continue
    shutil.move(f"{folder}/naip.tif", f"{folder}/naip_latest.tif")
    new = dict(item=best["id"], date=best["properties"]["datetime"], year_gap_to_lidar=abs(ny - ly),
               **F.crop(best["assets"]["image"]["href"], "naip", bb, f"{folder}/naip.tif", bands=[1, 2, 3]))
    d["layers"]["naip_latest"] = cur; d["layers"]["naip"] = new
    json.dump(d, open(f, "w"), indent=1)
