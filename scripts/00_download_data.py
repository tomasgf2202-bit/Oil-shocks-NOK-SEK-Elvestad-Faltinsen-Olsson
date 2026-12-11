from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import RAW  # noqa: E402

FRED = ["CPIAUCSL", "DCOILBRENTEU", "EXNOUS", "EXSDUS", "EXUSEU", "IGREA", "IR3TIB01NOM156N", "IR3TIB01SEM156N",
        "MCOILBRENTEU", "NBAUBIS", "NBCABIS", "PNGASEUUSDM", "RNNOBIS", "RNSEBIS", "VIXCLS"]
FILES = {f"fred/{s}.csv": f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}" for s in FRED}
FILES |= {
    "other/gpr_monthly.xls": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
    "other/bex_indices_20261005.xlsx": "https://www.nancyxu.net/_files/ugd/efd0b7_0a8d3633a3ad4be7b8f536261e500250.xlsx"
                                       "?dn=BEX_Indices_20261005.xlsx",
    "other/cpb_wtm_2026m08.xlsx": "https://www.cpb.nl/system/files/cpbmedia/CPB-world-trade-monitor-august-2026.xlsx",
}


def fetch(url: str) -> bytes:
    fred = "fred.stlouisfed.org" in url
    # FRED drops connections that send a custom User-Agent; the other sites want one
    headers = {} if fred else {"User-Agent": "oil-shocks-nok-sek replication package"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as resp:
            return resp.read()
    except OSError:
        if not fred:
            raise
        # on one of our machines FRED stalled Python while plain curl worked
        return subprocess.run(["curl", "-sSfL", "-m", "120", url], capture_output=True, check=True).stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="download again and replace existing files")
    ap.add_argument("--list", action="store_true", help="list the files and stop")
    a = ap.parse_args()
    if a.list:
        for rel, url in FILES.items():
            print(f"{rel:36s} {url}")
        return 0
    failed = []
    for rel, url in FILES.items():
        dst = RAW / rel
        if dst.exists() and not a.force:
            print(f"kept        {rel}")
            continue
        try:
            body = fetch(url)
        except Exception as e:  # noqa: BLE001 - report every failure, then go on
            print(f"FAILED      {rel}: {e}")
            failed.append(rel)
            continue
        if rel.startswith("fred/") and not body.startswith(b"observation_date"):
            print(f"FAILED      {rel}: FRED did not return a CSV")
            failed.append(rel)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(body)
        print(f"downloaded  {rel} ({len(body) / 1e3:.0f} kB)")
    if failed:
        print(f"\n{len(failed)} file(s) failed; download them by hand from the URLs in --list and save them under "
              f"{RAW} with the names shown.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
