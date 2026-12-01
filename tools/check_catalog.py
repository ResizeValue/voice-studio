"""Print what the Models tab would show: catalog source, GPU profile and each pack's state.

    python tools/check_catalog.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio.api import Api  # noqa: E402


def main() -> None:
    api = Api()
    catalog = api.catalog()
    print("source:", catalog["source"], "|", catalog.get("offline_reason") or "")
    print("gpus:", catalog["gpus"], "| profile:", catalog["profile"], "| free:", round(catalog["free_bytes"] / 1e9, 1), "GB")
    for item in catalog["items"]:
        print(f"  {item['id']:28} {item['state']:10} recommended={item['recommended']}")
    api._shutdown()


if __name__ == "__main__":
    main()
