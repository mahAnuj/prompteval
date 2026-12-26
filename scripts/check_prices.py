"""Check the bundled prices against OpenAI's and Anthropic's own pricing pages.

    uv run python scripts/check_prices.py            # report only
    uv run python scripts/check_prices.py --write    # and date what matched

Exits 1, writing nothing, when a price differs from the provider's page or a
page can't be read. A model on the page that the catalog lacks is reported, not
an error: the catalog's sources usually add a new model within days.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from prompteval.cost import provider_pages
from prompteval.cost.catalog import dump_catalog
from prompteval.cost.provider_pages import (
    PAGES,
    Price,
    check_catalog,
    stamp_catalog,
    stamp_table,
)

COST = Path(__file__).parent.parent / "src" / "prompteval" / "cost"


def main(argv: list[str] | None = None, cost: Path = COST) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--write", action="store_true", help="date the prices that matched")
    write = parser.parse_args(argv).write
    catalog, table = cost / "catalog.json", cost / "pricing.yaml"
    raw = json.loads(catalog.read_text())
    today = datetime.now(UTC).date().isoformat()

    pages: dict[str, dict[str, Price]] = {}
    checks = []
    for page in PAGES:
        try:
            pages[page.url] = provider_pages.fetch_page(page)
        except (OSError, ValueError) as err:
            print(f"ERROR {page.url}: {err}")
            return 1
        check = check_catalog(raw, page, pages[page.url])
        checks.append(check)
        print(f"{page.url}: {len(check.matched)} match, {len(check.wrong)} differ")
        if check.missing:
            print(f"  not in the catalog: {', '.join(check.missing)}")

    text, wrong = stamp_table(table.read_text(), pages, today)
    bad = [("catalog.json", *w) for c in checks for w in c.wrong]
    bad += [("pricing.yaml", *w) for w in wrong]
    for where, model, ours, theirs in bad:
        print(f"ERROR {where} {model}: ours {ours}, the provider's page {theirs}")
    if bad:
        return 1
    if write:
        catalog.write_text(dump_catalog(stamp_catalog(raw, checks, today)))
        table.write_text(text)
        print(f"Dated {sum(len(c.matched) for c in checks)} catalog prices {today}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
