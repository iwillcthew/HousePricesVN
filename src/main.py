"""Collect listing fields from publicly accessible pages."""

import argparse
from pathlib import Path
from time import sleep

import pandas as pd
import requests

from Module01 import extract_property_info, listing_urls


PAGE_URL = "https://alonhadat.com.vn/can-ban-nha-quang-ninh-t49/trang-{}.htm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.pages < 1:
        parser.error("--pages must be at least 1")

    with requests.Session() as session:
        links = {}
        for page in range(1, args.pages + 1):
            links.update(dict.fromkeys(listing_urls(session, PAGE_URL.format(page))))
            sleep(2)

        records = []
        for index, url in enumerate(links, start=1):
            print(f"{index}/{len(links)}", flush=True)
            fields = extract_property_info(session, url)
            if fields:
                records.append(fields)
            sleep(2)

    listings = pd.DataFrame(records)
    if args.out is None:
        print(listings)
    else:
        listings.to_csv(args.out, sep=";", index=False)


if __name__ == "__main__":
    main()
