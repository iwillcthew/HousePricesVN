"""Parse listing areas and resolve ambiguous dotted numbers using dimensions."""

import pandas as pd


def parse_measurement(values, suffix):
    digits = (values.astype("string").str.strip().str.lower()
              .str.extract(r"^(\d+(?:[.,]\d+)?)\s*" + suffix + r"$", expand=False))
    return pd.to_numeric(digits.str.replace(",", ".", regex=False), errors="coerce").astype(float)


def parse_listing_area(area, width, length):
    text = area.astype("string").str.strip().str.lower()
    decimal = parse_measurement(text, r"m[2²]")
    dotted = text.str.extract(r"^(\d{1,3}\.\d{3})\s*m[2²]$", expand=False)
    grouped = pd.to_numeric(dotted.str.replace(".", "", regex=False), errors="coerce").astype(float)
    width_m = parse_measurement(width, "m")
    length_m = parse_measurement(length, "m")
    rectangle = width_m.where(width_m.gt(0)) * length_m.where(length_m.gt(0))

    # Allow a factor of two because lot geometry can be irregular.
    supports_grouped = grouped.div(rectangle).between(0.5, 2.0)
    supports_decimal = decimal.div(rectangle).between(0.5, 2.0)
    ambiguous = grouped.notna() & grouped.ne(decimal)
    corrected = ambiguous & supports_grouped & ~supports_decimal
    status = pd.Series("unambiguous", index=area.index)
    status.loc[decimal.isna()] = "unparsed"
    status.loc[ambiguous] = "dimensions_inconclusive"
    status.loc[ambiguous & rectangle.isna()] = "dimensions_missing"
    status.loc[ambiguous & supports_decimal & ~supports_grouped] = "decimal_supported"
    status.loc[corrected] = "thousands_confirmed"
    return pd.DataFrame({
        "old_area_m2": decimal, "area_m2": decimal.where(~corrected, grouped),
        "width_m": width_m, "length_m": length_m, "rectangle_m2": rectangle, "status": status,
    })
