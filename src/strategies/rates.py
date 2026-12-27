"""FRED Treasury yields via fredgraph CSV (official FRED endpoint).

Estate substitution: the book uses CRSP/Ibbotson 1962-1994; ours = FRED
DGS3MO/DGS2/DGS5/DGS10 daily 2018-2026 aligned to the panel calendar.
"""

import pandas as pd


def load_fred(series_id, start="2018-01-01"):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    df = pd.read_csv(url, parse_dates=["observation_date"])
    df.columns = ["date", series_id]
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df.set_index("date")[series_id].dropna()


def load_yields(index):
    out = {}
    for sid in ("DGS3MO", "DGS2", "DGS5", "DGS10"):
        s = load_fred(sid)
        out[sid] = s.reindex(index, method="ffill")
    df = pd.DataFrame(out)
    df["spread_10y3m"] = df["DGS10"] - df["DGS3MO"]
    return df
