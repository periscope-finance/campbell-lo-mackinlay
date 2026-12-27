"""DB loaders. The DB is the only store; nothing is staged locally."""

import os
import warnings

import pandas as pd
import psycopg2

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy", category=UserWarning)


def connect():
    uri = os.environ.get("PERISCOPE_DB_URI")
    if not uri:
        raise RuntimeError("PERISCOPE_DB_URI is not set (source research-toolkit/.env)")
    return psycopg2.connect(uri)


def load_daily(tickers, start=None, end=None, cols=("open", "high", "low", "close", "volume")):
    """SIP daily bars, one DataFrame per field would waste round trips; returns long frame."""
    cols_sql = ", ".join(f'"{c}"' for c in cols)
    q = f"""SELECT ticker, d, {cols_sql} FROM prices.daily_price
            WHERE ticker = ANY(%s)"""
    params = [list(tickers)]
    if start:
        q += " AND d >= %s"
        params.append(start)
    if end:
        q += " AND d <= %s"
        params.append(end)
    q += " ORDER BY ticker, d"
    with connect() as conn:
        return pd.read_sql(q, conn, params=params)


def pivot_close(df):
    return df.pivot(index="d", columns="ticker", values="close").sort_index()


def load_commodity(symbol, start=None, end=None):
    q = "SELECT d, price FROM prices.commodity WHERE symbol = %s"
    params = [symbol]
    if start:
        q += " AND d >= %s"
        params.append(start)
    if end:
        q += " AND d <= %s"
        params.append(end)
    q += " ORDER BY d"
    with connect() as conn:
        df = pd.read_sql(q, conn, params=params)
    return df.set_index("d")["price"].sort_index()


def load_futures(symbols, start=None, end=None):
    q = """SELECT symbol, ts_event::date AS d, open, high, low, close, volume
           FROM databento.ohlcv_1d WHERE symbol = ANY(%s)"""
    params = [list(symbols)]
    if start:
        q += " AND ts_event >= %s"
        params.append(start)
    if end:
        q += " AND ts_event <= %s"
        params.append(end)
    q += " ORDER BY symbol, ts_event"
    with connect() as conn:
        return pd.read_sql(q, conn, params=params)


def stock_universe(exclude_etfs=True):
    """All tickers with price rows. NOTE: no delisted history (all tickers
    active), so any universe drawn here carries survivorship bias."""
    q = """SELECT t.ticker FROM prices.ticker t
           WHERE EXISTS (SELECT 1 FROM prices.daily_price p WHERE p.ticker = t.ticker)"""
    if exclude_etfs:
        q += " AND t.name NOT ILIKE '%etf%' AND t.name NOT ILIKE '%etn%'"
        q += " AND t.name NOT ILIKE '%proshares%' AND t.name NOT ILIKE '%direxion%'"
        q += " AND t.name NOT ILIKE '%leveraged%' AND t.name NOT ILIKE '% 2x %'"
        q += " AND t.name NOT ILIKE '% 3x %' AND t.ticker NOT IN ('VIXY','VIXM','UVIX','SVIX')"
    q += " ORDER BY 1"
    with connect() as conn:
        return pd.read_sql(q, conn)["ticker"].tolist()
