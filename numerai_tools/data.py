"""Functional helpers for building additive Yahoo Finance (yfinance) datasets for Numerai.

Attribution and modification notice (Apache License, Version 2.0):
Parts of this module (incremental Parquet date-range tracking, timezone start-date
filtering, holiday lookback alignment, RSI, SMA, percentage change, and cross-sectional
quintile lag/diff feature generation) are adapted from openSignals
(https://github.com/councilofelders/opensignals), originally authored by Jordi Villar
under the Apache License, Version 2.0. Those components have been rewritten by Numerai
as standalone, stateless functions targeting Numerai's ``numerai_ticker`` + ``date``
schema, pandas 2/3 compatibility, and ``yfinance``. See the ``NOTICE`` file for the
full license text and attribution.
"""

from __future__ import annotations

import datetime as dt
import logging
import pathlib
import time
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DateLike = Union[str, dt.date, dt.datetime, pd.Timestamp]
PathLike = Union[str, pathlib.Path]

CHUNK_PREFIX = "yfinance_"

OHLCV_COLUMNS: Tuple[str, ...] = (
    "date",
    "numerai_ticker",
    "yahoo_ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
)

# Mapping from ISO 3166-1 alpha-2 country code (suffix of ``numerai_ticker``)
# to the primary Yahoo Finance exchange suffix.
YAHOO_EXCHANGE_SUFFIXES: Dict[str, str] = {
    "AE": ".AE",
    "AT": ".VI",
    "AU": ".AX",
    "BE": ".BR",
    "BR": ".SA",
    "CA": ".TO",
    "CH": ".SW",
    "CL": ".SN",
    "CO": ".CL",
    "CZ": ".PR",
    "DE": ".DE",
    "DK": ".CO",
    "EG": ".CA",
    "ES": ".MC",
    "FI": ".HE",
    "FR": ".PA",
    "GB": ".L",
    "GR": ".AT",
    "HK": ".HK",
    "HU": ".BD",
    "ID": ".JK",
    "IE": ".IR",
    "IL": ".TA",
    "IT": ".MI",
    "JP": ".T",
    "KR": ".KS",
    "MX": ".MX",
    "MY": ".KL",
    "NL": ".AS",
    "NO": ".OL",
    "NZ": ".NZ",
    "PH": ".PS",
    "PL": ".WA",
    "PT": ".LS",
    "QA": ".QA",
    "SE": ".ST",
    "SG": ".SI",
    "TR": ".IS",
    "TW": ".TW",
    "US": "",
    "ZA": ".JO",
}

# Secondary Yahoo Finance exchange suffixes tried when the initial symbol
# returns no bars (e.g. KOSDAQ in Korea and TPEx in Taiwan).
YAHOO_FALLBACK_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    "KR": (".KQ",),
    "TW": (".TWO",),
}


def _to_timestamp(value: DateLike) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        # Preserve the exchange-local wall-clock date instead of shifting to UTC.
        ts = ts.tz_localize(None)
    return ts.normalize()


def _to_naive_date_ns(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        # Preserve exchange-local wall-clock calendar dates (e.g. Asia/Tokyo).
        ts = ts.dt.tz_localize(None)
    return ts.dt.normalize().astype("datetime64[ns]")


def _feature_base_name(name: str, prefix: Optional[str]) -> str:
    if prefix:
        return f"feature_{prefix}_{name}"
    return f"feature_{name}"


def numerai_ticker_to_yahoo(
    numerai_ticker: str,
    exchange_suffixes: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Convert a ``numerai_ticker`` (e.g. ``'AAPL US'``, ``'1 HK'``) to a Yahoo Finance symbol.

    Arguments:
        numerai_ticker: Ticker in ``'<SYMBOL> <ISO_COUNTRY>'`` format.
        exchange_suffixes: Optional country-code to Yahoo suffix override map.

    Returns:
        Yahoo Finance ticker string, or ``None`` if the ticker cannot be mapped.
    """
    if not isinstance(numerai_ticker, str):
        return None
    parts = numerai_ticker.strip().split()
    if len(parts) != 2:
        return None

    symbol, country = parts[0], parts[1].upper()
    suffix_map = (
        YAHOO_EXCHANGE_SUFFIXES if exchange_suffixes is None else exchange_suffixes
    )
    if country not in suffix_map:
        return None

    suffix = suffix_map[country]

    if country == "HK" and symbol.isdigit():
        symbol = symbol.zfill(4)
    elif country == "MX":
        symbol = symbol.rstrip("*")
    elif country == "US":
        symbol = symbol.replace("/", "-").replace(".", "-")

    if not symbol:
        return None
    return f"{symbol}{suffix}"


def build_yahoo_ticker_map(
    numerai_tickers: Iterable[str],
    exchange_suffixes: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """Build a 1-to-1 ``numerai_ticker`` to ``yahoo_ticker`` mapping DataFrame.

    Unmapped tickers and duplicate ``yahoo_ticker`` collisions are dropped
    deterministically (keeping the first sorted ``numerai_ticker``) so that
    downloaded Yahoo symbols map unambiguously back to ``numerai_ticker``.
    """
    unique_tickers = sorted({t for t in numerai_tickers if isinstance(t, str) and t.strip()})
    rows = []
    unmapped = []
    for ticker in unique_tickers:
        yahoo = numerai_ticker_to_yahoo(ticker, exchange_suffixes)
        if yahoo is None:
            unmapped.append(ticker)
        else:
            rows.append((ticker, yahoo))
    if unmapped:
        logger.warning(
            "Skipped %d unmapped numerai_ticker values (sample: %s)",
            len(unmapped),
            unmapped[:5],
        )
    if not rows:
        return pd.DataFrame(
            {
                "numerai_ticker": pd.Series([], dtype="object"),
                "yahoo_ticker": pd.Series([], dtype="object"),
            }
        )
    ticker_map = pd.DataFrame(rows, columns=["numerai_ticker", "yahoo_ticker"])
    return ticker_map.drop_duplicates(subset=["yahoo_ticker"], keep="first").reset_index(
        drop=True
    )


def empty_ohlcv_dataframe() -> pd.DataFrame:
    """Return an empty OHLCV DataFrame with the canonical schema and dtypes."""
    return pd.DataFrame(
        {
            "date": pd.Series([], dtype="datetime64[ns]"),
            "numerai_ticker": pd.Series([], dtype="object"),
            "yahoo_ticker": pd.Series([], dtype="object"),
            "open": pd.Series([], dtype="float32"),
            "high": pd.Series([], dtype="float32"),
            "low": pd.Series([], dtype="float32"),
            "close": pd.Series([], dtype="float32"),
            "adj_close": pd.Series([], dtype="float32"),
            "volume": pd.Series([], dtype="float64"),
        }
    )


def _extract_single_ticker_frame(
    frame: pd.DataFrame,
    yahoo_ticker: str,
    numerai_ticker: str,
) -> Optional[pd.DataFrame]:
    if frame.empty:
        return None

    col_lookup = {str(col).lower(): col for col in frame.columns}
    if "close" not in col_lookup:
        return None

    adj_col = col_lookup.get("adj close", col_lookup.get("adj_close", col_lookup["close"]))
    open_col = col_lookup.get("open", col_lookup["close"])
    high_col = col_lookup.get("high", col_lookup["close"])
    low_col = col_lookup.get("low", col_lookup["close"])
    close_col = col_lookup["close"]
    vol_col = col_lookup.get("volume")

    dates = _to_naive_date_ns(pd.Series(frame.index, index=frame.index))
    volume = (
        pd.to_numeric(frame[vol_col], errors="coerce").astype("float64")
        if vol_col is not None
        else pd.Series(np.nan, index=frame.index, dtype="float64")
    )

    out = pd.DataFrame(
        {
            "date": dates.to_numpy(),
            "numerai_ticker": numerai_ticker,
            "yahoo_ticker": yahoo_ticker,
            "open": pd.to_numeric(frame[open_col], errors="coerce").to_numpy(dtype="float32"),
            "high": pd.to_numeric(frame[high_col], errors="coerce").to_numpy(dtype="float32"),
            "low": pd.to_numeric(frame[low_col], errors="coerce").to_numpy(dtype="float32"),
            "close": pd.to_numeric(frame[close_col], errors="coerce").to_numpy(dtype="float32"),
            "adj_close": pd.to_numeric(frame[adj_col], errors="coerce").to_numpy(dtype="float32"),
            "volume": volume.to_numpy(dtype="float64"),
        }
    )
    out = out.dropna(subset=["date", "close", "adj_close"])
    if out.empty:
        return None
    return out


def normalize_yfinance_download(
    raw: pd.DataFrame,
    ticker_map: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize a ``yfinance.download`` result into the canonical OHLCV schema.

    Handles both MultiIndex (``group_by='ticker'`` or ``group_by='column'``) and
    single-ticker flat DataFrames returned by ``yfinance``.
    """
    if raw.empty or ticker_map.empty:
        return empty_ohlcv_dataframe()

    yahoo_to_numerai = dict(
        zip(ticker_map["yahoo_ticker"].astype(str), ticker_map["numerai_ticker"].astype(str))
    )
    frames: List[pd.DataFrame] = []

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = {str(v) for v in raw.columns.get_level_values(0)}
        level1 = {str(v) for v in raw.columns.get_level_values(1)}
        price_fields = {"open", "high", "low", "close", "adj close", "adj_close", "volume"}
        ticker_level = 0 if len(level0.intersection(yahoo_to_numerai)) > 0 else 1
        if ticker_level == 1 and len(level1.intersection(yahoo_to_numerai)) == 0:
            if len({v.lower() for v in level0}.intersection(price_fields)) > 0:
                ticker_level = 1
            else:
                ticker_level = 0

        available_tickers = list(dict.fromkeys(raw.columns.get_level_values(ticker_level)))
        for yahoo_ticker in available_tickers:
            yahoo_key = str(yahoo_ticker)
            if yahoo_key not in yahoo_to_numerai:
                continue
            sub = raw.xs(yahoo_ticker, axis=1, level=ticker_level)
            if isinstance(sub, pd.DataFrame):
                extracted = _extract_single_ticker_frame(
                    sub, yahoo_key, yahoo_to_numerai[yahoo_key]
                )
                if extracted is not None:
                    frames.append(extracted)
    else:
        if len(yahoo_to_numerai) != 1:
            raise ValueError(
                "Flat yfinance DataFrame requires a single-row ticker_map to identify the ticker."
            )
        yahoo_key, numerai_key = next(iter(yahoo_to_numerai.items()))
        extracted = _extract_single_ticker_frame(raw, yahoo_key, numerai_key)
        if extracted is not None:
            frames.append(extracted)

    if not frames:
        return empty_ohlcv_dataframe()

    combined = pd.concat(frames, ignore_index=True)
    return (
        combined.drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
        .sort_values(["numerai_ticker", "date"])
        .reset_index(drop=True)
    )


def _candidate_fallback_symbols(
    numerai_ticker: str,
    tried_symbols: set[str],
    fallback_suffixes: Mapping[str, Sequence[str]],
) -> List[str]:
    parts = numerai_ticker.strip().split()
    if len(parts) != 2:
        return []
    symbol, country = parts[0], parts[1].upper()
    secondary = fallback_suffixes.get(country)
    if not secondary:
        return []

    # Include the primary suffix as well so stored secondary symbols (e.g. .TWO / .KQ)
    # automatically fall back to the primary board (.TW / .KS) after an exchange move.
    candidate_suffixes: List[str] = []
    primary = YAHOO_EXCHANGE_SUFFIXES.get(country)
    if primary is not None:
        candidate_suffixes.append(primary)
    for suffix in secondary:
        if suffix not in candidate_suffixes:
            candidate_suffixes.append(suffix)

    return [
        f"{symbol}{suffix}"
        for suffix in candidate_suffixes
        if f"{symbol}{suffix}" not in tried_symbols
    ]


def _download_batches(
    yf_module: object,
    clean_map: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    *,
    batch_size: int,
    threads: bool,
    pause_seconds: float,
) -> pd.DataFrame:
    yf_start = start_ts.strftime("%Y-%m-%d")
    yf_end = (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    download_fn = getattr(yf_module, "download")

    batches: List[pd.DataFrame] = []
    num_rows = len(clean_map)
    for offset in range(0, num_rows, batch_size):
        batch_map = clean_map.iloc[offset : offset + batch_size]
        symbols = batch_map["yahoo_ticker"].astype(str).tolist()
        raw = download_fn(
            tickers=symbols,
            start=yf_start,
            end=yf_end,
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=threads,
        )
        normalized = normalize_yfinance_download(raw, batch_map)
        if not normalized.empty:
            # Guard against Yahoo returning a prior-day bar for some exchange timezones.
            normalized = normalized[
                (normalized["date"] >= start_ts) & (normalized["date"] <= end_ts)
            ]
            if not normalized.empty:
                batches.append(normalized)
        if pause_seconds > 0 and offset + batch_size < num_rows:
            time.sleep(pause_seconds)

    if not batches:
        return empty_ohlcv_dataframe()
    return pd.concat(batches, ignore_index=True)


def download_yfinance_ohlcv(
    ticker_map: pd.DataFrame,
    start: DateLike,
    end: Optional[DateLike] = None,
    *,
    batch_size: int = 100,
    threads: bool = True,
    pause_seconds: float = 0.0,
    fallback_suffixes: Optional[Mapping[str, Sequence[str]]] = YAHOO_FALLBACK_SUFFIXES,
    min_new_dates: Optional[Mapping[str, pd.Timestamp]] = None,
) -> pd.DataFrame:
    """Download daily OHLCV bars from Yahoo Finance using ``yfinance``.

    Arguments:
        ticker_map: DataFrame with ``numerai_ticker`` and ``yahoo_ticker`` columns.
        start: Inclusive start date.
        end: Inclusive end date (defaults to today). Internally incremented by
            one day for ``yfinance.download``, whose ``end`` bound is exclusive.
        batch_size: Number of Yahoo symbols requested per ``yfinance.download`` call.
        threads: Passed to ``yfinance.download``.
        pause_seconds: Optional sleep duration between batches.
        fallback_suffixes: Alternate country suffixes to try when the requested
            symbol returns no bars (e.g. ``KR`` ``.KS`` <-> ``.KQ``, ``TW``
            ``.TW`` <-> ``.TWO``). Pass ``None`` or ``{}`` to disable retries.
    """
    if ticker_map.empty:
        return empty_ohlcv_dataframe()
    assert batch_size > 0, "batch_size must be positive"

    try:
        import yfinance as yf  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "yfinance is required to download Yahoo Finance data. "
            "Install optional data dependencies with `pip install 'numerai-tools[data]'`."
        ) from exc

    start_ts = _to_timestamp(start)
    end_ts = _to_timestamp(dt.date.today() if end is None else end)
    if start_ts > end_ts:
        return empty_ohlcv_dataframe()

    clean_map = (
        ticker_map[["numerai_ticker", "yahoo_ticker"]]
        .dropna()
        .drop_duplicates(subset=["yahoo_ticker"], keep="first")
        .reset_index(drop=True)
    )

    def _satisfied_tickers(df: pd.DataFrame) -> set[str]:
        if df.empty:
            return set()
        if not min_new_dates:
            return set(df["numerai_ticker"].astype(str).unique())
        max_by_ticker = df.groupby("numerai_ticker")["date"].max()
        satisfied: set[str] = set()
        for ticker, max_dt in max_by_ticker.items():
            t_str = str(ticker)
            threshold = min_new_dates.get(t_str)
            if threshold is None or max_dt > threshold:
                satisfied.add(t_str)
        return satisfied

    primary = _download_batches(
        yf,
        clean_map,
        start_ts,
        end_ts,
        batch_size=batch_size,
        threads=threads,
        pause_seconds=pause_seconds,
    )
    by_ticker_frames: Dict[str, pd.DataFrame] = {}
    if not primary.empty:
        for ticker, grp in primary.groupby("numerai_ticker", sort=False):
            by_ticker_frames[str(ticker)] = grp.copy()

    satisfied_tickers = _satisfied_tickers(primary)
    tried_by_ticker: Dict[str, set[str]] = {
        str(nt): {str(yt)}
        for nt, yt in zip(clean_map["numerai_ticker"], clean_map["yahoo_ticker"])
    }
    remaining = sorted(set(clean_map["numerai_ticker"].astype(str)) - satisfied_tickers)

    if remaining and fallback_suffixes:
        while remaining:
            fb_rows: List[Tuple[str, str]] = []
            for ticker in remaining:
                candidates = _candidate_fallback_symbols(
                    ticker, tried_by_ticker[ticker], fallback_suffixes
                )
                if candidates:
                    next_sym = candidates[0]
                    tried_by_ticker[ticker].add(next_sym)
                    fb_rows.append((ticker, next_sym))
            if not fb_rows:
                break
            fb_map = (
                pd.DataFrame(fb_rows, columns=["numerai_ticker", "yahoo_ticker"])
                .drop_duplicates(subset=["yahoo_ticker"], keep="first")
                .reset_index(drop=True)
            )
            fb_df = _download_batches(
                yf,
                fb_map,
                start_ts,
                end_ts,
                batch_size=batch_size,
                threads=threads,
                pause_seconds=pause_seconds,
            )
            if not fb_df.empty:
                fb_satisfied = _satisfied_tickers(fb_df)
                for ticker, grp in fb_df.groupby("numerai_ticker", sort=False):
                    t_str = str(ticker)
                    # Replace stale primary bars when fallback advances past stored date_max
                    # (or fills in when primary returned no bars at all).
                    if t_str in fb_satisfied or t_str not in by_ticker_frames:
                        by_ticker_frames[t_str] = grp.copy()
                satisfied_tickers.update(fb_satisfied)
            remaining = sorted(
                set(clean_map["numerai_ticker"].astype(str)) - satisfied_tickers
            )

    missing_completely = sorted(
        set(clean_map["numerai_ticker"].astype(str)) - set(by_ticker_frames)
    )
    if missing_completely:
        logger.warning(
            "No Yahoo Finance bars returned for %d tickers (sample: %s)",
            len(missing_completely),
            missing_completely[:5],
        )

    if not by_ticker_frames:
        return empty_ohlcv_dataframe()

    return (
        pd.concat(list(by_ticker_frames.values()), ignore_index=True)
        .drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
        .sort_values(["numerai_ticker", "date"])
        .reset_index(drop=True)
    )


def load_parquet_dataset(db_dir: PathLike) -> pd.DataFrame:
    """Load and deduplicate an additive OHLCV Parquet dataset from disk.

    When ``db_dir`` is a directory, reads only chunk files written by this module
    (``yfinance_*.parquet``) so unrelated Parquet files in the same folder are
    ignored. Passing a single ``.parquet`` file path reads that file directly.
    """
    path = pathlib.Path(db_dir)
    if not path.exists():
        return empty_ohlcv_dataframe()

    if path.is_file():
        parquet_files = [path]
    else:
        parquet_files = sorted(path.glob(f"{CHUNK_PREFIX}*.parquet"))

    if not parquet_files:
        return empty_ohlcv_dataframe()

    frames = [pd.read_parquet(parquet_file) for parquet_file in parquet_files]
    non_empty = [frame for frame in frames if not frame.empty]
    if not non_empty:
        return empty_ohlcv_dataframe()

    combined = pd.concat(non_empty, ignore_index=True)
    combined["date"] = _to_naive_date_ns(combined["date"])
    return (
        combined.drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
        .sort_values(["numerai_ticker", "date"])
        .reset_index(drop=True)
    )


def get_missing_ticker_ranges(
    existing_data: pd.DataFrame,
    ticker_map: pd.DataFrame,
    default_start: DateLike = "2002-12-01",
    as_of_date: Optional[DateLike] = None,
    max_stale_days: Optional[int] = 365,
    *,
    preserve_stored_yahoo: bool = True,
    today: Optional[DateLike] = None,
) -> pd.DataFrame:
    """Determine which tickers are missing or outdated in the local OHLCV store.

    Adapted from ``opensignals.data.provider.Provider.get_ticker_missing``.

    Outdated tickers start from their second-most-recent stored trading date
    (falling back to ``date_max`` when only one bar is stored). Overlapping one
    finalized bar prior to ``date_max`` lets ``update_yfinance_dataset`` both
    overwrite any potentially partial ``date_max`` bar and detect split or
    dividend back-adjustments on a bar that was already final when stored.

    Arguments:
        existing_data: Existing OHLCV DataFrame containing ``numerai_ticker`` and ``date``.
        ticker_map: Target DataFrame containing ``numerai_ticker`` and ``yahoo_ticker``.
        default_start: Start date for tickers not yet present in ``existing_data``.
        as_of_date: Target latest date to bring tickers up to (defaults to today).
        max_stale_days: Skip re-querying tickers whose latest stored bar is older than
            this many days before the store's own newest bar (avoids repeatedly
            polling delisted tickers without freezing historical stores updated
            for live runs). Pass ``None`` to refresh all outdated tickers.
        preserve_stored_yahoo: When ``True`` (default for auto-mapped tickers),
            keep each ticker's previously resolved ``yahoo_ticker`` (e.g. ``.KQ``
            or ``.TWO``). Pass ``False`` when the caller supplies an explicit
            ``ticker_map`` override.
        today: Optional override for today's date (used to detect in-progress
            same-day bars).

    Returns:
        DataFrame with columns ``['numerai_ticker', 'yahoo_ticker', 'start']``.
    """
    if ticker_map.empty:
        return pd.DataFrame(
            {
                "numerai_ticker": pd.Series([], dtype="object"),
                "yahoo_ticker": pd.Series([], dtype="object"),
                "start": pd.Series([], dtype="object"),
            }
        )

    default_start_str = _to_timestamp(default_start).strftime("%Y-%m-%d")
    today_ts = _to_timestamp(dt.date.today() if today is None else today)
    as_of_ts = today_ts if as_of_date is None else _to_timestamp(as_of_date)

    target = ticker_map[["numerai_ticker", "yahoo_ticker"]].drop_duplicates(
        subset=["numerai_ticker"], keep="first"
    )

    if existing_data.empty:
        return target.assign(start=default_start_str).reset_index(drop=True)

    dated = existing_data.assign(_date=_to_naive_date_ns(existing_data["date"]))
    available = (
        dated.groupby("numerai_ticker", as_index=False)
        .agg(date_max=("_date", "max"))
    )
    # Second-most-recent stored date per ticker (finalized bar for drift detection).
    dated_with_max = dated.merge(available, on="numerai_ticker", how="left")
    prior_bars = (
        dated_with_max[dated_with_max["_date"] < dated_with_max["date_max"]]
        .groupby("numerai_ticker", as_index=False)
        .agg(date_prev=("_date", "max"))
    )
    available = available.merge(prior_bars, on="numerai_ticker", how="left")
    available["overlap_start"] = available["date_prev"].fillna(available["date_max"])

    if preserve_stored_yahoo and "yahoo_ticker" in existing_data.columns:
        latest_yahoo = (
            dated.sort_values(["numerai_ticker", "_date"])
            .drop_duplicates(subset=["numerai_ticker"], keep="last")[
                ["numerai_ticker", "yahoo_ticker"]
            ]
            .rename(columns={"yahoo_ticker": "_stored_yahoo_ticker"})
        )
        target = target.merge(latest_yahoo, on="numerai_ticker", how="left")
        target["yahoo_ticker"] = target["_stored_yahoo_ticker"].fillna(
            target["yahoo_ticker"]
        )
        target = target[["numerai_ticker", "yahoo_ticker"]]

    merged = target.merge(available, on="numerai_ticker", how="left")

    missing = merged.loc[
        merged["date_max"].isna(), ["numerai_ticker", "yahoo_ticker"]
    ].assign(start=default_start_str)

    # Re-fetch today's potentially in-progress bar; historical as_of_date < today stays finalized.
    if as_of_ts >= today_ts:
        outdated_mask = merged["date_max"].notna() & (merged["date_max"] <= as_of_ts)
    else:
        outdated_mask = merged["date_max"].notna() & (merged["date_max"] < as_of_ts)

    if max_stale_days is not None:
        store_max = available["date_max"].max()
        cutoff = store_max - pd.Timedelta(days=max_stale_days)
        outdated_mask = outdated_mask & (merged["date_max"] > cutoff)

    outdated = merged.loc[
        outdated_mask, ["numerai_ticker", "yahoo_ticker", "overlap_start"]
    ].copy()
    outdated["start"] = outdated["overlap_start"].dt.strftime("%Y-%m-%d")
    outdated = outdated[["numerai_ticker", "yahoo_ticker", "start"]]

    result = pd.concat([missing, outdated], ignore_index=True)
    return result.sort_values(["start", "numerai_ticker"]).reset_index(drop=True)


def detect_adjustment_drift_tickers(
    existing_data: pd.DataFrame,
    new_data: pd.DataFrame,
    *,
    rel_tol: float = 1e-4,
    before_date: Optional[DateLike] = None,
    exclude_latest_existing_bar: bool = False,
) -> List[str]:
    """Identify tickers whose overlapping ``adj_close`` shifted (split or dividend).

    Comparing overlapping ``(numerai_ticker, date)`` rows between stored data
    and an incremental download detects back-adjustment changes so those
    tickers can be backfilled on a single consistent adjustment basis.

    Arguments:
        existing_data: Previously stored OHLCV DataFrame.
        new_data: Newly downloaded OHLCV DataFrame.
        rel_tol: Relative difference threshold on ``adj_close``.
        before_date: Optional exclusive upper date bound (e.g. ``today``) to
            ignore in-progress same-day bars.
        exclude_latest_existing_bar: If ``True``, ignore each ticker's latest
            stored bar when an earlier stored bar also overlaps, avoiding false
            positives when the latest stored bar was captured intraday.
    """
    if existing_data.empty or new_data.empty:
        return []
    old_ov = existing_data[["numerai_ticker", "date", "adj_close"]].assign(
        date=_to_naive_date_ns(existing_data["date"])
    )
    new_ov = new_data[["numerai_ticker", "date", "adj_close"]].assign(
        date=_to_naive_date_ns(new_data["date"])
    )
    overlap = old_ov.merge(
        new_ov, on=["numerai_ticker", "date"], suffixes=("_old", "_new")
    )
    if before_date is not None:
        overlap = overlap[overlap["date"] < _to_timestamp(before_date)]
    if exclude_latest_existing_bar and not overlap.empty:
        existing_max = (
            old_ov.groupby("numerai_ticker", as_index=False)
            .agg(_existing_max=("date", "max"))
        )
        overlap = overlap.merge(existing_max, on="numerai_ticker", how="left")
        overlap = overlap[overlap["date"] < overlap["_existing_max"]]
    if overlap.empty:
        return []

    old_vals = overlap["adj_close_old"].astype("float64")
    new_vals = overlap["adj_close_new"].astype("float64")
    denom = old_vals.abs().clip(lower=1e-12)
    rel_diff = (new_vals - old_vals).abs() / denom
    drifted = overlap.loc[rel_diff > rel_tol, "numerai_ticker"].unique().tolist()
    return sorted(str(t) for t in drifted)


def update_yfinance_dataset(
    db_dir: PathLike,
    numerai_tickers: Optional[Iterable[str]] = None,
    *,
    ticker_map: Optional[pd.DataFrame] = None,
    default_start: DateLike = "2002-12-01",
    as_of_date: Optional[DateLike] = None,
    max_stale_days: Optional[int] = 365,
    batch_size: int = 100,
    threads: bool = True,
    pause_seconds: float = 0.0,
    recreate: bool = False,
    adj_close_rel_tol: float = 1e-4,
    today: Optional[DateLike] = None,
    downloader: Optional[Callable[..., pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Incrementally update a local Parquet OHLCV dataset from Yahoo Finance.

    Only missing tickers and dates from each outdated ticker's overlap start
    onward are downloaded, and new rows are appended as a
    ``yfinance_<timestamp>.parquet`` file in ``db_dir``. If a finalized
    overlapping bar's ``adj_close`` changed beyond ``adj_close_rel_tol``
    (indicating a stock split or dividend back-adjustment), that ticker's full
    history from its stored minimum date is re-downloaded and the Parquet store
    is compacted into a single deduplicated chunk. If a drifted ticker's
    backfill returns no rows, its incremental rows are withheld so the store
    never mixes adjustment bases and the next run retries automatically.

    Arguments:
        db_dir: Directory where ``yfinance_*.parquet`` chunks are stored.
        numerai_tickers: Iterable of ``numerai_ticker`` strings (ignored if
            ``ticker_map`` is supplied).
        ticker_map: Explicit DataFrame with ``numerai_ticker`` and ``yahoo_ticker``.
            When provided, its ``yahoo_ticker`` values take precedence over any
            previously stored symbols.
        default_start: Initial start date for tickers not yet in ``db_dir``.
        as_of_date: Inclusive target date to update through (defaults to today).
        max_stale_days: Maximum staleness window relative to the store's latest bar.
        batch_size: Tickers per ``yfinance.download`` batch.
        threads: Passed to ``download_yfinance_ohlcv``.
        pause_seconds: Sleep between batches.
        recreate: If ``True``, delete existing ``yfinance_*.parquet`` chunks in
            ``db_dir`` before downloading (unrelated files are preserved).
        adj_close_rel_tol: Relative tolerance on finalized overlap ``adj_close``
            before triggering a full-history backfill for that ticker.
        today: Optional override for today's date (used to detect same-day bars).
        downloader: Optional callable replacing ``download_yfinance_ohlcv`` (useful
            for testing or custom throttling).

    Returns:
        Full deduplicated, sorted OHLCV DataFrame combining existing and newly
        downloaded rows.
    """
    explicit_map = ticker_map is not None
    if ticker_map is None:
        if numerai_tickers is None:
            raise ValueError("Provide either `numerai_tickers` or `ticker_map`.")
        resolved_map = build_yahoo_ticker_map(numerai_tickers)
    else:
        resolved_map = ticker_map[["numerai_ticker", "yahoo_ticker"]].copy()

    db_path = pathlib.Path(db_dir)
    if recreate and db_path.exists():
        logger.warning(
            "Removing %s*.parquet chunks in %s to recreate dataset",
            CHUNK_PREFIX,
            db_path,
        )
        for chunk_file in db_path.glob(f"{CHUNK_PREFIX}*.parquet"):
            chunk_file.unlink()
    db_path.mkdir(parents=True, exist_ok=True)

    prior_chunks = sorted(db_path.glob(f"{CHUNK_PREFIX}*.parquet"))
    existing = load_parquet_dataset(db_path)
    today_ts = _to_timestamp(dt.date.today() if today is None else today)
    as_of_ts = today_ts if as_of_date is None else _to_timestamp(as_of_date)
    missing = get_missing_ticker_ranges(
        existing,
        resolved_map,
        default_start=default_start,
        as_of_date=as_of_ts,
        max_stale_days=max_stale_days,
        preserve_stored_yahoo=not explicit_map,
        today=today_ts,
    )
    if missing.empty:
        logger.info("Dataset at %s is already up to date", db_path)
        return existing

    logger.info("Downloading missing Yahoo Finance data for %d tickers", len(missing))

    stored_date_max: Dict[str, pd.Timestamp] = {}
    if not existing.empty:
        for ticker, max_dt in existing.groupby("numerai_ticker")["date"].max().items():
            if max_dt < as_of_ts:
                stored_date_max[str(ticker)] = pd.Timestamp(max_dt)

    def _run_download(
        group_map: pd.DataFrame,
        start_str: str,
        *,
        use_min_new_dates: bool = True,
    ) -> pd.DataFrame:
        if downloader is None:
            return download_yfinance_ohlcv(
                group_map,
                start=start_str,
                end=as_of_ts,
                batch_size=batch_size,
                threads=threads,
                pause_seconds=pause_seconds,
                min_new_dates=stored_date_max if use_min_new_dates else None,
            )
        return downloader(group_map, start=start_str, end=as_of_ts)

    new_chunks: List[pd.DataFrame] = []
    for start_str, group in missing.groupby("start", sort=True):
        group_map = group[["numerai_ticker", "yahoo_ticker"]].reset_index(drop=True)
        chunk = _run_download(group_map, str(start_str))
        if not chunk.empty:
            new_chunks.append(chunk)

    if not new_chunks:
        logger.info("No new Yahoo Finance rows returned for %s", db_path)
        return existing

    new_data = (
        pd.concat(new_chunks, ignore_index=True)
        .drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
        .sort_values(["numerai_ticker", "date"])
        .reset_index(drop=True)
    )

    # Detect corporate-action back-adjustment drift only on finalized prior bars
    # (strictly before both today and each ticker's previous date_max).
    drifted = detect_adjustment_drift_tickers(
        existing,
        new_data,
        rel_tol=adj_close_rel_tol,
        before_date=today_ts,
        exclude_latest_existing_bar=True,
    )
    backfilled_tickers: set[str] = set()
    if drifted:
        logger.info(
            "Detected adj_close basis change for %d tickers; backfilling full history",
            len(drifted),
        )
        min_dates = (
            existing[existing["numerai_ticker"].isin(drifted)]
            .groupby("numerai_ticker", as_index=False)
            .agg(date_min=("date", "min"))
        )
        drifted_map = (
            new_data[new_data["numerai_ticker"].isin(drifted)]
            .sort_values(["numerai_ticker", "date"])
            .drop_duplicates(subset=["numerai_ticker"], keep="last")[
                ["numerai_ticker", "yahoo_ticker"]
            ]
            .merge(min_dates, on="numerai_ticker", how="left")
        )
        drifted_map["start"] = drifted_map["date_min"].dt.strftime("%Y-%m-%d").fillna(
            _to_timestamp(default_start).strftime("%Y-%m-%d")
        )
        backfill_chunks: List[pd.DataFrame] = []
        for start_str, group in drifted_map.groupby("start", sort=True):
            group_map = group[["numerai_ticker", "yahoo_ticker"]].reset_index(drop=True)
            chunk = _run_download(group_map, str(start_str), use_min_new_dates=False)
            if not chunk.empty:
                backfill_chunks.append(chunk)

        if backfill_chunks:
            backfill_df = pd.concat(backfill_chunks, ignore_index=True)
            backfilled_tickers = set(backfill_df["numerai_ticker"].astype(str).unique())
            # Replace all incremental rows for backfilled tickers with their clean backfill.
            non_backfilled_new = new_data[
                ~new_data["numerai_ticker"].isin(backfilled_tickers)
            ]
            new_data = (
                pd.concat([non_backfilled_new, backfill_df], ignore_index=True)
                .drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
                .sort_values(["numerai_ticker", "date"])
                .reset_index(drop=True)
            )

        failed_backfill = sorted(set(drifted) - backfilled_tickers)
        if failed_backfill:
            logger.warning(
                "Full-history backfill returned no rows for %d drifted tickers; "
                "withholding incremental rows to avoid mixed adjustment bases (sample: %s)",
                len(failed_backfill),
                failed_backfill[:5],
            )
            new_data = new_data[
                ~new_data["numerai_ticker"].isin(failed_backfill)
            ].reset_index(drop=True)

    backfilled_any = len(backfilled_tickers) > 0
    if new_data.empty:
        return existing

    if existing.empty:
        combined = new_data
    else:
        # Drop all prior stored rows for backfilled tickers so no old-basis rows
        # survive if Yahoo returns a shorter history after a transfer/split.
        existing_kept = (
            existing[~existing["numerai_ticker"].isin(backfilled_tickers)]
            if backfilled_any
            else existing
        )
        combined = (
            pd.concat([existing_kept, new_data], ignore_index=True)
            .drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
            .sort_values(["numerai_ticker", "date"])
            .reset_index(drop=True)
        )

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    chunk_path = db_path / f"{CHUNK_PREFIX}{timestamp}.parquet"

    if backfilled_any and prior_chunks:
        # Compact into one deduplicated chunk so backfilled histories do not
        # accumulate duplicate rows across older Parquet files.
        combined.to_parquet(chunk_path, index=False)
        for old_chunk in prior_chunks:
            if old_chunk != chunk_path and old_chunk.exists():
                old_chunk.unlink()
        logger.info(
            "Compacted %d rows (%d tickers) into %s (removed %d superseded chunks)",
            len(combined),
            combined["numerai_ticker"].nunique(),
            chunk_path,
            len(prior_chunks),
        )
    else:
        new_data.to_parquet(chunk_path, index=False)
        logger.info(
            "Stored %d rows (%d tickers) to %s",
            len(new_data),
            new_data["numerai_ticker"].nunique(),
            chunk_path,
        )

    return combined


def relative_strength_index(prices: pd.Series, interval: int = 14) -> pd.Series:
    """Compute rolling Relative Strength Index (RSI) on a single ticker's price series.

    Adapted from ``opensignals.features.RSI.relative_strength_index``.
    """
    assert interval > 0, "interval must be positive"
    delta = prices.astype("float64").diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.rolling(interval).mean()
    avg_loss = losses.rolling(interval).mean()
    rel_strength = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rel_strength))
    # When avg_loss == 0 and avg_gain > 0, rel_strength is +inf and rsi is 100.0.
    return rsi


def simple_moving_average(prices: pd.Series, interval: int = 14) -> pd.Series:
    """Compute rolling Simple Moving Average (SMA) on a single ticker's price series.

    Adapted from ``opensignals.features.SMA.simple_moving_average``.
    """
    assert interval > 0, "interval must be positive"
    return prices.astype("float64").rolling(interval).mean()


def cross_sectional_quintile(values: pd.Series, num_bins: int = 5) -> pd.Series:
    """Assign cross-sectional quantile bins ``0 .. num_bins - 1`` within a single era.

    Returns NaN for rows with missing values or eras with fewer than 2 distinct
    non-null values.
    """
    assert num_bins >= 2, "num_bins must be at least 2"
    result = pd.Series(np.nan, index=values.index, dtype="float64")
    valid = values.dropna()
    if valid.nunique() < 2:
        return result
    bins = pd.qcut(valid, q=num_bins, labels=False, duplicates="drop")
    result.loc[valid.index] = bins.astype("float64")
    return result


def parse_lag_steps(lag_days: Union[int, Sequence[int]]) -> List[int]:
    """Parse ``lag_days`` into a sorted list of non-negative lag steps starting at 0.

    Adapted from ``opensignals.features._parse_num_days``.
    """
    if isinstance(lag_days, int) and not isinstance(lag_days, bool):
        if lag_days < 0:
            raise ValueError("`lag_days` must be non-negative")
        return list(range(lag_days + 1))
    if isinstance(lag_days, Sequence) and not isinstance(lag_days, (str, bytes)):
        if len(lag_days) == 0:
            raise ValueError("`lag_days` sequence must not be empty")
        steps = sorted({int(step) for step in lag_days})
        if steps[0] < 0:
            raise ValueError("`lag_days` entries must be non-negative")
        if steps[0] != 0:
            steps = [0] + steps
        return steps
    raise ValueError("`lag_days` must be an int or a sequence of ints")


def add_var_change_features(
    df: pd.DataFrame,
    num_days: int = 1,
    variable: str = "adj_close",
    *,
    ticker_col: str = "numerai_ticker",
    date_col: str = "date",
    prefix: Optional[str] = "yfinance",
) -> Tuple[pd.DataFrame, List[str]]:
    """Add N-day percentage change for ``variable`` per ticker.

    Adapted from ``opensignals.features.VarChange`` without mutating ``df``.
    """
    assert num_days > 0, "num_days must be positive"
    out = df.sort_values([ticker_col, date_col]).copy()
    feat_name = _feature_base_name(f"{variable}_pct_change_{num_days}d", prefix)
    shifted = out.groupby(ticker_col, sort=False)[variable].shift(num_days)
    denom = shifted.astype("float64").replace(0.0, np.nan)
    out[feat_name] = (out[variable].astype("float64") / denom - 1.0).astype("float32")
    return out, [feat_name]


def add_quintile_lag_features(
    df: pd.DataFrame,
    source_col: str,
    feature_prefix: str,
    lag_days: Union[int, Sequence[int]] = 5,
    *,
    num_bins: int = 5,
    ticker_col: str = "numerai_ticker",
    date_col: str = "date",
) -> Tuple[pd.DataFrame, List[str]]:
    """Create cross-sectional quintiles, per-ticker lags, diffs, and abs diffs.

    Adapted from ``opensignals.features`` (``RSI`` and ``SMA``) as a reusable
    pure transformation that does not mutate ``df`` or drop unrelated NaNs.
    """
    steps = parse_lag_steps(lag_days)
    out = df.sort_values([ticker_col, date_col]).copy()

    quintile_col = f"_{feature_prefix}_quintile"
    out[quintile_col] = out.groupby(date_col, sort=False)[source_col].transform(
        lambda group: cross_sectional_quintile(group, num_bins=num_bins)
    )

    ticker_groups = out.groupby(ticker_col, sort=False)[quintile_col]
    lag_cols: Dict[int, str] = {}
    diff_cols: Dict[int, str] = {}
    abs_diff_cols: Dict[int, str] = {}

    for step in steps:
        col_name = f"{feature_prefix}_quintile_lag_{step}"
        lag_cols[step] = col_name
        out[col_name] = ticker_groups.shift(step).astype("float32")

    for i in range(len(steps) - 1):
        step = steps[i]
        next_step = steps[i + 1]
        diff_name = f"{feature_prefix}_diff_{step}"
        abs_diff_name = f"{feature_prefix}_abs_diff_{step}"
        diff_cols[step] = diff_name
        abs_diff_cols[step] = abs_diff_name
        out[diff_name] = (out[lag_cols[step]] - out[lag_cols[next_step]]).astype("float32")
        out[abs_diff_name] = out[diff_name].abs().astype("float32")

    out = out.drop(columns=[quintile_col])
    feature_names = (
        list(lag_cols.values())
        + list(diff_cols.values())
        + list(abs_diff_cols.values())
    )
    return out, feature_names


def add_rsi_features(
    df: pd.DataFrame,
    interval: int = 14,
    lag_days: Union[int, Sequence[int]] = 5,
    variable: str = "adj_close",
    *,
    num_bins: int = 5,
    ticker_col: str = "numerai_ticker",
    date_col: str = "date",
    prefix: Optional[str] = "yfinance",
) -> Tuple[pd.DataFrame, List[str]]:
    """Add cross-sectional RSI quintile lags and diffs per ticker."""
    out = df.sort_values([ticker_col, date_col]).copy()
    feat_prefix = _feature_base_name(f"rsi_{interval}_{variable}", prefix)
    raw_col = f"_{feat_prefix}_raw"
    out[raw_col] = out.groupby(ticker_col, sort=False)[variable].transform(
        lambda prices: relative_strength_index(prices, interval=interval)
    )
    out, feature_names = add_quintile_lag_features(
        out,
        source_col=raw_col,
        feature_prefix=feat_prefix,
        lag_days=lag_days,
        num_bins=num_bins,
        ticker_col=ticker_col,
        date_col=date_col,
    )
    return out.drop(columns=[raw_col]), feature_names


def add_sma_features(
    df: pd.DataFrame,
    interval: int = 14,
    lag_days: Union[int, Sequence[int]] = 5,
    variable: str = "adj_close",
    *,
    relative: bool = True,
    num_bins: int = 5,
    ticker_col: str = "numerai_ticker",
    date_col: str = "date",
    prefix: Optional[str] = "yfinance",
) -> Tuple[pd.DataFrame, List[str]]:
    """Add cross-sectional SMA quintile lags and diffs per ticker.

    When ``relative=True`` (default), uses ``price / SMA(price) - 1`` so the
    cross-sectional ranking is currency- and price-level-invariant across
    global equities. Set ``relative=False`` for raw SMA ranking.
    """
    out = df.sort_values([ticker_col, date_col]).copy()
    feat_prefix = _feature_base_name(f"sma_{interval}_{variable}", prefix)
    raw_col = f"_{feat_prefix}_raw"
    sma = out.groupby(ticker_col, sort=False)[variable].transform(
        lambda prices: simple_moving_average(prices, interval=interval)
    )
    if relative:
        out[raw_col] = out[variable].astype("float64") / sma.replace(0.0, np.nan) - 1.0
    else:
        out[raw_col] = sma
    out, feature_names = add_quintile_lag_features(
        out,
        source_col=raw_col,
        feature_prefix=feat_prefix,
        lag_days=lag_days,
        num_bins=num_bins,
        ticker_col=ticker_col,
        date_col=date_col,
    )
    return out.drop(columns=[raw_col]), feature_names


def build_yfinance_features(
    ohlcv: pd.DataFrame,
    *,
    rsi_intervals: Sequence[int] = (14, 21),
    sma_intervals: Sequence[int] = (14, 21),
    return_horizons: Sequence[int] = (1, 5, 20),
    lag_days: Union[int, Sequence[int]] = 5,
    variable: str = "adj_close",
    relative_sma: bool = True,
    num_bins: int = 5,
    ticker_col: str = "numerai_ticker",
    date_col: str = "date",
    prefix: Optional[str] = "yfinance",
) -> Tuple[pd.DataFrame, List[str]]:
    """Build a feature table keyed on ``[ticker_col, date_col]`` from OHLCV data."""
    if ohlcv.empty:
        empty = pd.DataFrame(
            {
                ticker_col: pd.Series([], dtype="object"),
                date_col: pd.Series([], dtype="datetime64[ns]"),
            }
        )
        return empty, []

    work = ohlcv.sort_values([ticker_col, date_col]).copy()
    work[date_col] = _to_naive_date_ns(work[date_col])
    feature_names: List[str] = []

    for horizon in return_horizons:
        work, cols = add_var_change_features(
            work,
            num_days=horizon,
            variable=variable,
            ticker_col=ticker_col,
            date_col=date_col,
            prefix=prefix,
        )
        feature_names.extend(cols)

    for interval in rsi_intervals:
        work, cols = add_rsi_features(
            work,
            interval=interval,
            lag_days=lag_days,
            variable=variable,
            num_bins=num_bins,
            ticker_col=ticker_col,
            date_col=date_col,
            prefix=prefix,
        )
        feature_names.extend(cols)

    for interval in sma_intervals:
        work, cols = add_sma_features(
            work,
            interval=interval,
            lag_days=lag_days,
            variable=variable,
            relative=relative_sma,
            num_bins=num_bins,
            ticker_col=ticker_col,
            date_col=date_col,
            prefix=prefix,
        )
        feature_names.extend(cols)

    return work[[ticker_col, date_col, *feature_names]].reset_index(drop=True), feature_names


def align_features_to_dates(
    features: pd.DataFrame,
    universe: pd.DataFrame,
    feature_cols: Optional[Sequence[str]] = None,
    *,
    max_staleness_days: int = 4,
    ticker_col: str = "numerai_ticker",
    date_col: str = "date",
) -> pd.DataFrame:
    """Point-in-time left-join of ``features`` onto a Numerai ``universe`` DataFrame.

    Uses a backward ``merge_asof`` per ticker (``feature_date <= target_date``)
    within ``max_staleness_days`` (default 4 calendar days, covering both
    mid-week and Monday/long-weekend exchange holidays) without lookahead
    leakage. Preserves ``universe``'s exact row order, index, and ``date_col``
    dtype.
    """
    assert max_staleness_days >= 0, "max_staleness_days must be non-negative"
    selected_cols = (
        [c for c in features.columns if c not in (ticker_col, date_col)]
        if feature_cols is None
        else list(feature_cols)
    )
    overlap = set(universe.columns).intersection(selected_cols)
    if overlap:
        raise ValueError(
            f"Feature columns already exist in universe: {sorted(overlap)}"
        )

    if universe.empty or features.empty or not selected_cols:
        result = universe.copy()
        for col in selected_cols:
            result[col] = np.nan
        return result

    orig_index = universe.index
    left = pd.DataFrame(
        {
            "_orig_pos": np.arange(len(universe), dtype="int64"),
            ticker_col: universe[ticker_col].astype(str).to_numpy(),
            "_asof_date": _to_naive_date_ns(universe[date_col]).to_numpy(),
        }
    ).sort_values(["_asof_date", "_orig_pos"], kind="mergesort")

    right = (
        features[[ticker_col, date_col, *selected_cols]]
        .assign(
            **{
                ticker_col: features[ticker_col].astype(str),
                "_asof_date": _to_naive_date_ns(features[date_col]),
            }
        )
        .drop(columns=[date_col])
        .drop_duplicates(subset=[ticker_col, "_asof_date"], keep="last")
        .sort_values(["_asof_date", ticker_col], kind="mergesort")
    )

    merged = pd.merge_asof(
        left,
        right,
        on="_asof_date",
        by=ticker_col,
        direction="backward",
        tolerance=pd.Timedelta(days=max_staleness_days),
    )
    merged = merged.sort_values("_orig_pos", kind="mergesort").reset_index(drop=True)

    result = universe.copy()
    for col in selected_cols:
        result[col] = merged[col].to_numpy()
    result.index = orig_index
    return result


def build_additive_yfinance_dataset(
    universe: pd.DataFrame,
    db_dir: PathLike,
    *,
    ticker_map: Optional[pd.DataFrame] = None,
    default_start: DateLike = "2002-12-01",
    as_of_date: Optional[DateLike] = None,
    max_stale_days: Optional[int] = 365,
    rsi_intervals: Sequence[int] = (14, 21),
    sma_intervals: Sequence[int] = (14, 21),
    return_horizons: Sequence[int] = (1, 5, 20),
    lag_days: Union[int, Sequence[int]] = 5,
    relative_sma: bool = True,
    num_bins: int = 5,
    max_staleness_days: int = 4,
    batch_size: int = 100,
    threads: bool = True,
    pause_seconds: float = 0.0,
    recreate: bool = False,
    ticker_col: str = "numerai_ticker",
    date_col: str = "date",
    prefix: Optional[str] = "yfinance",
    today: Optional[DateLike] = None,
    downloader: Optional[Callable[..., pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Update a local Yahoo Finance Parquet store, generate features, and join onto ``universe``.

    Returns:
        Tuple of ``(enriched_universe, feature_names)``.
    """
    resolved_as_of = as_of_date
    if resolved_as_of is None and not universe.empty:
        resolved_as_of = _to_naive_date_ns(universe[date_col]).max()

    ohlcv = update_yfinance_dataset(
        db_dir=db_dir,
        numerai_tickers=universe[ticker_col].unique() if ticker_map is None else None,
        ticker_map=ticker_map,
        default_start=default_start,
        as_of_date=resolved_as_of,
        max_stale_days=max_stale_days,
        batch_size=batch_size,
        threads=threads,
        pause_seconds=pause_seconds,
        recreate=recreate,
        today=today,
        downloader=downloader,
    )
    features, feature_names = build_yfinance_features(
        ohlcv,
        rsi_intervals=rsi_intervals,
        sma_intervals=sma_intervals,
        return_horizons=return_horizons,
        lag_days=lag_days,
        relative_sma=relative_sma,
        num_bins=num_bins,
        ticker_col="numerai_ticker",
        date_col="date",
        prefix=prefix,
    )
    if ticker_col != "numerai_ticker" or date_col != "date":
        features = features.rename(
            columns={"numerai_ticker": ticker_col, "date": date_col}
        )
    enriched = align_features_to_dates(
        features,
        universe,
        feature_cols=feature_names,
        max_staleness_days=max_staleness_days,
        ticker_col=ticker_col,
        date_col=date_col,
    )
    return enriched, feature_names
