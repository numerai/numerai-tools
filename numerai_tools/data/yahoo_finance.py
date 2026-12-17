"""Yahoo Finance (yfinance) functional helpers for building additive Numerai datasets."""

from __future__ import annotations

import datetime as dt
import logging
import pathlib
import time
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from numerai_tools.data.utils import (
    FETCHED_AT_COL,
    DateLike,
    PathLike,
    align_features_to_dates,
    build_ohlcv_features,
    detect_adjustment_drift_tickers,
    empty_ohlcv_dataframe as _empty_generic_ohlcv,
    get_missing_ticker_ranges,
    list_chunk_files,
    load_parquet_dataset as _load_generic_parquet_dataset,
    load_parquet_with_fetch_dates,
    to_naive_date_ns,
    to_timestamp,
)

logger = logging.getLogger(__name__)

CHUNK_PREFIX = "yfinance_"

YAHOO_OHLCV_COLUMNS: Tuple[str, ...] = (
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


def empty_yfinance_dataframe() -> pd.DataFrame:
    """Return an empty Yahoo Finance OHLCV DataFrame with canonical dtypes."""
    return _empty_generic_ohlcv(extra_string_cols=("yahoo_ticker",))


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

    symbol = symbol.replace("/", "-")
    if country == "HK" and symbol.isdigit():
        symbol = symbol.zfill(4)
    elif country == "MX":
        symbol = symbol.rstrip("*")
    elif country == "US":
        symbol = symbol.replace(".", "-")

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

    dates = to_naive_date_ns(pd.Series(frame.index, index=frame.index))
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
    """Normalize a ``yfinance.download`` result into the canonical Yahoo OHLCV schema.

    Handles both MultiIndex (``group_by='ticker'`` or ``group_by='column'``) and
    single-ticker flat DataFrames returned by ``yfinance``.
    """
    if raw.empty or ticker_map.empty:
        return empty_yfinance_dataframe()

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
        return empty_yfinance_dataframe()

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
            normalized = normalized[
                (normalized["date"] >= start_ts) & (normalized["date"] <= end_ts)
            ]
            if not normalized.empty:
                batches.append(normalized)
        if pause_seconds > 0 and offset + batch_size < num_rows:
            time.sleep(pause_seconds)

    if not batches:
        return empty_yfinance_dataframe()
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
        end: Inclusive end date (defaults to UTC today). Internally incremented
            by one day for ``yfinance.download``, whose ``end`` bound is exclusive.
        batch_size: Number of Yahoo symbols requested per ``yfinance.download`` call.
        threads: Passed to ``yfinance.download``.
        pause_seconds: Optional sleep duration between batches.
        fallback_suffixes: Alternate country suffixes to try when the requested
            symbol returns no newer bars (e.g. ``KR`` ``.KS`` <-> ``.KQ``, ``TW``
            ``.TW`` <-> ``.TWO``). Pass ``None`` or ``{}`` to disable retries.
        min_new_dates: Optional per-ticker date threshold; when provided, a
            ticker only satisfies the download if it returns a bar strictly
            after its threshold date.
    """
    if ticker_map.empty:
        return empty_yfinance_dataframe()
    assert batch_size > 0, "batch_size must be positive"

    try:
        import yfinance as yf  # type: ignore[import-not-found,import-untyped]
    except ImportError as exc:
        raise ImportError(
            "yfinance is required to download Yahoo Finance data. "
            "Install optional data dependencies with `pip install 'numerai-tools[data]'`."
        ) from exc

    start_ts = to_timestamp(start)
    end_ts = to_timestamp(
        dt.datetime.now(dt.timezone.utc).date() if end is None else end
    )
    if start_ts > end_ts:
        return empty_yfinance_dataframe()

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
        return empty_yfinance_dataframe()

    return (
        pd.concat(list(by_ticker_frames.values()), ignore_index=True)
        .drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
        .sort_values(["numerai_ticker", "date"])
        .reset_index(drop=True)
    )


def load_yfinance_dataset(db_dir: PathLike) -> pd.DataFrame:
    """Load and deduplicate a local Yahoo Finance Parquet dataset from ``db_dir``."""
    return _load_generic_parquet_dataset(
        db_dir,
        chunk_prefix=CHUNK_PREFIX,
        empty_factory=empty_yfinance_dataframe,
    )


def update_yfinance_dataset(
    db_dir: PathLike,
    numerai_tickers: Optional[Iterable[str]] = None,
    *,
    ticker_map: Optional[pd.DataFrame] = None,
    default_start: DateLike = "2002-12-01",
    as_of_date: Optional[DateLike] = None,
    max_stale_days: Optional[int] = None,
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
            "Removing timestamped %s*.parquet chunks in %s to recreate dataset",
            CHUNK_PREFIX,
            db_path,
        )
        for chunk_file in list_chunk_files(db_path, chunk_prefix=CHUNK_PREFIX):
            chunk_file.unlink()
    db_path.mkdir(parents=True, exist_ok=True)

    prior_chunks = list_chunk_files(db_path, chunk_prefix=CHUNK_PREFIX)
    existing, ticker_fetched_dates = load_parquet_with_fetch_dates(
        db_path,
        chunk_prefix=CHUNK_PREFIX,
        empty_factory=empty_yfinance_dataframe,
    )
    today_ts = to_timestamp(
        dt.datetime.now(dt.timezone.utc).date() if today is None else today
    )
    as_of_ts = today_ts if as_of_date is None else to_timestamp(as_of_date)
    missing = get_missing_ticker_ranges(
        existing,
        resolved_map,
        default_start=default_start,
        as_of_date=as_of_ts,
        max_stale_days=max_stale_days,
        symbol_col="yahoo_ticker",
        preserve_stored_symbol=not explicit_map,
        today=today_ts,
        ticker_fetched_dates=ticker_fetched_dates,
    )
    if missing.empty:
        logger.info("Dataset at %s is already up to date", db_path)
        return existing.drop(columns=[FETCHED_AT_COL], errors="ignore")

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
        return existing.drop(columns=[FETCHED_AT_COL], errors="ignore")

    new_data = (
        pd.concat(new_chunks, ignore_index=True)
        .drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
        .sort_values(["numerai_ticker", "date"])
        .reset_index(drop=True)
    )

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
            to_timestamp(default_start).strftime("%Y-%m-%d")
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
            non_backfilled_new = new_data[
                ~new_data["numerai_ticker"].isin(backfilled_tickers)
            ]
            parts_new = [df for df in (non_backfilled_new, backfill_df) if not df.empty]
            new_data = (
                pd.concat(parts_new, ignore_index=True)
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
        return existing.drop(columns=[FETCHED_AT_COL], errors="ignore")

    new_data = new_data.assign(
        date=to_naive_date_ns(new_data["date"]), **{FETCHED_AT_COL: today_ts}
    )

    if existing.empty:
        combined = new_data
    else:
        existing_kept = (
            existing[~existing["numerai_ticker"].isin(backfilled_tickers)]
            if backfilled_any
            else existing
        )
        if existing_kept.empty:
            combined = new_data
        else:
            combined = (
                pd.concat([existing_kept, new_data], ignore_index=True)
                .drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
                .sort_values(["numerai_ticker", "date"])
                .reset_index(drop=True)
            )

    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    chunk_path = db_path / f"{CHUNK_PREFIX}{timestamp}.parquet"

    if backfilled_any and prior_chunks:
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

    return combined.drop(columns=[FETCHED_AT_COL], errors="ignore")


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
    """Build Yahoo Finance OHLCV features keyed on ``[ticker_col, date_col]``."""
    return build_ohlcv_features(
        ohlcv,
        rsi_intervals=rsi_intervals,
        sma_intervals=sma_intervals,
        return_horizons=return_horizons,
        lag_days=lag_days,
        variable=variable,
        relative_sma=relative_sma,
        num_bins=num_bins,
        ticker_col=ticker_col,
        date_col=date_col,
        prefix=prefix,
    )


def build_additive_yfinance_dataset(
    universe: pd.DataFrame,
    db_dir: PathLike,
    *,
    ticker_map: Optional[pd.DataFrame] = None,
    default_start: DateLike = "2002-12-01",
    as_of_date: Optional[DateLike] = None,
    max_stale_days: Optional[int] = None,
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
        resolved_as_of = to_naive_date_ns(universe[date_col]).max()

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
    requested_tickers = (
        set(ticker_map["numerai_ticker"].astype(str))
        if ticker_map is not None
        else set(universe[ticker_col].astype(str))
    )
    universe_ohlcv = ohlcv[ohlcv["numerai_ticker"].isin(requested_tickers)]
    features, feature_names = build_yfinance_features(
        universe_ohlcv,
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
