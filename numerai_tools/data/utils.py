"""Generic functional helpers for building additive market-data datasets for Numerai."""

from __future__ import annotations

import datetime as dt
import pathlib
import re
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

DateLike = Union[str, dt.date, dt.datetime, pd.Timestamp]
PathLike = Union[str, pathlib.Path]

FETCHED_AT_COL = "_fetched_at"

OHLCV_COLUMNS: Tuple[str, ...] = (
    "date",
    "numerai_ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
)


def _chunk_filename_pattern(chunk_prefix: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(chunk_prefix)}(\d{{8}})T\d{{6}}_\d{{6}}Z\.parquet$")


def to_timestamp(value: DateLike) -> pd.Timestamp:
    """Convert a date-like scalar to a tz-naive normalized Timestamp.

    Timezone-aware values drop their timezone without shifting to UTC so
    exchange-local calendar dates are preserved.
    """
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def to_naive_date_ns(series: pd.Series) -> pd.Series:
    """Convert a Series of dates to tz-naive normalized ``datetime64[ns]``.

    Timezone-aware values drop their timezone without shifting to UTC so
    exchange-local calendar dates are preserved.
    """
    ts = pd.to_datetime(series)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        ts = ts.dt.tz_localize(None)
    return ts.dt.normalize().astype("datetime64[ns]")


def _feature_base_name(name: str, prefix: Optional[str]) -> str:
    if prefix:
        return f"feature_{prefix}_{name}"
    return f"feature_{name}"


def empty_ohlcv_dataframe(extra_string_cols: Sequence[str] = ()) -> pd.DataFrame:
    """Return an empty OHLCV DataFrame with canonical dtypes."""
    data: Dict[str, pd.Series] = {
        "date": pd.Series([], dtype="datetime64[ns]"),
        "numerai_ticker": pd.Series([], dtype="object"),
    }
    for col in extra_string_cols:
        data[col] = pd.Series([], dtype="object")
    data.update(
        {
            "open": pd.Series([], dtype="float32"),
            "high": pd.Series([], dtype="float32"),
            "low": pd.Series([], dtype="float32"),
            "close": pd.Series([], dtype="float32"),
            "adj_close": pd.Series([], dtype="float32"),
            "volume": pd.Series([], dtype="float64"),
        }
    )
    return pd.DataFrame(data)


def list_chunk_files(
    db_path: pathlib.Path,
    chunk_prefix: str = "chunk_",
) -> List[pathlib.Path]:
    """List timestamped Parquet chunk files matching ``chunk_prefix`` in ``db_path``."""
    if not db_path.exists() or not db_path.is_dir():
        return []
    pattern = _chunk_filename_pattern(chunk_prefix)
    return sorted(
        child
        for child in db_path.iterdir()
        if child.is_file() and pattern.match(child.name) is not None
    )


def chunk_utc_date(
    chunk_file: pathlib.Path,
    chunk_prefix: str = "chunk_",
) -> Optional[pd.Timestamp]:
    """Extract the UTC calendar date from a timestamped chunk filename."""
    match = _chunk_filename_pattern(chunk_prefix).match(chunk_file.name)
    if match is None:
        return None
    return pd.Timestamp(match.group(1))


def load_parquet_with_fetch_dates(
    db_dir: PathLike,
    *,
    chunk_prefix: str = "chunk_",
    empty_factory: Optional[Callable[[], pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, Dict[str, pd.Timestamp]]:
    """Load deduplicated OHLCV Parquet chunks along with each ticker's latest fetch date."""
    make_empty = empty_ohlcv_dataframe if empty_factory is None else empty_factory
    path = pathlib.Path(db_dir)
    if not path.exists():
        return make_empty(), {}

    if path.is_file():
        parquet_files = [path]
    else:
        parquet_files = list_chunk_files(path, chunk_prefix=chunk_prefix)

    if not parquet_files:
        return make_empty(), {}

    non_empty: List[pd.DataFrame] = []
    for parquet_file in parquet_files:
        frame = pd.read_parquet(parquet_file)
        if frame.empty:
            continue
        frame = frame.copy()
        if FETCHED_AT_COL not in frame.columns:
            c_date = chunk_utc_date(parquet_file, chunk_prefix=chunk_prefix)
            frame[FETCHED_AT_COL] = pd.NaT if c_date is None else c_date
        else:
            frame[FETCHED_AT_COL] = to_naive_date_ns(frame[FETCHED_AT_COL])
        non_empty.append(frame)

    if not non_empty:
        return make_empty(), {}

    combined = pd.concat(non_empty, ignore_index=True)
    combined["date"] = to_naive_date_ns(combined["date"])
    combined[FETCHED_AT_COL] = to_naive_date_ns(combined[FETCHED_AT_COL])
    deduped = (
        combined.drop_duplicates(subset=["numerai_ticker", "date"], keep="last")
        .sort_values(["numerai_ticker", "date"])
        .reset_index(drop=True)
    )
    latest_rows = deduped.drop_duplicates(subset=["numerai_ticker"], keep="last")
    ticker_fetched_dates: Dict[str, pd.Timestamp] = {
        str(nt): pd.Timestamp(ft)
        for nt, ft in zip(latest_rows["numerai_ticker"], latest_rows[FETCHED_AT_COL])
        if pd.notna(ft)
    }
    return deduped, ticker_fetched_dates


def load_parquet_dataset(
    db_dir: PathLike,
    *,
    chunk_prefix: str = "chunk_",
    empty_factory: Optional[Callable[[], pd.DataFrame]] = None,
) -> pd.DataFrame:
    """Load and deduplicate an additive OHLCV Parquet dataset from disk.

    When ``db_dir`` is a directory, reads only timestamped chunk files matching
    ``<chunk_prefix><YYYYMMDD>T<HHMMSS>_<ffffff>Z.parquet`` so unrelated Parquet
    files in the same folder are ignored. Passing a single ``.parquet`` file
    path reads that file directly.
    """
    data, _ = load_parquet_with_fetch_dates(
        db_dir, chunk_prefix=chunk_prefix, empty_factory=empty_factory
    )
    if FETCHED_AT_COL in data.columns:
        data = data.drop(columns=[FETCHED_AT_COL])
    return data


def get_missing_ticker_ranges(
    existing_data: pd.DataFrame,
    ticker_map: pd.DataFrame,
    default_start: DateLike = "2002-12-01",
    as_of_date: Optional[DateLike] = None,
    max_stale_days: Optional[int] = 365,
    *,
    symbol_col: str = "yahoo_ticker",
    preserve_stored_symbol: bool = True,
    today: Optional[DateLike] = None,
    ticker_fetched_dates: Optional[Mapping[str, DateLike]] = None,
) -> pd.DataFrame:
    """Determine which tickers are missing or outdated in a local OHLCV store.

    Outdated tickers start from their second-most-recent stored trading date
    (falling back to ``date_max`` when only one bar is stored). Overlapping one
    finalized bar prior to ``date_max`` allows incremental updates to both
    overwrite potentially partial ``date_max`` bars and detect corporate-action
    back-adjustments on a finalized bar.

    Arguments:
        existing_data: Existing OHLCV DataFrame containing ``numerai_ticker`` and ``date``.
        ticker_map: Target DataFrame containing ``numerai_ticker`` and ``symbol_col``.
        default_start: Start date for tickers not yet present in ``existing_data``.
        as_of_date: Target latest date to bring tickers up to (defaults to UTC today).
        max_stale_days: Skip re-querying tickers whose latest stored bar lags the
            store's own newest bar by more than this many days. Pass ``None`` to
            refresh all outdated tickers.
        symbol_col: Name of the vendor symbol column in ``ticker_map`` and
            ``existing_data``.
        preserve_stored_symbol: When ``True``, keep each ticker's previously
            stored vendor symbol. Pass ``False`` when the caller supplies an
            explicit ``ticker_map`` override.
        today: Optional override for today's UTC date.
        ticker_fetched_dates: Optional mapping of ``numerai_ticker`` to the UTC
            date on which its latest stored bar was fetched.

    Returns:
        DataFrame with columns ``['numerai_ticker', symbol_col, 'start']``.
    """
    if ticker_map.empty:
        return pd.DataFrame(
            {
                "numerai_ticker": pd.Series([], dtype="object"),
                symbol_col: pd.Series([], dtype="object"),
                "start": pd.Series([], dtype="object"),
            }
        )

    default_start_str = to_timestamp(default_start).strftime("%Y-%m-%d")
    today_ts = to_timestamp(
        dt.datetime.now(dt.timezone.utc).date() if today is None else today
    )
    as_of_ts = today_ts if as_of_date is None else to_timestamp(as_of_date)

    target = ticker_map[["numerai_ticker", symbol_col]].drop_duplicates(
        subset=["numerai_ticker"], keep="first"
    )

    if existing_data.empty:
        return target.assign(start=default_start_str).reset_index(drop=True)

    dated = existing_data.assign(_date=to_naive_date_ns(existing_data["date"]))
    available = (
        dated.groupby("numerai_ticker", as_index=False)
        .agg(date_max=("_date", "max"))
    )
    dated_with_max = dated.merge(available, on="numerai_ticker", how="left")
    prior_bars = (
        dated_with_max[dated_with_max["_date"] < dated_with_max["date_max"]]
        .groupby("numerai_ticker", as_index=False)
        .agg(date_prev=("_date", "max"))
    )
    available = available.merge(prior_bars, on="numerai_ticker", how="left")
    available["overlap_start"] = available["date_prev"].fillna(available["date_max"])

    if preserve_stored_symbol and symbol_col in existing_data.columns:
        latest_sym = (
            dated.sort_values(["numerai_ticker", "_date"])
            .drop_duplicates(subset=["numerai_ticker"], keep="last")[
                ["numerai_ticker", symbol_col]
            ]
            .rename(columns={symbol_col: "_stored_symbol"})
        )
        target = target.merge(latest_sym, on="numerai_ticker", how="left")
        target[symbol_col] = target["_stored_symbol"].fillna(target[symbol_col])
        target = target[["numerai_ticker", symbol_col]]

    merged = target.merge(available, on="numerai_ticker", how="left")

    missing = merged.loc[
        merged["date_max"].isna(), ["numerai_ticker", symbol_col]
    ].assign(start=default_start_str)

    if as_of_ts >= today_ts:
        outdated_mask = merged["date_max"].notna() & (merged["date_max"] <= as_of_ts)
    else:
        outdated_mask = merged["date_max"].notna() & (merged["date_max"] < as_of_ts)
        if ticker_fetched_dates:
            fetched_map = {
                str(k): to_timestamp(v) for k, v in ticker_fetched_dates.items()
            }
            fetched_series = merged["numerai_ticker"].map(fetched_map)
            partial_same_day = (
                merged["date_max"].notna()
                & (merged["date_max"] == as_of_ts)
                & fetched_series.notna()
                & (fetched_series <= as_of_ts)
            )
            outdated_mask = outdated_mask | partial_same_day

    if max_stale_days is not None:
        store_max = available["date_max"].max()
        cutoff = store_max - pd.Timedelta(days=max_stale_days)
        outdated_mask = outdated_mask & (merged["date_max"] > cutoff)

    outdated = merged.loc[
        outdated_mask, ["numerai_ticker", symbol_col, "overlap_start"]
    ].copy()
    outdated["start"] = outdated["overlap_start"].dt.strftime("%Y-%m-%d")
    outdated = outdated[["numerai_ticker", symbol_col, "start"]]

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
    and an incremental download detects back-adjustment changes so affected
    tickers can be backfilled on a single consistent adjustment basis.
    """
    if existing_data.empty or new_data.empty:
        return []
    old_ov = existing_data[["numerai_ticker", "date", "adj_close"]].assign(
        date=to_naive_date_ns(existing_data["date"])
    )
    new_ov = new_data[["numerai_ticker", "date", "adj_close"]].assign(
        date=to_naive_date_ns(new_data["date"])
    )
    overlap = old_ov.merge(
        new_ov, on=["numerai_ticker", "date"], suffixes=("_old", "_new")
    )
    if before_date is not None:
        overlap = overlap[overlap["date"] < to_timestamp(before_date)]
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


def relative_strength_index(prices: pd.Series, interval: int = 14) -> pd.Series:
    """Compute rolling Relative Strength Index (RSI) on a single ticker's price series."""
    assert interval > 0, "interval must be positive"
    delta = prices.astype("float64").diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.rolling(interval).mean()
    avg_loss = losses.rolling(interval).mean()
    rel_strength = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rel_strength))


def simple_moving_average(prices: pd.Series, interval: int = 14) -> pd.Series:
    """Compute rolling Simple Moving Average (SMA) on a single ticker's price series."""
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
    """Parse ``lag_days`` into a sorted list of non-negative lag steps starting at 0."""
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
    prefix: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Add N-day percentage change for ``variable`` per ticker without mutating ``df``."""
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
    """Create cross-sectional quintiles, per-ticker lags, diffs, and abs diffs."""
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
    prefix: Optional[str] = None,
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
    prefix: Optional[str] = None,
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


def build_ohlcv_features(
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
    prefix: Optional[str] = None,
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
    work[date_col] = to_naive_date_ns(work[date_col])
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
            "_asof_date": to_naive_date_ns(universe[date_col]).to_numpy(),
        }
    ).sort_values(["_asof_date", "_orig_pos"], kind="mergesort")

    right = (
        features[[ticker_col, date_col, *selected_cols]]
        .assign(
            **{
                ticker_col: features[ticker_col].astype(str),
                "_asof_date": to_naive_date_ns(features[date_col]),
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
