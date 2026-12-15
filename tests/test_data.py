import builtins
import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from numerai_tools.data import (
    OHLCV_COLUMNS,
    add_quintile_lag_features,
    add_rsi_features,
    add_sma_features,
    add_var_change_features,
    align_features_to_dates,
    build_additive_yfinance_dataset,
    build_yahoo_ticker_map,
    build_yfinance_features,
    cross_sectional_quintile,
    download_yfinance_ohlcv,
    empty_ohlcv_dataframe,
    get_missing_ticker_ranges,
    load_parquet_dataset,
    normalize_yfinance_download,
    numerai_ticker_to_yahoo,
    parse_lag_steps,
    relative_strength_index,
    simple_moving_average,
    update_yfinance_dataset,
)


def make_synthetic_ohlcv(
    tickers: list[str],
    dates: pd.DatetimeIndex,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for idx, ticker in enumerate(tickers):
        yahoo = numerai_ticker_to_yahoo(ticker) or ticker
        base = 50.0 * (idx + 1)
        steps = rng.normal(0.001, 0.02, size=len(dates))
        prices = base * np.cumprod(1.0 + steps)
        for date, price in zip(dates, prices):
            rows.append(
                {
                    "date": date,
                    "numerai_ticker": ticker,
                    "yahoo_ticker": yahoo,
                    "open": np.float32(price * 0.99),
                    "high": np.float32(price * 1.01),
                    "low": np.float32(price * 0.98),
                    "close": np.float32(price),
                    "adj_close": np.float32(price),
                    "volume": float(1_000_000),
                }
            )
    return pd.DataFrame(rows)


class TestTickerMapping(unittest.TestCase):
    def test_numerai_ticker_to_yahoo(self) -> None:
        assert numerai_ticker_to_yahoo("AAPL US") == "AAPL"
        assert numerai_ticker_to_yahoo("BRK.B US") == "BRK-B"
        assert numerai_ticker_to_yahoo("BRK/B US") == "BRK-B"
        assert numerai_ticker_to_yahoo("1332 JP") == "1332.T"
        assert numerai_ticker_to_yahoo("1 HK") == "0001.HK"
        assert numerai_ticker_to_yahoo("1024 HK") == "1024.HK"
        assert numerai_ticker_to_yahoo("AC* MX") == "AC.MX"
        assert numerai_ticker_to_yahoo("AAF GB") == "AAF.L"
        assert numerai_ticker_to_yahoo("000100 KR") == "000100.KS"
        assert numerai_ticker_to_yahoo("INVALID") is None
        assert numerai_ticker_to_yahoo("FOO ZZ") is None
        assert numerai_ticker_to_yahoo("AAPL US", {"US": ".US"}) == "AAPL.US"

    def test_build_yahoo_ticker_map_deduplicates_and_drops_collisions(self) -> None:
        ticker_map = build_yahoo_ticker_map(
            ["MSFT US", "AAPL US", "AAPL US", "BRK.B US", "BRK/B US", "BAD ZZ"]
        )
        assert list(ticker_map.columns) == ["numerai_ticker", "yahoo_ticker"]
        assert ticker_map["yahoo_ticker"].is_unique
        assert set(ticker_map["yahoo_ticker"]) == {"AAPL", "BRK-B", "MSFT"}
        # Deterministic first sorted numerai_ticker wins collision ("BRK.B US" < "BRK/B US")
        brk_row = ticker_map[ticker_map["yahoo_ticker"] == "BRK-B"].iloc[0]
        assert brk_row["numerai_ticker"] == "BRK.B US"

    def test_build_yahoo_ticker_map_empty(self) -> None:
        ticker_map = build_yahoo_ticker_map(["UNKNOWN ZZ"])
        assert ticker_map.empty
        assert list(ticker_map.columns) == ["numerai_ticker", "yahoo_ticker"]


class TestNormalizeAndDownload(unittest.TestCase):
    def test_normalize_multiindex_by_ticker_and_drops_failed_tickers(self) -> None:
        dates = pd.to_datetime(["2026-12-01", "2026-12-02"], utc=True)
        cols = pd.MultiIndex.from_product(
            [["AAPL", "FAIL"], ["Open", "High", "Low", "Close", "Adj Close", "Volume"]],
            names=["Ticker", "Price"],
        )
        raw = pd.DataFrame(
            [
                [100.0, 102.0, 99.0, 101.0, 101.0, 1000.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                [101.0, 103.0, 100.0, 102.0, 102.0, 2000.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            ],
            index=dates,
            columns=cols,
        )
        ticker_map = pd.DataFrame(
            {"numerai_ticker": ["AAPL US", "FAIL US"], "yahoo_ticker": ["AAPL", "FAIL"]}
        )
        out = normalize_yfinance_download(raw, ticker_map)
        assert tuple(out.columns) == OHLCV_COLUMNS
        assert len(out) == 2
        assert list(out["numerai_ticker"]) == ["AAPL US", "AAPL US"]
        assert out["date"].dt.tz is None
        assert out["date"].dtype == np.dtype("datetime64[ns]")

    def test_normalize_multiindex_by_column(self) -> None:
        dates = pd.to_datetime(["2026-12-01", "2026-12-02"])
        cols = pd.MultiIndex.from_product(
            [["Open", "High", "Low", "Close", "Adj Close", "Volume"], ["AAPL"]],
            names=["Price", "Ticker"],
        )
        raw = pd.DataFrame(
            [
                [100.0, 102.0, 99.0, 101.0, 101.0, 1000.0],
                [101.0, 103.0, 100.0, 102.0, 102.0, 2000.0],
            ],
            index=dates,
            columns=cols,
        )
        ticker_map = pd.DataFrame({"numerai_ticker": ["AAPL US"], "yahoo_ticker": ["AAPL"]})
        out = normalize_yfinance_download(raw, ticker_map)
        assert len(out) == 2
        assert list(out["yahoo_ticker"]) == ["AAPL", "AAPL"]

    def test_normalize_flat_single_ticker_frame(self) -> None:
        dates = pd.to_datetime(["2026-12-01", "2026-12-02"])
        raw = pd.DataFrame(
            {
                "Open": [10.0, 11.0],
                "High": [12.0, 13.0],
                "Low": [9.0, 10.0],
                "Close": [11.0, 12.0],
                "Adj Close": [11.0, 12.0],
                "Volume": [500.0, 600.0],
            },
            index=dates,
        )
        ticker_map = pd.DataFrame({"numerai_ticker": ["AAPL US"], "yahoo_ticker": ["AAPL"]})
        out = normalize_yfinance_download(raw, ticker_map)
        assert len(out) == 2
        assert out["adj_close"].iloc[-1] == np.float32(12.0)

        two_row_map = pd.DataFrame(
            {"numerai_ticker": ["AAPL US", "MSFT US"], "yahoo_ticker": ["AAPL", "MSFT"]}
        )
        with self.assertRaises(ValueError):
            normalize_yfinance_download(raw, two_row_map)

    def test_download_yfinance_ohlcv_batches_and_filters_start(self) -> None:
        ticker_map = build_yahoo_ticker_map(["AAPL US", "MSFT US", "GOOG US"])
        calls: list[tuple[list[str], str, str]] = []

        def fake_download(tickers, start, end, **kwargs):
            calls.append((list(tickers), start, end))
            # Include one prior-day bar to verify timezone guard drops date < start
            dates = pd.to_datetime(["2026-11-30", "2026-12-01", "2026-12-02"])
            cols = pd.MultiIndex.from_product(
                [tickers, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]],
                names=["Ticker", "Price"],
            )
            data = np.ones((len(dates), len(cols)), dtype=float) * 100.0
            return pd.DataFrame(data, index=dates, columns=cols)

        fake_yf = MagicMock()
        fake_yf.download.side_effect = fake_download
        with patch.dict("sys.modules", {"yfinance": fake_yf}):
            df = download_yfinance_ohlcv(
                ticker_map, start="2026-12-01", end="2026-12-02", batch_size=2
            )

        assert len(calls) == 2
        # Inclusive end='2026-12-02' becomes exclusive end='2026-12-03' for yfinance
        assert calls[0][1:] == ("2026-12-01", "2026-12-03")
        assert df["date"].min() == pd.Timestamp("2026-12-01")
        assert df["date"].max() == pd.Timestamp("2026-12-02")
        assert set(df["numerai_ticker"]) == {"AAPL US", "GOOG US", "MSFT US"}

    def test_download_yfinance_ohlcv_missing_dependency_message(self) -> None:
        ticker_map = build_yahoo_ticker_map(["AAPL US"])
        real_import = builtins.__import__

        def block_yfinance(name, *args, **kwargs):
            if name == "yfinance":
                raise ImportError("No module named 'yfinance'")
            return real_import(name, *args, **kwargs)

        with patch.dict("sys.modules", {"yfinance": None}):
            with patch("builtins.__import__", side_effect=block_yfinance):
                with self.assertRaises(ImportError) as ctx:
                    download_yfinance_ohlcv(ticker_map, start="2026-12-01", end="2026-12-02")
        assert "numerai-tools[data]" in str(ctx.exception)


class TestIncrementalParquetStorage(unittest.TestCase):
    def test_get_missing_ticker_ranges(self) -> None:
        existing = pd.DataFrame(
            {
                "numerai_ticker": ["AAPL US", "MSFT US", "OLD US"],
                "date": pd.to_datetime(["2026-12-10", "2026-12-14", "2024-01-01"]),
            }
        )
        ticker_map = build_yahoo_ticker_map(
            ["AAPL US", "MSFT US", "OLD US", "NVDA US"]
        )
        missing = get_missing_ticker_ranges(
            existing,
            ticker_map,
            default_start="2020-01-01",
            as_of_date="2026-12-14",
            max_stale_days=365,
        )
        by_ticker = dict(zip(missing["numerai_ticker"], missing["start"]))
        # NVDA is missing -> default_start
        # AAPL is outdated -> max_date + 1 day
        # MSFT is up to date -> omitted
        # OLD is older than 365 days -> omitted (delisted guard)
        assert by_ticker == {"NVDA US": "2020-01-01", "AAPL US": "2026-12-11"}

        # With max_stale_days=None, OLD is also refreshed
        missing_all = get_missing_ticker_ranges(
            existing,
            ticker_map,
            default_start="2020-01-01",
            as_of_date="2026-12-14",
            max_stale_days=None,
        )
        assert "OLD US" in set(missing_all["numerai_ticker"])

    def test_update_yfinance_dataset_is_additive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = pathlib.Path(tmp) / "yf"
            assert load_parquet_dataset(db_dir).empty

            download_calls: list[tuple[list[str], str, str]] = []

            def fake_downloader(tmap: pd.DataFrame, start: str, end: pd.Timestamp) -> pd.DataFrame:
                tickers = sorted(tmap["numerai_ticker"].tolist())
                download_calls.append((tickers, start, end.strftime("%Y-%m-%d")))
                dates = pd.bdate_range(start, end)
                if len(dates) == 0:
                    return empty_ohlcv_dataframe()
                return make_synthetic_ohlcv(tickers, dates, seed=1)

            # Initial load for AAPL & MSFT through 2026-12-04
            df1 = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                downloader=fake_downloader,
            )
            assert len(list(db_dir.glob("*.parquet"))) == 1
            assert set(df1["numerai_ticker"]) == {"AAPL US", "MSFT US"}
            assert df1["date"].max() == pd.Timestamp("2026-12-04")
            assert len(download_calls) == 1

            # Second run with same as_of_date does zero downloads
            df_noop = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                downloader=fake_downloader,
            )
            assert len(download_calls) == 1
            assert len(df_noop) == len(df1)

            # Third run advances as_of_date and adds NVDA:
            # AAPL & MSFT only fetch 2026-12-05..2026-12-08; NVDA fetches 2026-12-01..2026-12-08
            df2 = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US", "NVDA US"],
                default_start="2026-12-01",
                as_of_date="2026-12-08",
                downloader=fake_downloader,
            )
            assert len(list(db_dir.glob("*.parquet"))) == 2
            assert set(df2["numerai_ticker"]) == {"AAPL US", "MSFT US", "NVDA US"}
            assert df2["date"].max() == pd.Timestamp("2026-12-08")
            assert download_calls[1] == (["NVDA US"], "2026-12-01", "2026-12-08")
            assert download_calls[2] == (["AAPL US", "MSFT US"], "2026-12-05", "2026-12-08")

            # Reloading from disk matches returned DataFrame
            reloaded = load_parquet_dataset(db_dir)
            pd.testing.assert_frame_equal(df2, reloaded)

            # recreate=True wipes prior chunks and starts clean
            df3 = update_yfinance_dataset(
                db_dir,
                ["AAPL US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                recreate=True,
                downloader=fake_downloader,
            )
            assert len(list(db_dir.glob("*.parquet"))) == 1
            assert set(df3["numerai_ticker"]) == {"AAPL US"}


class TestFeatures(unittest.TestCase):
    def test_relative_strength_index_extremes(self) -> None:
        up = pd.Series(np.arange(1.0, 20.0))
        rsi_up = relative_strength_index(up, interval=5)
        assert rsi_up.iloc[:5].isna().all()
        assert np.allclose(rsi_up.iloc[5:], 100.0)

        down = pd.Series(np.arange(20.0, 1.0, -1.0))
        rsi_down = relative_strength_index(down, interval=5)
        assert np.allclose(rsi_down.iloc[5:], 0.0)

        osc = pd.Series([10.0, 11.0, 10.0, 11.0, 10.0, 11.0, 10.0])
        rsi_osc = relative_strength_index(osc, interval=4)
        assert np.isclose(rsi_osc.iloc[-1], 50.0)

    def test_simple_moving_average(self) -> None:
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        sma = simple_moving_average(s, interval=3)
        assert sma.iloc[:2].isna().all()
        assert np.allclose(sma.iloc[2:], [2.0, 3.0, 4.0])

    def test_cross_sectional_quintile(self) -> None:
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, np.nan])
        q = cross_sectional_quintile(s, num_bins=5)
        assert list(q.iloc[:5]) == [0.0, 1.0, 2.0, 3.0, 4.0]
        assert pd.isna(q.iloc[5])

        const = pd.Series([5.0, 5.0, 5.0])
        assert cross_sectional_quintile(const, num_bins=5).isna().all()

    def test_parse_lag_steps(self) -> None:
        assert parse_lag_steps(3) == [0, 1, 2, 3]
        assert parse_lag_steps(0) == [0]
        assert parse_lag_steps([5, 2, 5]) == [0, 2, 5]
        with self.assertRaises(ValueError):
            parse_lag_steps(-1)
        with self.assertRaises(ValueError):
            parse_lag_steps([])
        with self.assertRaises(ValueError):
            parse_lag_steps(True)  # type: ignore[arg-type]

    def test_add_var_change_features_pure_and_sorted(self) -> None:
        df = pd.DataFrame(
            {
                "numerai_ticker": ["AAPL US", "AAPL US", "MSFT US", "MSFT US"],
                "date": pd.to_datetime(["2026-12-02", "2026-12-01", "2026-12-01", "2026-12-02"]),
                "adj_close": [110.0, 100.0, 200.0, 180.0],
            }
        )
        orig_cols = list(df.columns)
        out, names = add_var_change_features(df, num_days=1)
        # Input is never mutated
        assert list(df.columns) == orig_cols
        assert names == ["feature_yfinance_adj_close_pct_change_1d"]

        aapl = out[out["numerai_ticker"] == "AAPL US"].reset_index(drop=True)
        msft = out[out["numerai_ticker"] == "MSFT US"].reset_index(drop=True)
        assert pd.isna(aapl.loc[0, names[0]])
        assert np.isclose(aapl[names[0]].iloc[1], 0.10, atol=1e-6)
        assert pd.isna(msft[names[0]].iloc[0])
        assert np.isclose(msft[names[0]].iloc[1], -0.10, atol=1e-6)

    def test_add_quintile_lag_features_math(self) -> None:
        dates = pd.bdate_range("2026-11-02", periods=6)
        tickers = [f"T{i} US" for i in range(5)]
        rows = []
        for d_idx, date in enumerate(dates):
            for t_idx, ticker in enumerate(tickers):
                # Rotate ordering across days so diffs are non-zero
                rows.append(
                    {
                        "numerai_ticker": ticker,
                        "date": date,
                        "score": float((t_idx + d_idx) % 5),
                    }
                )
        df = pd.DataFrame(rows)
        out, names = add_quintile_lag_features(df, "score", "feature_test", lag_days=2)
        expected = [
            "feature_test_quintile_lag_0",
            "feature_test_quintile_lag_1",
            "feature_test_quintile_lag_2",
            "feature_test_diff_0",
            "feature_test_diff_1",
            "feature_test_abs_diff_0",
            "feature_test_abs_diff_1",
        ]
        assert names == expected
        valid = out.dropna(subset=names)
        assert not valid.empty
        assert np.allclose(
            valid["feature_test_diff_0"],
            valid["feature_test_quintile_lag_0"] - valid["feature_test_quintile_lag_1"],
        )
        assert np.allclose(
            valid["feature_test_abs_diff_0"],
            valid["feature_test_diff_0"].abs(),
        )

    def test_add_rsi_features_direct(self) -> None:
        tickers = [f"T{i} US" for i in range(6)]
        dates = pd.bdate_range("2026-09-01", periods=25)
        ohlcv = make_synthetic_ohlcv(tickers, dates, seed=11)
        orig_cols = list(ohlcv.columns)
        out, names = add_rsi_features(ohlcv, interval=5, lag_days=2)
        assert list(ohlcv.columns) == orig_cols
        assert len(names) == 7
        assert all(n.startswith("feature_yfinance_rsi_5_adj_close_") for n in names)
        last = out[out["date"] == dates[-1]]
        assert last[names].notna().all().all()

    def test_add_sma_features_relative_is_scale_invariant(self) -> None:
        dates = pd.bdate_range("2026-10-01", periods=10)
        # Stock A is 10x price of Stock B, but B grows faster relative to its SMA
        rows = []
        for i, date in enumerate(dates):
            for idx, (ticker, base, rate) in enumerate(
                [
                    ("T0 US", 10000.0, 0.001),
                    ("T1 US", 5000.0, 0.002),
                    ("T2 US", 1000.0, 0.005),
                    ("T3 US", 500.0, 0.010),
                    ("T4 US", 10.0, 0.030),
                ]
            ):
                rows.append(
                    {
                        "numerai_ticker": ticker,
                        "date": date,
                        "adj_close": base * ((1.0 + rate) ** i),
                    }
                )
        df = pd.DataFrame(rows)
        rel_out, rel_names = add_sma_features(df, interval=3, lag_days=0, relative=True)
        raw_out, raw_names = add_sma_features(df, interval=3, lag_days=0, relative=False)
        last_date = dates[-1]
        rel_last = rel_out[rel_out["date"] == last_date].set_index("numerai_ticker")
        raw_last = raw_out[raw_out["date"] == last_date].set_index("numerai_ticker")
        # Under relative SMA, fastest-growing cheap stock T4 is top quintile (4)
        assert rel_last.loc["T4 US", rel_names[0]] == 4.0
        # Under raw SMA, highest nominal price stock T0 is top quintile (4)
        assert raw_last.loc["T0 US", raw_names[0]] == 4.0

    def test_build_yfinance_features(self) -> None:
        tickers = [f"T{i} US" for i in range(6)]
        dates = pd.bdate_range("2026-09-01", periods=40)
        ohlcv = make_synthetic_ohlcv(tickers, dates)
        feats, names = build_yfinance_features(
            ohlcv,
            rsi_intervals=(5,),
            sma_intervals=(5,),
            return_horizons=(1, 5),
            lag_days=2,
        )
        assert list(feats.columns) == ["numerai_ticker", "date", *names]
        assert all(name.startswith("feature_yfinance_") for name in names)
        # Last date should have complete, non-null features
        last = feats[feats["date"] == dates[-1]]
        assert len(last) == len(tickers)
        assert last[names].notna().all().all()


class TestAlignmentAndEndToEnd(unittest.TestCase):
    def test_align_features_to_dates_holiday_fallback_and_no_lookahead(self) -> None:
        features = pd.DataFrame(
            {
                "numerai_ticker": ["AAPL US", "AAPL US", "MSFT US", "JP US"],
                "date": pd.to_datetime(
                    ["2026-12-10", "2026-12-14", "2026-12-11", "2026-12-08"]
                ),
                "feature_x": [1.0, 99.0, 2.0, 3.0],
            }
        )
        # Universe has string dates, custom index, and non-sorted order:
        # - AAPL on 2026-12-11 falls back 1 day to 2026-12-10 (NOT future 2026-12-14!)
        # - MSFT on 2026-12-11 matches exact date
        # - JP on 2026-12-11 is 3 days stale (> max_staleness_days=1) -> NaN
        # - UNKNOWN has no features -> NaN
        universe = pd.DataFrame(
            {
                "numerai_ticker": ["MSFT US", "AAPL US", "JP US", "UNKNOWN US"],
                "date": ["2026-12-11", "2026-12-11", "2026-12-11", "2026-12-11"],
                "target": [0.5, 0.25, 0.75, 0.5],
            },
            index=["row_b", "row_a", "row_c", "row_d"],
        )
        aligned = align_features_to_dates(features, universe, max_staleness_days=1)
        assert list(aligned.index) == ["row_b", "row_a", "row_c", "row_d"]
        assert list(aligned["numerai_ticker"]) == ["MSFT US", "AAPL US", "JP US", "UNKNOWN US"]
        assert aligned["date"].dtype == universe["date"].dtype
        assert aligned.loc["row_b", "feature_x"] == 2.0
        assert aligned.loc["row_a", "feature_x"] == 1.0
        assert pd.isna(aligned.loc["row_c", "feature_x"])
        assert pd.isna(aligned.loc["row_d", "feature_x"])

        # Overlapping feature column raises ValueError
        with self.assertRaises(ValueError):
            align_features_to_dates(features, aligned, max_staleness_days=1)

    def test_build_additive_yfinance_dataset_end_to_end(self) -> None:
        tickers = [f"T{i} US" for i in range(6)]
        dates = pd.bdate_range("2026-10-01", periods=35)
        full_ohlcv = make_synthetic_ohlcv(tickers, dates, seed=7)

        def fake_downloader(tmap: pd.DataFrame, start: str, end: pd.Timestamp) -> pd.DataFrame:
            wanted = set(tmap["numerai_ticker"])
            start_ts = pd.Timestamp(start)
            return full_ohlcv[
                full_ohlcv["numerai_ticker"].isin(wanted)
                & (full_ohlcv["date"] >= start_ts)
                & (full_ohlcv["date"] <= end)
            ].copy()

        universe = pd.DataFrame(
            {
                "numerai_ticker": tickers,
                "date": [dates[-1].strftime("%Y-%m-%d")] * len(tickers),
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            enriched, feature_names = build_additive_yfinance_dataset(
                universe,
                db_dir=tmp,
                default_start="2026-10-01",
                rsi_intervals=(5,),
                sma_intervals=(5,),
                return_horizons=(1, 5),
                lag_days=2,
                downloader=fake_downloader,
            )
            assert len(enriched) == len(universe)
            assert list(enriched["numerai_ticker"]) == tickers
            assert enriched[feature_names].notna().all().all()
            assert len(list(pathlib.Path(tmp).glob("*.parquet"))) == 1


if __name__ == "__main__":
    unittest.main()
