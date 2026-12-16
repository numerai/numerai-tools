import builtins
import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from numerai_tools.data.utils import (
    add_quintile_lag_features,
    add_rsi_features,
    add_sma_features,
    add_var_change_features,
    align_features_to_dates,
    cross_sectional_quintile,
    detect_adjustment_drift_tickers,
    get_missing_ticker_ranges,
    parse_lag_steps,
    relative_strength_index,
    simple_moving_average,
)
from numerai_tools.data.yahoo_finance import (
    CHUNK_PREFIX,
    YAHOO_OHLCV_COLUMNS,
    build_additive_yfinance_dataset,
    build_yahoo_ticker_map,
    build_yfinance_features,
    download_yfinance_ohlcv,
    empty_yfinance_dataframe,
    load_yfinance_dataset,
    normalize_yfinance_download,
    numerai_ticker_to_yahoo,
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
        assert numerai_ticker_to_yahoo("NOVO/B DK") == "NOVO-B.CO"
        assert numerai_ticker_to_yahoo("RCI/B CA") == "RCI-B.TO"
        assert numerai_ticker_to_yahoo("BT/A GB") == "BT-A.L"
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
        assert tuple(out.columns) == YAHOO_OHLCV_COLUMNS
        assert len(out) == 2
        assert list(out["numerai_ticker"]) == ["AAPL US", "AAPL US"]
        assert out["date"].dt.tz is None
        assert out["date"].dtype == np.dtype("datetime64[ns]")

    def test_normalize_preserves_east_of_utc_exchange_local_date(self) -> None:
        dates = pd.DatetimeIndex(
            ["2026-12-02 00:00:00", "2026-12-03 00:00:00"], tz="Asia/Tokyo"
        )
        raw = pd.DataFrame(
            {
                "Open": [1000.0, 1010.0],
                "High": [1020.0, 1030.0],
                "Low": [990.0, 1000.0],
                "Close": [1010.0, 1020.0],
                "Adj Close": [1010.0, 1020.0],
                "Volume": [5000.0, 6000.0],
            },
            index=dates,
        )
        ticker_map = pd.DataFrame({"numerai_ticker": ["1332 JP"], "yahoo_ticker": ["1332.T"]})
        out = normalize_yfinance_download(raw, ticker_map)
        assert list(out["date"]) == [pd.Timestamp("2026-12-02"), pd.Timestamp("2026-12-03")]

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
        assert calls[0][1:] == ("2026-12-01", "2026-12-03")
        assert df["date"].min() == pd.Timestamp("2026-12-01")
        assert df["date"].max() == pd.Timestamp("2026-12-02")
        assert set(df["numerai_ticker"]) == {"AAPL US", "GOOG US", "MSFT US"}

    def test_download_yfinance_ohlcv_bidirectional_kr_tw_fallback(self) -> None:
        # Both directions: primary -> secondary (.KS -> .KQ) AND secondary -> primary (.TWO -> .TW)
        ticker_map = pd.DataFrame(
            {
                "numerai_ticker": ["247540 KR", "5347 TW"],
                "yahoo_ticker": ["247540.KS", "5347.TWO"],
            }
        )
        requested: list[list[str]] = []

        def fake_download(tickers, start, end, **kwargs):
            requested.append(list(tickers))
            dates = pd.to_datetime(["2026-12-01", "2026-12-02"])
            cols = pd.MultiIndex.from_product(
                [tickers, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]],
                names=["Ticker", "Price"],
            )
            df = pd.DataFrame(np.nan, index=dates, columns=cols, dtype=float)
            for sym in tickers:
                if sym in ("247540.KQ", "5347.TW"):
                    df.loc[:, (sym, slice(None))] = 50.0
            return df

        fake_yf = MagicMock()
        fake_yf.download.side_effect = fake_download
        with patch.dict("sys.modules", {"yfinance": fake_yf}):
            df = download_yfinance_ohlcv(
                ticker_map, start="2026-12-01", end="2026-12-02"
            )

        assert requested == [["247540.KS", "5347.TWO"], ["247540.KQ", "5347.TW"]]
        yahoo_by_numerai = dict(zip(df["numerai_ticker"], df["yahoo_ticker"]))
        assert yahoo_by_numerai == {"247540 KR": "247540.KQ", "5347 TW": "5347.TW"}

    def test_download_yfinance_ohlcv_fallback_when_old_symbol_only_returns_stale_overlap(
        self,
    ) -> None:
        # 5347.TWO stopped trading on 2026-12-04 and moved to 5347.TW; Yahoo still serves old bars for .TWO
        ticker_map = pd.DataFrame(
            {"numerai_ticker": ["5347 TW"], "yahoo_ticker": ["5347.TWO"]}
        )
        requested: list[list[str]] = []

        def fake_download(tickers, start, end, **kwargs):
            requested.append(list(tickers))
            cols = pd.MultiIndex.from_product(
                [tickers, ["Open", "High", "Low", "Close", "Adj Close", "Volume"]],
                names=["Ticker", "Price"],
            )
            if tickers == ["5347.TWO"]:
                dates = pd.to_datetime(["2026-12-03", "2026-12-04"])
                return pd.DataFrame(50.0, index=dates, columns=cols)
            dates = pd.to_datetime(["2026-12-03", "2026-12-04", "2026-12-07"])
            return pd.DataFrame(55.0, index=dates, columns=cols)

        fake_yf = MagicMock()
        fake_yf.download.side_effect = fake_download
        with patch.dict("sys.modules", {"yfinance": fake_yf}):
            df = download_yfinance_ohlcv(
                ticker_map,
                start="2026-12-03",
                end="2026-12-07",
                min_new_dates={"5347 TW": pd.Timestamp("2026-12-04")},
            )

        assert requested == [["5347.TWO"], ["5347.TW"]]
        assert set(df["yahoo_ticker"]) == {"5347.TW"}
        assert df["date"].max() == pd.Timestamp("2026-12-07")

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
    def test_get_missing_ticker_ranges_and_historical_store_refresh(self) -> None:
        existing = pd.DataFrame(
            {
                "numerai_ticker": ["AAPL US", "AAPL US", "MSFT US", "OLD US"],
                "yahoo_ticker": ["AAPL", "AAPL", "MSFT", "OLD"],
                "date": pd.to_datetime(
                    ["2026-12-09", "2026-12-10", "2026-12-14", "2024-01-01"]
                ),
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
            today="2026-12-15",
        )
        by_ticker = dict(zip(missing["numerai_ticker"], missing["start"]))
        # NVDA is missing -> default_start
        # AAPL is outdated -> starts at second-most-recent bar (2026-12-09)
        # MSFT is at finalized as_of_date (< today) -> omitted
        # OLD lags store_max (2026-12-14) by > 365 days -> omitted
        assert by_ticker == {"NVDA US": "2020-01-01", "AAPL US": "2026-12-09"}

        # Same-day (as_of_date == today) refreshes MSFT so an intraday partial bar is overwritten
        missing_today = get_missing_ticker_ranges(
            existing,
            ticker_map,
            default_start="2020-01-01",
            as_of_date="2026-12-14",
            max_stale_days=365,
            today="2026-12-14",
        )
        assert "MSFT US" in set(missing_today["numerai_ticker"])

        # Per-ticker freshness: MSFT fetched on day D refreshes on D+1 even if another ticker was fetched on D+1
        missing_after_intraday = get_missing_ticker_ranges(
            existing,
            ticker_map,
            default_start="2020-01-01",
            as_of_date="2026-12-14",
            max_stale_days=365,
            today="2026-12-15",
            ticker_fetched_dates={"AAPL US": "2026-12-15", "MSFT US": "2026-12-14"},
        )
        assert "MSFT US" in set(missing_after_intraday["numerai_ticker"])
        # Once MSFT itself is refreshed on D+1, rerunning for day D skips MSFT
        missing_after_finalized = get_missing_ticker_ranges(
            existing,
            ticker_map,
            default_start="2020-01-01",
            as_of_date="2026-12-14",
            max_stale_days=365,
            today="2026-12-15",
            ticker_fetched_dates={"AAPL US": "2026-12-15", "MSFT US": "2026-12-15"},
        )
        assert "MSFT US" not in set(missing_after_finalized["numerai_ticker"])

        # A historical store (built through 2018) still refreshes active tickers for 2026 live
        hist_existing = pd.DataFrame(
            {
                "numerai_ticker": ["AAPL US", "DELISTED US"],
                "date": pd.to_datetime(["2018-12-28", "2010-06-01"]),
            }
        )
        hist_map = build_yahoo_ticker_map(["AAPL US", "DELISTED US"])
        hist_missing = get_missing_ticker_ranges(
            hist_existing,
            hist_map,
            default_start="2002-12-01",
            as_of_date="2026-12-14",
            max_stale_days=365,
            today="2026-12-15",
        )
        assert list(hist_missing["numerai_ticker"]) == ["AAPL US"]
        assert list(hist_missing["start"]) == ["2018-12-28"]

    def test_explicit_ticker_map_overrides_stored_yahoo_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = pathlib.Path(tmp) / "yf"
            seen_yahoo: list[str] = []

            def fake_downloader(tmap: pd.DataFrame, start: str, end: pd.Timestamp) -> pd.DataFrame:
                seen_yahoo.extend(tmap["yahoo_ticker"].tolist())
                dates = pd.bdate_range(start, end)
                rows = []
                for nt, yt in zip(tmap["numerai_ticker"], tmap["yahoo_ticker"]):
                    for d in dates:
                        rows.append(
                            {
                                "date": d,
                                "numerai_ticker": nt,
                                "yahoo_ticker": yt,
                                "open": np.float32(100.0),
                                "high": np.float32(100.0),
                                "low": np.float32(100.0),
                                "close": np.float32(100.0),
                                "adj_close": np.float32(100.0),
                                "volume": 1000.0,
                            }
                        )
                return pd.DataFrame(rows)

            old_map = pd.DataFrame({"numerai_ticker": ["FB US"], "yahoo_ticker": ["FB"]})
            update_yfinance_dataset(
                db_dir,
                ticker_map=old_map,
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                today="2026-12-15",
                downloader=fake_downloader,
            )
            new_map = pd.DataFrame({"numerai_ticker": ["FB US"], "yahoo_ticker": ["META"]})
            df = update_yfinance_dataset(
                db_dir,
                ticker_map=new_map,
                default_start="2026-12-01",
                as_of_date="2026-12-08",
                today="2026-12-15",
                downloader=fake_downloader,
            )
            assert seen_yahoo == ["FB", "META"]
            assert df[df["date"] == pd.Timestamp("2026-12-08")]["yahoo_ticker"].iloc[0] == "META"

    def test_update_yfinance_dataset_is_additive_and_ignores_foreign_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = pathlib.Path(tmp) / "shared_dir"
            db_dir.mkdir()
            foreign = db_dir / "live.parquet"
            foreign_prefixed = db_dir / "yfinance_features.parquet"
            pd.DataFrame({"numerai_ticker": ["AAPL US"], "date": ["2026-12-14"]}).to_parquet(
                foreign, index=False
            )
            pd.DataFrame({"numerai_ticker": ["AAPL US"], "date": ["2026-12-14"]}).to_parquet(
                foreign_prefixed, index=False
            )
            assert load_yfinance_dataset(db_dir).empty

            download_calls: list[tuple[list[str], str, str]] = []

            def fake_downloader(tmap: pd.DataFrame, start: str, end: pd.Timestamp) -> pd.DataFrame:
                tickers = sorted(tmap["numerai_ticker"].tolist())
                download_calls.append((tickers, start, end.strftime("%Y-%m-%d")))
                dates = pd.bdate_range(start, end)
                if len(dates) == 0:
                    return empty_yfinance_dataframe()
                rows = []
                for ticker in tickers:
                    yahoo = numerai_ticker_to_yahoo(ticker) or ticker
                    for d in dates:
                        price = float(100 + d.day)
                        rows.append(
                            {
                                "date": d,
                                "numerai_ticker": ticker,
                                "yahoo_ticker": yahoo,
                                "open": np.float32(price),
                                "high": np.float32(price),
                                "low": np.float32(price),
                                "close": np.float32(price),
                                "adj_close": np.float32(price),
                                "volume": 1000.0,
                            }
                        )
                return pd.DataFrame(rows)

            df1 = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US"],
                default_start="2026-11-20",
                as_of_date="2026-12-04",
                today="2026-12-15",
                downloader=fake_downloader,
            )
            assert len(list(db_dir.glob("yfinance_2*.parquet"))) == 1
            assert set(df1["numerai_ticker"]) == {"AAPL US", "MSFT US"}
            assert df1["date"].max() == pd.Timestamp("2026-12-04")
            assert len(download_calls) == 1

            # Second run with same historical as_of_date (< today) does zero downloads
            df_noop = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US"],
                default_start="2026-11-20",
                as_of_date="2026-12-04",
                today="2026-12-15",
                downloader=fake_downloader,
            )
            assert len(download_calls) == 1
            assert len(df_noop) == len(df1)

            # Third run advances as_of_date and adds NVDA:
            # NVDA fetches full default_start (2026-11-20); AAPL & MSFT overlap last 5 bdays (2026-11-30)
            df2 = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US", "NVDA US"],
                default_start="2026-11-20",
                as_of_date="2026-12-08",
                today="2026-12-15",
                downloader=fake_downloader,
            )
            assert len(list(db_dir.glob("yfinance_2*.parquet"))) == 2
            assert set(df2["numerai_ticker"]) == {"AAPL US", "MSFT US", "NVDA US"}
            assert df2["date"].max() == pd.Timestamp("2026-12-08")
            assert download_calls[1] == (["NVDA US"], "2026-11-20", "2026-12-08")
            assert download_calls[2] == (["AAPL US", "MSFT US"], "2026-11-30", "2026-12-08")

            reloaded = load_yfinance_dataset(db_dir)
            pd.testing.assert_frame_equal(df2, reloaded)

            # recreate=True removes only yfinance_*.parquet chunks and preserves foreign live.parquet
            df3 = update_yfinance_dataset(
                db_dir,
                ["AAPL US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                today="2026-12-15",
                recreate=True,
                downloader=fake_downloader,
            )
            assert len(list(db_dir.glob("yfinance_2*.parquet"))) == 1
            assert foreign.exists()
            assert foreign_prefixed.exists()
            assert set(df3["numerai_ticker"]) == {"AAPL US"}

    def test_intraday_partial_bar_overwrites_without_triggering_full_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = pathlib.Path(tmp) / "yf"
            dec15_price = 105.0
            calls: list[tuple[str, str]] = []

            def intraday_downloader(tmap: pd.DataFrame, start: str, end: pd.Timestamp) -> pd.DataFrame:
                calls.append((start, end.strftime("%Y-%m-%d")))
                dates = pd.bdate_range(start, end)
                rows = []
                for ticker in tmap["numerai_ticker"]:
                    yahoo = numerai_ticker_to_yahoo(ticker) or ticker
                    for d in dates:
                        price = dec15_price if d == pd.Timestamp("2026-12-15") else 100.0
                        rows.append(
                            {
                                "date": d,
                                "numerai_ticker": ticker,
                                "yahoo_ticker": yahoo,
                                "open": np.float32(price),
                                "high": np.float32(price),
                                "low": np.float32(price),
                                "close": np.float32(price),
                                "adj_close": np.float32(price),
                                "volume": 1000.0,
                            }
                        )
                return pd.DataFrame(rows)

            # Run 1: intraday on Dec 15 (partial close 105.0)
            update_yfinance_dataset(
                db_dir,
                ["AAPL US"],
                default_start="2026-12-01",
                as_of_date="2026-12-15",
                today="2026-12-15",
                downloader=intraday_downloader,
            )
            # Run 2: later on Dec 15 after close (final close 112.0) -> overwrites without backfilling to Dec 1
            dec15_price = 112.0
            df_same_day = update_yfinance_dataset(
                db_dir,
                ["AAPL US"],
                default_start="2026-12-01",
                as_of_date="2026-12-15",
                today="2026-12-15",
                downloader=intraday_downloader,
            )
            assert df_same_day[df_same_day["date"] == pd.Timestamp("2026-12-15")]["adj_close"].iloc[0] == 112.0
            # Run 3: next day (Dec 16) when Dec 15 settles to 113.0 -> still no full backfill to Dec 1!
            dec15_price = 113.0
            df_next_day = update_yfinance_dataset(
                db_dir,
                ["AAPL US"],
                default_start="2026-12-01",
                as_of_date="2026-12-16",
                today="2026-12-16",
                downloader=intraday_downloader,
            )
            assert df_next_day[df_next_day["date"] == pd.Timestamp("2026-12-15")]["adj_close"].iloc[0] == 113.0
            # Only the initial run fetched from 2026-12-01; runs 2 and 3 overlapped the last 5 trading days (Dec 9)
            assert calls == [
                ("2026-12-01", "2026-12-15"),
                ("2026-12-09", "2026-12-15"),
                ("2026-12-09", "2026-12-16"),
            ]

    def test_update_backfills_and_compacts_on_split_and_withholds_failed_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = pathlib.Path(tmp) / "yf"
            split_happened = False
            fail_backfill = False

            is_backfill_call = False

            def split_downloader(tmap: pd.DataFrame, start: str, end: pd.Timestamp) -> pd.DataFrame:
                nonlocal is_backfill_call
                if fail_backfill and is_backfill_call:
                    return empty_yfinance_dataframe()
                if split_happened:
                    is_backfill_call = True
                dates = pd.bdate_range(start, end)
                rows = []
                for ticker in tmap["numerai_ticker"]:
                    yahoo = numerai_ticker_to_yahoo(ticker) or ticker
                    factor = 0.5 if (split_happened and ticker == "AAPL US") else 1.0
                    for d in dates:
                        adj = float(100.0 * factor)
                        rows.append(
                            {
                                "date": d,
                                "numerai_ticker": ticker,
                                "yahoo_ticker": yahoo,
                                "open": np.float32(adj),
                                "high": np.float32(adj),
                                "low": np.float32(adj),
                                "close": np.float32(adj),
                                "adj_close": np.float32(adj),
                                "volume": 1000.0,
                            }
                        )
                return pd.DataFrame(rows)

            df1 = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                today="2026-12-15",
                downloader=split_downloader,
            )
            assert (df1[df1["numerai_ticker"] == "AAPL US"]["adj_close"] == 100.0).all()

            # Split happens, but backfill transiently fails -> AAPL incremental rows are withheld!
            split_happened = True
            fail_backfill = True
            df_partial = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US"],
                default_start="2026-12-01",
                as_of_date="2026-12-08",
                today="2026-12-15",
                downloader=split_downloader,
            )
            aapl_partial = df_partial[df_partial["numerai_ticker"] == "AAPL US"]
            msft_partial = df_partial[df_partial["numerai_ticker"] == "MSFT US"]
            # AAPL stays cleanly at pre-split Dec 4 (no mixed bases); MSFT advances to Dec 8
            assert aapl_partial["date"].max() == pd.Timestamp("2026-12-04")
            assert (aapl_partial["adj_close"] == 100.0).all()
            assert msft_partial["date"].max() == pd.Timestamp("2026-12-08")

            # Next run: backfill succeeds -> AAPL history is backfilled to 50.0 AND chunks are compacted to 1
            fail_backfill = False
            is_backfill_call = False
            df2 = update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US"],
                default_start="2026-12-01",
                as_of_date="2026-12-08",
                today="2026-12-15",
                downloader=split_downloader,
            )
            aapl = df2[df2["numerai_ticker"] == "AAPL US"]
            msft = df2[df2["numerai_ticker"] == "MSFT US"]
            assert (aapl["adj_close"] == 50.0).all()
            assert aapl["date"].max() == pd.Timestamp("2026-12-08")
            assert (msft["adj_close"] == 100.0).all()
            # Store compacted down to a single Parquet chunk after backfill
            assert len(list(db_dir.glob(f"{CHUNK_PREFIX}*.parquet"))) == 1
            pd.testing.assert_frame_equal(df2, load_yfinance_dataset(db_dir))

            ret_df, ret_cols = add_var_change_features(df2, num_days=1)
            aapl_ret = ret_df[ret_df["numerai_ticker"] == "AAPL US"][ret_cols[0]].dropna()
            assert np.allclose(aapl_ret, 0.0)
            assert detect_adjustment_drift_tickers(df1, df2) == ["AAPL US"]


    def test_backfill_drops_pre_range_old_basis_rows_when_history_shorter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = pathlib.Path(tmp) / "yf"
            split_happened = False

            backfill_symbols: list[str] = []

            post_split_calls = 0

            def short_backfill_downloader(
                tmap: pd.DataFrame, start: str, end: pd.Timestamp
            ) -> pd.DataFrame:
                nonlocal post_split_calls
                if split_happened:
                    post_split_calls += 1
                    if post_split_calls == 2:
                        backfill_symbols.extend(tmap["yahoo_ticker"].tolist())
                # After split/transfer, Yahoo only returns data starting 2026-12-03 (not 2026-12-01)
                eff_start = "2026-12-03" if split_happened else start
                dates = pd.bdate_range(eff_start, end)
                factor = 0.5 if split_happened else 1.0
                rows = [
                    {
                        "date": d,
                        "numerai_ticker": "AAPL US",
                        "yahoo_ticker": "AAPL.NEW" if split_happened else "AAPL",
                        "open": np.float32(100.0 * factor),
                        "high": np.float32(100.0 * factor),
                        "low": np.float32(100.0 * factor),
                        "close": np.float32(100.0 * factor),
                        "adj_close": np.float32(100.0 * factor),
                        "volume": 1000.0,
                    }
                    for d in dates
                ]
                return pd.DataFrame(rows)

            update_yfinance_dataset(
                db_dir,
                ["AAPL US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                today="2026-12-15",
                downloader=short_backfill_downloader,
            )
            split_happened = True
            df2 = update_yfinance_dataset(
                db_dir,
                ["AAPL US"],
                default_start="2026-12-01",
                as_of_date="2026-12-08",
                today="2026-12-15",
                downloader=short_backfill_downloader,
            )
            # Pre-2026-12-03 old-basis rows (100.0) were dropped; all remaining rows share 50.0 basis
            assert df2["date"].min() == pd.Timestamp("2026-12-03")
            assert (df2["adj_close"] == 50.0).all()
            assert backfill_symbols == ["AAPL.NEW"]
            pd.testing.assert_frame_equal(df2, load_yfinance_dataset(db_dir))


    def test_compaction_preserves_untouched_ticker_fetch_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = pathlib.Path(tmp) / "yf"
            split_aapl = False
            msft_final = False

            def dl(tmap: pd.DataFrame, start: str, end: pd.Timestamp) -> pd.DataFrame:
                dates = pd.bdate_range(start, end)
                rows = []
                for ticker in tmap["numerai_ticker"]:
                    yahoo = numerai_ticker_to_yahoo(ticker) or ticker
                    for d in dates:
                        if ticker == "AAPL US":
                            price = 50.0 if split_aapl else 100.0
                        else:
                            price = 210.0 if (msft_final and d == pd.Timestamp("2026-12-04")) else 200.0
                        rows.append(
                            {
                                "date": d,
                                "numerai_ticker": ticker,
                                "yahoo_ticker": yahoo,
                                "open": np.float32(price),
                                "high": np.float32(price),
                                "low": np.float32(price),
                                "close": np.float32(price),
                                "adj_close": np.float32(price),
                                "volume": 1000.0,
                            }
                        )
                return pd.DataFrame(rows)

            # Day D (Dec 4): fetch both AAPL and MSFT intraday (today == Dec 4)
            update_yfinance_dataset(
                db_dir,
                ["AAPL US", "MSFT US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                today="2026-12-04",
                downloader=dl,
            )
            # Day D+1 (Dec 5): AAPL splits and triggers compaction of ONLY AAPL (MSFT untouched)
            split_aapl = True
            update_yfinance_dataset(
                db_dir,
                ["AAPL US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                today="2026-12-05",
                downloader=dl,
            )
            # Still on D+1: rerun targeting Dec 4 for MSFT -> MSFT's preserved _fetched_at is Dec 4,
            # so MSFT still refreshes and gets its final 210.0 close despite compaction!
            msft_final = True
            df = update_yfinance_dataset(
                db_dir,
                ["MSFT US"],
                default_start="2026-12-01",
                as_of_date="2026-12-04",
                today="2026-12-05",
                downloader=dl,
            )
            msft_dec4 = df[(df["numerai_ticker"] == "MSFT US") & (df["date"] == pd.Timestamp("2026-12-04"))]
            assert msft_dec4["adj_close"].iloc[0] == 210.0
            assert "_fetched_at" not in df.columns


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
        assert list(df.columns) == orig_cols
        assert names == ["feature_adj_close_pct_change_1d"]

        aapl = out[out["numerai_ticker"] == "AAPL US"].reset_index(drop=True)
        msft = out[out["numerai_ticker"] == "MSFT US"].reset_index(drop=True)
        assert pd.isna(aapl[names[0]].iloc[0])
        assert np.isclose(aapl[names[0]].iloc[1], 0.10, atol=1e-6)
        assert pd.isna(msft[names[0]].iloc[0])
        assert np.isclose(msft[names[0]].iloc[1], -0.10, atol=1e-6)

    def test_add_quintile_lag_features_math(self) -> None:
        dates = pd.bdate_range("2026-11-02", periods=6)
        tickers = [f"T{i} US" for i in range(5)]
        rows = []
        for d_idx, date in enumerate(dates):
            for t_idx, ticker in enumerate(tickers):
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
        assert all(n.startswith("feature_rsi_5_adj_close_") for n in names)
        last = out[out["date"] == dates[-1]]
        assert last[names].notna().all().all()

    def test_add_sma_features_relative_is_scale_invariant(self) -> None:
        dates = pd.bdate_range("2026-10-01", periods=10)
        rows = []
        for i, date in enumerate(dates):
            for ticker, base, rate in [
                ("T0 US", 10000.0, 0.001),
                ("T1 US", 5000.0, 0.002),
                ("T2 US", 1000.0, 0.005),
                ("T3 US", 500.0, 0.010),
                ("T4 US", 10.0, 0.030),
            ]:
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
        assert rel_last.loc["T4 US", rel_names[0]] == 4.0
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
        last = feats[feats["date"] == dates[-1]]
        assert len(last) == len(tickers)
        assert last[names].notna().all().all()


class TestAlignmentAndEndToEnd(unittest.TestCase):
    def test_align_features_to_dates_monday_holiday_and_no_lookahead(self) -> None:
        features = pd.DataFrame(
            {
                "numerai_ticker": ["AAPL US", "AAPL US", "MSFT US", "STALE US"],
                "date": pd.to_datetime(
                    ["2026-12-11", "2026-12-15", "2026-12-14", "2026-12-09"]
                ),
                "feature_x": [1.0, 99.0, 2.0, 3.0],
            }
        )
        universe = pd.DataFrame(
            {
                "numerai_ticker": ["MSFT US", "AAPL US", "STALE US", "UNKNOWN US"],
                "date": ["2026-12-14", "2026-12-14", "2026-12-14", "2026-12-14"],
                "target": [0.5, 0.25, 0.75, 0.5],
            },
            index=["row_b", "row_a", "row_c", "row_d"],
        )
        aligned = align_features_to_dates(features, universe)
        assert list(aligned.index) == ["row_b", "row_a", "row_c", "row_d"]
        assert list(aligned["numerai_ticker"]) == ["MSFT US", "AAPL US", "STALE US", "UNKNOWN US"]
        assert aligned["date"].dtype == universe["date"].dtype
        assert aligned.loc["row_b", "feature_x"] == 2.0
        assert aligned.loc["row_a", "feature_x"] == 1.0
        assert pd.isna(aligned.loc["row_c", "feature_x"])
        assert pd.isna(aligned.loc["row_d", "feature_x"])

        with self.assertRaises(ValueError):
            align_features_to_dates(features, aligned)

    def test_build_additive_yfinance_dataset_end_to_end_and_custom_columns(self) -> None:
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
                "ticker": tickers,
                "friday_date": [dates[-1].strftime("%Y-%m-%d")] * len(tickers),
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
                ticker_col="ticker",
                date_col="friday_date",
                today="2026-12-15",
                downloader=fake_downloader,
            )
            assert len(enriched) == len(universe)
            assert list(enriched["ticker"]) == tickers
            assert enriched[feature_names].notna().all().all()
            assert len(list(pathlib.Path(tmp).glob(f"{CHUNK_PREFIX}*.parquet"))) == 1


    def test_build_additive_yfinance_dataset_ranks_only_requested_universe(self) -> None:
        all_tickers = [f"T{i} US" for i in range(10)]
        sub_tickers = all_tickers[:5]
        dates = pd.bdate_range("2026-10-01", periods=35)
        full_ohlcv = make_synthetic_ohlcv(all_tickers, dates, seed=9)

        def fake_downloader(tmap: pd.DataFrame, start: str, end: pd.Timestamp) -> pd.DataFrame:
            wanted = set(tmap["numerai_ticker"])
            start_ts = pd.Timestamp(start)
            return full_ohlcv[
                full_ohlcv["numerai_ticker"].isin(wanted)
                & (full_ohlcv["date"] >= start_ts)
                & (full_ohlcv["date"] <= end)
            ].copy()

        sub_universe = pd.DataFrame(
            {"numerai_ticker": sub_tickers, "date": [dates[-1].strftime("%Y-%m-%d")] * len(sub_tickers)}
        )
        full_universe = pd.DataFrame(
            {"numerai_ticker": all_tickers, "date": [dates[-1].strftime("%Y-%m-%d")] * len(all_tickers)}
        )

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            # Isolated store with only sub_tickers
            isolated, feat_names = build_additive_yfinance_dataset(
                sub_universe,
                db_dir=tmp1,
                default_start="2026-10-01",
                rsi_intervals=(5,),
                sma_intervals=(5,),
                return_horizons=(1,),
                lag_days=1,
                today="2026-12-15",
                downloader=fake_downloader,
            )
            # Shared store pre-populated with all 10 tickers, then queried for sub_tickers
            build_additive_yfinance_dataset(
                full_universe,
                db_dir=tmp2,
                default_start="2026-10-01",
                rsi_intervals=(5,),
                sma_intervals=(5,),
                return_horizons=(1,),
                lag_days=1,
                today="2026-12-15",
                downloader=fake_downloader,
            )
            from_shared, _ = build_additive_yfinance_dataset(
                sub_universe,
                db_dir=tmp2,
                default_start="2026-10-01",
                rsi_intervals=(5,),
                sma_intervals=(5,),
                return_horizons=(1,),
                lag_days=1,
                today="2026-12-15",
                downloader=fake_downloader,
            )
            pd.testing.assert_frame_equal(isolated[feat_names], from_shared[feat_names])


if __name__ == "__main__":
    unittest.main()
