"""AMeDAS daily snowfall / snow depth from the JMA data-download portal (manual pull, see docs/AMEDAS.md).

The portal (https://www.data.jma.go.jp/risk/obsdl/) writes Shift-JIS CSV with a multi-row header
(format: https://www.data.jma.go.jp/risk/obsdl/top/help3):
    row 1: "ダウンロードした時刻：..."
    row 2: blank
    (optional prefecture-name row, when 都道府県名を格納 is ticked)
    row 3: station names, repeated over each of that station's columns
    row 4: 年月日, then element names (降雪量合計(cm), 最深積雪(cm), ...) repeated over their columns
    row 5: sub-headers: blank over the value column, 現象なし情報 / 品質情報 / 均質番号 over the flag columns
    then: one data row per day.
This parser finds the element row by content, keeps only value columns (blank sub-header), and
returns a tidy DataFrame (time, station, element, value). Licence: JMA Public Data License;
credit 出典：気象庁ホームページ.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

ELEMENTS = {"降雪量合計(cm)": "snowfall_cm", "最深積雪(cm)": "snow_depth_max_cm", "降水量の合計(mm)": "precip_mm",
            "平均気温(℃)": "tmean_c", "日照時間(時間)": "sunshine_h"}
FLAG_COLUMNS = ("現象なし情報", "品質情報", "均質番号")


def parse_obsdl_csv(path: Path | str, encoding: str = "cp932") -> pd.DataFrame:
    raw = Path(path).read_bytes().decode(encoding, errors="replace")
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(raw))]
    try:
        el_i = next(i for i, r in enumerate(rows) if any(c in ELEMENTS for c in r[1:]))
    except StopIteration:
        raise ValueError(f"could not find the element header row in {path}") from None
    if el_i == 0 or not any(rows[el_i - 1][1:]):
        raise ValueError(f"could not find the station header row in {path}")
    station_row, element_row = rows[el_i - 1], rows[el_i]
    sub_row = rows[el_i + 1] if el_i + 1 < len(rows) else []
    data = [r for r in rows[el_i + 1:] if r and pd.to_datetime(r[0].replace("/", "-"), errors="coerce") is not pd.NaT]
    if not data:
        return pd.DataFrame(columns=["time", "station", "element", "value"])
    time = pd.to_datetime([r[0].replace("/", "-") for r in data])
    out = []
    for j in range(1, len(element_row)):
        el = ELEMENTS.get(element_row[j])
        sub = sub_row[j] if j < len(sub_row) else ""
        if el is None or j >= len(station_row) or sub in FLAG_COLUMNS or sub not in ("", "値"):
            continue
        vals = pd.to_numeric(pd.Series([r[j] if j < len(r) else "" for r in data]), errors="coerce")
        out.append(pd.DataFrame({"time": time, "station": station_row[j], "element": el, "value": vals.values}))
    if not out:
        return pd.DataFrame(columns=["time", "station", "element", "value"])
    return pd.concat(out, ignore_index=True)


def load_amedas_dir(folder: Path) -> pd.DataFrame:
    frames = [parse_obsdl_csv(p) for p in sorted(Path(folder).glob("*.csv"))]
    if not frames:
        return pd.DataFrame(columns=["time", "station", "element", "value"])
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["time", "station", "element"], keep="last")
    return df.sort_values(["station", "element", "time"]).reset_index(drop=True)


def weekly_station_snowfall(df: pd.DataFrame) -> pd.DataFrame:
    """Weekly (7-day, labelled by start) snowfall sum per station for comparison with SNOW-W."""
    s = df[df.element == "snowfall_cm"].pivot(index="time", columns="station", values="value").asfreq("D")
    return s.rolling(7).sum().shift(-6).dropna(how="all")
