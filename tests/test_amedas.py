"""The AMeDAS parser reads the JMA download portal's real CSV layout (年月日 on the element row,
flag columns under 現象なし情報 / 品質情報 / 均質番号) and keeps only the value columns."""
from dokayuki.fetch.amedas import load_amedas_dir, parse_obsdl_csv, weekly_station_snowfall

CSV = """ダウンロードした時刻：2026/12/17 10:00:00

,倶知安,倶知安,倶知安,倶知安,倶知安,倶知安,倶知安,札幌,札幌,札幌,札幌
年月日,降雪量合計(cm),降雪量合計(cm),降雪量合計(cm),降雪量合計(cm),最深積雪(cm),最深積雪(cm),最深積雪(cm),降雪量合計(cm),降雪量合計(cm),降雪量合計(cm),降雪量合計(cm)
,,現象なし情報,品質情報,均質番号,,品質情報,均質番号,,現象なし情報,品質情報,均質番号
"""
DAYS = 8


def _write(tmp_path, name="w.csv", prefecture_row=False):
    text = CSV
    if prefecture_row:
        text = text.replace("\n\n,倶知安", "\n\n,北海道,北海道,北海道,北海道,北海道,北海道,北海道,北海道,北海道,北海道,北海道\n,倶知安", 1)
    for d in range(1, DAYS + 1):
        text += f"2026/1/{d},{d * 10},0,8,1,{d * 20},8,1,{d},1,8,1\n"
    p = tmp_path / name
    p.write_bytes(text.encode("cp932"))
    return p


def test_parse_keeps_value_columns_only(tmp_path):
    df = parse_obsdl_csv(_write(tmp_path))
    assert set(df.station) == {"倶知安", "札幌"}
    assert set(df.element) == {"snowfall_cm", "snow_depth_max_cm"}
    assert len(df) == 3 * DAYS          # one row per (day, station, element): flags dropped
    k = df[(df.station == "倶知安") & (df.element == "snowfall_cm")].set_index("time").value
    assert k.iloc[0] == 10 and k.iloc[-1] == DAYS * 10
    assert not df.duplicated(["time", "station", "element"]).any()


def test_parse_with_prefecture_row(tmp_path):
    df = parse_obsdl_csv(_write(tmp_path, prefecture_row=True))
    assert set(df.station) == {"倶知安", "札幌"} and len(df) == 3 * DAYS


def test_weekly_snowfall_from_dir(tmp_path):
    _write(tmp_path)
    w = weekly_station_snowfall(load_amedas_dir(tmp_path))
    assert w["倶知安"].iloc[0] == sum(d * 10 for d in range(1, 8))
