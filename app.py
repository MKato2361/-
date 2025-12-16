import io
import re
import math
import calendar
from dataclasses import dataclass
from datetime import datetime, date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

try:
    import holidays as holidays_pkg
    JP_HOLIDAYS = holidays_pkg.JP()
except Exception:
    JP_HOLIDAYS = None

st.set_page_config(page_title="点検予定 解析＆全部盛り自動作成", layout="wide")

# -----------------------------
# Utilities
# -----------------------------
COMMON_START_COLS = ["予定開始", "予定開始日時", "開始", "start", "Start", "予定_開始"]
COMMON_END_COLS   = ["予定終了", "予定終了日時", "終了", "end", "End", "予定_終了"]
COMMON_PROP_COLS  = ["管理番号", "建築物名称", "建築物名", "物件名", "建物名", "現場名", "物件", "設備", "名称"]

WEEKDAY_MAP = {0:"月",1:"火",2:"水",3:"木",4:"金",5:"土",6:"日"}
WEEKDAY_INV = {v:k for k,v in WEEKDAY_MAP.items()}

def guess_col(df, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

def to_datetime(series: pd.Series) -> pd.Series:
    s = series.copy()
    if np.issubdtype(s.dtype, np.datetime64):
        return pd.to_datetime(s, errors="coerce")
    s = s.replace({None: np.nan})
    return pd.to_datetime(s, errors="coerce")

def minutes_from_midnight(ts: pd.Timestamp) -> float:
    if pd.isna(ts):
        return np.nan
    return ts.hour * 60 + ts.minute + ts.second / 60.0

def fmt_hhmm(mins):
    if pd.isna(mins):
        return ""
    mins = int(round(float(mins)))
    return f"{mins//60:02d}:{mins%60:02d}"

def safe_quantile(x, q):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return np.nan
    return float(x.quantile(q))

def mode_int(x):
    x = x.dropna()
    if len(x) == 0:
        return np.nan
    return int(x.mode().iloc[0])

def clip_day(year: int, month: int, day: int) -> int:
    last = calendar.monthrange(year, month)[1]
    return max(1, min(day, last))

def is_weekend(d: date) -> bool:
    return d.weekday() >= 5

def is_holiday_jp(d: date) -> bool:
    if JP_HOLIDAYS is None:
        return False
    return d in JP_HOLIDAYS

def is_business_day(d: date) -> bool:
    if is_weekend(d):
        return False
    if is_holiday_jp(d):
        return False
    return True

def adjust_to_business_day(d: date, strategy: str, max_shift_days: int = 14) -> date:
    """strategy: 'forward' | 'backward' | 'nearest'"""
    if is_business_day(d):
        return d
    if strategy == "forward":
        for i in range(1, max_shift_days + 1):
            cand = d + timedelta(days=i)
            if is_business_day(cand):
                return cand
        return d
    if strategy == "backward":
        for i in range(1, max_shift_days + 1):
            cand = d - timedelta(days=i)
            if is_business_day(cand):
                return cand
        return d

    # nearest
    best = d
    best_abs = 10**9
    for i in range(1, max_shift_days + 1):
        for cand in (d - timedelta(days=i), d + timedelta(days=i)):
            if is_business_day(cand) and i < best_abs:
                best = cand
                best_abs = i
    return best

def nearest_weekday(d: date, weekday: int, max_shift_days: int = 7) -> date:
    """dから±max_shift_daysで指定weekdayに最も近い日を返す"""
    if d.weekday() == weekday:
        return d
    best = d
    best_abs = 10**9
    for delta in range(-max_shift_days, max_shift_days + 1):
        cand = d + timedelta(days=delta)
        if cand.weekday() == weekday:
            if abs(delta) < best_abs:
                best_abs = abs(delta)
                best = cand
    return best

def normalize_building_name(name: str, custom_regex: str = "") -> str:
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return ""
    s = str(name).strip()

    # よくある「◯号機」表記を除去（全角/半角対応）
    patterns = [
        r"\s*[（(]?\s*[0-9０-９]+?\s*号機\s*[）)]?\s*$",
        r"\s*[-ー―]\s*[0-9０-９]+?\s*号機\s*$",
        r"\s*[#＃]\s*[0-9０-９]+\s*$",
    ]
    for p in patterns:
        s = re.sub(p, "", s).strip()

    if custom_regex.strip():
        try:
            s = re.sub(custom_regex, "", s).strip()
        except re.error:
            pass

    return s

@dataclass
class GenEvent:
    key: str
    base_key: str
    date_raw: date
    date_final: date
    start_dt: datetime
    end_dt: datetime
    duration_min: int
    weekday_mode: int
    start_med_min: float
    dur_med: float
    samples: int


def compute_median_interval_days(dates: list[date]) -> float:
    """同一物件の訪問日リストから中央値間隔(日)を算出"""
    dates_sorted = sorted(set(dates))
    if len(dates_sorted) < 3:
        return np.nan
    diffs = []
    for a, b in zip(dates_sorted[:-1], dates_sorted[1:]):
        diffs.append((b - a).days)
    diffs = [d for d in diffs if d > 0]
    if len(diffs) == 0:
        return np.nan
    return float(np.median(diffs))

def generate_dates_in_month_by_interval(anchor: date, interval_days: float, ym_start: date, ym_end: date, cap: int = 10):
    """anchorから±方向にintervalで進め、対象月に入る日を抽出"""
    if not interval_days or np.isnan(interval_days) or interval_days <= 0:
        return []
    step = max(1, int(round(interval_days)))
    # 対象月の前後に少し余裕
    min_d = ym_start - timedelta(days=step * 2)
    max_d = ym_end + timedelta(days=step * 2)

    # anchorを範囲内に寄せる（後ろに寄りすぎなら戻す）
    d = anchor
    while d > max_d:
        d = d - timedelta(days=step)
    while d < min_d:
        d = d + timedelta(days=step)

    # いったん範囲内を全列挙
    dates = []
    # 後ろ方向
    dd = d
    while dd >= min_d:
        dates.append(dd)
        dd = dd - timedelta(days=step)
    # 前方向（重複除外）
    dd = d + timedelta(days=step)
    while dd <= max_d:
        dates.append(dd)
        dd = dd + timedelta(days=step)

    # 対象月のみ
    dates = sorted(set([x for x in dates if ym_start <= x <= ym_end]))
    return dates[:cap]

# -----------------------------
# UI
# -----------------------------
st.title("点検予定データ：解析＆全部盛り予定作成（頻度推定・祝日回避・1日上限・担当者割当・号機除外）")

uploaded = st.file_uploader("解析したいExcel（.xlsx）をアップロード", type=["xlsx"])
if not uploaded:
    st.stop()

try:
    df0 = pd.read_excel(uploaded, dtype=object)
except Exception as e:
    st.error(f"Excelの読み込みに失敗しました: {e}")
    st.stop()

st.subheader("1) 列の割り当て")
c1, c2, c3 = st.columns(3)
start_guess = guess_col(df0, COMMON_START_COLS)
end_guess   = guess_col(df0, COMMON_END_COLS)
prop_guess  = guess_col(df0, COMMON_PROP_COLS)

with c1:
    start_col = st.selectbox("予定開始 列", options=list(df0.columns), index=(list(df0.columns).index(start_guess) if start_guess in df0.columns else 0))
with c2:
    end_col = st.selectbox("予定終了 列", options=list(df0.columns), index=(list(df0.columns).index(end_guess) if end_guess in df0.columns else 0))
with c3:
    base_col = st.selectbox("物件列（管理番号 or 建築物名称など）", options=list(df0.columns), index=(list(df0.columns).index(prop_guess) if prop_guess in df0.columns else 0))

st.subheader("2) グルーピング（号機除外のスイッチ）")
g1, g2 = st.columns([1,2])
with g1:
    use_unit_strip = st.toggle("建築物名称の『号機』を除外してまとめる", value=False)
with g2:
    custom_strip_regex = st.text_input("追加で除外したい正規表現（任意）", value="", help="例： r'\\s*（.*?）$' など。空なら無視。")

df = df0.copy()
df["_start"] = to_datetime(df[start_col])
df["_end"]   = to_datetime(df[end_col])
df["_valid"] = df["_start"].notna() & df["_end"].notna()

df["_dur_min"] = (df["_end"] - df["_start"]).dt.total_seconds() / 60.0
df["_start_minute"] = df["_start"].apply(minutes_from_midnight)
df["_weekday"] = df["_start"].dt.weekday
df["_day"] = df["_start"].dt.day
df["_date"] = df["_start"].dt.date
df["_ym"] = df["_start"].dt.to_period("M").astype(str)

# key
df["_base_key_raw"] = df[base_col].astype(str)
if use_unit_strip:
    df["_base_key"] = df["_base_key_raw"].apply(lambda s: normalize_building_name(s, custom_strip_regex))
else:
    df["_base_key"] = df["_base_key_raw"].astype(str)

st.subheader("3) 前処理フィルタ（任意）")
f1, f2, f3, f4 = st.columns(4)
with f1:
    drop_zero = st.checkbox("所要0分を除外", value=True)
with f2:
    drop_negative = st.checkbox("終了<開始（マイナス）を除外", value=True)
with f3:
    drop_too_long = st.checkbox("所要が24時間超を除外", value=True)
with f4:
    min_n = st.slider("物件別分析に含める最小件数", 1, 30, 5)

df_f = df[df["_valid"]].copy()
if drop_zero:
    df_f = df_f[df_f["_dur_min"] != 0]
if drop_negative:
    df_f = df_f[df_f["_dur_min"] >= 0]
if drop_too_long:
    df_f = df_f[df_f["_dur_min"] <= 24 * 60]

# Overall summary
st.subheader("4) 全体サマリ")
colA, colB, colC, colD = st.columns(4)
colA.metric("元データ行数", f"{len(df0):,}")
colB.metric("有効行数（フィルタ後）", f"{len(df_f):,}")
colC.metric("物件数（キー）", f"{df_f['_base_key'].nunique(dropna=True):,}")
if len(df_f) > 0:
    colD.metric("期間", f"{min(df_f['_start']).date()} 〜 {max(df_f['_start']).date()}")

dur_median = safe_quantile(df_f["_dur_min"], 0.5)
dur_p10 = safe_quantile(df_f["_dur_min"], 0.1)
dur_p90 = safe_quantile(df_f["_dur_min"], 0.9)
if not np.isnan(dur_median):
    st.write(f"所要時間（分）: **中央値 {dur_median:.0f} / p10 {dur_p10:.0f} / p90 {dur_p90:.0f}**")

weekday_counts = df_f["_weekday"].value_counts().sort_index()
weekday_df = pd.DataFrame({
    "曜日": [WEEKDAY_MAP.get(i, str(i)) for i in weekday_counts.index],
    "件数": weekday_counts.values,
    "割合(%)": (weekday_counts.values / weekday_counts.values.sum() * 100.0) if weekday_counts.sum() else 0
})
cL, cR = st.columns([1,2])
with cL:
    st.dataframe(weekday_df, use_container_width=True, hide_index=True)
with cR:
    st.bar_chart(weekday_df.set_index("曜日")["件数"])

# Monthly counts
st.subheader("5) 月別件数")
month_counts = df_f["_ym"].value_counts().sort_index()
month_df = pd.DataFrame({"年月": month_counts.index, "件数": month_counts.values})
st.line_chart(month_df.set_index("年月")["件数"])

# Property stats
st.subheader("6) 物件別の傾向（開始時刻・所要時間・頻度推定）")
group = df_f.groupby("_base_key", dropna=True)

prop_stats = pd.DataFrame({
    "件数": group.size(),
    "開始時刻_中央値(分)": group["_start_minute"].median(),
    "開始時刻_p10(分)": group["_start_minute"].quantile(0.1),
    "開始時刻_p90(分)": group["_start_minute"].quantile(0.9),
    "所要_中央値(分)": group["_dur_min"].median(),
    "所要_p10(分)": group["_dur_min"].quantile(0.1),
    "所要_p90(分)": group["_dur_min"].quantile(0.9),
    "曜日_最頻": group["_weekday"].apply(mode_int),
    "日付_中央値": group["_day"].median(),
    "最終訪問日": group["_date"].max(),
}).reset_index()

prop_stats["開始時刻_ブレ(分)"] = prop_stats["開始時刻_p90(分)"] - prop_stats["開始時刻_p10(分)"]
prop_stats["所要_ブレ(分)"] = prop_stats["所要_p90(分)"] - prop_stats["所要_p10(分)"]
prop_stats["曜日_最頻"] = prop_stats["曜日_最頻"].map(WEEKDAY_MAP)

# interval estimate
intervals = []
for key, sub in group:
    dates = list(sub["_date"].dropna())
    intervals.append((key, compute_median_interval_days(dates)))
interval_df = pd.DataFrame(intervals, columns=["_base_key", "頻度_中央値間隔(日)"])
prop_stats = prop_stats.merge(interval_df, on="_base_key", how="left")

def freq_label(interval_days):
    if pd.isna(interval_days):
        return "不明/少データ"
    if interval_days <= 10:
        return "毎週くらい"
    if interval_days <= 18:
        return "月2回くらい"
    if interval_days <= 40:
        return "月1回くらい"
    if interval_days <= 75:
        return "隔月くらい"
    if interval_days <= 130:
        return "四半期くらい"
    return "不定期"

prop_stats["頻度_推定"] = prop_stats["頻度_中央値間隔(日)"].apply(freq_label)

# format times
prop_stats["開始時刻_中央値"] = prop_stats["開始時刻_中央値(分)"].apply(fmt_hhmm)
prop_stats["開始時刻_p10"] = prop_stats["開始時刻_p10(分)"].apply(fmt_hhmm)
prop_stats["開始時刻_p90"] = prop_stats["開始時刻_p90(分)"].apply(fmt_hhmm)

prop_view = prop_stats[prop_stats["件数"] >= min_n].copy()

sort_key = st.selectbox("並び替え", ["件数（多い順）", "開始時刻のブレ（大きい順）", "所要のブレ（大きい順）", "頻度間隔（日）が短い順"])
if sort_key == "件数（多い順）":
    prop_view = prop_view.sort_values("件数", ascending=False)
elif sort_key == "開始時刻のブレ（大きい順）":
    prop_view = prop_view.sort_values("開始時刻_ブレ(分)", ascending=False)
elif sort_key == "所要のブレ（大きい順）":
    prop_view = prop_view.sort_values("所要_ブレ(分)", ascending=False)
else:
    prop_view = prop_view.sort_values("頻度_中央値間隔(日)", ascending=True)

show_cols = [
    "_base_key", "件数", "頻度_中央値間隔(日)", "頻度_推定",
    "開始時刻_p10", "開始時刻_中央値", "開始時刻_p90", "開始時刻_ブレ(分)",
    "所要_p10(分)", "所要_中央値(分)", "所要_p90(分)", "所要_ブレ(分)",
    "曜日_最頻", "日付_中央値", "最終訪問日"
]
st.dataframe(prop_view[show_cols], use_container_width=True)

# -----------------------------
# Schedule Generation (ALL IN)
# -----------------------------
st.subheader("7) 指定年月の予定を全部盛りで作成")

today = datetime.now()
gen1, gen2, gen3, gen4 = st.columns(4)
with gen1:
    target_year = st.number_input("年", 2000, 2100, today.year, 1)
with gen2:
    target_month = st.number_input("月", 1, 12, today.month, 1)
with gen3:
    max_weekday_shift = st.slider("曜日補正の最大ずらし日数（±）", 0, 14, 7)
with gen4:
    cap_per_property = st.slider("1物件あたり月内最大生成件数（暴走防止）", 1, 20, 10)

opt1, opt2, opt3, opt4 = st.columns(4)
with opt1:
    avoid_weekend_holiday = st.checkbox("祝日・土日を回避する", value=True)
with opt2:
    business_shift_strategy = st.selectbox("回避時のずらし方", ["nearest", "forward", "backward"], index=0)
with opt3:
    daily_cap = st.number_input("1日あたり上限件数（0なら無制限）", min_value=0, max_value=200, value=8, step=1)
with opt4:
    shift_window = st.slider("上限超過時のずらし範囲（日）", 0, 21, 7)

# 담당자
st.markdown("### 担当者割り振り（負荷分散）")
staff_text = st.text_area("担当者名を1行1名で入力（空なら割当なし）", value="Aさん\nBさん\nCさん")
staff_list = [s.strip() for s in staff_text.splitlines() if s.strip()]

assign_mode = st.selectbox("割当方式", ["総件数が少ない人を優先（おすすめ）", "単純ローテーション"], index=0)

# 対象物件
prop_list = list(prop_view["_base_key"].dropna().astype(str).unique())
selected_props = st.multiselect("生成対象の物件（未選択なら全件）", options=prop_list, default=[])

gen_base = prop_view.copy()
gen_base["_base_key"] = gen_base["_base_key"].astype(str)
if selected_props:
    gen_base = gen_base[gen_base["_base_key"].isin(selected_props)]

ym_start = date(int(target_year), int(target_month), 1)
ym_end = date(int(target_year), int(target_month), calendar.monthrange(int(target_year), int(target_month))[1])

def build_events():
    events: list[GenEvent] = []
    for _, r in gen_base.iterrows():
        key = str(r["_base_key"])
        samples = int(r["件数"]) if not pd.isna(r["件数"]) else 0

        # 基本パラメータ
        start_med_min = r["開始時刻_中央値(分)"]
        if pd.isna(start_med_min):
            start_med_min = 9 * 60
        start_med_min_int = int(round(float(start_med_min)))

        dur_med = r["所要_中央値(分)"]
        if pd.isna(dur_med) or dur_med <= 0:
            dur_med = 60
        dur_med_int = int(round(float(dur_med)))

        wd_mode = r["曜日_最頻"]
        wd_int = WEEKDAY_INV.get(wd_mode, 3) if isinstance(wd_mode, str) else 3

        anchor = r["最終訪問日"]
        if pd.isna(anchor):
            anchor = ym_start
        if isinstance(anchor, pd.Timestamp):
            anchor = anchor.date()
        if isinstance(anchor, datetime):
            anchor = anchor.date()
        if not isinstance(anchor, date):
            # fallback
            anchor = ym_start

        interval_days = r["頻度_中央値間隔(日)"]
        if pd.isna(interval_days):
            # 少データは月1回（中央値日付ベース）に寄せる
            day_med = r["日付_中央値"]
            day_med = int(round(float(day_med))) if not pd.isna(day_med) else 1
            d0 = date(int(target_year), int(target_month), clip_day(int(target_year), int(target_month), day_med))
            candidates = [d0]
        else:
            candidates = generate_dates_in_month_by_interval(anchor, float(interval_days), ym_start, ym_end, cap=int(cap_per_property))
            if not candidates:
                # 隔月などで月内に来ない場合の救済：何も作らない（ここが「発生する分だけ」）
                candidates = []

        for d_raw in candidates:
            d1 = nearest_weekday(d_raw, wd_int, max_shift_days=int(max_weekday_shift)) if max_weekday_shift > 0 else d_raw
            d2 = d1
            if avoid_weekend_holiday:
                d2 = adjust_to_business_day(d2, business_shift_strategy, max_shift_days=14)

            sdt = datetime(d2.year, d2.month, d2.day, start_med_min_int // 60, start_med_min_int % 60)
            edt = sdt + timedelta(minutes=dur_med_int)

            events.append(
                GenEvent(
                    key=key,
                    base_key=key,
                    date_raw=d_raw,
                    date_final=d2,
                    start_dt=sdt,
                    end_dt=edt,
                    duration_min=dur_med_int,
                    weekday_mode=wd_int,
                    start_med_min=float(start_med_min),
                    dur_med=float(dur_med),
                    samples=samples,
                )
            )
    return events

events = build_events()

# 1日上限件数の調整
def rebalance_daily_cap(events: list[GenEvent]):
    if daily_cap is None or int(daily_cap) <= 0:
        return events

    cap = int(daily_cap)
    win = int(shift_window)

    # 日付別にカウント
    def count_by_day(evts):
        c = {}
        for e in evts:
            c.setdefault(e.date_final, 0)
            c[e.date_final] += 1
        return c

    counts = count_by_day(events)

    # ずらし候補を探す（近い順、同曜日優先→それでもダメなら任意）
    def find_alt_day(d: date, prefer_weekday: int):
        candidates = []
        for delta in range(0, win + 1):
            for sign in (-1, 1) if delta != 0 else (1,):
                cand = d + timedelta(days=delta * sign)
                if cand < ym_start or cand > ym_end:
                    continue
                if avoid_weekend_holiday and not is_business_day(cand):
                    continue
                # 同曜日なら優先度低いスコア
                score = delta + (0 if cand.weekday() == prefer_weekday else 0.5)
                candidates.append((score, cand))
        candidates.sort(key=lambda x: x[0])
        for _, cand in candidates:
            if counts.get(cand, 0) < cap:
                return cand
        return None

    # “動かしやすい”順（開始時刻ブレ/所要ブレを入れてもいいが、ここは単純に件数少ない/距離で）
    # まず超過日を洗い出して、そこにいるイベントを順番に動かす
    changed = True
    safety = 0
    while changed and safety < 5000:
        safety += 1
        changed = False
        counts = count_by_day(events)

        over_days = [d for d, c in counts.items() if c > cap]
        if not over_days:
            break

        # 超過日のイベントから順に動かす（後ろのほうを動かす）
        for od in over_days:
            if counts.get(od, 0) <= cap:
                continue
            # 対象日イベント抽出
            idxs = [i for i, e in enumerate(events) if e.date_final == od]
            # 多いぶんだけ動かす
            move_need = counts[od] - cap
            for i in idxs[::-1][:move_need]:
                e = events[i]
                alt = find_alt_day(e.date_final, e.weekday_mode)
                if alt is None:
                    continue
                # 更新
                events[i].date_final = alt
                events[i].start_dt = datetime(alt.year, alt.month, alt.day, e.start_dt.hour, e.start_dt.minute)
                events[i].end_dt = events[i].start_dt + timedelta(minutes=e.duration_min)
                counts[od] -= 1
                counts[alt] = counts.get(alt, 0) + 1
                changed = True

    return events

events = rebalance_daily_cap(events)

# 担当者割当
def assign_staff(events: list[GenEvent]):
    if not staff_list:
        return None

    # 並びは日付・開始時刻
    events_sorted = sorted(events, key=lambda e: (e.start_dt, e.key))

    total_counts = {s: 0 for s in staff_list}
    per_day_counts = {}  # (date, staff)->count
    assigned = []

    rr_idx = 0
    for e in events_sorted:
        if assign_mode.startswith("単純ローテーション"):
            staff = staff_list[rr_idx % len(staff_list)]
            rr_idx += 1
        else:
            # 総件数が少ない人を優先、同点なら当日の件数が少ない人
            d = e.date_final
            best = None
            for s in staff_list:
                key = (d, s)
                day_c = per_day_counts.get(key, 0)
                score = (total_counts[s], day_c)
                if best is None or score < best[0]:
                    best = (score, s)
            staff = best[1]

        total_counts[staff] += 1
        per_day_counts[(e.date_final, staff)] = per_day_counts.get((e.date_final, staff), 0) + 1
        assigned.append(staff)

    return assigned

assigned_staff = assign_staff(events)

# 出力DF
rows = []
events_sorted = sorted(events, key=lambda e: (e.start_dt, e.key))
for idx, e in enumerate(events_sorted):
    rows.append({
        "物件キー": e.base_key,
        "予定開始(生成)": e.start_dt,
        "予定終了(生成)": e.end_dt,
        "生成所要(分)": e.duration_min,
        "生成日(最終)": e.date_final,
        "生成日(元)": e.date_raw,
        "曜日": WEEKDAY_MAP[e.date_final.weekday()],
        "頻度推定": freq_label(next((x for x in gen_base.loc[gen_base['_base_key']==e.base_key, '頻度_中央値間隔(日)']), np.nan)),
        "根拠_開始中央値": fmt_hhmm(e.start_med_min),
        "根拠_所要中央値(分)": int(round(e.dur_med)) if not pd.isna(e.dur_med) else "",
        "根拠_曜日最頻": WEEKDAY_MAP.get(e.weekday_mode, ""),
        "サンプル件数": e.samples,
        "担当者": assigned_staff[idx] if assigned_staff else "",
    })

gen_df = pd.DataFrame(rows)

st.markdown("### 生成結果")
st.dataframe(gen_df, use_container_width=True)

# 日別件数チェック
day_counts = gen_df["生成日(最終)"].value_counts().sort_index()
day_count_df = pd.DataFrame({"日付": day_counts.index.astype(str), "件数": day_counts.values})
st.markdown("### 日別件数（上限調整の結果確認）")
st.dataframe(day_count_df, use_container_width=True, hide_index=True)

# Export Excel
st.subheader("8) Excel出力（解析＋生成予定）")
out = io.BytesIO()
with pd.ExcelWriter(out, engine="xlsxwriter", datetime_format="yyyy-mm-dd hh:mm") as writer:
    df_f.to_excel(writer, sheet_name="raw_clean", index=False)
    weekday_df.to_excel(writer, sheet_name="weekday_dist", index=False)
    month_df.to_excel(writer, sheet_name="month_counts", index=False)
    prop_stats.to_excel(writer, sheet_name="property_stats_all", index=False)
    prop_view.to_excel(writer, sheet_name="property_stats_filtered", index=False)
    gen_df.to_excel(writer, sheet_name="generated_schedule", index=False)
    day_count_df.to_excel(writer, sheet_name="daily_counts", index=False)

    # 設定ログ
    settings = pd.DataFrame([{
        "start_col": start_col,
        "end_col": end_col,
        "base_col": base_col,
        "use_unit_strip": use_unit_strip,
        "custom_strip_regex": custom_strip_regex,
        "min_n": min_n,
        "target_year": target_year,
        "target_month": target_month,
        "max_weekday_shift": max_weekday_shift,
        "avoid_weekend_holiday": avoid_weekend_holiday,
        "business_shift_strategy": business_shift_strategy,
        "daily_cap": daily_cap,
        "shift_window": shift_window,
        "staff_count": len(staff_list),
        "assign_mode": assign_mode,
    }])
    settings.to_excel(writer, sheet_name="settings", index=False)

st.download_button(
    label="解析結果＋生成予定をExcelでダウンロード",
    data=out.getvalue(),
    file_name=f"点検予定_全部盛り_{target_year}-{int(target_month):02d}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

if JP_HOLIDAYS is None and avoid_weekend_holiday:
    st.warning("祝日判定ライブラリ(holidays)が使えない状態です。requirements.txt に holidays が入っているか確認してください。")
