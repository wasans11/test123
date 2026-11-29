# app.py - 무잉 발주 도우미 (잠실점 실제 데이터 버전)
import math
import zlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from catboost import CatBoostRegressor
from scipy.stats import nbinom, poisson

from weather_auto import get_future_weather_calendar, now_kst_naive

st.set_page_config(page_title="무잉 발주 도우미", page_icon="🧊", layout="wide")

# ───────────────────────── 설정 ─────────────────────────
MODEL_DIR = "model_잠실점_catboost"
DATA_PATH = "data.csv"  # 학습에 쓴 최종 표 (날짜, 상품ID, 카테고리, 판매수량 + 변수들)
STORE_NAME = "잠실점"
STORE_LAT, STORE_LON = 37.5133, 127.1002
HORIZON = 7  # 앞으로 예측할 일수
PHI_DEFAULT = 0.5  # test_predictions.csv를 못 읽을 때 쓰는 흩어짐 정도
BLUE, RED, ORANGE = "#2f6fed", "#d33", "#f59e0b"
WEEKDAY_KR = ["월", "화", "수", "목", "금", "토", "일"]
DEFAULT_PACK = {"하드": 12, "쭈쭈바": 10, "콘": 6, "샌드": 8, "파인트": 4, "과자": 20}
DEFAULT_PACK_FALLBACK = 12
WEATHER_COLS = ["평균기온", "최고기온", "최저기온", "강수량_mm", "공휴일_코드보완후", "방학_근사구분"]
FEATURES_EXPECTED = [
    "상품ID", "카테고리", "요일", "월", "연중일차",
    "평균기온", "최고기온", "최저기온", "강수량_mm",
    "공휴일_코드보완후", "방학_근사구분", "최근7일평균", "최근28일평균",
]


# ───────────────────────── 불러오기 ─────────────────────────
def get_secret(key, default=""):
    try:
        return st.secrets[key]
    except Exception:
        return default


@st.cache_resource
def load_model():
    model = CatBoostRegressor()
    model.load_model(f"{MODEL_DIR}/model.cbm")
    return model


@st.cache_data
def load_data():
    df = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig",
        parse_dates=["날짜"],
        dtype={"상품ID": str, "카테고리": str},
    )
    return df.sort_values(["날짜", "상품ID"]).reset_index(drop=True)


@st.cache_data
def load_test():
    try:
        return pd.read_csv(f"{MODEL_DIR}/test_predictions.csv", encoding="utf-8-sig")
    except Exception:
        return None


@st.cache_data(ttl=1800)
def load_live_calendar(kma_key):
    """weather_auto의 시간별 예보를 하루 단위(평균/최고/최저기온, 강수량 합계)로 바꾼다."""
    hourly = get_future_weather_calendar(
        lat=STORE_LAT, lon=STORE_LON, kma_api_key=kma_key, hours=24 * 9
    )
    hourly["날짜"] = hourly["datetime"].dt.normalize()
    daily = hourly.groupby("날짜").agg(
        평균기온=("기온", "mean"),
        최고기온=("기온", "max"),
        최저기온=("기온", "min"),
        강수량_mm=("강수량", "sum"),
        공휴일_코드보완후=("공휴일", "max"),
        방학_근사구분=("초중고방학", "max"),
        시간수=("기온", "count"),
        기상출처=("기상출처", "first"),
    )
    today = pd.Timestamp(now_kst_naive().date())
    daily = daily[(daily.index > today) & (daily["시간수"] == 24)]
    return daily.head(HORIZON).round(1)


def find_col(df, keywords):
    for col in df.columns:
        name = str(col).lower()
        for k in keywords:
            if k in name:
                return col
    return None


# ───────────────────────── 모델 입력/예측 ─────────────────────────
def is_int_like(series):
    if pd.api.types.is_integer_dtype(series):
        return True
    if pd.api.types.is_float_dtype(series):
        return bool((series.dropna() % 1 == 0).all())
    return False


def uses_exp_link(model):
    """Poisson/Tweedie로 학습했으면 예측값에 exp를 적용해야 판매 개수가 된다."""
    try:
        loss = str(model.get_all_params().get("loss_function", ""))
    except Exception:
        loss = ""
    return loss.startswith("Poisson") or loss.startswith("Tweedie")


def to_model_frame(rows):
    X = pd.DataFrame(rows)[features].copy()
    for col in features:
        if col in cat_cols:
            if is_int_like(data[col]):
                X[col] = X[col].astype(int)
            else:
                X[col] = X[col].astype(str)
        else:
            X[col] = X[col].astype(float)
    return X


def predict_rows(rows):
    X = to_model_frame(rows)
    if use_exp:
        pred = model.predict(X, prediction_type="Exponent")
    else:
        pred = model.predict(X)
    return np.maximum(0.0, np.asarray(pred, dtype=float))


def run_forecast(items, history, cal):
    """하루씩 예측하고, 그 값을 '최근 7일/28일 평균'에 이어 붙여 다음 날을 예측한다."""
    sales = {}
    for it in items:
        sub = history[history["상품ID"] == it]
        sales[it] = [float(v) for v in sub["판매수량"].to_numpy()]

    records = []
    for day, w in cal.iterrows():
        rows = []
        for it in items:
            past = sales[it]
            last7 = float(np.mean(past[-7:])) if past else 0.0
            last28 = float(np.mean(past[-28:])) if past else 0.0
            rows.append({
                "상품ID": it,
                "카테고리": item_cat[it],
                "요일": day.dayofweek,
                "월": day.month,
                "연중일차": day.dayofyear,
                "평균기온": float(w["평균기온"]),
                "최고기온": float(w["최고기온"]),
                "최저기온": float(w["최저기온"]),
                "강수량_mm": float(w["강수량_mm"]),
                "공휴일_코드보완후": int(w["공휴일_코드보완후"]),
                "방학_근사구분": int(w["방학_근사구분"]),
                "최근7일평균": last7,
                "최근28일평균": last28,
            })
        pred = predict_rows(rows)
        for it, row, p in zip(items, rows, pred):
            sales[it].append(float(p))
            record = dict(row)
            record["날짜"] = day
            record["pred_mean"] = float(p)
            records.append(record)
    return pd.DataFrame(records)


# ───────────────────────── 예상 범위 계산 ─────────────────────────
def estimate_phi(actual, pred):
    """판매량이 평균보다 얼마나 더 흩어지는지(과분산)를 테스트 결과에서 추정한다."""
    a = np.asarray(actual, dtype=float)
    m = np.asarray(pred, dtype=float)
    keep = m > 0.05
    a, m = a[keep], m[keep]
    top = (((a - m) ** 2 - m) * m ** 2).sum()
    bottom = (m ** 4).sum()
    return max(0.0, float(top / bottom))


def count_interval(mean, var, low=0.1, high=0.9):
    """평균·분산에 맞는 개수 분포에서 하위 10% / 상위 90% 값을 구한다."""
    if mean <= 1e-9:
        return 0.0, 0.0
    if var <= mean * 1.001:
        dist = poisson(mean)
    else:
        r = mean ** 2 / (var - mean)
        dist = nbinom(r, r / (r + mean))
    return float(dist.ppf(low)), float(dist.ppf(high))


def interval_coverage(actual, pred, phi):
    m = np.maximum(np.asarray(pred, dtype=float), 1e-6)
    a = np.asarray(actual, dtype=float)
    if phi <= 1e-6:
        lo, hi = poisson.ppf(0.1, m), poisson.ppf(0.9, m)
    else:
        r = 1.0 / phi
        p = r / (r + m)
        lo, hi = nbinom.ppf(0.1, r, p), nbinom.ppf(0.9, r, p)
    return float(np.mean((a >= lo) & (a <= hi)))


def regression_metrics(actual, pred):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    err = a - p
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r2 = float(1 - np.sum(err ** 2) / np.sum((a - a.mean()) ** 2))
    return rmse, mae, r2


def show(fig, title, height=320):
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(t=50, b=20, l=20, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, width="stretch")


# ───────────────────────── 1. 모델·데이터 로드 ─────────────────────────
model = load_model()
data = load_data()
features = list(model.feature_names_)
cat_cols = [features[i] for i in model.get_cat_feature_indices()]
use_exp = uses_exp_link(model)

unknown = [f for f in features if f not in FEATURES_EXPECTED]
if unknown:
    st.error(f"모델에 앱이 만들 수 없는 변수가 있어요: {unknown}")
    st.stop()

item_cat = data.drop_duplicates("상품ID").set_index("상품ID")["카테고리"].to_dict()


def label(item_id):
    return f"{item_cat[item_id]} · {item_id}"


test = load_test()
test_actual, test_pred, test_dates = None, None, None
phi = PHI_DEFAULT
if test is not None:
    a_col = find_col(test, ["실제", "actual", "true", "판매수량"])
    p_col = find_col(test, ["예측", "pred"])
    if a_col is not None and p_col is not None and a_col != p_col:
        pair = test[[a_col, p_col]].apply(pd.to_numeric, errors="coerce").dropna()
        test_actual = pair[a_col].to_numpy()
        test_pred = np.maximum(0.0, pair[p_col].to_numpy())
        phi = estimate_phi(test_actual, test_pred)
        d_col = find_col(test, ["날짜", "date"])
        if d_col is not None:
            test_dates = pd.to_datetime(test.loc[pair.index, d_col])

# ───────────────────────── 2. 사이드바 ─────────────────────────
st.sidebar.header(f"🏪 {STORE_NAME} 발주 설정")
mode = st.sidebar.radio("예측 기준", ["데이터 속 날짜로 시연", "오늘 기준 (실시간 예보)"])
demo = mode.startswith("데이터")

last_date = data["날짜"].max()
first_date = data["날짜"].min()
today = pd.Timestamp(now_kst_naive().date())

with st.sidebar.expander("🌤️ 기상청 API (실시간 예보용)"):
    kma_key = st.text_input("기상청 API 키 (선택)", value=get_secret("KMA_API_KEY", ""), type="password")
    if st.button("기상 데이터 새로고침", width="stretch"):
        load_live_calendar.clear()

if demo:
    min_base = first_date + pd.Timedelta(days=28)
    max_base = last_date - pd.Timedelta(days=HORIZON)
    picked = st.sidebar.date_input(
        "기준일",
        value=max_base.date(),
        min_value=min_base.date(),
        max_value=max_base.date(),
        help="이 날까지의 판매를 안다고 보고, 다음 7일을 예측해요. 날씨는 그날의 실제 값을 써요.",
    )
    base_date = pd.Timestamp(picked)
    cal_all = data.groupby("날짜")[WEATHER_COLS].first()
    cal = cal_all.loc[base_date + pd.Timedelta(days=1): base_date + pd.Timedelta(days=HORIZON)]
else:
    base_date = last_date
    cal = load_live_calendar(kma_key)
    if (today - last_date).days > 1:
        st.sidebar.warning(
            f"판매 데이터가 {last_date:%Y-%m-%d}까지만 있어요. "
            "최근 판매 평균이 오래된 값이라 예측이 어긋날 수 있어요."
        )

if cal.empty:
    st.error("예측할 날짜의 날씨 정보를 만들지 못했어요.")
    st.stop()

history = data[data["날짜"] <= base_date]
lead_days = st.sidebar.number_input("다음 입고까지 남은 일수", min_value=1, max_value=HORIZON, value=3)
lead_days = int(min(lead_days, len(cal)))

category_filter = st.sidebar.multiselect("카테고리 (비우면 전체)", sorted(set(item_cat.values())))
recent_sales = (
    history[history["날짜"] > base_date - pd.Timedelta(days=28)]
    .groupby("상품ID")["판매수량"]
    .sum()
    .sort_values(ascending=False)
)
options = list(recent_sales.index) + [i for i in item_cat if i not in recent_sales.index]
if category_filter:
    options = [i for i in options if item_cat[i] in category_filter]

selected_items = st.sidebar.multiselect(
    "발주 관리 품목",
    options=options,
    default=options[:6],
    format_func=label,
    help="기본값은 최근 28일에 가장 많이 팔린 품목이에요.",
)
if not selected_items:
    st.warning("사이드바에서 최소 1개 이상의 품목을 선택해 주세요.")
    st.stop()

# ───────────────────────── 3. 예측 ─────────────────────────
fut = run_forecast(selected_items, history, cal)
fut["_label"] = fut["상품ID"].map(label)
day_labels = [f"{d:%m/%d}({WEEKDAY_KR[d.dayofweek]})" for d in cal.index]

lead_cal = cal.iloc[:lead_days]
avg_t = float(lead_cal["평균기온"].mean())
max_t = float(lead_cal["최고기온"].max())
tot_r = float(lead_cal["강수량_mm"].sum())

st.title("🧊 무잉 발주 도우미")
st.caption(f"{STORE_NAME} · 기준일 {base_date:%Y-%m-%d} · 다음 입고까지 {lead_days}일")
st.markdown(f"🌡️ 앞으로 {lead_days}일 날씨: 평균 **{avg_t:.0f}°C** (최고 {max_t:.0f}°C) · 비 **{tot_r:.0f}mm**")
if demo:
    st.caption("시연 모드: 예측하는 날의 날씨는 실제로 관측된 값을 쓰고, 실제 판매와 비교해 볼 수 있어요.")
elif "기상출처" in cal.columns and (cal["기상출처"] == "기본값").all():
    st.warning("날씨 예보를 불러오지 못해 기본값(20°C)으로 계산했어요.")

train_months = {int(m) for m in data["날짜"].dt.month.unique()}
if not set(cal.index.month).issubset(train_months):
    st.warning(
        f"학습 데이터는 {sorted(train_months)}월 판매만 있어서, 이 시기의 예측은 정확도가 떨어질 수 있어요."
    )

pred_rows = []
for it in selected_items:
    means = fut.loc[fut["상품ID"] == it, "pred_mean"].to_numpy()[:lead_days]
    m_sum = float(means.sum())
    v_sum = float((means + phi * means ** 2).sum())
    lo, hi = count_interval(m_sum, v_sum)
    pred_rows.append({
        "품목": label(it),
        "상품ID": it,
        "카테고리": item_cat[it],
        "예측(평균)": round(m_sum, 1),
        "하위10%": lo,
        "상위90%": hi,
    })
pred_summary_df = pd.DataFrame(pred_rows)
id_of = dict(zip(pred_summary_df["품목"], pred_summary_df["상품ID"]))

# 화면 순서: AI 도우미 → 이번 발주 → 그림 → 직접 고치기 → 분석가용 상세
ai_box = st.container()
order_box = st.container()
viz_box = st.container()
edit_box = st.container()
detail_box = st.container()

# ───────────────────────── 4. 재고 상태 ─────────────────────────
if "inventory_state" not in st.session_state:
    st.session_state["inventory_state"] = {}
if "stock_logs" not in st.session_state:
    st.session_state["stock_logs"] = []

for _, r in pred_summary_df.iterrows():
    key = r["품목"]
    if key not in st.session_state["inventory_state"]:
        # 실제 재고 자료가 없어서, 품목마다 고정된 비율(0.5~2.0배)로 시연용 시작 재고를 만든다
        factor = 0.5 + (zlib.crc32(key.encode("utf-8")) % 100) / 100 * 1.5
        st.session_state["inventory_state"][key] = {
            "재고": max(2, int(round(r["예측(평균)"] * factor))),
            "입고예정": 0,
            "입수": DEFAULT_PACK.get(r["카테고리"], DEFAULT_PACK_FALLBACK),
            "점주수정": np.nan,
        }

with order_box:
    st.subheader("① 이번 발주")
    mode_label = st.radio(
        "발주 스타일",
        ["넉넉하게 (품절 걱정 없이)", "보통", "알뜰하게 (남는 재고 적게)"],
        index=1,
        horizontal=True,
    )
mode_col = {
    "넉넉하게 (품절 걱정 없이)": "상위90%",
    "보통": "예측(평균)",
    "알뜰하게 (남는 재고 적게)": "하위10%",
}[mode_label]

table_rows = []
for _, r in pred_summary_df.iterrows():
    state = st.session_state["inventory_state"][r["품목"]]
    stock = int(state["재고"])
    inb = int(state["입고예정"])
    pack = max(1, int(state["입수"]))
    edit_val = state["점주수정"]

    needed = max(0.0, math.ceil(float(r[mode_col]) - stock - inb))
    rec_boxes = int(math.ceil(needed / pack))
    final_boxes = rec_boxes if pd.isna(edit_val) else int(max(0, edit_val))

    table_rows.append({
        "품목": r["품목"],
        "예측(평균)": r["예측(평균)"],
        "하위10%": r["하위10%"],
        "상위90%": r["상위90%"],
        "재고": stock,
        "입고예정": inb,
        "입수": pack,
        "추천(박스)": rec_boxes,
        "필요(개)": int(needed),
        "점주 수정(박스)": np.nan if pd.isna(edit_val) else float(edit_val),
        "최종": final_boxes,
    })
order_df = pd.DataFrame(table_rows)

with edit_box:
    st.divider()
    st.subheader("③ 재고·주문 직접 고치기")
    st.caption("재고는 시연용 예시값으로 시작해요. 실제와 다르면 칸을 눌러 고쳐 주세요. 위의 추천이 바로 다시 계산돼요.")
    reason = st.selectbox("재고를 고치는 이유", ["실제와 달라서", "파손", "분실", "폐기", "미도착", "원인 미상"])
    edited_df = st.data_editor(
        order_df,
        key="order_editor",
        width="stretch",
        hide_index=True,
        column_order=["품목", "재고", "입고예정", "입수", "추천(박스)", "점주 수정(박스)"],
        disabled=["품목", "예측(평균)", "하위10%", "상위90%", "추천(박스)", "최종"],
        column_config={
            "재고": st.column_config.NumberColumn("지금 재고(추정)", min_value=0, step=1, format="%d"),
            "입고예정": st.column_config.NumberColumn("들어올 예정 수량", min_value=0, step=1, format="%d"),
            "입수": st.column_config.NumberColumn("한 박스 개수", min_value=1, step=1, format="%d"),
            "추천(박스)": st.column_config.NumberColumn("추천(박스)", format="%d 박스"),
            "점주 수정(박스)": st.column_config.NumberColumn(
                "내가 정할 박스 수 (비우면 추천대로)", min_value=0, step=1, format="%d"
            ),
        },
    )

    changed = False
    for _, row in edited_df.iterrows():
        prev = st.session_state["inventory_state"][row["품목"]]
        new_stock = int(max(0, 0 if pd.isna(row["재고"]) else row["재고"]))
        new_inb = int(max(0, 0 if pd.isna(row["입고예정"]) else row["입고예정"]))
        new_pack = int(max(1, 1 if pd.isna(row["입수"]) else row["입수"]))
        new_edit = row["점주 수정(박스)"]
        prev_edit = prev["점주수정"]
        edit_changed = (pd.isna(new_edit) != pd.isna(prev_edit)) or (
            not pd.isna(new_edit) and int(new_edit) != int(prev_edit)
        )

        if new_stock != prev["재고"]:
            st.session_state["stock_logs"].insert(
                0,
                f"[{now_kst_naive().strftime('%H:%M')}] {row['품목']}: "
                f"재고 {prev['재고']}개 → {new_stock}개 ({reason})",
            )
            prev["재고"] = new_stock
            changed = True
        if new_inb != prev["입고예정"] or new_pack != prev["입수"] or edit_changed:
            prev["입고예정"] = new_inb
            prev["입수"] = new_pack
            prev["점주수정"] = np.nan if pd.isna(new_edit) else int(max(0, new_edit))
            changed = True

    if changed:
        st.rerun()

    if st.button("재고를 예시값으로 다시 맞추기"):
        st.session_state["inventory_state"] = {}
        st.rerun()

    with st.expander("재고 고친 기록"):
        if st.session_state["stock_logs"]:
            for log in st.session_state["stock_logs"]:
                st.write(f"- {log}")
        else:
            st.caption("아직 고친 기록이 없어요.")

# ───────────────────────── 5. AI 도우미 (Groq) ─────────────────────────
SYSTEM_PROMPT = (
    "당신은 무인 아이스크림·과자 매장 점주를 돕는 발주 도우미입니다. "
    "통계나 기계학습 용어(분위수, 모델, 신뢰구간 등)는 쓰지 말고 누구나 이해할 쉬운 말로 3~5문장 이내로 답하세요. "
    "숫자는 아래 [현재 상황]에 있는 것만 쓰고 새로 계산하거나 지어내지 마세요. "
    "예측은 추정치라서 실제와 다를 수 있다는 점을 부드럽게 알려 주세요. 모르는 것은 모른다고 말하세요. "
    "단위를 정확히 구분하세요: 주문은 '박스', 재고와 판매 예상은 '개'입니다. 개수를 박스로 바꿔 말하지 마세요. "
    "이전 대화의 숫자는 옛 조건 기준일 수 있으니 반드시 [현재 상황]의 숫자만 사용하세요. "
    "주문을 추천하는 질문에는 이 형식으로 답하세요: 첫 줄에 오늘 주문할 총 박스 수를 한 문장으로 말하고, "
    "이어서 주문할 품목마다 줄을 바꿔 '- 품목 N박스 (재고 A개, 예상 판매 B~C개)' 형태로 쓰고, "
    "주문하지 않아도 되는 품목은 한 줄로 묶어 말하고, 마지막에 현재 발주 스타일을 한 문장으로 알려 주세요. "
    "숫자와 단위는 붙여 쓰세요(예: 2박스, 12개)."
)

cover_days = (order_df["재고"] + order_df["입고예정"]) / np.maximum(0.1, order_df["예측(평균)"] / lead_days)
risk_mask = cover_days < lead_days
risk_items = order_df.loc[risk_mask, "품목"].tolist()


def build_context():
    total_boxes = int(order_df["최종"].sum())
    total_pieces = int((order_df["최종"] * order_df["입수"]).sum())
    rows = "\n".join(
        f"- {r['품목']}: {lead_days}일 예상 판매 보통 {r['예측(평균)']:.0f}개 "
        f"(적게 {r['하위10%']:.0f}~많이 {r['상위90%']:.0f}개), 지금 재고(추정) {int(r['재고'])}개, "
        f"추천 {int(r['추천(박스)'])}박스, 최종 {int(r['최종'])}박스(한 박스 {int(r['입수'])}개)"
        for _, r in order_df.iterrows()
    )
    return (
        f"매장 {STORE_NAME}, 기준일 {base_date:%Y-%m-%d}\n"
        f"앞으로 {lead_days}일 날씨: 평균 {avg_t:.1f}°C(최고 {max_t:.1f}°C), 비 {tot_r:.1f}mm\n"
        f"발주 스타일: {mode_label}\n"
        f"다음 입고 전에 떨어질 수 있는 품목: {risk_items if risk_items else '없음'}\n"
        f"주문 합계: {total_boxes}박스 (낱개로 {total_pieces}개)\n{rows}"
    )


def run_chat(question):
    api_key = get_secret("GROQ_API_KEY")
    ctx = build_context()
    history_msgs = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["chat"]
        if m.get("ctx") == ctx
    ][-8:]
    st.session_state["chat"].append({"role": "user", "content": question, "ctx": ctx})
    if not api_key:
        answer = "Streamlit Secrets에 GROQ_API_KEY를 등록하면 AI 도우미를 쓸 수 있어요."
    else:
        try:
            from groq import Groq

            msgs = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n[현재 상황]\n" + ctx}]
            msgs += history_msgs + [{"role": "user", "content": question}]
            res = Groq(api_key=api_key).chat.completions.create(
                model="openai/gpt-oss-120b", messages=msgs, temperature=0.3
            )
            answer = res.choices[0].message.content
        except Exception as e:
            answer = f"AI 도우미 연결에 문제가 생겼어요: {e}"
    st.session_state["chat"].append({"role": "assistant", "content": answer, "ctx": ctx})


with ai_box:
    st.subheader("🤖 AI 도우미")
    if "chat" not in st.session_state:
        st.session_state["chat"] = []
    ctx_now = build_context()
    old_msgs = [m for m in st.session_state["chat"] if m.get("ctx") != ctx_now]
    if old_msgs:
        with st.expander("이전 기준 대화 (숫자가 지금과 다를 수 있어요)"):
            for m in old_msgs:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
    for m in st.session_state["chat"]:
        if m.get("ctx") == ctx_now:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
    q_btn = st.button("오늘 뭘 주문하면 좋을지 알려 주세요", width="stretch")
    with st.form("ask_form", clear_on_submit=True):
        q_text = st.text_input("궁금한 점을 적어 주세요", placeholder="예: 비 오는 날은 어떤 게 덜 팔려요?")
        sent = st.form_submit_button("물어보기")
    if q_btn:
        question = "오늘 발주를 어떻게 하면 좋을지 쉽게 알려 주세요."
    elif sent:
        question = q_text.strip()
    else:
        question = ""
    if question:
        with st.spinner("생각하는 중이에요..."):
            run_chat(question)
        st.rerun()

# ───────────────────────── 6. 이번 발주 요약 ─────────────────────────
with order_box:
    if risk_items:
        st.warning(f"다음 입고 전에 떨어질 수 있는 품목이 {len(risk_items)}개 있어요: " + ", ".join(risk_items))
    else:
        st.success("지금 재고로 다음 입고까지 버틸 수 있어요.")
    show_df = pd.DataFrame({
        "품목": order_df["품목"],
        "상태": np.where(risk_mask, "🔴 서둘러 주문", "🟢 여유 있음"),
        "지금 재고(추정)": order_df["재고"],
        f"앞으로 {lead_days}일 예상 판매": [
            f"{a:.0f} ~ {b:.0f}개" for a, b in zip(order_df["하위10%"], order_df["상위90%"])
        ],
        "부족한 개수": [f"{int(x)}개" for x in order_df["필요(개)"]],
        "한 박스": [f"{int(x)}개입" for x in order_df["입수"]],
        "추천 주문": [f"{int(x)}박스" for x in order_df["추천(박스)"]],
        "최종 주문": [f"{int(x)}박스" for x in order_df["최종"]],
    })
    st.dataframe(show_df, hide_index=True, width="stretch")

    with st.expander("발주 스타일별로 비교해 보기"):
        cmp_rows = []
        for _, r in order_df.iterrows():
            row = {"품목": r["품목"]}
            for style, col in [("알뜰하게", "하위10%"), ("보통", "예측(평균)"), ("넉넉하게", "상위90%")]:
                need_i = max(0.0, math.ceil(float(r[col]) - r["재고"] - r["입고예정"]))
                row[style] = f"{int(math.ceil(need_i / max(1, r['입수'])))}박스"
            cmp_rows.append(row)
        st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")
        st.caption("박스 단위로 올림하기 때문에, 스타일 차이가 한 박스보다 작으면 같은 박스 수로 보일 수 있어요.")

    if st.button("✅ 이 내용으로 주문 확정", type="primary"):
        confirmed = [f"{r['품목']} {int(r['최종'])}박스" for _, r in order_df.iterrows() if r["최종"] > 0]
        st.session_state["confirmed_msg"] = (
            "주문 확정 완료: " + ", ".join(confirmed) if confirmed else "이번에는 추가로 주문할 품목이 없어요."
        )
    if "confirmed_msg" in st.session_state:
        st.success(st.session_state["confirmed_msg"])

# ───────────────────────── 7. 그림으로 보기 ─────────────────────────
with viz_box:
    st.subheader("② 그림으로 보기")
    viz_label = st.selectbox("품목 고르기", order_df["품목"].tolist())
    viz_id = id_of[viz_label]
    viz = fut[fut["상품ID"] == viz_id].reset_index(drop=True)
    viz_row = order_df[order_df["품목"] == viz_label].iloc[0]
    means = viz["pred_mean"].to_numpy()

    tab_names = ["📈 앞으로 판매 예상", "📦 재고로 버티는 날", "🌡️ 날씨·요일"]
    if demo:
        tab_names.append("✅ 실제와 비교")
    tabs = st.tabs(tab_names)

    # 실제 판매 (시연 모드에서만 존재)
    actual_by_day = (
        data[(data["상품ID"] == viz_id) & (data["날짜"].isin(cal.index))]
        .set_index("날짜")["판매수량"]
        .reindex(cal.index)
    )

    with tabs[0]:
        col_left, col_right = st.columns(2)

        with col_left:
            bands = [count_interval(m, m + phi * m * m) for m in means]
            lows = [b[0] for b in bands]
            highs = [b[1] for b in bands]

            fig_band = go.Figure()
            fig_band.add_vrect(
                x0=day_labels[0],
                x1=day_labels[lead_days - 1],
                fillcolor="rgba(255, 224, 102, 0.28)",
                layer="below",
                line_width=0,
                annotation_text=f"입고 대기 {lead_days}일",
                annotation_position="top left",
            )
            fig_band.add_trace(go.Scatter(
                x=day_labels + day_labels[::-1],
                y=highs + lows[::-1],
                fill="toself",
                fillcolor="rgba(47, 111, 237, 0.20)",
                line=dict(color="rgba(255,255,255,0)"),
                name="적게~많이 팔릴 범위",
            ))
            fig_band.add_trace(go.Scatter(
                x=day_labels, y=means, mode="lines+markers",
                line=dict(color=BLUE, width=3), name="보통 예상",
            ))
            if demo:
                fig_band.add_trace(go.Scatter(
                    x=day_labels, y=actual_by_day.to_numpy(), mode="markers",
                    marker=dict(symbol="diamond", size=11, color=ORANGE), name="실제 판매",
                ))
            fig_band.update_yaxes(title_text="하루 판매(개)")
            show(fig_band, f"[{viz_label}] 앞으로 7일, 하루에 몇 개 팔릴까요?", 330)

        with col_right:
            stock_now = float(viz_row["재고"]) + float(viz_row["입고예정"])
            cum_mean = np.cumsum(means)
            cum_var = np.cumsum(means + phi * means ** 2)
            cum_high = [count_interval(m, v)[1] for m, v in zip(cum_mean, cum_var)]

            fig_dep = go.Figure()
            fig_dep.add_hline(y=0, line_color=RED, line_width=1.5, annotation_text="0개 = 품절")
            fig_dep.add_vrect(
                x0=day_labels[0], x1=day_labels[lead_days - 1],
                fillcolor="rgba(255, 224, 102, 0.28)", layer="below", line_width=0,
            )
            fig_dep.add_trace(go.Scatter(
                x=day_labels, y=stock_now - cum_mean, mode="lines+markers",
                line=dict(color=BLUE, width=2.5), name="보통 팔릴 때",
            ))
            fig_dep.add_trace(go.Scatter(
                x=day_labels, y=stock_now - np.array(cum_high), mode="lines",
                line=dict(color=RED, width=2, dash="dash"), name="많이 팔릴 때",
            ))
            fig_dep.update_yaxes(title_text="남은 재고(개)")
            show(fig_dep, f"[{viz_label}] 재고가 얼마나 남을까요?", 330)

    with tabs[1]:
        cover_rows = []
        for _, r in order_df.iterrows():
            daily_avg = max(0.1, float(r["예측(평균)"]) / lead_days)
            cover = (r["재고"] + r["입고예정"]) / daily_avg
            cover_rows.append({
                "품목": r["품목"],
                "가능일수": round(cover, 1),
                "상태": "입고 전에 떨어질 수 있음" if cover < lead_days else "여유 있음",
            })
        fig_cover = px.bar(
            pd.DataFrame(cover_rows), x="가능일수", y="품목", orientation="h",
            color="상태", text="가능일수",
            color_discrete_map={"입고 전에 떨어질 수 있음": RED, "여유 있음": BLUE},
        )
        fig_cover.add_vline(x=lead_days, line_dash="dash", line_color=RED)
        show(fig_cover, "지금 재고로 며칠 버틸 수 있을까요? (빨강 = 다음 입고 전에 떨어질 수 있어요)")

    with tabs[2]:
        base = viz.iloc[0].to_dict()
        base_pred = max(1e-6, float(base["pred_mean"]))
        c_temp, c_rain, c_week = st.columns(3)

        with c_temp:
            t_min = int(math.floor(data["평균기온"].min()))
            t_max = int(math.ceil(data["평균기온"].max()))
            temps = list(range(t_min, t_max + 1, 2))
            temp_rows = []
            for t in temps:
                row = dict(base)
                row["평균기온"] = float(t)
                row["최고기온"] = t + (base["최고기온"] - base["평균기온"])
                row["최저기온"] = t - (base["평균기온"] - base["최저기온"])
                temp_rows.append(row)
            temp_idx = predict_rows(temp_rows) / base_pred * 100

            fig_temp = go.Figure()
            fig_temp.add_hline(y=100, line_dash="dot", line_color="gray")
            fig_temp.add_vline(x=base["평균기온"], line_dash="dot", line_color=ORANGE,
                               annotation_text="내일 예상 기온")
            fig_temp.add_trace(go.Scatter(
                x=temps, y=temp_idx, mode="lines+markers",
                line=dict(color=BLUE, width=2.5), name="기온별 지수",
            ))
            fig_temp.update_xaxes(title_text="평균기온 (°C)")
            fig_temp.update_yaxes(title_text="판매 정도")
            show(fig_temp, "기온이 달라지면? (내일 예상 = 100)", 320)

        with c_rain:
            rains = [0, 2, 5, 10, 20, 40]
            rain_rows = []
            for rain in rains:
                row = dict(base)
                row["강수량_mm"] = float(rain)
                rain_rows.append(row)
            rain_pred = predict_rows(rain_rows)
            rain_idx = rain_pred / max(1e-6, rain_pred[0]) * 100
            fig_rain = go.Figure(go.Bar(
                x=[f"{r}mm" for r in rains], y=rain_idx, marker_color=BLUE, opacity=0.8,
            ))
            fig_rain.add_hline(y=100, line_dash="dot", line_color="gray")
            show(fig_rain, "비가 오면? (비 없음 = 100)", 320)

        with c_week:
            week_avg = (
                data[data["상품ID"] == viz_id].groupby("요일")["판매수량"].mean().reindex(range(7))
            )
            fig_week = go.Figure(go.Bar(x=WEEKDAY_KR, y=week_avg.to_numpy(), marker_color=BLUE, opacity=0.8))
            fig_week.update_yaxes(title_text="하루 평균 판매(개)")
            show(fig_week, "요일별 평균 판매 (실제 데이터)", 320)

    if demo:
        with tabs[3]:
            lead_dates = cal.index[:lead_days]
            actual_lead = (
                data[data["날짜"].isin(lead_dates) & data["상품ID"].isin(selected_items)]
                .groupby("상품ID")["판매수량"]
                .sum()
            )
            cmp_df = pred_summary_df.copy()
            cmp_df["실제"] = cmp_df["상품ID"].map(actual_lead).fillna(0.0)
            inside = int(((cmp_df["실제"] >= cmp_df["하위10%"]) & (cmp_df["실제"] <= cmp_df["상위90%"])).sum())
            st.metric(
                f"앞으로 {lead_days}일 실제 판매가 예상 범위 안에 들어온 품목",
                f"{inside} / {len(cmp_df)}개",
            )
            err_up = np.maximum(0.0, cmp_df["상위90%"] - cmp_df["예측(평균)"])
            err_down = np.maximum(0.0, cmp_df["예측(평균)"] - cmp_df["하위10%"])
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(
                x=cmp_df["품목"], y=cmp_df["예측(평균)"], marker_color=BLUE, opacity=0.6,
                error_y=dict(type="data", symmetric=False, array=err_up, arrayminus=err_down),
                name="예상 (막대 = 평균, 선 = 적게~많이)",
            ))
            fig_cmp.add_trace(go.Scatter(
                x=cmp_df["품목"], y=cmp_df["실제"], mode="markers",
                marker=dict(symbol="diamond", size=13, color=ORANGE), name="실제 판매",
            ))
            fig_cmp.update_yaxes(title_text=f"{lead_days}일 판매(개)")
            show(fig_cmp, "예상과 실제 판매 비교", 340)

# ───────────────────────── 8. 분석가용 상세 ─────────────────────────
with detail_box:
    with st.expander("🔬 분석가용 상세 (모델 성능·데이터 탐색)"):
        st.markdown("**모델 성능 (테스트 데이터)**")
        if test_actual is None:
            cols_found = list(test.columns) if test is not None else "파일 없음"
            st.info(f"test_predictions.csv에서 실제/예측 열을 찾지 못했어요. (열: {cols_found})")
        else:
            rmse, mae, r2 = regression_metrics(test_actual, test_pred)
            cover = interval_coverage(test_actual, test_pred, phi)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("RMSE", f"{rmse:.3f}")
            m2.metric("MAE", f"{mae:.3f}")
            m3.metric("R²", f"{r2:.3f}")
            m4.metric("예상 범위 적중률", f"{cover:.0%}", help="목표는 약 80%예요. 하루 단위, 품목 하나씩 기준이에요.")

            c_cal, c_day = st.columns(2)
            with c_cal:
                tmp = pd.DataFrame({"예측": test_pred, "실제": test_actual})
                tmp["구간"] = pd.qcut(tmp["예측"], 10, duplicates="drop")
                cal_tbl = tmp.groupby("구간", observed=True)[["예측", "실제"]].mean()
                top = float(max(cal_tbl["예측"].max(), cal_tbl["실제"].max()))
                fig_cal = go.Figure()
                fig_cal.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines",
                                             line=dict(color="gray", dash="dot"), name="완벽히 맞을 때"))
                fig_cal.add_trace(go.Scatter(x=cal_tbl["예측"], y=cal_tbl["실제"], mode="lines+markers",
                                             line=dict(color=BLUE, width=2.5), name="예측 크기별 실제"))
                fig_cal.update_xaxes(title_text="예측 평균(개)")
                fig_cal.update_yaxes(title_text="실제 평균(개)")
                show(fig_cal, "예측이 클 때 실제도 클까요? (예측 10구간별 평균)")
            with c_day:
                if test_dates is not None:
                    day_tbl = pd.DataFrame({
                        "날짜": test_dates.to_numpy(), "실제": test_actual, "예측": test_pred,
                    }).groupby("날짜")[["실제", "예측"]].sum()
                    fig_day = go.Figure()
                    fig_day.add_trace(go.Scatter(x=day_tbl.index, y=day_tbl["실제"], mode="lines",
                                                 line=dict(color=ORANGE, width=2), name="실제"))
                    fig_day.add_trace(go.Scatter(x=day_tbl.index, y=day_tbl["예측"], mode="lines",
                                                 line=dict(color=BLUE, width=2), name="예측"))
                    show(fig_day, "테스트 기간 하루 전체 판매 (실제 vs 예측)")
                else:
                    st.caption("test_predictions.csv에 날짜 열이 없어서 일별 비교 그림은 건너뛰었어요.")

        st.markdown("**모델이 중요하게 본 변수**")
        imp_df = pd.DataFrame({"변수": features, "중요도": model.get_feature_importance()})
        imp_df = imp_df.sort_values("중요도", ascending=True)
        fig_imp = px.bar(imp_df, x="중요도", y="변수", orientation="h")
        fig_imp.update_traces(marker_color=BLUE)
        show(fig_imp, "변수 중요도", 380)

        st.markdown("**데이터 탐색 (실제 판매 기록)**")
        e1, e2 = st.columns(2)
        with e1:
            capped = data[data["판매수량"] <= 15]
            fig_dist = px.histogram(capped, x="판매수량", nbins=16)
            fig_dist.update_traces(marker_color=BLUE)
            fig_dist.update_yaxes(type="log", title_text="건수 (로그 눈금)")
            skipped = int((data["판매수량"] > 15).sum())
            show(fig_dist, f"하루 판매 개수 분포 (15개 초과 {skipped}건 제외)")
        with e2:
            by_temp = data.groupby(pd.cut(data["평균기온"], bins=8), observed=True)["판매수량"].mean()
            temp_labels = [f"{iv.left:.0f}~{iv.right:.0f}°C" for iv in by_temp.index]
            fig_bt = go.Figure(go.Bar(x=temp_labels, y=by_temp.to_numpy(), marker_color=BLUE))
            fig_bt.update_yaxes(title_text="평균 판매(개)")
            show(fig_bt, "기온 구간별 평균 판매")

        e3, e4 = st.columns(2)
        with e3:
            by_cat = data.groupby("카테고리")["판매수량"].mean().sort_values()
            fig_cat = go.Figure(go.Bar(x=by_cat.to_numpy(), y=by_cat.index.tolist(),
                                       orientation="h", marker_color=BLUE))
            fig_cat.update_xaxes(title_text="하루 평균 판매(개)")
            show(fig_cat, "카테고리별 평균 판매", 360)
        with e4:
            by_lag = data.groupby(pd.qcut(data["최근7일평균"], 10, duplicates="drop"), observed=True)["판매수량"].mean()
            lag_labels = [f"{iv.left:.1f}~{iv.right:.1f}" for iv in by_lag.index]
            fig_lag = go.Figure(go.Scatter(x=lag_labels, y=by_lag.to_numpy(), mode="lines+markers",
                                           line=dict(color=BLUE, width=2.5)))
            fig_lag.update_xaxes(title_text="최근 7일 평균 판매(개)", tickangle=-45)
            fig_lag.update_yaxes(title_text="오늘 평균 판매(개)")
            show(fig_lag, "최근 7일 평균이 높을수록 오늘도 많이 팔려요", 360)

        st.caption(
            f"예상 범위는 테스트 결과에서 추정한 흩어짐 정도(φ={phi:.2f})로 계산해요. "
            f"손실함수는 {'Poisson/Tweedie (exp 적용)' if use_exp else '그 외 (그대로 사용)'}으로 자동 판별했어요."
        )

st.caption("실제 판매를 보장하지 않는 예측이에요. 주문 전에 실제 재고와 매장 상황을 확인하세요.")
