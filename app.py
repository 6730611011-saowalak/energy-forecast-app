import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf

WINDOW = 48  # จำนวนชั่วโมงย้อนหลังที่โมเดลต้องใช้

st.set_page_config(page_title="Energy Forecast", page_icon="⚡", layout="wide")


@st.cache_resource
def load_artifacts():
    """โหลดโมเดลและ scaler (โหลดครั้งเดียว แล้วจำไว้)"""
    model = tf.keras.models.load_model("final_lstm.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


@st.cache_data
def load_data():
    """โหลดข้อมูลการใช้ไฟรายชั่วโมง"""
    return pd.read_csv("hourly_power.csv", index_col=0, parse_dates=True)


model, scaler = load_artifacts()
data = load_data()
power = data["Global_active_power"]

st.title("⚡ ระบบพยากรณ์การใช้พลังงานไฟฟ้าในครัวเรือน")
st.caption("โมเดล LSTM 2 ชั้น | ใช้ข้อมูลย้อนหลัง 48 ชั่วโมง เพื่อพยากรณ์การใช้ไฟชั่วโมงถัดไป")

st.subheader("🔮 พยากรณ์ชั่วโมงถัดไป")
st.write("เลือกวันและเวลาที่ต้องการพยากรณ์ ระบบจะนำการใช้ไฟ 48 ชั่วโมงก่อนหน้ามาให้โมเดลทำนาย")

# ค่าเริ่มต้น: ช่วงข้อมูลทดสอบ (Test Set) ที่โมเดลไม่เคยเห็นตอนฝึก
test_start = data.index[data["split"] == "test"][0]
default_date = (test_start + pd.Timedelta(days=7)).date()

col_a, col_b = st.columns(2)
with col_a:
    d = st.date_input(
        "วันที่",
        value=default_date,
        min_value=data.index[WINDOW].date(),
        max_value=data.index[-1].date(),
    )
with col_b:
    hour = st.slider("ชั่วโมงที่ต้องการพยากรณ์ (0-23)", 0, 23, 20)

target = pd.Timestamp(f"{d} {hour:02d}:00")

if target not in data.index or data.index.get_loc(target) < WINDOW:
    st.error("ไม่มีข้อมูลสำหรับวัน/เวลานี้ กรุณาเลือกใหม่")
    st.stop()

# บอกผู้ใช้ว่าช่วงเวลานี้อยู่ในชุดข้อมูลไหน
split = data.loc[target, "split"]
if split == "test":
    st.success("✅ ช่วงเวลานี้อยู่ในชุดทดสอบ (Test Set) โมเดลไม่เคยเห็นข้อมูลนี้ตอนฝึก ผลเชื่อถือได้")
else:
    st.warning("⚠️ ช่วงเวลานี้อยู่ในชุดฝึกหรือชุดตรวจสอบ โมเดลเคยเห็นข้อมูลช่วงนี้แล้ว ผลอาจดูดีเกินจริง")

# เตรียมข้อมูล 48 ชั่วโมงก่อนหน้า แล้วให้โมเดลทำนาย
idx = data.index.get_loc(target)
history = power.iloc[idx - WINDOW: idx]
x = scaler.transform(history.values.reshape(-1, 1)).reshape(1, WINDOW, 1)
pred = float(scaler.inverse_transform(model.predict(x, verbose=0))[0, 0])
pred = max(pred, 0.0)

actual = float(power.iloc[idx])
naive = float(history.iloc[-1])

# แสดงตัวเลขสรุป
c1, c2, c3, c4 = st.columns(4)
c1.metric("LSTM พยากรณ์", f"{pred:.3f} kW")
c2.metric("ค่าจริง", f"{actual:.3f} kW")
c3.metric("ความคลาดเคลื่อนของ LSTM", f"{abs(pred - actual):.3f} kW")
c4.metric("ความคลาดเคลื่อนของ Naive", f"{abs(naive - actual):.3f} kW",
          help="Naive = ใช้ค่าของชั่วโมงก่อนหน้าเป็นค่าพยากรณ์")

# กราฟ
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(history.index, history.values, color="tab:blue", label="Last 48 hours (input)")
ax.scatter([target], [actual], color="black", s=90, zorder=3, label="Actual")
ax.scatter([target], [pred], color="red", marker="X", s=110, zorder=3, label="LSTM prediction")
ax.scatter([target], [naive], color="orange", marker="s", s=70, zorder=3, label="Naive")
ax.set_ylabel("Power (kW)")
ax.set_title(f"Forecast for {target:%Y-%m-%d %H:%M}")
ax.legend()
fig.autofmt_xdate()
st.pyplot(fig)

st.caption("หน่วย kW คือกำลังไฟฟ้าเฉลี่ยในชั่วโมงนั้น (ชุดข้อมูล UCI Household Power Consumption)")
