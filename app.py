import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf

WINDOW = 48   # จำนวนชั่วโมงย้อนหลังที่โมเดลต้องใช้
STEPS = 24    # จำนวนชั่วโมงที่พยากรณ์ล่วงหน้า (แท็บที่ 2)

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

# ค่าเริ่มต้น: ช่วงข้อมูลทดสอบ (Test Set) ที่โมเดลไม่เคยเห็นตอนฝึก
test_start = data.index[data["split"] == "test"][0]
default_date = (test_start + pd.Timedelta(days=7)).date()


# ---------------------------------------------------------------
# ฟังก์ชันที่ใช้ร่วมกันทุกแท็บ
# ---------------------------------------------------------------
def predict_next(values):
    """ทำนาย 1 ชั่วโมงถัดไป จากการใช้ไฟ 48 ชั่วโมงล่าสุด (หน่วย kW)"""
    x = scaler.transform(np.asarray(values).reshape(-1, 1)).reshape(1, WINDOW, 1)
    p = float(scaler.inverse_transform(model.predict(x, verbose=0))[0, 0])
    return max(p, 0.0)


def pick_time(key):
    """ให้ผู้ใช้เลือกวันและชั่วโมง คืนค่าเป็น Timestamp (หรือ None ถ้าเลือกไม่ได้)"""
    col_a, col_b = st.columns(2)
    with col_a:
        d = st.date_input(
            "วันที่",
            value=default_date,
            min_value=data.index[WINDOW].date(),
            max_value=data.index[-1].date(),
            key=f"date_{key}",
        )
    with col_b:
        hour = st.slider("ชั่วโมงที่ต้องการพยากรณ์ (0-23)", 0, 23, 20, key=f"hour_{key}")

    target = pd.Timestamp(f"{d} {hour:02d}:00")
    if target not in data.index or data.index.get_loc(target) < WINDOW:
        st.error("ไม่มีข้อมูลสำหรับวัน/เวลานี้ กรุณาเลือกใหม่")
        return None
    return target


def show_split_notice(target):
    """บอกผู้ใช้ว่าช่วงเวลานี้อยู่ในชุดข้อมูลไหน"""
    if data.loc[target, "split"] == "test":
        st.success("✅ ช่วงเวลานี้อยู่ในชุดทดสอบ (Test Set) โมเดลไม่เคยเห็นข้อมูลนี้ตอนฝึก ผลเชื่อถือได้")
    else:
        st.warning("⚠️ ช่วงเวลานี้อยู่ในชุดฝึกหรือชุดตรวจสอบ โมเดลเคยเห็นข้อมูลช่วงนี้แล้ว ผลอาจดูดีเกินจริง")


# ---------------------------------------------------------------
# แท็บที่ 1: พยากรณ์ชั่วโมงถัดไป
# ---------------------------------------------------------------
def tab_next_hour():
    st.subheader("🔮 พยากรณ์ชั่วโมงถัดไป")
    st.write("เลือกวันและเวลาที่ต้องการพยากรณ์ ระบบจะนำการใช้ไฟ 48 ชั่วโมงก่อนหน้ามาให้โมเดลทำนาย")

    target = pick_time("1h")
    if target is None:
        return
    show_split_notice(target)

    idx = data.index.get_loc(target)
    history = power.iloc[idx - WINDOW: idx]
    pred = predict_next(history.values)
    actual = float(power.iloc[idx])
    naive = float(history.iloc[-1])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LSTM พยากรณ์", f"{pred:.3f} kW")
    c2.metric("ค่าจริง", f"{actual:.3f} kW")
    c3.metric("ความคลาดเคลื่อนของ LSTM", f"{abs(pred - actual):.3f} kW")
    c4.metric("ความคลาดเคลื่อนของ Naive", f"{abs(naive - actual):.3f} kW",
              help="Naive = ใช้ค่าของชั่วโมงก่อนหน้าเป็นค่าพยากรณ์")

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


# ---------------------------------------------------------------
# แท็บที่ 2: พยากรณ์ล่วงหน้า 24 ชั่วโมง
# ---------------------------------------------------------------
def tab_24h():
    st.subheader("📈 พยากรณ์ล่วงหน้า 24 ชั่วโมง")
    st.write("ระบบจะพยากรณ์ต่อเนื่อง 24 ชั่วโมงนับจากชั่วโมงที่เลือก "
             "โดยนำค่าที่โมเดลทำนายแล้วไปใช้เป็นข้อมูลนำเข้าของชั่วโมงถัดไป")
    st.warning("⚠️ โมเดลนี้ถูกฝึกให้พยากรณ์ล่วงหน้า **1 ชั่วโมง** เท่านั้น "
               "เมื่อพยากรณ์ไกลขึ้น ความคลาดเคลื่อนจะสะสมเพิ่มขึ้น "
               "ผลที่ได้ควรใช้ดูแนวโน้มคร่าว ๆ ไม่ควรใช้ตัดสินใจที่ต้องการความแม่นยำสูง")

    target = pick_time("24h")
    if target is None:
        return
    show_split_notice(target)

    idx = data.index.get_loc(target)
    history = power.iloc[idx - WINDOW: idx]

    # พยากรณ์ทีละชั่วโมง แล้วป้อนค่าที่ทายกลับเข้าไปเป็นข้อมูลนำเข้า
    with st.spinner("กำลังพยากรณ์ 24 ชั่วโมง..."):
        window = list(history.values)
        preds = []
        for _ in range(STEPS):
            p = predict_next(window[-WINDOW:])
            preds.append(p)
            window.append(p)
        preds = np.array(preds)

    future_idx = pd.date_range(target, periods=STEPS, freq="h")

    # ข้อมูลจริงที่มีให้เทียบ (อาจไม่ครบ 24 ชม. ถ้าใกล้สิ้นสุดข้อมูล)
    avail = min(STEPS, len(data) - idx)
    actual = power.iloc[idx: idx + avail]
    yesterday = power.iloc[idx - 24: idx - 24 + avail]   # เวลาเดียวกันเมื่อวาน

    if avail < STEPS:
        st.info(f"ข้อมูลจริงมีเพียง {avail} ชั่วโมงสำหรับช่วงนี้ จึงเทียบผลเฉพาะ {avail} ชั่วโมงแรก")

    mae_lstm = float(np.mean(np.abs(preds[:avail] - actual.values)))
    mae_yest = float(np.mean(np.abs(yesterday.values - actual.values)))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE ของ LSTM", f"{mae_lstm:.3f} kW")
    c2.metric("MAE ของ 'เวลาเดียวกันเมื่อวาน'", f"{mae_yest:.3f} kW",
              help="Baseline แบบ Seasonal Naive: ใช้การใช้ไฟของเมื่อวานเวลาเดียวกันเป็นค่าพยากรณ์")
    c3.metric("พลังงานรวมที่ LSTM พยากรณ์", f"{preds[:avail].sum():.1f} kWh")
    c4.metric("พลังงานรวมจริง", f"{actual.values.sum():.1f} kWh")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(history.index, history.values, color="tab:blue", label="Last 48 hours (input)")
    ax.plot(actual.index, actual.values, color="black", linewidth=2, label="Actual")
    ax.plot(future_idx, preds, color="red", marker="o", markersize=3, label="LSTM forecast (24h)")
    ax.axvline(target, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("Power (kW)")
    ax.set_title(f"24-hour forecast starting {target:%Y-%m-%d %H:%M}")
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig)

    with st.expander("ดูตารางค่าพยากรณ์รายชั่วโมง"):
        table = pd.DataFrame({"เวลา": future_idx, "LSTM พยากรณ์ (kW)": preds.round(3)})
        table["ค่าจริง (kW)"] = list(actual.values.round(3)) + [np.nan] * (STEPS - avail)
        st.dataframe(table, hide_index=True, use_container_width=True)

    st.caption("พลังงานรวม (kWh) คำนวณจากผลรวมของกำลังไฟฟ้าเฉลี่ยรายชั่วโมง (kW) ตลอดช่วงที่พยากรณ์")


# ---------------------------------------------------------------
# แท็บที่ 3: อัปโหลดข้อมูลของตัวเอง
# ---------------------------------------------------------------
def parse_uploaded(file):
    """อ่านไฟล์ CSV แล้วคืนการใช้ไฟ 48 ชั่วโมงล่าสุด (kW) พร้อมชื่อคอลัมน์ที่ใช้"""
    df = pd.read_csv(file)
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] == 0:
        raise ValueError("ไม่พบคอลัมน์ที่เป็นตัวเลขในไฟล์")

    col = numeric.columns[-1]   # ค่าเริ่มต้น: คอลัมน์ตัวเลขสุดท้าย
    for name in ["power_kW", "Global_active_power", "power", "kW"]:
        if name in numeric.columns:
            col = name
            break

    series = numeric[col]
    if series.isna().any():
        raise ValueError(f"คอลัมน์ '{col}' มีค่าว่าง กรุณาเติมให้ครบก่อนอัปโหลด")
    if len(series) < WINDOW:
        raise ValueError(f"ต้องมีข้อมูลอย่างน้อย {WINDOW} แถว แต่ไฟล์นี้มี {len(series)} แถว")

    values = series.values[-WINDOW:].astype(float)
    if (values < 0).any():
        raise ValueError("พบค่าติดลบ ซึ่งเป็นไปไม่ได้สำหรับกำลังไฟฟ้า")
    return values, col


def tab_upload():
    st.subheader("📂 อัปโหลดข้อมูลของคุณเอง")
    st.write("อัปโหลดไฟล์ CSV ที่มีการใช้ไฟฟ้า 48 ชั่วโมงล่าสุด แล้วให้โมเดลพยากรณ์ชั่วโมงถัดไป")

    with st.expander("📋 รูปแบบไฟล์ที่ต้องใช้", expanded=True):
        st.markdown(
            f"""
- ไฟล์ **.csv** ที่มีคอลัมน์ตัวเลขของการใช้ไฟฟ้า หน่วย **kW (ค่าเฉลี่ยรายชั่วโมง)**
- เรียงข้อมูลจาก **เก่า → ใหม่** และมีอย่างน้อย **{WINDOW} แถว** (ระบบใช้ {WINDOW} แถวสุดท้าย)
- ไม่มีค่าว่าง และไม่มีค่าติดลบ
- ชื่อคอลัมน์ที่ระบบรู้จัก: `power_kW`, `Global_active_power`, `power`, `kW` (ถ้าไม่ตรง ระบบจะใช้คอลัมน์ตัวเลขคอลัมน์สุดท้าย)
"""
        )

    # ไฟล์ตัวอย่างสำหรับดาวน์โหลด (48 ชั่วโมงก่อน 20:00 ของวันเริ่มต้น)
    sample_target = pd.Timestamp(f"{default_date} 20:00")
    sidx = data.index.get_loc(sample_target)
    sample = pd.DataFrame({
        "datetime": power.index[sidx - WINDOW: sidx],
        "power_kW": power.values[sidx - WINDOW: sidx].round(3),
    })
    st.download_button(
        "⬇️ ดาวน์โหลดไฟล์ตัวอย่าง (48 ชั่วโมง)",
        data=sample.to_csv(index=False).encode("utf-8"),
        file_name="sample_48h.csv",
        mime="text/csv",
    )

    file = st.file_uploader("เลือกไฟล์ CSV", type=["csv"])
    if file is None:
        st.info("ลองดาวน์โหลดไฟล์ตัวอย่างด้านบน แล้วอัปโหลดกลับเข้ามาเพื่อดูการทำงาน")
        return

    try:
        values, col = parse_uploaded(file)
    except Exception as e:
        st.error(f"อ่านไฟล์ไม่สำเร็จ: {e}")
        return

    st.success(f"อ่านไฟล์สำเร็จ ใช้คอลัมน์ '{col}' จำนวน {WINDOW} ชั่วโมงสุดท้าย")

    train_max = float(scaler.data_max_[0])
    if values.max() > train_max * 1.5:
        st.warning(
            f"⚠️ พบค่าสูงถึง {values.max():.2f} kW ซึ่งสูงกว่าที่โมเดลเคยเห็นตอนฝึกมาก "
            f"(สูงสุดในชุดฝึก {train_max:.2f} kW) กรุณาตรวจว่าหน่วยเป็น kW ไม่ใช่ W "
            "ผลพยากรณ์อาจไม่น่าเชื่อถือ"
        )

    pred = predict_next(values)
    last = float(values[-1])

    c1, c2, c3 = st.columns(3)
    c1.metric("ใช้ไฟชั่วโมงล่าสุดในไฟล์", f"{last:.3f} kW")
    c2.metric("LSTM พยากรณ์ชั่วโมงถัดไป", f"{pred:.3f} kW", delta=f"{pred - last:+.3f} kW")
    c3.metric("ค่าเฉลี่ย 48 ชั่วโมง", f"{values.mean():.3f} kW")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(range(-WINDOW, 0), values, color="tab:blue", label="Uploaded data (48 hours)")
    ax.scatter([0], [pred], color="red", marker="X", s=110, zorder=3, label="LSTM prediction (next hour)")
    ax.set_xlabel("Hours relative to forecast (0 = next hour)")
    ax.set_ylabel("Power (kW)")
    ax.set_title("Forecast from uploaded data")
    ax.legend()
    st.pyplot(fig)

    st.caption(
        "⚠️ โมเดลถูกฝึกจากข้อมูลบ้านหลังเดียวในประเทศฝรั่งเศส ผลกับบ้านที่มีพฤติกรรมหรือสภาพอากาศต่างกัน "
        "(เช่น ประเทศไทยที่ใช้เครื่องปรับอากาศเป็นหลัก) อาจไม่แม่นยำ "
        "โค้ดของแอปนี้ไม่ได้บันทึกไฟล์ที่อัปโหลด แต่ไม่ควรอัปโหลดข้อมูลที่เป็นความลับ"
    )


# ---------------------------------------------------------------
# แท็บที่ 4: ผลการทดลองและข้อควรระวัง
# ---------------------------------------------------------------
import json
import os


def tab_results():
    st.subheader("📊 ผลการทดลองและข้อควรระวัง")

    # ---------- 1) ผลบน Test Set ----------
    st.markdown("### 1. ผลการประเมินบน Test Set (พยากรณ์ 1 ชั่วโมงถัดไป)")
    results = pd.read_csv("test_results.csv")
    results.columns = ["โมเดล", "MAE (kW)", "MSE", "RMSE (kW)", "MAPE (%)"]
    st.dataframe(results, hide_index=True, use_container_width=True)
    st.markdown(
        "LSTM 2 ชั้น (Window 48 ชั่วโมง) ให้ผลดีที่สุดในทุกตัวชี้วัด เมื่อเทียบกับ Naive ซึ่งเป็น Baseline ที่ดีที่สุด "
        "LSTM ลด **MAE ได้ 14.1%** และ **RMSE ได้ 17.0%** (ประเมินบน 5,141 ตัวอย่างที่โมเดลไม่เคยเห็นตอนฝึก) "
        "ค่า MAPE ยังสูงเพราะช่วงกลางคืนใช้ไฟต่ำ (ประมาณ 0.3 kW) ความคลาดเคลื่อนเล็กน้อยจึงคิดเป็นร้อยละสูง "
        "จึงใช้ MAE และ RMSE เป็นตัวชี้วัดหลัก"
    )

    # ---------- 2) Learning curve ----------
    st.markdown("### 2. กราฟการเรียนรู้ของโมเดล (Learning Curve)")
    if os.path.exists("history_lstm.json"):
        with open("history_lstm.json") as f:
            hist = json.load(f)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(hist["loss"], label="Train loss")
        ax.plot(hist["val_loss"], label="Validation loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.set_title("LSTM Learning Curve")
        ax.legend()
        st.pyplot(fig)
        st.caption(f"ฝึกทั้งหมด {len(hist['loss'])} epochs และหยุดโดย Early Stopping เมื่อ Validation Loss ไม่ดีขึ้นต่อเนื่อง 5 รอบ")

    # ---------- 3) พยากรณ์ล่วงหน้า 1-24 ชั่วโมง ----------
    st.markdown("### 3. ความแม่นยำเมื่อพยากรณ์ล่วงหน้า 1–24 ชั่วโมง")
    if os.path.exists("horizon_mae.csv"):
        hz = pd.read_csv("horizon_mae.csv")
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.plot(hz["horizon_h"], hz["LSTM_MAE"], "r-o", markersize=4, label="LSTM (recursive)")
        ax.plot(hz["horizon_h"], hz["Yesterday_MAE"], "g-s", markersize=4, label="Same hour yesterday")
        ax.plot(hz["horizon_h"], hz["Naive_MAE"], "b-^", markersize=4, label="Naive (last value)")
        ax.set_xlabel("Forecast horizon (hours ahead)")
        ax.set_ylabel("MAE (kW)")
        ax.set_title("Test Set: Error vs Forecast Horizon")
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig)

        sel = hz[hz["horizon_h"].isin([1, 3, 6, 12, 24])][["horizon_h", "LSTM_MAE", "Yesterday_MAE", "Naive_MAE"]]
        sel.columns = ["พยากรณ์ล่วงหน้า (ชั่วโมง)", "LSTM", "เมื่อวานเวลาเดียวกัน", "Naive"]
        st.dataframe(sel, hide_index=True, use_container_width=True)

    st.markdown(
        """
ประเมินจากจุดเริ่มต้นการพยากรณ์ 5,118 จุดใน Test Set (ค่า MAE หน่วย kW)

- LSTM ให้ MAE เฉลี่ย 24 ชั่วโมง **0.435** ดีกว่า "เมื่อวานเวลาเดียวกัน" (0.484) ประมาณ **10%** และดีกว่า Naive (0.675) ประมาณ **36%** โดยดีกว่าครบทุกชั่วโมงที่พยากรณ์
- ความคลาดเคลื่อนเพิ่มขึ้นเร็วในช่วง 6 ชั่วโมงแรก (0.33 → 0.44 kW) แล้วค่อนข้างคงที่ ความได้เปรียบเหนือ "เมื่อวาน" ลดจากประมาณ 32% (ชั่วโมงที่ 1) เหลือประมาณ 8% (ชั่วโมงที่ 24)
- พลังงานรวมที่ LSTM พยากรณ์สูงกว่าค่าจริงเฉลี่ย **4.4%** (ไม่พบแนวโน้มทายต่ำกว่าจริงโดยรวม) แต่ในบางวันที่ใช้ไฟผิดปกติ ผลพยากรณ์อาจต่างจากความจริงมาก
- โมเดลถูกฝึกให้พยากรณ์ล่วงหน้า 1 ชั่วโมง ผลระยะไกลจึงเหมาะสำหรับดูแนวโน้มเท่านั้น
"""
    )

    # ---------- 4) ข้อจำกัด ----------
    st.markdown("### 4. ข้อจำกัดของโมเดล")
    st.markdown(
        """
1. **ใช้ข้อมูลบ้านหลังเดียวในประเทศฝรั่งเศส** (ธ.ค. 2006 – พ.ย. 2010) ใช้กับบ้านอื่นหรือประเทศอื่น (เช่น ไทยที่ใช้เครื่องปรับอากาศเป็นหลัก) โดยไม่ฝึกใหม่อาจไม่แม่นยำ
2. **ใช้ข้อมูลกำลังไฟฟ้าอย่างเดียว** ไม่มีข้อมูลสภาพอากาศ วันหยุด หรือจำนวนผู้อยู่อาศัย
3. **ทายยอดพุ่งสูงได้ไม่เต็มค่า** ช่วงที่เปิดเครื่องใช้ไฟฟ้ากำลังสูง เพราะขึ้นกับพฤติกรรมที่ทายล่วงหน้าไม่ได้
4. **ไม่สามารถทายเหตุการณ์พิเศษได้** เช่น ช่วงที่ผู้อยู่อาศัยไม่อยู่บ้านนาน ๆ
5. **ข้อมูลที่หายไป 1.25%** ถูกเติมด้วยค่าของเวลาเดียวกันในวันก่อนหน้า ซึ่งเป็นการประมาณ ไม่ใช่ค่าจริง
6. **ผลการเปรียบเทียบเป็นผลจากการทดลองชุดเดียว** (seed เดียว) ผลต่างระหว่างโมเดลที่น้อยกว่า 1–2% เช่น LSTM กับ GRU ไม่ควรตีความว่ามีนัยสำคัญ
"""
    )

    # ---------- 5) Responsible AI ----------
    st.markdown("### 5. จริยธรรมและความรับผิดชอบในการใช้ AI (Responsible AI)")
    st.markdown(
        """
| ความเสี่ยง | แนวทางป้องกัน/ลดความเสี่ยงในโครงงาน |
|---|---|
| **ความเป็นส่วนตัว:** ข้อมูลการใช้ไฟรายชั่วโมงบอกพฤติกรรมได้ เช่น ช่วงเวลาที่อยู่บ้านหรือไม่อยู่บ้าน | ใช้ชุดข้อมูลสาธารณะที่ไม่ระบุตัวตน โค้ดของแอปไม่บันทึกไฟล์ที่อัปโหลด และเตือนผู้ใช้ไม่ให้อัปโหลดข้อมูลที่เป็นความลับ |
| **การพึ่งพาผลพยากรณ์มากเกินไป** | แสดงค่าจริงและ Baseline เทียบกับผลพยากรณ์ทุกครั้ง เตือนว่าผลระยะไกลใช้ดูแนวโน้มเท่านั้น และไม่ควรใช้ตัดสินใจที่เสี่ยงสูง เช่น งานด้านความปลอดภัยหรือการบริหารโครงข่ายไฟฟ้า |
| **ข้อมูลไม่เป็นตัวแทน (Bias):** ฝึกจากบ้านหลังเดียว | ระบุข้อจำกัดชัดเจนในแอปและรายงาน เตือนเมื่อผู้ใช้อัปโหลดข้อมูลที่มีค่าสูงผิดปกติหรือหน่วยผิด |
| **การรายงานผลเกินจริง (Data Leakage)** | แบ่งข้อมูลตามลำดับเวลา ปรับ Scaler จากชุดฝึกเท่านั้น เลือกโมเดลด้วย Validation Set และแอปแจ้งว่าช่วงเวลาที่เลือกอยู่ในชุดฝึกหรือชุดทดสอบ |
| **คุณภาพข้อมูล:** มีค่าที่ถูกเติมแทนข้อมูลที่หายไป | รายงานสัดส่วนและวิธีการเติมค่า (1.25%) อย่างโปร่งใส |
| **แหล่งที่มาและลิขสิทธิ์** | ระบุแหล่งที่มาของชุดข้อมูล โมเดล และ Library ทั้งหมด |

**ผู้ใช้ควรตรวจสอบผลจากแหล่งอื่นเพิ่มเติม** เมื่อนำผลพยากรณ์ไปใช้วางแผนจริง หรือเมื่อข้อมูลที่ป้อนมาจากบ้านที่ต่างจากบ้านในชุดข้อมูลฝึกมาก
"""
    )

    st.markdown("### แหล่งอ้างอิง")
    st.markdown(
        """
- Hebrail, G. & Berard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository.
- เครื่องมือ: Python, TensorFlow/Keras, scikit-learn, pandas, Matplotlib, Streamlit
"""
    )


# ---------------------------------------------------------------
# หน้าหลัก
# ---------------------------------------------------------------
st.title("⚡ ระบบพยากรณ์การใช้พลังงานไฟฟ้าในครัวเรือน")
st.caption("โมเดล LSTM 2 ชั้น | ใช้ข้อมูลย้อนหลัง 48 ชั่วโมง | ชุดข้อมูล UCI Household Power Consumption")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 พยากรณ์ชั่วโมงถัดไป",
    "📈 พยากรณ์ล่วงหน้า 24 ชั่วโมง",
    "📂 อัปโหลดข้อมูลของคุณ",
    "📊 ผลการทดลองและข้อควรระวัง",
])
with tab1:
    tab_next_hour()
with tab2:
    tab_24h()
with tab3:
    tab_upload()
with tab4:
    tab_results()
