import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from io import StringIO

# ==========================================
# CONFIG
# ==========================================
st.set_page_config(
    page_title="ระบบวิเคราะห์และคาดการณ์การซ่อมบำรุงอากาศยาน",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# STYLE
# ==========================================
st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 4px;
}
.sub-title {
    color: #475569;
    margin-bottom: 20px;
}
.metric-card {
    background: white;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 16px rgba(15,23,42,0.04);
    text-align: center;
}
.metric-value {
    font-size: 28px;
    font-weight: 800;
    color: #0f172a;
}
.metric-label {
    color: #64748b;
    font-size: 14px;
}
.chart-note {
    background: #f8fafc;
    border-left: 4px solid #cbd5e1;
    padding: 12px 14px;
    border-radius: 8px;
    color: #475569;
    margin-top: 10px;
    font-size: 14px;
}
.insight-box {
    background: #fff7ed;
    border-left: 5px solid #f59e0b;
    padding: 14px;
    border-radius: 8px;
    color: #7c2d12;
    margin-bottom: 15px;
}
.model-box {
    background: #ecfeff;
    border-left: 5px solid #0891b2;
    padding: 14px;
    border-radius: 8px;
    color: #164e63;
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# CONSTANTS
# ==========================================
THAI_AIRPORTS = {
    'BKK (สุวรรณภูมิ)': (13.6900, 100.7501),
    'DMK (ดอนเมือง)': (13.9126, 100.6068),
    'HKT (ภูเก็ต)': (8.1111, 98.3169),
    'CNX (เชียงใหม่)': (18.7668, 98.9626),
    'HDY (หาดใหญ่)': (6.9332, 100.3935),
    'UTP (อู่ตะเภา)': (12.6760, 101.0058)
}

AIRCRAFT_TYPES = ['Boeing 737', 'Boeing 777', 'Airbus A320', 'Airbus A330', 'Airbus A350']
PARTS_LIST = [
    'Oil_Filter', 'O_Ring', 'Turbine_Blade', 'Compressor',
    'Hydraulic_Pump', 'Landing_Gear', 'Avionics',
    'Temp_Sensor', 'Pressure_Valve'
]

# ==========================================
# DATA GENERATION
# ==========================================
@st.cache_data
def generate_demo_data(n_rows=100000, seed=42):
    np.random.seed(seed)
    rows = []

    airports = list(THAI_AIRPORTS.keys())

    for i in range(1, n_rows + 1):
        aircraft = np.random.choice(AIRCRAFT_TYPES)
        station = np.random.choice(airports)
        flight_hours = np.random.randint(1000, 50001)

        chance = np.random.random()
        base_downtime = np.random.randint(2, 12)
        base_cost = np.random.randint(50000, 200000)

        if chance < 0.20:
            basket = ['Turbine_Blade', 'Compressor', 'Temp_Sensor']
            base_downtime += 48
            base_cost += 1500000
        elif chance < 0.45:
            basket = ['Oil_Filter', 'O_Ring', 'Pressure_Valve']
            base_downtime += 4
            base_cost += 80000
        elif chance < 0.60:
            basket = ['Hydraulic_Pump', 'Landing_Gear']
            base_downtime += 24
            base_cost += 800000
        else:
            n_parts = np.random.randint(1, 3)
            basket = list(np.random.choice(PARTS_LIST, n_parts, replace=False))

        age_factor = flight_hours / 50000
        downtime = int(base_downtime * (1 + age_factor))
        cost = int(base_cost * (1 + age_factor))

        rows.append({
            "Flight_ID": f"TG{str(i).zfill(6)}",
            "Aircraft_Type": aircraft,
            "Maintenance_Station": station,
            "Flight_Hours": flight_hours,
            "Replaced_Parts": ", ".join(sorted(set(basket))),
            "Downtime_Hours": downtime,
            "Maintenance_Cost_THB": cost
        })

    return pd.DataFrame(rows)

# ==========================================
# CSV PARSER
# ==========================================
def load_uploaded_csv(uploaded_file):
    df = pd.read_csv(uploaded_file)
    required_cols = [
        "Flight_ID", "Aircraft_Type", "Maintenance_Station",
        "Flight_Hours", "Replaced_Parts", "Downtime_Hours",
        "Maintenance_Cost_THB"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"ไฟล์ CSV ขาดคอลัมน์: {', '.join(missing)}")
        return None
    return df

# ==========================================
# ASSOCIATION RULES
# ==========================================
def association_rules_from_df(df, min_sup=0.05, min_conf=0.5):
    item_counts = {}
    pair_counts = {}
    n = len(df)

    if n == 0:
        return pd.DataFrame()

    for parts_str in df["Replaced_Parts"].astype(str):
        items = sorted([x.strip() for x in parts_str.split(",") if x.strip()])
        for item in items:
            item_counts[item] = item_counts.get(item, 0) + 1
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pair = (items[i], items[j])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

    rules = []
    for pair, count in pair_counts.items():
        support_pair = count / n
        if support_pair < min_sup:
            continue

        a, b = pair
        sup_a = item_counts[a] / n
        sup_b = item_counts[b] / n

        conf_ab = support_pair / sup_a
        lift_ab = conf_ab / sup_b
        if conf_ab >= min_conf and lift_ab > 1:
            rules.append({
                "Antecedent": a,
                "Consequent": b,
                "Support": support_pair,
                "Confidence": conf_ab,
                "Lift": lift_ab
            })

        conf_ba = support_pair / sup_b
        lift_ba = conf_ba / sup_a
        if conf_ba >= min_conf and lift_ba > 1:
            rules.append({
                "Antecedent": b,
                "Consequent": a,
                "Support": support_pair,
                "Confidence": conf_ba,
                "Lift": lift_ba
            })

    if not rules:
        return pd.DataFrame()

    return pd.DataFrame(rules).sort_values("Lift", ascending=False).reset_index(drop=True)

# ==========================================
# MODEL
# ==========================================
@st.cache_resource
def train_model(df):
    features = ["Aircraft_Type", "Maintenance_Station", "Flight_Hours", "Maintenance_Cost_THB"]
    target = "Downtime_Hours"

    data = df[features + [target]].dropna().copy()

    X = data[features]
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Aircraft_Type", "Maintenance_Station"])
        ],
        remainder="passthrough"
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=80,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    return model, r2, mae

# ==========================================
# SESSION STATE
# ==========================================
if "df" not in st.session_state:
    st.session_state.df = generate_demo_data(100000)

df = st.session_state.df.copy()

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("🛠️ จัดการข้อมูล")
uploaded_file = st.sidebar.file_uploader("นำเข้าข้อมูลจากไฟล์ CSV", type=["csv"])

if uploaded_file is not None:
    uploaded_df = load_uploaded_csv(uploaded_file)
    if uploaded_df is not None:
        st.session_state.df = uploaded_df
        df = st.session_state.df.copy()
        st.sidebar.success("นำเข้าข้อมูลสำเร็จ")

col_btn1, col_btn2 = st.sidebar.columns(2)
with col_btn1:
    if st.button("โหลดข้อมูลสาธิต", use_container_width=True):
        st.session_state.df = generate_demo_data(100000)
        df = st.session_state.df.copy()
        st.rerun()

with col_btn2:
    if st.button("โหลด 200k", use_container_width=True):
        st.session_state.df = generate_demo_data(200000)
        df = st.session_state.df.copy()
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("ตัวกรองข้อมูล")

selected_aircraft = st.sidebar.multiselect(
    "รุ่นอากาศยาน",
    options=sorted(df["Aircraft_Type"].unique()),
    default=sorted(df["Aircraft_Type"].unique())
)

selected_station = st.sidebar.multiselect(
    "ศูนย์ซ่อมบำรุง",
    options=sorted(df["Maintenance_Station"].unique()),
    default=sorted(df["Maintenance_Station"].unique())
)

filtered_df = df[
    (df["Aircraft_Type"].isin(selected_aircraft)) &
    (df["Maintenance_Station"].isin(selected_station))
].copy()

if filtered_df.empty:
    st.warning("ไม่พบข้อมูลตามเงื่อนไขที่เลือก")
    st.stop()

# ==========================================
# HEADER
# ==========================================
st.markdown('<div class="main-title">✈️ ระบบวิเคราะห์และคาดการณ์การซ่อมบำรุงอากาศยาน</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">สรุปผลจากข้อมูลที่อยู่ในระบบและข้อมูลที่ผ่านตัวกรองปัจจุบัน</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="model-box"><b>โมเดลที่ใช้:</b> Random Forest Regressor สำหรับคาดการณ์เวลาจอดซ่อม (Downtime_Hours)</div>',
    unsafe_allow_html=True
)

# ==========================================
# KPI
# ==========================================
part_counter = {}
for parts in filtered_df["Replaced_Parts"].astype(str):
    for p in [x.strip() for x in parts.split(",") if x.strip()]:
        part_counter[p] = part_counter.get(p, 0) + 1

top_part = max(part_counter, key=part_counter.get) if part_counter else "-"

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">ประวัติการซ่อมทั้งหมด</div>
        <div class="metric-value">{len(filtered_df):,}</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">เวลาจอดซ่อมเฉลี่ย</div>
        <div class="metric-value">{filtered_df['Downtime_Hours'].mean():.1f}</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">มูลค่าการซ่อมรวม</div>
        <div class="metric-value">{filtered_df['Maintenance_Cost_THB'].sum():,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">ชิ้นส่วนที่พบบ่อย</div>
        <div class="metric-value" style="font-size:22px;">{top_part}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# TABS
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 ภาพรวมระบบ",
    "🔗 ความสัมพันธ์ของชิ้นส่วน",
    "🤖 การประเมินการซ่อม",
    "🗄️ ข้อมูลดิบ"
])

# ==========================================
# TAB 1
# ==========================================
with tab1:
    st.subheader("ภาพรวมศูนย์ซ่อมบำรุง")

    station_summary = filtered_df.groupby("Maintenance_Station").agg(
        Count=("Flight_ID", "count"),
        Avg_Downtime=("Downtime_Hours", "mean"),
        Total_Cost=("Maintenance_Cost_THB", "sum")
    ).reset_index()

    station_summary["lat"] = station_summary["Maintenance_Station"].map(lambda x: THAI_AIRPORTS[x][0])
    station_summary["lon"] = station_summary["Maintenance_Station"].map(lambda x: THAI_AIRPORTS[x][1])

    col1, col2 = st.columns([2, 1])

    with col1:
        fig_map = px.scatter_mapbox(
            station_summary,
            lat="lat",
            lon="lon",
            size="Count",
            color="Avg_Downtime",
            hover_name="Maintenance_Station",
            hover_data=["Total_Cost"],
            color_continuous_scale="Reds",
            zoom=4.5,
            center={"lat": 13.0, "lon": 101.0},
            mapbox_style="carto-positron",
            title="การกระจายตัวของศูนย์ซ่อมและเวลาจอดซ่อมเฉลี่ย"
        )
        st.plotly_chart(fig_map, use_container_width=True)

        top_station = station_summary.sort_values("Avg_Downtime", ascending=False).iloc[0]
        st.markdown(
            f'<div class="chart-note">ศูนย์ซ่อมที่มีเวลาจอดซ่อมเฉลี่ยสูงที่สุดคือ <b>{top_station["Maintenance_Station"]}</b> '
            f'โดยมีค่าเฉลี่ยประมาณ <b>{top_station["Avg_Downtime"]:.1f}</b> ชั่วโมง</div>',
            unsafe_allow_html=True
        )

    with col2:
        aircraft_cost = filtered_df.groupby("Aircraft_Type")["Maintenance_Cost_THB"].sum().reset_index()
        fig_pie = px.pie(
            aircraft_cost,
            values="Maintenance_Cost_THB",
            names="Aircraft_Type",
            hole=0.45,
            title="สัดส่วนค่าใช้จ่ายตามรุ่นอากาศยาน"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        avg_dt = filtered_df.groupby("Aircraft_Type")["Downtime_Hours"].mean().reset_index().sort_values("Downtime_Hours")
        fig_bar = px.bar(
            avg_dt,
            x="Downtime_Hours",
            y="Aircraft_Type",
            orientation="h",
            title="เวลาจอดซ่อมเฉลี่ยตามรุ่น"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        top_aircraft = aircraft_cost.sort_values("Maintenance_Cost_THB", ascending=False).iloc[0]
        st.markdown(
            f'<div class="chart-note">รุ่นอากาศยานที่มีค่าใช้จ่ายรวมสูงที่สุดคือ <b>{top_aircraft["Aircraft_Type"]}</b> '
            f'คิดเป็นมูลค่าประมาณ <b>{top_aircraft["Maintenance_Cost_THB"]:,.0f}</b> บาท</div>',
            unsafe_allow_html=True
        )

# ==========================================
# TAB 2
# ==========================================
with tab2:
    st.subheader("วิเคราะห์ความสัมพันธ์ของชิ้นส่วน")

    colx, coly = st.columns([1, 2])
    with colx:
        min_sup = st.slider("Minimum Support", 0.01, 0.20, 0.05, 0.01)
        min_conf = st.slider("Minimum Confidence", 0.10, 1.00, 0.50, 0.05)
        run_rules = st.button("ประมวลผลความสัมพันธ์", type="primary", use_container_width=True)

    with coly:
        if run_rules:
            rules_df = association_rules_from_df(filtered_df, min_sup=min_sup, min_conf=min_conf)

            if rules_df.empty:
                st.warning("ไม่พบกฎที่ผ่านเกณฑ์ ลองปรับค่า Support หรือ Confidence ให้ต่ำลง")
            else:
                top_rule = rules_df.iloc[0]
                st.markdown(
                    f'<div class="insight-box"><b>ข้อสังเกตจากข้อมูล:</b> เมื่อพบปัญหาที่ <b>{top_rule["Antecedent"]}</b> '
                    f'มีโอกาสประมาณ <b>{top_rule["Confidence"]*100:.1f}%</b> ที่จะพบการเปลี่ยนหรือการตรวจสอบ '
                    f'<b>{top_rule["Consequent"]}</b> ร่วมด้วย (Lift = <b>{top_rule["Lift"]:.2f}x</b>)</div>',
                    unsafe_allow_html=True
                )

                show_df = rules_df.copy()
                show_df["Support"] = show_df["Support"].map(lambda x: f"{x:.4f}")
                show_df["Confidence"] = show_df["Confidence"].map(lambda x: f"{x*100:.1f}%")
                show_df["Lift"] = show_df["Lift"].map(lambda x: f"{x:.2f}x")
                st.dataframe(show_df, use_container_width=True)

# ==========================================
# TAB 3
# ==========================================
with tab3:
    st.subheader("การประเมินเวลาจอดซ่อมด้วยโมเดล")

    model, r2, mae = train_model(df)

    c1, c2 = st.columns(2)
    with c1:
        st.metric("R² Score", f"{r2:.3f}")
    with c2:
        st.metric("Mean Absolute Error", f"{mae:.2f} ชั่วโมง")

    st.markdown(
        '<div class="chart-note">โมเดลที่ใช้คือ <b>Random Forest Regressor</b> '
        'สำหรับคาดการณ์เวลาจอดซ่อมจากข้อมูลรุ่นอากาศยาน ศูนย์ซ่อม ชั่วโมงบิน และต้นทุนอะไหล่</div>',
        unsafe_allow_html=True
    )

    colf1, colf2 = st.columns([1, 2])

    with colf1:
        st.markdown("#### แบบฟอร์มประเมิน")

        sim_aircraft = st.selectbox("รุ่นอากาศยาน", AIRCRAFT_TYPES)
        sim_station = st.selectbox("ศูนย์ซ่อมบำรุง", list(THAI_AIRPORTS.keys()))
        sim_hours = st.number_input("ชั่วโมงบินสะสม", min_value=1000, max_value=60000, value=25000, step=1000)
        sim_cost = st.number_input("ต้นทุนอะไหล่เบื้องต้น (บาท)", min_value=50000, max_value=5000000, value=150000, step=10000)

        if st.button("ประเมินเวลาจอดซ่อม", type="primary", use_container_width=True):
            input_df = pd.DataFrame([{
                "Aircraft_Type": sim_aircraft,
                "Maintenance_Station": sim_station,
                "Flight_Hours": sim_hours,
                "Maintenance_Cost_THB": sim_cost
            }])
            pred = model.predict(input_df)[0]

            same_aircraft = filtered_df[filtered_df["Aircraft_Type"] == sim_aircraft]
            avg_aircraft = same_aircraft["Downtime_Hours"].mean() if not same_aircraft.empty else None

            st.success(f"ระบบประเมินว่าเที่ยวบินนี้อาจต้องใช้เวลาจอดซ่อมประมาณ {pred:.0f} ชั่วโมง")

            if avg_aircraft is not None and avg_aircraft > 0:
                diff = ((pred - avg_aircraft) / avg_aircraft) * 100
                st.info(
                    f"เมื่อเทียบกับข้อมูลของรุ่น {sim_aircraft} ค่าที่ประเมิน "
                    f"{'สูงกว่า' if diff >= 0 else 'ต่ำกว่า'} ค่าเฉลี่ยประมาณ {abs(diff):.1f}%"
                )

    with colf2:
        sample_df = filtered_df.sample(min(2000, len(filtered_df)), random_state=42)
        fig_scatter = px.scatter(
            sample_df,
            x="Flight_Hours",
            y="Downtime_Hours",
            color="Aircraft_Type",
            title="ความสัมพันธ์ระหว่างชั่วโมงบินกับเวลาจอดซ่อม"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown(
            '<div class="chart-note">จากข้อมูลตัวอย่างที่แสดง แนวโน้มโดยรวมสะท้อนว่าชั่วโมงบินที่สูงขึ้นมักสัมพันธ์กับเวลาจอดซ่อมที่เพิ่มขึ้น</div>',
            unsafe_allow_html=True
        )

# ==========================================
# TAB 4
# ==========================================
with tab4:
    st.subheader("ข้อมูลดิบ")

    st.dataframe(filtered_df, use_container_width=True, height=450)

    csv_data = filtered_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "ดาวน์โหลดข้อมูลเป็น CSV",
        data=csv_data,
        file_name="aircraft_maintenance_data.csv",
        mime="text/csv"
    )