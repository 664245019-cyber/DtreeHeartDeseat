import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
import time

# ============================================================
# 🎨 Custom CSS
# ============================================================
st.set_page_config(page_title="Heart Disease Predictor", page_icon="🫀", layout="wide")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #f5f7fa 0%, #e8edf3 100%); }
    .main-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-size: 3rem !important; font-weight: 800 !important;
        text-align: center; margin-bottom: 0.2rem;
    }
    .sub-title { text-align: center; color: #6b7280; font-size: 1.1rem; margin-bottom: 2rem; }
    .result-card { padding: 2rem; border-radius: 20px; text-align: center; margin: 1rem 0; box-shadow: 0 10px 30px rgba(0,0,0,0.1); }
    .result-safe { background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); border: 2px solid #10b981; }
    .result-risk { background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); border: 2px solid #ef4444; }
    .result-icon { font-size: 4rem; margin-bottom: 0.5rem; }
    .result-text { font-size: 1.8rem; font-weight: 700; margin: 0.5rem 0; }
    .result-desc { color: #4b5563; font-size: 1rem; }
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #667eea 0%, #764ba2 100%); }
    section[data-testid="stSidebar"] .stMarkdown { color: white !important; }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important; border: none !important;
        padding: 0.6rem 2rem !important; font-size: 1.1rem !important;
        font-weight: 600 !important; border-radius: 12px !important; width: 100%;
    }
    .info-box { background: white; padding: 1.5rem; border-radius: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 🧠 เทรนโมเดลอัตโนมัติ (ไม่ต้องใช้ไฟล์ .pkl!)
# ============================================================
@st.cache_resource
def train_model():
    """เทรนโมเดลจากข้อมูลโดยตรง — ไม่ต้องพึ่งไฟล์ .pkl"""
    # ข้อมูลตัวอย่างจาก Heart4.csv (ใส่ subset ที่ครอบคลุมทุก class)
    # คุณสามารถเปลี่ยนเป็นโหลดจากไฟล์ CSV ที่อัปโหลดใน repo ได้
    data_url = "https://raw.githubusercontent.com/664245019-cyber/DtreeHeartDeseat/main/Heart4.csv"
    
    try:
        df = pd.read_csv(data_url)
    except:
        # ถ้าโหลดจาก URL ไม่ได้ ให้สร้างข้อมูลตัวอย่าง
        st.error("❌ ไม่สามารถโหลดข้อมูลได้ กรุณาอัปโหลดไฟล์ Heart4.csv ขึ้น GitHub")
        st.stop()
    
    X = df.drop('HeartDisease', axis=1)
    y = df['HeartDisease']
    
    numeric_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    categorical_features = ['Sex', 'ChestPainType', 'FastingBS', 'RestingECG',
                            'ExerciseAngina', 'ST_Slope']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(
            criterion='gini', max_depth=6,
            min_samples_split=10, min_samples_leaf=5, random_state=42
        ))
    ])
    
    model.fit(X, y)
    return model

# แสดง spinner ขณะเทรน
with st.spinner("🧠 กำลังเตรียมโมเดล..."):
    model = train_model()

# ============================================================
# 🎨 ส่วนหัว
# ============================================================
st.markdown('<p class="main-title">🫀 Heart Disease Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">ระบบทำนายความเสี่ยงโรคหัวใจด้วย Machine Learning</p>', unsafe_allow_html=True)

# ============================================================
# 📝 Sidebar
# ============================================================
with st.sidebar:
    st.markdown("## 📋 ข้อมูลผู้ป่วย")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("🎂 อายุ (ปี)", 20, 100, 50)
        sex = st.selectbox("⚥ เพศ", ["ชาย", "หญิง"])
        fasting_bs = st.selectbox("🩸 น้ำตาลตอนท้องว่าง > 120?", ["ไม่ใช่", "ใช่"])
        exercise_angina = st.selectbox("💪 เจ็บหน้าอกเมื่อออกกำลังกาย?", ["ไม่ใช่", "ใช่"])
    with col2:
        resting_bp = st.number_input("💓 ความดันขณะพัก", 80, 200, 120)
        cholesterol = st.number_input("🧪 โคเลสเตอรอล", 0, 600, 200)
        max_hr = st.number_input("❤️ HR สูงสุด", 60, 220, 150)
        oldpeak = st.number_input("📈 Oldpeak", 0.0, 6.0, 1.0, step=0.1)
    
    chest_pain = st.selectbox("🫁 อาการเจ็บหน้าอก",
        ["แบบที่ 1 (Typical Angina)", "แบบที่ 2 (Atypical Angina)",
         "แบบที่ 3 (Non-anginal Pain)", "แบบที่ 4 (Asymptomatic)"])
    resting_ecg = st.selectbox("📊 ผล ECG",
        ["ปกติ (0)", "ST-T abnormality (1)", "LV Hypertrophy (2)"])
    st_slope = st.selectbox("📉 ST Slope",
        ["Up sloping (1)", "Flat (2)", "Down sloping (3)"])
    
    st.markdown("---")
    predict_btn = st.button("🔮 ทำนายผล", use_container_width=True)

# ============================================================
# 🔄 Mapping
# ============================================================
sex_map = {"ชาย": 1, "หญิง": 0}
chest_pain_map = {"แบบที่ 1 (Typical Angina)": 1, "แบบที่ 2 (Atypical Angina)": 2,
                  "แบบที่ 3 (Non-anginal Pain)": 3, "แบบที่ 4 (Asymptomatic)": 4}
fasting_bs_map = {"ไม่ใช่": 0, "ใช่": 1}
resting_ecg_map = {"ปกติ (0)": 0, "ST-T abnormality (1)": 1, "LV Hypertrophy (2)": 2}
exercise_angina_map = {"ไม่ใช่": 0, "ใช่": 1}
st_slope_map = {"Up sloping (1)": 1, "Flat (2)": 2, "Down sloping (3)": 3}

# ============================================================
# 🎯 ผลลัพธ์
# ============================================================
col_left, col_right = st.columns([2, 1])

with col_left:
    if predict_btn:
        input_data = pd.DataFrame([{
            'Age': age, 'Sex': sex_map[sex],
            'ChestPainType': chest_pain_map[chest_pain],
            'RestingBP': resting_bp, 'Cholesterol': cholesterol,
            'FastingBS': fasting_bs_map[fasting_bs],
            'RestingECG': resting_ecg_map[resting_ecg],
            'MaxHR': max_hr, 'ExerciseAngina': exercise_angina_map[exercise_angina],
            'Oldpeak': oldpeak, 'ST_Slope': st_slope_map[st_slope]
        }])
        
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]
        
        if prediction == 0:
            st.markdown(f"""
            <div class="result-card result-safe">
                <div class="result-icon">✅</div>
                <div class="result-text" style="color:#065f46;">ไม่มีความเสี่ยง</div>
                <div class="result-desc">ผลทำนาย: <b>ไม่พบโรคหัวใจ</b></div>
                <div class="result-desc">ความมั่นใจ: <b>{proba[0]*100:.1f}%</b></div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-risk">
                <div class="result-icon">⚠️</div>
                <div class="result-text" style="color:#991b1b;">มีความเสี่ยง</div>
                <div class="result-desc">ผลทำนาย: <b>พบความเสี่ยงโรคหัวใจ</b></div>
                <div class="result-desc">ความมั่นใจ: <b>{proba[1]*100:.1f}%</b></div>
            </div>""", unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-box">
            <b>⚕️ คำแนะนำ:</b> ผลลัพธ์นี้เป็นเพียงการประเมินเบื้องต้น ไม่ใช่การวินิจฉัยทางการแพทย์
        </div>""", unsafe_allow_html=True)
    else:
        st.info("👈 กรุณากรอกข้อมูลทางฝั่งซ้าย แล้วกดปุ่ม <b>ทำนายผล</b>", unsafe_allow_html=True)

with col_right:
    st.markdown("### 📊 สรุปข้อมูล")
    summary_df = pd.DataFrame({
        'รายการ': ['อายุ', 'เพศ', 'ความดัน', 'โคเลสเตอรอล', 'HR สูงสุด', 'Oldpeak'],
        'ค่า': [f"{age} ปี", sex, f"{resting_bp} mmHg",
                f"{cholesterol} mg/dl", f"{max_hr} bpm", f"{oldpeak}"]
    })
    st.dataframe(summary_df, hide_index=True, use_container_width=True)