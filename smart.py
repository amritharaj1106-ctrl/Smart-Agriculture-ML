import streamlit as st
import pandas as pd
import joblib
import base64
from pathlib import Path
from PIL import Image

# 1. PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(page_title="Smart Agriculture",page_icon="🌱",layout="wide")

# 2. PROJECT FILES
# --------------------------------------------------
model_file = "decision_tree_1.sav"
scaler_file = "scaler_tree_1.sav"
feature_file = "feature_columns_1.csv"
dataset_file = "cropdata_updated.csv"

farm_file = "farm_img_.jpg"
water_file = "watering_img.jpg"
seedling_file = "growing_stage_img.jpg"

# 3. CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #10271f, #183a2d);
    color: #edf5ee;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #b8e6c2 !important;
}

p, label, .stMarkdown {
    color: #e0eee3;
}

div[data-testid="stMetric"] {
    background: #1e4936;
    border: 1px solid #38664b;
    padding: 17px;
    border-radius: 13px;
}

div[data-testid="stMetricLabel"] {
    color: #c4dfca;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
}

div[data-testid="stForm"] {
    background: #183a2d;
    border: 1px solid #41694f;
    padding: 22px;
    border-radius: 16px;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #328653;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: bold;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #45a76b;
    color: white;
}

div[data-baseweb="select"] > div {
    background-color: #244735;
}

input {
    background-color: #244735 !important;
}

hr {
    border-color: #456c51;
}

.banner img {
    width: 100%;
    height: 165px;
    object-fit: cover;
    object-position: center 55%;
    border-radius: 16px;
}

.result-card {
    background: #1e4936;
    border: 1px solid #4d805c;
    border-radius: 14px;
    padding: 22px;
    margin-top: 12px;
}

.footer {
    text-align: center;
    color: #a9cbb1;
    padding: 12px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# 4. LOAD MODEL AND FILES
# --------------------------------------------------
@st.cache_resource
def load_files():
    model = joblib.load(model_file)
    scaler = joblib.load(scaler_file)
    feature_df = pd.read_csv(feature_file)
    if feature_df.shape[1] == 1:
        features = (feature_df.iloc[:, 0].dropna().astype(str).tolist())
    else:
        features = feature_df.columns.tolist()
    return model, scaler, features
@st.cache_data
def load_dataset():
    return pd.read_csv(dataset_file)
required_files = [model_file,scaler_file,feature_file,dataset_file]
missing_files = [
    file for file in required_files
    if not Path(file).exists()]
if missing_files:
    st.error("Some project files are missing.")
    for file in missing_files:
        st.write("•", file)
    st.stop()
try:
    model, scaler, feature_columns = load_files()
    df = load_dataset()

except Exception as e:

    st.error("Unable to load project files.")
    st.error(str(e))
    st.stop()

# 5. DATASET VALIDATION
# --------------------------------------------------

required_columns = ["crop ID","soil_type","Seedling Stage","MOI","temp","humidity","result"]
if not all(col in df.columns for col in required_columns):
    st.error("Dataset columns do not match.")
    st.stop()

# 6. RESULT LABELS
# --------------------------------------------------
result_labels = {0: "No Irrigation Required",1: "Irrigation Required",2: "Excess Water Condition"}

# 7. MAIN HEADING
# --------------------------------------------------
st.markdown(
    """
    <h1 style="text-align:center; letter-spacing:2px;">
        🌱 SMART AGRICULTURE
    </h1>
    <h3 style="text-align:center; font-weight:normal;">
        Smart Irrigation Prediction Using Machine Learning
    </h3>
    """,
    unsafe_allow_html=True)

# 8. FARM BANNER IMAGE
# --------------------------------------------------
if Path(farm_file).exists():
    with open(farm_file, "rb") as f:
        farm_base64 = base64.b64encode(
            f.read()
        ).decode()

    st.markdown(
        f"""
        <div class="banner">
            <img src="data:image/jpeg;base64,{farm_base64}">
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("")

# 9. DATASET HIGHLIGHTS
# --------------------------------------------------
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Records",f"{len(df):,}")
with col2:
    st.metric("Crop Types",df["crop ID"].nunique())
with col3:
    st.metric("Soil Types",df["soil_type"].nunique())
st.markdown("---")

# 10. PREDICTION SECTION
# --------------------------------------------------
st.markdown("## 💧 Irrigation Prediction")
st.write("Enter the crop and environmental details ""to generate an irrigation prediction.")
col1, col2 = st.columns([1.7, 1])
with col1:
    with st.form("prediction_form"):
        st.markdown("### 🌾 Crop Information")
        crop = st.selectbox("Select Crop",sorted(df["crop ID"].dropna().unique()))
        soil = st.selectbox("Select Soil Type",sorted(df["soil_type"].dropna().unique()))
        stage = st.selectbox("Select Seedling Stage",sorted(df["Seedling Stage"].dropna().unique()))
        st.markdown("### 🌤️ Environmental Conditions")
        c1, c2, c3 = st.columns(3)
        with c1:
            moi = st.number_input("MOI",value=0.0,step=0.1)
        with c2:temp = st.number_input("Temperature (°C)",value=0.0,step=0.1)
        with c3:
            humidity = st.number_input("Humidity (%)",value=0.0,step=0.1)
        submitted = st.form_submit_button("🌱 Predict Irrigation",use_container_width=True)
with col2:
    st.markdown("### 🌿 Smart Farming")
    if Path(water_file).exists():
        st.image(Image.open(water_file),use_container_width=True)
    st.info(
        "Provide the crop and environmental details "
        "to get the predicted irrigation condition.")

# 11. PREDICTION RESULT
# --------------------------------------------------
if submitted:
    try:

        input_data = pd.DataFrame({"crop ID": [crop],"soil_type": [soil],"Seedling Stage": [stage],
                                   "MOI": [moi],"temp": [temp],"humidity": [humidity]})
        # One-hot encoding
        input_encoded = pd.get_dummies(input_data)
        # Match training feature columns
        input_encoded = input_encoded.reindex(columns=feature_columns,fill_value=0)
        # Scale numerical features
        numeric_columns = ["MOI","temp","humidity"]
        input_encoded[numeric_columns] = scaler.transform(input_encoded[numeric_columns])
        # Generate prediction
        prediction = model.predict(input_encoded)
        result = int(prediction[0])
        st.markdown("---")
        st.markdown("## 📊 Prediction Result")
        if result == 0:
            st.success("🌿 No Irrigation Required")
            st.write("The model predicts that irrigation "
                "is not required under the given conditions.")
        elif result == 1:
            st.success("💧 Irrigation Required")
            st.write(
                "The model predicts that irrigation "
                "is required under the given conditions.")
        elif result == 2:
            st.warning("⚠️ Excess Water Condition")
            st.write(
                "The model predicts an excess water condition. "
                "Check the soil and watering conditions.")
        else:
            st.info("Unknown prediction class.")
        st.caption(
            "Prediction generated using the trained "
            "Decision Tree model.")
    except Exception as e:
        st.error("Prediction could not be completed.")
        st.error(str(e))

# 12. CROP CARE SECTION
# --------------------------------------------------
st.markdown("---")
st.markdown("## 🌱 Crop Growth & Care")
col1, col2 = st.columns([1, 2])
with col1:
    if Path(seedling_file).exists():
        st.image(Image.open(seedling_file),use_container_width=True)
with col2:
    st.markdown("### 💧 Better Water Management")
    st.write(
        """
        - Monitor soil moisture regularly.
        - Avoid unnecessary irrigation.
        - Observe crop growth stages.
        - Maintain suitable soil drainage.
        """
    )

# 13. FOOTER
# --------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div class="footer">
        🌱 SMART AGRICULTURE
        <br>
        Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)