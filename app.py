from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Predictor", page_icon="🚢")

BASE_DIR = Path(__file__).parent


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "titanic_model.pkl")
    model_features = joblib.load(BASE_DIR / "model_features.pkl")
    return model, model_features


model, model_features = load_artifacts()

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["male", "female"])
    age = st.slider("Age", 0.0, 80.0, 28.0)
    embarked = st.selectbox(
        "Embarkation Port", ["Southampton", "Cherbourg", "Queenstown"]
    )

with col2:
    fare = st.number_input("Fare Paid ($)", value=15.0, min_value=0.0)
    sibsp = st.number_input("Siblings / Spouses aboard", value=0, min_value=0)
    parch = st.number_input("Parents / Children aboard", value=0, min_value=0)

if st.button("Predict Survival", type="primary"):
    is_alone = int(sibsp == 0 and parch == 0)
    is_male = int(sex == "male")
    is_adult_male = int(is_male and age >= 16)

    input_data = {
        "pclass": pclass,
        "sex": is_male,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "adult_male": is_adult_male,
        "alone": is_alone,
        "embark_town_Queenstown": int(embarked == "Queenstown"),
        "embark_town_Southampton": int(embarked == "Southampton"),
        "who_man": int(sex == "male" and age >= 16),
        "who_woman": int(sex == "female" and age >= 16),
    }

    input_df = pd.DataFrame([input_data]).reindex(
        columns=model_features, fill_value=0
    )

    prediction = model.predict(input_df)[0]
    prob_survived = model.predict_proba(input_df)[0][1]

    st.divider()
    if prediction == 1:
        st.success(
            f"**Survived!** Survival Chance: **{prob_survived * 100:.1f}%**"
        )
    else:
        st.error(
            f"**Did not survive.** Survival Chance: **{prob_survived * 100:.1f}%**"
        )
