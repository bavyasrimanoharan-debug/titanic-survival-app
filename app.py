import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]   # same order as in train.py

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    try:
        return joblib.load("model.joblib")
    except FileNotFoundError:
        raise
    except Exception:
        # The saved file came from a different scikit-learn version: retrain quickly.
        from train import train_model
        model, _ = train_model()
        return model


st.title("🚢 Would this passenger have survived?")
st.write("An educational decision tree model trained on the Titanic passenger list.")

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age (years)", 1, 80, 30)
fare = st.slider("Fare paid (pounds)", 0, 500, 30)

if st.button("Predict"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Run train.py first to create model.joblib.")
        st.stop()
    except Exception:
        st.error("The model could not be loaded. Please try again later.")
        st.stop()

    try:
        row = pd.DataFrame([[pclass, 1 if sex == "female" else 0, age, fare]], columns=FEATURES)
        chance = model.predict_proba(row)[0][1]
    except Exception:
        st.error("Something is wrong with these inputs. Please change them and try again.")
        st.stop()

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(float(chance))
    if chance >= 0.5:
        st.success("The model predicts: likely to survive")
    else:
        st.warning("The model predicts: unlikely to survive")

st.caption(
    "Model: decision tree (max depth 4) trained on 714 Titanic passengers, "
    "about 80% accurate on unseen data. A learning exercise describing a historical "
    "dataset. It is not advice. No personal data is collected."
)
