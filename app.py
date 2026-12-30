import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.data_loader import load_adult_data
from src.models import build_model_pipeline, build_random_forest, train_model
from src.preprocessing import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, encode_target,
                               get_feature_names, split_features_target)

st.set_page_config(page_title="Explainable Income Classifier")


@st.cache_resource(show_spinner="Training the model (first visit only)...")
def load_model():
    train, _ = load_adult_data()
    X, y = split_features_target(train)
    # min_samples_leaf=5 keeps the forest small enough for free hosting
    forest = build_random_forest().set_params(min_samples_leaf=5, n_jobs=1)
    pipe = train_model(build_model_pipeline(forest), X, encode_target(y))
    return pipe, shap.TreeExplainer(forest), X


pipe, explainer, X = load_model()

st.title("Explainable Income Classifier")
st.warning("Educational demo trained on 1994 US census data. "
           "Do not use it for any real decision about a person.")


def choose(label, column):
    options = sorted(v for v in X[column].dropna().unique() if v != "?")
    return st.selectbox(label, options, index=options.index(X[column].mode()[0]))


# each education level has one matching education-num
levels = X.groupby("education")["education-num"].first().sort_values()

row = {
    "age": st.slider("Age", 17, 90, 37),
    "workclass": choose("Work class", "workclass"),
    "education": st.selectbox("Education", list(levels.index), index=list(levels.index).index("HS-grad")),
    "marital-status": choose("Marital status", "marital-status"),
    "occupation": choose("Occupation", "occupation"),
    "relationship": choose("Relationship", "relationship"),
    "race": choose("Race", "race"),
    "sex": choose("Sex", "sex"),
    "hours-per-week": st.slider("Hours per week", 1, 99, 40),
    "capital-gain": st.number_input("Capital gain (USD)", 0, 99999, 0),
    "capital-loss": st.number_input("Capital loss (USD)", 0, 4356, 0),
    "native-country": choose("Native country", "native-country"),
}
row["education-num"] = int(levels[row["education"]])
row["fnlwgt"] = X["fnlwgt"].median()  # census sampling weight, not a personal trait

if st.button("Predict"):
    frame = pd.DataFrame([row])[list(X.columns)]
    prob = pipe.predict_proba(frame)[0, 1]
    st.success(f"Predicted income: {'above $50K' if prob > 0.5 else '$50K or below'}")
    st.metric("Model's estimated probability of above $50K", f"{prob:.0%}")

    prep = pipe.named_steps["preprocessor"]
    values = explainer.shap_values(prep.transform(frame))
    values = values[1][0] if isinstance(values, list) else values[0, :, 1]

    # add the one-hot columns back together into the original inputs
    total = {}
    for name, value in zip(get_feature_names(prep), values):
        key = next((c for c in CATEGORICAL_FEATURES if name.startswith(c + "_")), name)
        total[key] = total.get(key, 0) + value
    top = pd.Series(total).sort_values(key=abs).tail(8)

    st.subheader("Why this prediction? (SHAP)")
    fig, ax = plt.subplots()
    ax.barh(top.index, top.values, color=["#d62728" if v > 0 else "#1f77b4" for v in top])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Push on probability (red: higher, blue: lower)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("SHAP shows what influenced the model, not what causes income.")
