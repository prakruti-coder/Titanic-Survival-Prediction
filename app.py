
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

# Load dataset and train model
@st.cache_resource
def load_model():
    df = pd.read_csv("train.csv")

    features = [
        "Pclass", "Sex", "Age", "SibSp",
        "Parch", "Fare", "Embarked"
    ]

    X = df[features]
    y = df["Survived"]

    numeric_features = [
        "Pclass", "Age", "SibSp", "Parch", "Fare"
    ]
    categorical_features = ["Sex", "Embarked"]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numeric_features),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])

    # Evaluate on a separate validation set
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    validation_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ])

    validation_model.fit(X_train, y_train)
    val_predictions = validation_model.predict(X_val)
    accuracy = accuracy_score(y_val, val_predictions)

    # Train final prediction model on all training data
    final_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ])

    final_model.fit(X, y)

    return final_model, accuracy, df


model, accuracy, df = load_model()

# Application heading
st.title("🚢 Titanic Survival Prediction")
st.write(
    "Predict whether a passenger might have survived "
    "the Titanic disaster using Machine Learning."
)

st.info(
    "This is an educational prediction model, "
    "not a guarantee of actual survival."
)

# Model performance
col1, col2, col3 = st.columns(3)

col1.metric("Training Passengers", len(df))
col2.metric("Random Forest Accuracy", f"{accuracy * 100:.2f}%")
col3.metric("Features Used", 7)

st.divider()

st.header("Enter Passenger Details")

with st.form("passenger_form"):

    col1, col2 = st.columns(2)

    with col1:
        passenger_class = st.selectbox(
            "Passenger Class",
            [1, 2, 3],
            index=2
        )

        sex = st.selectbox(
            "Gender",
            ["male", "female"]
        )

        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
            step=1.0
        )

        fare = st.number_input(
            "Ticket Fare",
            min_value=0.0,
            max_value=1000.0,
            value=10.0,
            step=1.0
        )

    with col2:
        siblings_spouses = st.number_input(
            "Siblings / Spouses Aboard",
            min_value=0,
            max_value=10,
            value=0,
            step=1
        )

        parents_children = st.number_input(
            "Parents / Children Aboard",
            min_value=0,
            max_value=10,
            value=0,
            step=1
        )

        embarked = st.selectbox(
            "Port of Embarkation",
            ["S", "C", "Q"],
            format_func=lambda x: {
                "S": "Southampton",
                "C": "Cherbourg",
                "Q": "Queenstown"
            }[x]
        )

    submitted = st.form_submit_button(
        "Predict Survival",
        type="primary",
        use_container_width=True
    )

if submitted:

    passenger = pd.DataFrame([{
        "Pclass": passenger_class,
        "Sex": sex,
        "Age": age,
        "SibSp": siblings_spouses,
        "Parch": parents_children,
        "Fare": fare,
        "Embarked": embarked
    }])

    prediction = model.predict(passenger)[0]
    probability = model.predict_proba(passenger)[0][prediction]

    st.divider()
    st.header("Prediction Result")

    if prediction == 1:
        st.success("Prediction: Survived")
    else:
        st.error("Prediction: Not Survived")

    st.write(
        f"Model confidence for this predicted class: "
        f"{probability * 100:.2f}%"
    )

    st.caption(
        "This probability is the model's estimate, "
        "not a guarantee that the prediction is correct."
    )

# Historical dataset insights
st.divider()
st.header("Dataset Insights")

survival_counts = df["Survived"].value_counts().reindex(
    [0, 1], fill_value=0
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Survival Count")
    st.bar_chart(survival_counts.rename(
        index={0: "Not Survived", 1: "Survived"}
    ))

with col2:
    st.subheader("Survival by Gender")
    gender_data = pd.crosstab(df["Sex"], df["Survived"])
    gender_data = gender_data.rename(
        columns={0: "Not Survived", 1: "Survived"}
    )
    st.bar_chart(gender_data)

st.caption(
    "Mini Project: Titanic Survival Prediction Using Machine Learning"
)

