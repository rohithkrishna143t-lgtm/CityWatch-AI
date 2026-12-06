import cv2
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

LABELS = ["No Motion", "Low Motion", "High Motion"]


# GENERATE SYNTHETIC FRAMES

def make_frames(speed, size, rng):

    start = int(rng.integers(5, 20))
    y = int(rng.integers(5, 30))

    frames = []

    for i in range(8):

        frame = np.zeros(
            (64, 112), dtype=np.uint8
        )

        x = start + i * speed

        cv2.rectangle(
            frame,
            (x, y),
            (x + size, y + size),
            200,
            -1
        )

        noise = rng.normal(0, 3, frame.shape)

        frame = np.clip(
            frame.astype(float) + noise,
            0, 255
        ).astype(np.uint8)

        frames.append(frame)

    return frames


# FEATURE EXTRACTION

def extract_features(frames):

    changes = []

    for before, after in zip(frames, frames[1:]):

        difference = cv2.absdiff(before, after)

        changes.append(
            100 * np.mean(difference > 25)
        )

    return [
        np.mean(changes),
        np.std(changes),
        np.max(changes),
        np.mean(frames[0])
    ]


# CREATE DATASET

def make_dataset(n, seed):

    rng = np.random.default_rng(seed)

    X = []
    y = []

    speed_groups = [
        [0],
        [1, 2, 3],
        [4, 5, 6, 7, 8]
    ]

    for label, speeds in zip(LABELS, speed_groups):

        for _ in range(n):

            speed = int(rng.choice(speeds))

            size = int(rng.integers(12, 25))

            frames = make_frames(speed, size, rng)

            X.append(extract_features(frames))

            y.append(label)

    return X, y


# TRAIN AND EVALUATE MODEL

@st.cache_resource
def train_model():

    X_train, y_train = make_dataset(100, 42)

    X_test, y_test = make_dataset(40, 123)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=LABELS
    )

    return model, accuracy, matrix


# MACHINE LEARNING INTERFACE

def render_ml_page():

    st.header("Machine Learning - Motion Classification")

    st.info(
        "Experimental model trained on synthetic data only."
    )

    model, accuracy, matrix = train_model()

    a, b, c = st.columns(3)

    a.metric(
        "Test Accuracy",
        f"{accuracy * 100:.2f}%",
        border=True
    )

    b.metric(
        "Training Samples",
        300,
        border=True
    )

    c.metric(
        "Testing Samples",
        120,
        border=True
    )

    st.subheader("Model Information")

    st.write("Algorithm: Random Forest Classifier")
    st.write("Decision Trees: 100")
    st.write("Output Classes: 3")

    st.subheader("Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )

    st.caption("Rows: Actual | Columns: Predicted")

    st.dataframe(matrix_df)

    st.divider()

    st.subheader("Test Motion Classification")

    speed = st.slider(
        "Synthetic Motion Speed",
        0, 8, 6
    )

    size = st.slider(
        "Synthetic Object Size",
        12, 24, 18
    )

    if st.button("Predict Motion Class"):

        rng = np.random.default_rng(2026)

        frames = make_frames(speed, size, rng)

        features = extract_features(frames)

        prediction = model.predict([features])[0]

        probabilities = model.predict_proba(
            [features]
        )[0]

        st.success(
            f"Predicted Motion Class: {prediction}"
        )

        st.metric(
            "Model Prediction Score",
            f"{max(probabilities) * 100:.2f}%"
        )

        probability_df = pd.DataFrame({
            "Motion Class": model.classes_,
            "Probability (%)": probabilities * 100
        })

        st.bar_chart(
            probability_df.set_index("Motion Class")
        )

    st.warning(
        "Synthetic test accuracy does not establish "
        "real-world CCTV performance."
    )


if __name__ == "__main__":

    st.set_page_config(
        page_title="CityWatch Machine Learning",
        layout="wide"
    )

    st.title("🏙️ CityWatch AI")

    render_ml_page()