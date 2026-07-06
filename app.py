import streamlit as st
import joblib
import tempfile
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import librosa
from datetime import datetime
from src.features import extract_features

st.set_page_config(
    page_title="Speech Emotion Recognition",
    
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.stApp{
    background:#0E1117;
    color:white;
}

[data-testid="stSidebar"]{
    background:#111827;
}

[data-testid="stSidebar"] *{
    color:white;
}

div[data-testid="stMetric"]{
    background:#1F2937;
    border:1px solid #374151;
    border-radius:12px;
    padding:15px;
}

[data-testid="stFileUploader"]{
    background:#1F2937;
    border:1px solid #374151;
    border-radius:10px;
    padding:15px;
}

.block-container{
    max-width:1200px;
    padding-top:2rem;
}

</style>
""", unsafe_allow_html=True)

st.sidebar.title("Speech Emotion Recognition")

st.sidebar.markdown("---")

st.sidebar.subheader("Model")
st.sidebar.write("Random Forest")

st.sidebar.subheader("Dataset")
st.sidebar.write("RAVDESS")

st.sidebar.subheader("Features")

st.sidebar.write("• MFCC")
st.sidebar.write("• Chroma")
st.sidebar.write("• Mel Spectrogram")

st.sidebar.markdown("---")
st.sidebar.caption("Version 1.0")

st.markdown("""
<h1 style='text-align:center;color:white;font-size:42px;'>
Speech Emotion Recognition System
</h1>
""", unsafe_allow_html=True)

st.markdown("""
<p style='text-align:center;color:#9CA3AF;font-size:18px;'>
Emotion Classification using Machine Learning and Audio Signal Processing
</p>
""", unsafe_allow_html=True)

st.divider()

model = joblib.load("models/emotion_model.pkl")

uploaded_file = st.file_uploader(
    "Upload WAV Audio",
    type=["wav"]
)

if uploaded_file is not None:

    st.audio(uploaded_file, format="audio/wav")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("File Name", uploaded_file.name)

    with col2:
        st.metric(
            "File Size",
            f"{uploaded_file.size/1024:.2f} KB"
        )

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as tmp:

        tmp.write(uploaded_file.read())

        temp_path = tmp.name

    audio, sr = librosa.load(
        temp_path,
        sr=None
    )

    duration = librosa.get_duration(
        y=audio,
        sr=sr
    )

    st.subheader("Audio Information")

    a1, a2, a3 = st.columns(3)

    with a1:
        st.metric(
            "Duration",
            f"{duration:.2f} sec"
        )

    with a2:
        st.metric(
            "Sample Rate",
            f"{sr} Hz"
        )

    with a3:
        st.metric(
            "Samples",
            f"{len(audio):,}"
        )

    st.divider()

    features = extract_features(temp_path)

    prediction = model.predict([features])[0]

    probabilities = model.predict_proba([features])[0]

    confidence = np.max(probabilities) * 100

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Predicted Emotion",
            prediction
        )

    with c2:
        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    if confidence >= 85:
        st.success("Prediction Confidence : High")

    elif confidence >= 60:
        st.info("Prediction Confidence : Moderate")

    else:
        st.warning(
            "Prediction Confidence : Low"
        )

    st.caption(
        f"Prediction Time : {datetime.now().strftime('%d %b %Y | %I:%M:%S %p')}"
    )

    st.divider()

    st.subheader("Prediction Confidence Gauge")

    gauge = go.Figure(go.Indicator(

        mode="gauge+number",

        value=confidence,

        title={
            "text":"Confidence (%)"
        },

        gauge={

            "axis":{
                "range":[0,100]
            },

            "bar":{
                "color":"#3B82F6"
            },

            "steps":[

                {
                    "range":[0,50],
                    "color":"#3b1f1f"
                },

                {
                    "range":[50,80],
                    "color":"#665c00"
                },

                {
                    "range":[80,100],
                    "color":"#1f4d2e"
                }

            ]

        }

    ))

    gauge.update_layout(

        height=350,

        paper_bgcolor="#0E1117",

        font={
            "color":"white"
        }

    )

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    st.divider()
    st.subheader("Emotion Confidence Distribution")

    df = pd.DataFrame({
        "Emotion": model.classes_,
        "Confidence": probabilities * 100
    })

    df = df.sort_values("Confidence", ascending=True)

    fig = px.bar(
        df,
        x="Confidence",
        y="Emotion",
        orientation="h",
        text="Confidence",
        color="Confidence",
        color_continuous_scale="Blues"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        plot_bgcolor="#0E1117",
        paper_bgcolor="#0E1117",
        font=dict(color="white", size=15),
        coloraxis_showscale=False,
        xaxis_title="Confidence (%)",
        yaxis_title="Emotion",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.divider()

    top3 = (
        df.sort_values("Confidence", ascending=False)
          .head(3)
          .reset_index(drop=True)
    )

    st.subheader("Prediction Summary")

    st.markdown(f"""
### Analysis Report

The uploaded speech sample has been successfully analyzed using a trained **Random Forest Classifier**.

The model extracted important acoustic features including:

- MFCC (Mel Frequency Cepstral Coefficients)
- Chroma Features
- Mel Spectrogram

These features capture speech characteristics such as frequency, pitch, energy and spectral information.

---

### Prediction Result

**Predicted Emotion:** **{prediction}**

**Confidence Score:** **{confidence:.2f}%**

The model predicts that the speaker is most likely expressing **{prediction}** emotion.

---

### Top 3 Predicted Emotions

🥇 **{top3.loc[0,'Emotion']}** — **{top3.loc[0,'Confidence']:.2f}%**

🥈 **{top3.loc[1,'Emotion']}** — **{top3.loc[1,'Confidence']:.2f}%**

🥉 **{top3.loc[2,'Emotion']}** — **{top3.loc[2,'Confidence']:.2f}%**

---

### Interpretation

The confidence chart above shows how likely each emotion is according to the trained model.

A higher confidence score indicates stronger similarity between the uploaded speech sample and the learned speech patterns for that emotion.

If the highest confidence is relatively low (below 60%), the speech may contain mixed emotions or ambiguous vocal characteristics.
""")

    st.divider()

    report = f"""
Speech Emotion Recognition Report
================================

Prediction Time:
{datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

File Name:
{uploaded_file.name}

Duration:
{duration:.2f} seconds

Sample Rate:
{sr} Hz

Predicted Emotion:
{prediction}

Confidence:
{confidence:.2f}%

Top Predictions

1. {top3.loc[0,'Emotion']} ({top3.loc[0,'Confidence']:.2f}%)

2. {top3.loc[1,'Emotion']} ({top3.loc[1,'Confidence']:.2f}%)

3. {top3.loc[2,'Emotion']} ({top3.loc[2,'Confidence']:.2f}%)

Model:
Random Forest

Dataset:
RAVDESS

Features:
MFCC
Chroma
Mel Spectrogram
"""

    st.download_button(
        "📄 Download Prediction Report",
        report,
        file_name="speech_emotion_report.txt",
        mime="text/plain"
    )

    st.divider()

    st.subheader("Model Information")

    about = pd.DataFrame({

        "Property":[
            "Model",
            "Dataset",
            "Programming Language",
            "Feature Extraction",
            "Supported Emotions"
        ],

        "Value":[
            "Random Forest",
            "RAVDESS",
            "Python",
            "MFCC, Chroma, Mel Spectrogram",
            "Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprise"
        ]

    })

    st.dataframe(
        about,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

 

    st.divider()

    st.markdown(
        """
        <center>
        <h4>Speech Emotion Recognition System</h4>

        Developed using <b>Python</b>, <b>Streamlit</b>,
        <b>Scikit-learn</b>, <b>Librosa</b> and <b>Plotly</b>

        Dataset : <b>RAVDESS Emotional Speech Dataset</b>

        © 2026
        </center>
        """,
        unsafe_allow_html=True
    )