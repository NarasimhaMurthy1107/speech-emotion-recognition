#  Speech Emotion Recognition System

A Machine Learning-based Speech Emotion Recognition (SER) system that detects human emotions from speech using audio signal processing techniques and a Random Forest classifier. The application provides an interactive Streamlit dashboard for uploading speech samples, predicting emotions, visualizing confidence scores, and generating downloadable prediction reports.

---

##  Features

- Upload WAV audio files for emotion prediction
- Detects 8 different speech emotions
- Interactive confidence distribution chart
- Animated confidence gauge
- Audio statistics (duration, sample rate, samples)
- Confidence level indicator
- Prediction timestamp
- AI-generated prediction summary
- Downloadable prediction report
- Professional Streamlit dashboard

---

##  Supported Emotions

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

---

##  Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Audio Processing | Librosa |
| Data Handling | NumPy, Pandas |
| Visualization | Plotly |
| Web Framework | Streamlit |
| Model Storage | Joblib |

---

##  Project Structure

```text
speech-emotion-recognition/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── emotion_model.pkl
│
├── src/
│   ├── features.py
│   ├── prepare_data.py
│   ├── train_model.py
│   └── predict.py
│
├── data/
│   └── README.md
│
└── screenshots/
```

---

## 📊 Dataset

This project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset.

Download the Speech dataset from:

https://zenodo.org/record/1188976

After downloading, extract the dataset into the **data/** folder.

---

##  Installation

### Clone the repository

```bash
git clone https://github.com/[text](https://github.com/NarasimhaMurthy1107)/speech-emotion-recognition.git
```

```bash
cd speech-emotion-recognition
```

### Create Virtual Environment

Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

##  Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

##  Workflow

1. Upload a WAV audio file.
2. Audio features are extracted using Librosa.
3. Random Forest predicts the emotion.
4. Confidence scores are calculated.
5. Results are displayed through interactive visualizations.
6. A prediction report can be downloaded.

---

##  Audio Features Used

- MFCC (Mel Frequency Cepstral Coefficients)
- Chroma Features
- Mel Spectrogram

These features capture important speech characteristics such as pitch, frequency, spectral content, and energy.

---


---

##  Prediction Report

The application can generate a downloadable report containing:

- Prediction Time
- Audio File Name
- Audio Statistics
- Predicted Emotion
- Confidence Score
- Top Predicted Emotion
- Model Information

---

##  Future Improvements

- Live microphone recording
- Deep Learning (CNN/LSTM)
- Real-time emotion detection
- Multi-language speech support
- REST API integration
- Cloud deployment
- Prediction history dashboard

---

##  Author

**Thummalachervu Venkata Sai Narasimha Murthy**

GitHub: https://github.com/NarasimhaMurthy1107

LinkedIn: *(Add your LinkedIn profile link here)*

---

##  License

This project is developed for educational and internship purposes.