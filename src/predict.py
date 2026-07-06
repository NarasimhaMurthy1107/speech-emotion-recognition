import joblib
import numpy as np
from features import extract_features

model = joblib.load("models/emotion_model.pkl")

file_path = input("Enter audio path: ")

features = extract_features(file_path)

prediction = model.predict([features])[0]

probabilities = model.predict_proba([features])[0]

print("\nPredicted Emotion:", prediction)

print("\nConfidence Scores:")
for emotion, prob in zip(model.classes_, probabilities):
    print(f"{emotion:10} : {prob*100:.2f}%")