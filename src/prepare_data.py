import os
import numpy as np
import pandas as pd
from features import extract_features

emotion_map = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

X = []
y = []

data_path = "data"

for actor in os.listdir(data_path):
    actor_path = os.path.join(data_path, actor)

    for file in os.listdir(actor_path):
        if file.endswith(".wav"):
            file_path = os.path.join(actor_path, file)

            emotion_code = file.split("-")[2]
            emotion = emotion_map[emotion_code]

            features = extract_features(file_path)

            X.append(features)
            y.append(emotion)

X = np.array(X)
y = np.array(y)

print("Features shape:", X.shape)
print("Labels shape:", y.shape)
 
np.save("models/X.npy", X)
np.save("models/y.npy", y)