import os
import pandas as pd

paths = []
emotions = []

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

data_path = "data"

for actor in os.listdir(data_path):
    actor_path = os.path.join(data_path, actor)

    for file in os.listdir(actor_path):
        if file.endswith(".wav"):
            emotion_code = file.split("-")[2]

            paths.append(
                os.path.join(actor_path, file)
            )
            emotions.append(
                emotion_map[emotion_code]
            )

df = pd.DataFrame({
    "Path": paths,
    "Emotion": emotions
})

print(df.head())
print("\nTotal Files:", len(df))
print(df["Emotion"].value_counts())