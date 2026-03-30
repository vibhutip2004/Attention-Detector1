
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("atentive_data.csv")
num_cols = ['Eye Contact', 'study hrs', 'phone usage', 'writing notes']
cat_cols = ['talkative', 'Attentive']
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])
X = df.drop('Attentive', axis=1)
y = df['Attentive']
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(df[num_cols])

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression(random_state=42)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print(accuracy_score(y_test, y_pred))