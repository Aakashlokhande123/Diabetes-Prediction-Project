import numpy as np
import pandas as pd

np.random.seed(42)

rows = 1000

data = {
    "Pregnancies": np.random.randint(0, 10, rows),
    "Glucose": np.random.randint(70, 200, rows),
    "BloodPressure": np.random.randint(60, 90, rows),
    "SkinThickness": np.random.randint(10, 50, rows),
    "Insulin": np.random.randint(0, 300, rows),
    "BMI": np.round(np.random.uniform(18, 45, rows), 1),
    "DiabetesPedigree": np.round(np.random.uniform(0.1, 2.5, rows), 2),
    "Age": np.random.randint(18, 70, rows),
}

df = pd.DataFrame(data)

# Logistic-style Outcome generation
df["Outcome"] = (
    (df["Glucose"] > 140).astype(int) |
    (df["BMI"] > 30).astype(int) |
    (df["Age"] > 45).astype(int)
)

# Save CSV
df.to_csv("diabetes_1000.csv", index=False)

print("✅ diabetes_1000.csv file created with 1000 rows")
