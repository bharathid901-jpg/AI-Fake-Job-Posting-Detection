import joblib
import pandas as pd

model = joblib.load("models/fake_job_model.pkl")

print("FAKE JOB DETECTION SYSTEM")
print("Paste full job description.")
print("Type END in a new line to finish.")

lines = []

while True:
    line = input()

    if line.strip().upper() == "END":
        break

    lines.append(line)

job_description = " ".join(lines)

if job_description.strip():

    prediction = model.predict(
        pd.Series([job_description])
    )[0]

    probability = model.predict_proba(
        pd.Series([job_description])
    )[0]

    fake_index = list(model.classes_).index(1)
    fake_score = probability[fake_index] * 100

    if prediction == 1:
        print("FAKE JOB DETECTED!")
    else:
        print("GENUINE JOB")

    print(f"Fake Probability: {fake_score:.2f}%")

else:
    print("No job description entered.")