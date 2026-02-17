from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load ML models
scaler = pickle.load(open("C:/Users/lokha/OneDrive/Desktop/Diabetes Prediction Project/Model/standarscalar.pkl", "rb"))
model = pickle.load(open("C:/Users/lokha/OneDrive/Desktop/Diabetes Prediction Project/Model/modelforprediction.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def main():
    result = ""

    if request.method == "POST":
        try:
            Pregnancies = float(request.form["Pregnancies"])
            Glucose = float(request.form["Glucose"])
            BloodPressure = float(request.form["BloodPressure"])
            SkinThickness = float(request.form["SkinThickness"])
            Insulin = float(request.form["Insulin"])
            BMI = float(request.form["BMI"])
            DiabetesPedigreeFunction = float(request.form["DiabetesPedigreeFunction"])
            Age = float(request.form["Age"])

            input_data = np.array([[Pregnancies, Glucose, BloodPressure,SkinThickness, Insulin, BMI,DiabetesPedigreeFunction, Age]])

            scaled_data = scaler.transform(input_data)
            prediction = model.predict(scaled_data)

            if prediction[0] == 1:
                result = "Diabetic"
            else:
                result = "Non Diabetic"

        except Exception as e:
            result = "Invalid Input"

    return render_template("main.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
