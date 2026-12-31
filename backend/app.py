
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

# Load Machine Learning Models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

knn = joblib.load(os.path.join(BASE_DIR, "model", "KNN.joblib"))
svm = joblib.load(os.path.join(BASE_DIR, "model", "SVM.joblib"))
dt = joblib.load(os.path.join(BASE_DIR, "model", "Decision_Tree.joblib"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    customer = {
        "State": request.form["State"],
        "Account length": int(request.form["Account length"]),
        "Area code": int(request.form["Area code"]),
        "International plan": request.form["International plan"],
        "Voice mail plan": request.form["Voice mail plan"],
        "Number vmail messages": int(request.form["Number vmail messages"]),
        "Total day minutes": float(request.form["Total day minutes"]),
        "Total day calls": int(request.form["Total day calls"]),
        "Total day charge": float(request.form["Total day charge"]),
        "Total eve minutes": float(request.form["Total eve minutes"]),
        "Total eve calls": int(request.form["Total eve calls"]),
        "Total eve charge": float(request.form["Total eve charge"]),
        "Total night minutes": float(request.form["Total night minutes"]),
        "Total night calls": int(request.form["Total night calls"]),
        "Total night charge": float(request.form["Total night charge"]),
        "Total intl minutes": float(request.form["Total intl minutes"]),
        "Total intl calls": int(request.form["Total intl calls"]),
        "Total intl charge": float(request.form["Total intl charge"]),
        "Customer service calls": int(request.form["Customer service calls"])
    }

    data = pd.DataFrame([customer])

    results = {
        "KNN": "Churn" if knn.predict(data)[0] else "Stay",
        "SVM": "Churn" if svm.predict(data)[0] else "Stay",
        "Decision Tree": "Churn" if dt.predict(data)[0] else "Stay"
    }

    return render_template("index.html", results=results)


if __name__ == "__main__":
    app.run(debug=True)
