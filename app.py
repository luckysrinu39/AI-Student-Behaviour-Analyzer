from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
app.secret_key = "secretkey"

MODEL_FILE = "model.pkl"
SCALER_FILE = "scaler.pkl"
DATASET_FILE = "dataset.csv"

# ---------------- SIMPLE USER STORAGE ----------------
# (Instead of SQL database)

users = {}


# ---------------- TRAIN MODEL ----------------

def train_model():

    data = pd.read_csv(DATASET_FILE)

    features = data[[
        "Study_Hours_Per_Day",
        "Break_Time_Minutes",
        "Focus_Score_1_to_5",
        "Consistency_Days_Per_Week"
    ]]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(scaled)

    pickle.dump(kmeans, open(MODEL_FILE, "wb"))
    pickle.dump(scaler, open(SCALER_FILE, "wb"))


if not os.path.exists(MODEL_FILE):
    train_model()


# ---------------- CLUSTER TYPE ----------------

def map_cluster(cluster):

    if cluster == 0:
        return "Highly Consistent Learner"

    elif cluster == 1:
        return "Moderate Learner"

    else:
        return "Needs Structured Guidance"


# ---------------- RECOMMENDATION ----------------

def get_recommendation(cluster):

    if cluster == 0:
        return "Maintain your study routine and try advanced study techniques."

    elif cluster == 1:
        return "Improve consistency and reduce distractions for better performance."

    else:
        return "Follow a strict daily schedule and increase focus time."


# ---------------- HOME ----------------

@app.route("/")
def home():

    # Always start with login
    return redirect(url_for("login"))


# ---------------- REGISTER ----------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]

        if email in users:
            return "User already exists"

        users[email] = {
            "name": name,
            "password": password
        }

        return redirect(url_for("login"))

    return render_template("register.html")


# ---------------- LOGIN ----------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form["email"]
        password = request.form["password"]

        user = users.get(email)

        if user and user["password"] == password:

            session["user"] = user["name"]

            return redirect(url_for("dashboard"))

        else:
            return "Invalid login credentials"

    return render_template("login.html")


# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
def dashboard():

    if "user" not in session:
        return redirect(url_for("login"))

    return render_template(
        "dashboard.html",
        username=session["user"]
    )


# ---------------- PREDICT ----------------

@app.route("/predict", methods=["POST"])
def predict():

    if "user" not in session:
        return redirect(url_for("login"))

    study_hours = float(request.form["study_hours"])
    break_time = float(request.form["break_time"])
    focus = float(request.form["focus_score"])
    consistency = float(request.form["consistency"])

    model = pickle.load(open(MODEL_FILE, "rb"))
    scaler = pickle.load(open(SCALER_FILE, "rb"))

    data = np.array([[study_hours, break_time, focus, consistency]])

    scaled = scaler.transform(data)

    cluster = model.predict(scaled)[0]

    result = map_cluster(cluster)

    recommendation = get_recommendation(cluster)

    return render_template(
        "dashboard.html",
        username=session["user"],
        prediction=result,
        recommendation=recommendation
    )


# ---------------- ADMIN ----------------

@app.route("/admin")
def admin():

    if "user" not in session:
        return redirect(url_for("login"))

    return render_template(
        "admin.html",
        username=session["user"]
    )


# ---------------- RETRAIN MODEL ----------------

@app.route("/retrain", methods=["POST"])
def retrain():

    if "user" not in session:
        return redirect(url_for("login"))

    train_model()

    return render_template(
        "admin.html",
        username=session["user"],
        message="Model retrained successfully!"
    )


# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ---------------- RUN ----------------

if __name__ == "__main__":
    app.run(debug=True)