from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    
    if request.method == "POST":
        msg = request.form.get("msg")

        # Prevent empty input
        if not msg or msg.strip() == "":
            return render_template("index.html", result=None)

        data = vectorizer.transform([msg])
        pred = model.predict(data)[0]
        result = "Spam 🚨" if pred == 1 else "Not Spam ✅"

    return render_template("index.html", result=result)

# 🔥 IMPORTANT FOR DEPLOYMENT
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)