from flask import Flask, render_template, request
import os

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "/tmp/docs"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    return "IntelliRAG Server is Active"

if __name__ == "__main__":
    app.run(debug=True, port=5001)
