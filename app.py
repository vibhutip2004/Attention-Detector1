from flask import Flask, render_template, redirect, url_for
import numpy as np

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

# @app.route('/')
# def predict():
    
if(__name__)  == "__main__":
    app.run(debug=True)