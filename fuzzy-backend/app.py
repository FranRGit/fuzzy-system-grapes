import os
import io
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
from utils.predict import predecir_imagen


app = Flask(__name__)
CORS(app)

MODEL_PATH = "modelo/fuzzy_model.pkl"
print("Cargando modelo Fuzzy C-Means...")

try:
    fuzzy_model = joblib.load(MODEL_PATH)
    cntr = fuzzy_model["cntr"]
    scaler = fuzzy_model.get("scaler", None)
    mapa_clusters = fuzzy_model.get("mapa_clusters", None)
    m = fuzzy_model.get("m", 2)
    print("Modelo cargado correctamente.")
except Exception as e:
    print("Error cargando modelo Fuzzy:", e)
    cntr, scaler, mapa_clusters, m = None, None, None, 2


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "filename" not in data:
        return jsonify({"error": "Debes enviar un nombre de archivo en JSON: {'filename': 'hoja1.jpg'}"}), 400

    nombre = data["filename"]

    if fuzzy_model is None:
        return jsonify({"error": "El modelo no está cargado correctamente."}), 500

    resultado = predecir_imagen(nombre, fuzzy_model)
    return jsonify(resultado)

    
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)