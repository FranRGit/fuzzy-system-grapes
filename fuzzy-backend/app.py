import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename  # <- Import necesario
import joblib
from utils.predict import predecir_imagen

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "modelo/fuzzy_model.pkl"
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
    fuzzy_model = None


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    return jsonify({'filename': filename})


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
