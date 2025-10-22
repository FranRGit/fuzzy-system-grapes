import os
import numpy as np
import cv2
from skfuzzy import cmeans_predict
from utils.extractFeatures import extract_features

def predecir_imagen(nombre_archivo, modelo, carpeta="data/"):
    """
    Carga una imagen local, extrae características y predice su clase usando el modelo fuzzy.
    """
    cntr = modelo["cntr"]
    scaler = modelo.get("scaler", None)
    mapa_clusters = modelo.get("mapa_clusters", {})
    m = modelo.get("m", 2)

    ruta_img = os.path.join(carpeta, nombre_archivo)

    if not os.path.exists(ruta_img):
        return {"error": f"No se encontró la imagen: {ruta_img}"}

    img = cv2.imread(ruta_img)
    if img is None:
        return {"error": "No se pudo leer la imagen."}

    # Extraer características
    features = extract_features(img)
    if features is None:
        return {"error": "No se pudieron extraer características."}

    # Escalado
    if scaler is not None:
        features_scaled = scaler.transform([features]).T
    else:
        features_scaled = np.array([features]).T

    # Predicción fuzzy
    u_pred, _, _, _, _, _ = cmeans_predict(
        features_scaled, cntr, m=m, error=0.005, maxiter=1000
    )

    cluster_pred = int(np.argmax(u_pred))
    clase_predicha = mapa_clusters.get(cluster_pred, f"Cluster {cluster_pred}")

    return {
        "class": clase_predicha,
        "cluster_index": cluster_pred,
        "membership": u_pred.flatten().round(4).tolist(),
        "features": features.round(4).tolist(),
        "mapa_clusters": mapa_clusters  
    }
