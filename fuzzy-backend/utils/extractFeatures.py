import cv2
import numpy as np
from scipy.stats import entropy

def extract_features(img):
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (256, 256))

    # 1. Estadísticas del canal verde
    mean_green = np.mean(img_rgb[:, :, 1])
    std_green  = np.std(img_rgb[:, :, 1])

    # 2. Colores marrones (necrosis)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lower_brown = np.array([10, 50, 20])
    upper_brown = np.array([30, 255, 200])
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
    mean_brown_ratio = np.sum(mask_brown > 0) / mask_brown.size

    # 3. Colores amarillos (clorosis)
    lower_yellow = np.array([20, 50, 100])
    upper_yellow = np.array([40, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mean_yellow_ratio = np.sum(mask_yellow > 0) / mask_yellow.size

    # 4. Textura (entropía)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0,256])
    hist_norm = hist.ravel() / hist.sum()
    texture_entropy = entropy(hist_norm)

    # 5. Bordes (densidad)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size

    # 6. Morfología de manchas
    contours, _ = cv2.findContours(mask_brown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 20]

    mean_spot_area = np.mean(areas) if len(areas) > 0 else 0
    num_spots = len(areas)

    # Normalización
    mean_spot_area_norm = mean_spot_area / (256 * 256)
    num_spots_norm = num_spots / 100.0

    # Devuelve un vector de 8 características
    return np.array([
        mean_green, std_green,
        mean_brown_ratio, mean_yellow_ratio,
        texture_entropy, edge_density,
        mean_spot_area_norm, num_spots_norm
    ])
