"""Prueba del modelo original, adaptada para TensorFlow/Keras moderno."""
from pathlib import Path
import cv2
import numpy as np
from model_compat import build_model

CLASS_NAMES = ["cat", "dog"]
BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "dataset" / "testImage"


def main():
    model = build_model(normalized_input=False)

    files = sorted([
        p for p in TEST_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ])
    print("Modelo original cargado mediante sus pesos compatibles.")
    print("file count :", len(files))

    for path in files:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print("No se pudo leer:", path.name)
            continue

        img = cv2.resize(img, (224, 224))
        img = np.asarray([img], dtype=np.float32)
        res = model.predict(img, verbose=0)
        pred_index = int(np.argmax(res[0]))
        pred_name = CLASS_NAMES[pred_index]
        confidence = float(res[0][pred_index]) * 100
        print(f"result: {pred_name:<3} confidence: {confidence:6.2f}% file: {path.name}")


if __name__ == "__main__":
    main()
