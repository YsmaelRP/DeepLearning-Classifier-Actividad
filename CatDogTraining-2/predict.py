import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from model_compat import build_model

CLASS_NAMES_ES = ["Gato", "Perro"]


def preprocess_image(image_path):
    """Carga, convierte a RGB, redimensiona a 224x224 y normaliza a 0..1."""
    image = Image.open(image_path).convert("RGB")
    display_image = image.copy()
    image = image.resize((224, 224))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)
    return display_image, array


def predict_image(model, image_array):
    scores = model.predict(image_array, verbose=0)[0]
    index = int(np.argmax(scores))
    confidence = float(scores[index])
    return index, confidence, scores


def main():
    parser = argparse.ArgumentParser(description="Clasificador de imágenes: Perro o Gato")
    parser.add_argument("--image", required=True, help="Ruta de una imagen JPG o PNG")
    parser.add_argument("--no-show", action="store_true", help="No abrir la ventana con la imagen")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"Error: no existe la imagen: {image_path}")
    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise SystemExit("Error: use una imagen JPG, JPEG o PNG.")

    print("Cargando modelo...")
    model = build_model(normalized_input=True)

    original_image, image_array = preprocess_image(image_path)
    pred_index, confidence, scores = predict_image(model, image_array)
    predicted_class = CLASS_NAMES_ES[pred_index]

    print(f"Imagen: {image_path}")
    print(f"Clase predicha: {predicted_class}")
    print(f"Probabilidad / confianza: {confidence * 100:.2f}%")

    if not args.no_show:
        plt.figure(figsize=(7, 6))
        plt.imshow(original_image)
        plt.axis("off")
        plt.title(f"Predicción: {predicted_class} | Confianza: {confidence * 100:.2f}%")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
