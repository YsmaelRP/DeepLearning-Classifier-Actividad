from pathlib import Path
import tensorflow as tf

WEIGHTS_PATH = Path(__file__).resolve().parent / "trainedmodels" / "vgg16_epoch_13_accuracy_84.55_weights_.h5"


def build_model(normalized_input=False):
    layers = tf.keras.layers

    model_layers = [layers.Input(shape=(224, 224, 3), name="input_image")]

    if normalized_input:
        # La actividad exige normalizar la imagen externa. El modelo original fue
        # entrenado sin rescale=1/255, por eso se restaura su escala internamente.
        model_layers.append(layers.Rescaling(255.0, name="restore_original_scale"))

    model_layers.extend([
        layers.Conv2D(1, kernel_size=3, padding="same", name="conv2d_1"),
        layers.GaussianNoise(0.25, name="gaussian_noise_1"),

        layers.Conv2D(8, kernel_size=3, padding="same", activation="relu", name="conv2d_2"),
        layers.MaxPooling2D(pool_size=(3, 3), name="max_pooling2d_1"),

        layers.Conv2D(16, kernel_size=3, padding="same", activation="relu", name="conv2d_3"),
        layers.MaxPooling2D(pool_size=(3, 3), name="max_pooling2d_2"),

        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu", name="conv2d_4"),
        layers.MaxPooling2D(pool_size=(3, 3), name="max_pooling2d_3"),

        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu", name="conv2d_5"),
        layers.GaussianNoise(0.25, name="gaussian_noise_2"),
        layers.Conv2D(128, kernel_size=3, padding="same", activation="relu", name="conv2d_6"),
        layers.MaxPooling2D(pool_size=(3, 3), name="max_pooling2d_4"),

        layers.Conv2D(256, kernel_size=3, padding="same", activation="relu", name="conv2d_7"),
        layers.GaussianNoise(0.25, name="gaussian_noise_3"),
        layers.Conv2D(512, kernel_size=3, padding="same", activation="relu", name="conv2d_8"),
        layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_5"),

        layers.Flatten(name="flatten_1"),
        layers.Dense(512, activation="relu", name="dense_1"),
        layers.Dropout(0.1, name="dropout_1"),
        layers.GaussianNoise(0.25, name="gaussian_noise_4"),
        layers.Dense(512, activation="relu", name="dense_2"),
        layers.Dense(2, activation="sigmoid", name="dense_3"),
    ])

    model = tf.keras.Sequential(model_layers, name="cat_dog_classifier_compat")

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"No se encontraron los pesos: {WEIGHTS_PATH}")

    # Carga por topología. Las capas sin pesos (Input/Rescaling/Noise/Pooling/etc.)
    # no alteran la correspondencia de las capas con parámetros.
    model.load_weights(str(WEIGHTS_PATH))
    return model
