import kagglehub
import idx2numpy  # La librería correcta para estos archivos
import os 
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np

# --- Parte 1: Carga y preparación de datos ---

print("Descargando el dataset desde Kaggle Hub (Archivos UBYTE)...")
# 1. Descarga los archivos (Esto funciona y nos da la ruta a la carpeta)
path = kagglehub.dataset_download("hojjatk/mnist-dataset")
print(f"Dataset descargado en: {path}")

# 2. Define las rutas a los 4 archivos .ubyte
# (Versión corregida con los puntos en los nombres de archivo)
TRAIN_IMG_PATH = os.path.join(path, 'train-images.idx3-ubyte')
TRAIN_LBL_PATH = os.path.join(path, 'train-labels.idx1-ubyte')
TEST_IMG_PATH  = os.path.join(path, 't10k-images.idx3-ubyte')
TEST_LBL_PATH  = os.path.join(path, 't10k-labels.idx1-ubyte')

# 3. Carga los archivos .ubyte usando idx2numpy
print("Cargando archivos .ubyte en arrays de NumPy...")
train_images = idx2numpy.convert_from_file(TRAIN_IMG_PATH)
train_labels = idx2numpy.convert_from_file(TRAIN_LBL_PATH)
test_images = idx2numpy.convert_from_file(TEST_IMG_PATH)
test_labels = idx2numpy.convert_from_file(TEST_LBL_PATH)

# 4. Imprime las dimensiones
print('--- Dimensiones (Forma) de los arrays ---')
print('Forma de train_images: ', train_images.shape)
print('Forma de train_labels: ', train_labels.shape)
print('Forma de test_images: ', test_images.shape)
print('Forma de test_labels: ', test_labels.shape)


# --- Parte 2: Visualización en terminal ---
print('\n--- Visualización del primer dígito ---')

# Imprime la etiqueta y la imagen (con asteriscos)
print('label for first training example: ', train_labels[0])
print('---beginning of pattern for first training example---')
for line in train_images[0]:
    for num in line:
        if num > 0:
            print('*', end=' ')
        else:
            print(' ', end=' ')
    print('') # Salto de línea después de cada fila
print('---end of pattern for first training example---')


# --- Parte 3: Pre-procesamiento para Keras ---

print("\n--- Preparando datos para Keras ---")

# 1. Reformatear (Flatten):
# Convertimos las imágenes de (28, 28) a un vector plano de 784 píxeles.
x_train = train_images.reshape(60000, 784)
x_test = test_images.reshape(10000, 784)

# 2. Normalizar (Estandarizar):
# Convertimos los valores de píxeles (0-255) a un rango (0.0-1.0).
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 3. Las etiquetas (Labels) están listas:
# Keras puede usar las etiquetas como números simples (0, 1, 5, etc.)
y_train = train_labels
y_test = test_labels

print("Datos listos. Forma de x_train:", x_train.shape)

# --- Parte 4: Construir el Modelo en Keras ---

print("\n--- Construyendo el modelo de Keras ---")

# Usamos un modelo Secuencial (una pila lineal de capas)
model = keras.Sequential([
    
    # Capa de entrada: Keras infiere la entrada de 784
    keras.layers.Dense(25, activation="tanh", input_shape=(784,)),
    
    # Capa de salida:
    # Debe tener 10 neuronas (una para cada dígito).
    # Usamos 'softmax' porque es un problema de clasificación multiclase.
    keras.layers.Dense(10, activation="softmax")
])

# Imprime un resumen del modelo
model.summary()

# --- Parte 5: Compilar el Modelo ---

model.compile(
    optimizer="sgd",  # Descenso de Gradiente Estocástico
    loss="sparse_categorical_crossentropy", # La pérdida correcta para etiquetas de enteros
    metrics=["accuracy"] # Queremos que reporte la precisión
)

# --- Parte 6: Entrenar el Modelo ---

print("\n--- Entrenando el modelo ---")

# 'fit' es el bucle de entrenamiento.
history = model.fit(
    x_train, 
    y_train, 
    epochs=10, 
    batch_size=32,
    validation_data=(x_test, y_test)
)

# --- Parte 7: Evaluar y Graficar Resultados ---

print("\n--- Evaluación final ---")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Precisión en el set de prueba: {test_acc * 100:.2f}%")

# Graficar el error (pérdida)
plt.plot(history.history['loss'], label='Error de Entrenamiento (loss)')
plt.plot(history.history['val_loss'], label='Error de Prueba (val_loss)')
plt.title('Error (Loss) durante el Entrenamiento')
plt.xlabel('Épocas')
plt.ylabel('Error (Loss)')
plt.legend()
plt.grid(True)
plt.show()

# Graficar la precisión
plt.plot(history.history['accuracy'], label='Precisión de Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Precisión de Prueba')
plt.title('Precisión durante el Entrenamiento')
plt.xlabel('Épocas')
plt.ylabel('Precisión')
plt.legend()
plt.grid(True)
plt.show()

# --- Parte 8: Guardar el modelo entrenado ---
print("\n--- Guardando el modelo entrenado en mnist_model.keras ---")
model.save("mnist_model.keras")
print("Modelo guardado exitosamente.")