# Documentación del Código

Este documento describe el funcionamiento de los archivos principales del proyecto Handwritten Digit Recognition.

---

## main.py

Este script descarga el dataset MNIST desde Kaggle, lo procesa y entrena un modelo de red neuronal para reconocer dígitos manuscritos.

### Principales secciones:
- **Descarga y carga de datos:** Utiliza `kagglehub` para descargar los archivos UBYTE y `idx2numpy` para convertirlos en arrays de NumPy.
- **Visualización:** Muestra en consola el primer dígito del dataset usando asteriscos para representar los píxeles.
- **Preprocesamiento:** Convierte las imágenes de 28x28 píxeles en vectores planos de 784 elementos para ser usados por Keras.
- **Entrenamiento:** (No incluido en el fragmento, pero normalmente aquí se define y entrena el modelo con Keras).

---

## predict.py

Este script carga el modelo entrenado y permite predecir el dígito presente en una imagen proporcionada por el usuario.

### Principales secciones:
- **Carga del modelo:** Usa Keras para cargar el modelo guardado en `mnist_model.keras`. Si no existe, muestra un error.
- **Preprocesamiento de imágenes:**
  - Convierte la imagen a escala de grises.
  - Invierte los colores para simular el formato MNIST (dígito blanco sobre fondo negro).
  - Encuentra el recuadro del dígito, lo recorta y lo centra en un lienzo cuadrado.
  - Redimensiona el dígito a 20x20 píxeles y lo pega en el centro de un lienzo de 28x28 píxeles.
- **Interfaz gráfica:** (No incluido en el fragmento, pero el script utiliza Tkinter para seleccionar imágenes y mostrar resultados).

---

## Arquitectura de la Red Neuronal

El modelo implementado es una red neuronal simple de tipo **Secuencial** con las siguientes capas:

- **Capa de entrada:**
  - `Dense(25, activation="tanh", input_shape=(784,))`
  - 25 neuronas, función de activación tangente hiperbólica (`tanh`).
  - Recibe imágenes aplanadas de 28x28 píxeles (784 valores).

- **Capa de salida:**
  - `Dense(10, activation="softmax")`
  - 10 neuronas, una por cada dígito (0-9).
  - Función de activación `softmax` para clasificación multiclase.

**Compilación y entrenamiento:**
- Optimizador: `sgd` (descenso de gradiente estocástico).
- Función de pérdida: `sparse_categorical_crossentropy` (adecuada para etiquetas enteras).
- Métrica: `accuracy`.
- Entrenamiento: 10 épocas, batch size de 32, con validación en el set de prueba.

---

## Estructura general
- El proyecto utiliza TensorFlow/Keras para el modelo, PIL para el procesamiento de imágenes y Tkinter para la interfaz gráfica.
- El preprocesamiento asegura que las imágenes de entrada tengan el mismo formato que las del dataset MNIST.

---

## Recomendaciones
- Ejecuta primero `main.py` para entrenar y guardar el modelo.
- Usa `predict.py` para realizar predicciones sobre nuevas imágenes.
- El entorno virtual (`env/`) contiene todas las dependencias necesarias.

---

Para detalles adicionales sobre funciones específicas, consulta los comentarios en cada archivo fuente.