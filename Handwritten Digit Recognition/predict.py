import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image, ImageOps, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, PhotoImage

# --- 1. Configuración ---
MODEL_PATH = "mnist_model.keras"  # Asegúrate que el modelo esté en la misma carpeta
try:
    model = keras.models.load_model(MODEL_PATH)
except IOError:
    messagebox.showerror("Error", f"No se pudo cargar el modelo '{MODEL_PATH}'.\nAsegúrate de ejecutar 'main.py' primero para entrenar y guardar el modelo.")
    exit()

IMG_WIDTH = 28
IMG_HEIGHT = 28

# --- 2. Lógica de Pre-procesamiento (¡Mejorada!) ---

def preprocess_image(pil_img):
    """
    Pre-procesa la imagen de PIL para el modelo MNIST.
    1. Convierte a escala de grises.
    2. Aumenta el contraste y aplica umbral (Thresholding).
    3. Auto-Invierte para asegurar formato blanco-sobre-negro.
    4. Recorta, centra y redimensiona.
    """
    
    # 1. Convertir a escala de grises ('L')
    img_gray = pil_img.convert('L')
    
    # --- ¡NUEVA LÓGICA DE CONTRASTE Y AUTO-INVERSIÓN! ---
    
    # 2. Aplicar umbral (Thresholding)
    #    Esto fuerza la imagen a ser solo blanco o negro,
    #    eliminando colores o grises intermedios.
    #    '128' es el umbral; puedes ajustarlo si es necesario.
    img_threshold = img_gray.point(lambda p: 255 if p > 128 else 0, '1').convert('L')

    # 3. Auto-Inversión Inteligente
    #    Revisamos si la imagen es 'negro sobre blanco' o 'blanco sobre negro'.
    img_array_bw = np.array(img_threshold)
    
    if np.mean(img_array_bw) > 128:
        # Si el promedio es > 128, la imagen es mayormente BLANCA (fondo blanco).
        # La invertimos para que sea 'blanco sobre negro'.
        img_processed = ImageOps.invert(img_threshold)
    else:
        # Si el promedio es <= 128, la imagen es mayormente NEGRA (fondo negro).
        # Ya está en el formato correcto.
        img_processed = img_threshold
        
    # --- FIN DE LA NUEVA LÓGICA ---

    # 4. Encontrar el recuadro (Bounding Box) de la tinta
    #    (Usamos 'img_processed' de ahora en adelante)
    bbox = img_processed.getbbox()
    if not bbox:
        raise ValueError("No se encontró ningún dígito (o la imagen es de un solo color).")

    # 5. Recortar la imagen al recuadro
    img_cropped = img_processed.crop(bbox)

    # 6. Convertir la imagen recortada a un cuadrado (centrado)
    width, height = img_cropped.size
    new_size = max(width, height)
    img_square = Image.new('L', (new_size, new_size), 'black')
    paste_x = (new_size - width) // 2
    paste_y = (new_size - height) // 2
    img_square.paste(img_cropped, (paste_x, paste_y))

    # 7. Simular MNIST: Redimensionar a 20x20
    img_mnist_size = img_square.resize((20, 20), Image.Resampling.LANCZOS)

    # 8. Crear el lienzo final de 28x28 y pegar el 20x20 en el centro
    final_img = Image.new('L', (IMG_WIDTH, IMG_HEIGHT), 'black')
    final_img.paste(img_mnist_size, (4, 4)) # Pegar en (4, 4)

    # 9. Normalizar y Aplanar
    img_array = np.array(final_img)
    img_array = img_array.astype('float32') / 255.0
    img_array = img_array.reshape(1, IMG_WIDTH * IMG_HEIGHT)
    
    return img_array, final_img # Devolvemos el array Y la imagen procesada

def predict_digit(img_path):
    """Abre, procesa y predice una imagen desde una ruta de archivo."""
    
    pil_img = Image.open(img_path)
    
    x, processed_img = preprocess_image(pil_img)
    
    pred = model.predict(x)
    digit = np.argmax(pred)
    confidence = np.max(pred) * 100
    
    return digit, confidence, processed_img

# --- 3. Lógica de la Interfaz Gráfica (GUI) ---

def select_image():
    """Abre el diálogo para seleccionar archivo y muestra el resultado."""
    
    file_path = filedialog.askopenfilename(filetypes=[("Imágenes", "*.png;*.jpg;*.jpeg")])
    if not file_path:
        return

    try:
        digit, confidence, processed_img = predict_digit(file_path)
        
        result_label.config(text=f"Predicción: {digit}\nConfianza: {confidence:.2f}%")
        
        img_tk = ImageTk.PhotoImage(processed_img.resize((140, 140))) # Escalar 5x
        
        image_label.config(image=img_tk)
        image_label.image = img_tk # Guardar referencia
        
    except Exception as e:
        messagebox.showerror("Error", f"No se pudo predecir la imagen:\n{repr(e)}")

# --- 4. Configuración de la Interfaz Gráfica (GUI) ---

root = tk.Tk()
root.title("Reconocimiento de Dígitos")
root.geometry("300x350")

result_label = tk.Label(root, text="Importa una imagen", font=("Arial", 16), height=3)
result_label.pack(pady=10)

image_label = tk.Label(root, bg="#333")
image_label.pack(pady=10)

btn = tk.Button(root, text="Importar Imagen", command=select_image, font=("Arial", 12), width=20)
btn.pack(pady=20)

root.mainloop()