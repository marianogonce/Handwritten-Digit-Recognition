# Handwritten Digit Recognition

Este proyecto implementa un sistema de reconocimiento de dígitos manuscritos utilizando aprendizaje automático y redes neuronales profundas (Deep Learning).

## Descripción
El sistema utiliza el dataset MNIST para entrenar un modelo capaz de identificar dígitos escritos a mano (0-9). El modelo está guardado en el archivo `mnist_model.keras` y puede ser utilizado para realizar predicciones sobre nuevas imágenes de dígitos.

## Estructura del proyecto
- `main.py`: Script principal para entrenar el modelo y guardarlo.
- `mnist_model.keras`: Archivo del modelo entrenado.
- `predict.py`: Script para realizar predicciones usando el modelo entrenado.
- `env/`: Entorno virtual de Python con las dependencias necesarias.

## Requisitos
- Python 3.8+
- Paquetes: keras, numpy, matplotlib, pandas, idx2numpy, PIL, etc.

Se recomienda activar el entorno virtual antes de ejecutar los scripts:

```powershell
cd "Handwritten Digit Recognition"
.\env\Scripts\Activate.ps1
```

## Uso
### Entrenamiento del modelo
Ejecuta el script principal para entrenar y guardar el modelo:
```powershell
python main.py
```

### Predicción
Para predecir el dígito de una imagen:
```powershell
python predict.py <ruta_a_imagen>
```

## Créditos
- Basado en el dataset MNIST.
- Desarrollado por Mariano.

## Licencia
Este proyecto se distribuye bajo la licencia MIT.