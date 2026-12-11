# DL Lab

Deep learning explicado de forma **visual e interactiva**, directamente en el navegador (sin servidor).

| Página | Qué enseña |
| --- | --- |
| **Reconocer dígitos** | Dibuja un número y mira cómo lo procesa una red 784→64→32→10 entrenada con MNIST (97,7 % en test): activaciones capa a capa, conexiones más influyentes, probabilidades de salida y lo que «busca» cada neurona de la primera capa. |
| **Entrenar una red** | Playground: elige datos (círculos, XOR, espiral…), capas, neuronas, activación y tasa de aprendizaje, y mira cómo se mueve la frontera de decisión y baja la pérdida mientras entrena. |
| **Convoluciones** | Un filtro 3×3 se desliza por un dígito: multiplicar y sumar en cada posición, mapa de activación, ReLU y max-pooling. Filtros predefinidos (bordes, desenfoque…) o propios. |
| **Autoencoder** | Una red 784→64→2→64→784 comprime cada dígito a 2 números. Mapa del espacio latente en el que arrastras el cursor y el decodificador dibuja dígitos nuevos; codifica y reconstruye tu propio dibujo. |

La red neuronal (propagación, retropropagación, SGD) está escrita desde cero en `frontend/src/lib/nn.js` y la usan tanto el entrenamiento de MNIST (Node) como la web.

## Desarrollo

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173
npm run build    # genera frontend/dist (base relativa, válido para GitHub Pages)
```

Para reentrenar: descarga los 4 ficheros idx de MNIST en una carpeta y ejecuta `npm run train:mnist -- <carpeta>`. Escribe `public/models/mnist-mlp.json` (~0,4 MB). El autoencoder se reentrena con `node scripts/train-autoencoder.mjs <carpeta>`.

## Próximamente

RNN, GAN y transformadores, con el mismo enfoque visual.

---

## Notebooks originales

### Proyectos de Deep Learning

Este repositorio reúne proyectos prácticos para explorar técnicas de Deep Learning. Aquí encontrarás implementaciones que abarcan desde redes neuronales básicas hasta arquitecturas avanzadas como GANs y Transformadores.

## Notebooks

1. **Redes Neuronales (NNs)**: Introducción a las redes neuronales utilizando TensorFlow/Keras. Ejemplo práctico con el dataset MNIST.  
2. **Convolutional Neural Networks (CNNs)**: Aplicación de redes convolucionales para clasificación de imágenes. Dataset: CIFAR-10.  
3. **Redes Neuronales Recurrentes (RNNs)**: Uso de redes neuronales recurrentes para predicción de series temporales y procesamiento de lenguaje natural (NLP).  
4. **Redes Generativas Antagónicas (GANs)**: Generación de imágenes sintéticas utilizando redes generativas antagónicas.  
5. **Autoencoders**: Uso de autoencoders para la reconstrucción de datos y reducción de dimensionalidad.  
6. **Transformadores**: Implementación de arquitecturas de transformadores para tareas avanzadas de procesamiento de lenguaje natural (NLP).
   
## Enfoque del Proyecto

- **EDA (Exploratory Data Analysis)**: Analizar y visualizar los datos para comprender mejor sus características y patrones.

- **Preprocesamiento**: Limpiar y preparar los datos para el modelo, incluyendo la normalización y la división en conjuntos de entrenamiento, validación y prueba.

- **Definicion de la arquitectura**: Diseñar la estructura de la red neuronal adecuada para el problema a resolver.

- **Entrenamiento y ajuste de hiperparámetros**: Entrenar el modelo y ajustar los parámetros para optimizar el rendimiento.

- **Evaluación**: Medir y evaluar el rendimiento del modelo utilizando métricas adecuadas.

## Uso
1. Clona este repositorio:
   ```bash
   git clone https://github.com/tuusuario/deep-learning-projects.git

2. Instalar dependencias
   ```bash
   pip install -r requirements.txt
   
3. Navega y abre los notebooks en Jupyter o VSCode:


Contacto:

Email: jhonyprius@gmail.com

GitHub: https://github.com/jhonadanil

LinkedIn: https://www.linkedin.com/in/danilchuk-jhonatan/
