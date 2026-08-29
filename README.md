# Checkpoint 1 — Pipeline de Entrenamiento, Validación y Clasificador Base

## Descripción

Este es el primer checkpoint del Proyecto Final. Implementa la infraestructura
base de un pipeline de deep learning con PyTorch: configuración del entorno,
arquitectura de un clasificador simple (MLP), ciclo de entrenamiento y
validación, y registro de métricas por época.

El objetivo no es la complejidad del modelo, sino la calidad y solidez del
pipeline sobre el que se construirán los próximos checkpoints (clasificadores
de texto, traducción, modelos generativos).

## Estructura del repositorio

```
proyecto-final/
├── data/              # (el dataset Iris se carga directamente desde sklearn,
│                         no requiere archivos locales en esta entrega)
├── src/
│   └── train.py       # lógica del modelo, entrenamiento y validación
├── README.md
└── requirements.txt
```

## Dataset

Se utiliza **Iris** (`sklearn.datasets.load_iris`), un dataset clásico de
clasificación multiclase (3 clases, 4 features numéricas), elegido por su
simplicidad para validar que el pipeline funciona de punta a punta antes de
escalar a datasets más complejos.

- Split: 80% train / 20% validación, estratificado por clase.
- Preprocesamiento: estandarización (`StandardScaler`) ajustada solo con el
  set de entrenamiento, para evitar fuga de información (*data leakage*)
  hacia validación.

## Arquitectura

`MLPClassifier`: `Linear(4 → 16) → ReLU → Linear(16 → 3)`, devuelve logits
(la conversión a probabilidades queda a cargo de `CrossEntropyLoss`, que
aplica `softmax` internamente).

## Configuración

| Parámetro         | Valor                                   |
|--------------------|------------------------------------------|
| Versión de PyTorch | 2.13.0                                   |
| Dispositivo        | Detección automática (`cuda` > `mps` > `cpu`) |
| Learning rate      | 0.01                                     |
| Optimizador        | Adam                                     |
| Función de pérdida | CrossEntropyLoss                         |
| Épocas             | 100                                      |
| Semilla (seed)     | 42 (fijada en `numpy`, `random` y `torch`) |

## Cómo ejecutar

```bash
pip install -r requirements.txt
python src/train.py
```

## Resultados obtenidos

La corrida de referencia (semilla 42, CPU) dio los siguientes resultados:

| Epoch | Train Loss | Val Loss | Val Accuracy |
|-------|-----------|----------|---------------|
| 0     | 1.0461    | 0.9991   | 53.3%         |
| 30    | 0.2534    | 0.3066   | 83.3%         |
| 60    | 0.1036    | 0.1348   | 93.3%         |
| 99    | 0.0590    | 0.0851   | **96.7%**     |

### Interpretación de la curva de pérdida

Tanto la pérdida de entrenamiento como la de validación **descienden de
forma consistente y monótona** a lo largo de las 100 épocas, sin señales de
overfitting (la curva de validación no repunta ni se despega de forma
significativa de la de entrenamiento). El accuracy en validación sube en
paralelo hasta estabilizarse cerca del 96–97%. Esto indica que, para un
dataset simple como Iris, el pipeline entrena correctamente y el modelo
generaliza bien a datos no vistos. El siguiente paso natural sería probar el
pipeline con un dataset más exigente (p. ej. MNIST) para verificar que la
infraestructura escala y para empezar a observar comportamientos de
overfitting que sí requieran técnicas de regularización.

## Errores comunes evitados

- **`zero_grad()`**: se llama explícitamente al inicio de cada iteración
  antes del forward, para evitar la acumulación de gradientes entre épocas.
- **Consistencia de dispositivos**: tanto el modelo como los tensores de
  datos (`X_train`, `y_train`, `X_val`, `y_val`) se mueven al mismo
  `device` detectado automáticamente con `.to(device)`.
