# Análisis ML — Predicción de Dolor de Cuello en Adolescentes

## Descripción del Proyecto

Este proyecto aplica **9 modelos de Machine Learning tradicional** para predecir la presencia de **dolor de cuello** en adolescentes, basándose en variables posturales, antropométricas y de estilo de vida. Los datos provienen de mediciones biomecánicas (ángulos posturales en posición espontánea, usando celular y deltas de cambio), además de variables como IMC, actividad física (PAQ-A) y calidad de sueño.

### Problema de Clasificación

- **Variable objetivo**: ¿Ha tenido dolor o molestia en el cuello durante los últimos 6 meses? (Sí/No)
- **Tipo**: Clasificación binaria desbalanceada (≈3:1 — 124 sin dolor vs 40 con dolor)
- **Muestras**: 164 adolescentes
- **Features**: 15 variables numéricas tras preprocesamiento

---

## Estructura del Proyecto

```
ML/
├── Base_postura.xlsx                  # Dataset original
├── data_loader.py                     # Clase DataLoader — carga, limpieza y preprocesamiento
├── base_model.py                      # Clase BaseModel — evaluación y visualización común
├── modelo_regresion_logistica.py      # Regresión Logística + tuning
├── modelo_arbol_decision.py           # Árbol de Decisión + tuning + reglas + visualización del árbol
├── modelo_random_forest.py            # Random Forest + tuning + importancia de variables
├── modelo_svm.py                      # Support Vector Machine + tuning
├── modelo_knn.py                      # K-Nearest Neighbors + tuning
├── modelo_naive_bayes.py              # Naive Bayes Gaussiano + tuning
├── modelo_gradient_boosting.py        # Gradient Boosting + tuning + importancia de variables
├── modelo_xgboost.py                  # XGBoost + tuning + importancia de variables
├── modelo_lightgbm.py                 # LightGBM + tuning + importancia de variables
├── main.py                            # Orquestador — ejecuta todo y genera comparación
├── analisis_dolor_cuello.py           # Script original (solo Reg. Logística)
└── README.md                          # Este archivo
```

---

## Arquitectura del Código

### `data_loader.py` — Clase `DataLoader`
Centraliza todo el preprocesamiento de datos:
- Carga el archivo Excel `Base_postura.xlsx`
- Crea la variable objetivo binaria (Y)
- Elimina columnas no relevantes (código, género, grado, variables de otros dolores, y features con baja contribución identificadas previamente)
- Imputa valores faltantes con la **mediana** (`SimpleImputer`)
- Escala features con **StandardScaler** (media=0, desviación=1)
- Divide en **train/test** (75%/25%) con estratificación para mantener proporción de clases

### `base_model.py` — Clase `BaseModel`
Clase base que hereda cada modelo:
- **`train()`**: Entrena el modelo y genera predicciones
- **`evaluate()`**: Calcula métricas (Accuracy, AUC-ROC, F1, Precision, Recall) + Cross Validation 5-fold
- **`plot_results()`**: Genera matriz de confusión y curva ROC
- **`get_metrics()`**: Retorna diccionario de métricas para comparación

### Cada `modelo_*.py`
Hereda de `BaseModel` y agrega:
- Configuración específica del modelo con `class_weight='balanced'` (cuando aplica)
- **`hyperparameter_tuning()`**: GridSearchCV con validación cruzada estratificada, optimizando AUC-ROC
- **`feature_importance_analysis()`**: Análisis de variables más importantes (modelos basados en árboles)
- **`run_complete()`**: Pipeline completo (entrenar → evaluar → tuning → re-evaluar → features → gráficas)

### `main.py`
Orquesta la ejecución completa:
1. Carga datos con `DataLoader`
2. Ejecuta los 9 modelos secuencialmente
3. Genera tabla comparativa con ranking por AUC-ROC
4. Crea gráfica de **consenso de importancia de variables** entre modelos basados en árboles
5. Genera **curvas ROC superpuestas** de todos los modelos

---

## Modelos Implementados

| # | Modelo | Manejo Desbalance | Hiperparámetros Explorados |
|---|--------|-------------------|---------------------------|
| 1 | **Regresión Logística** | `class_weight='balanced'` | C, penalty (L1/L2), solver |
| 2 | **Árbol de Decisión** | `class_weight='balanced'` | max_depth, min_samples_split/leaf, criterion, max_features |
| 3 | **Random Forest** | `class_weight='balanced'` | n_estimators, max_depth, min_samples_split/leaf, max_features |
| 4 | **SVM** | `class_weight='balanced'` | C, kernel (rbf/linear/poly), gamma |
| 5 | **KNN** | — | n_neighbors, weights, metric, p |
| 6 | **Naive Bayes** | — | var_smoothing |
| 7 | **Gradient Boosting** | — | n_estimators, max_depth, learning_rate, min_samples, subsample |
| 8 | **XGBoost** | `scale_pos_weight` | n_estimators, max_depth, learning_rate, min_child_weight, subsample, colsample_bytree |
| 9 | **LightGBM** | `scale_pos_weight` | n_estimators, max_depth, learning_rate, num_leaves, min_child_samples, subsample |

---

## Variables (Features) Utilizados

Las 15 variables seleccionadas para el modelado:

| Variable | Descripción |
|----------|-------------|
| `Qué edad tiene?` | Edad del adolescente |
| `Espo Ángulo de Inclinación Vertical del Cuerpo` | Inclinación del cuerpo en posición espontánea |
| `Espo Ángulo de Inclinación Vertical del Torso` | Inclinación del torso en posición espontánea |
| `Espo Ángulo flexión cuello` | Flexión del cuello en posición espontánea |
| `Espo Ángulo CraneoCervical` | Ángulo craneocervical en posición espontánea |
| `Celu Ángulo de Inclinación Vertical del Cuerpo` | Inclinación del cuerpo usando celular |
| `Celu Ángulo Craneocervical` | Ángulo craneocervical usando celular |
| `Delta Ángulo Inclinación del Cuerpo` | Cambio en inclinación del cuerpo (celular vs espontánea) |
| `Delta Ángulo Inclinación del Torso` | Cambio en inclinación del torso |
| `Delta Ángulo Flexión de cuello` | Cambio en flexión del cuello |
| `Delta Ángulo Craneocervical` | Cambio en ángulo craneocervical |
| `Dorsal Curva 2 Dorsal` | Curvatura dorsal |
| `IMC` | Índice de Masa Corporal |
| `PromedioIndividual PAQ-A` | Nivel de actividad física (cuestionario PAQ-A) |
| `PromedioGlobalSueño` | Calidad global de sueño |

---

## Métricas de Evaluación

- **Accuracy**: Porcentaje de predicciones correctas
- **AUC-ROC**: Área bajo la curva ROC — capacidad de discriminación del modelo
- **F1-Score**: Media armónica entre Precision y Recall
- **Precision**: De los predichos como "con dolor", ¿cuántos realmente lo tienen?
- **Recall (Sensibilidad)**: De los que tienen dolor, ¿cuántos detectamos?
- **Cross Validation (5-fold)**: Estimación robusta del rendimiento generalizando a datos no vistos

---

## Gráficas Generadas

| Archivo | Contenido |
|---------|-----------|
| `resultados_regresion_logistica.png` | Matriz de confusión + Curva ROC |
| `resultados_rl_coeficientes.png` | Coeficientes del modelo (importancia de variables) |
| `resultados_arbol_decision.png` | Matriz de confusión + Curva ROC |
| `resultados_arbol_features.png` | Variables utilizadas por el árbol |
| `resultados_arbol_estructura.png` | Visualización gráfica del árbol de decisión |
| `resultados_random_forest.png` | Matriz de confusión + Curva ROC |
| `resultados_rf_features.png` | Top 15 variables + importancia acumulada |
| `resultados_svm.png` | Matriz de confusión + Curva ROC |
| `resultados_knn.png` | Matriz de confusión + Curva ROC |
| `resultados_naive_bayes.png` | Matriz de confusión + Curva ROC |
| `resultados_gradient_boosting.png` | Matriz de confusión + Curva ROC |
| `resultados_gb_features.png` | Top 15 variables |
| `resultados_xgboost.png` | Matriz de confusión + Curva ROC |
| `resultados_xgb_features.png` | Top 15 variables |
| `resultados_lightgbm.png` | Matriz de confusión + Curva ROC |
| `resultados_lgbm_features.png` | Top 15 variables |
| `comparacion_metricas.png` | Comparación de barras de todas las métricas |
| `consenso_features.png` | Top 10 variables por consenso entre modelos de árboles |
| `curvas_roc_todos.png` | Curvas ROC superpuestas de todos los modelos |

---

## Cómo Ejecutar

### Requisitos
```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl xgboost lightgbm
```

### Ejecutar todo el análisis
```bash
python main.py
```

### Ejecutar un modelo individual
```bash
python modelo_random_forest.py
python modelo_arbol_decision.py
python modelo_xgboost.py
# ... cualquier modelo_*.py
```

---

## Notas Técnicas

1. **Desbalance de clases**: Se usa `class_weight='balanced'` (sklearn) o `scale_pos_weight` (XGBoost/LightGBM) para compensar que hay ~3x más muestras sin dolor que con dolor.

2. **Búsqueda de hiperparámetros**: GridSearchCV con validación cruzada estratificada de 5 folds, optimizando AUC-ROC como métrica principal.

3. **Importancia de variables**: 
   - **Regresión Logística**: Magnitud de los coeficientes (positivo = aumenta riesgo, negativo = protege)
   - **Árboles/Random Forest/Boosting**: Importancia Gini (reducción media de impureza)
   - **Consenso**: Promedio de importancia entre todos los modelos basados en árboles

4. **Preprocesamiento**: Imputación por mediana + estandarización (StandardScaler). Esto es crítico para modelos como SVM, KNN y Regresión Logística que son sensibles a la escala.

5. **Reproducibilidad**: `random_state=42` en todos los splits y modelos.

