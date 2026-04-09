
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score, StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

# 1. CARGAR DATOS 
df = pd.read_excel('Base_postura.xlsx')

# 2. VARIABLE OBJETIVO 
col_cuello = '¿Usted ha tenido dolor o molestia en el cuello (de color rojo) durante los últimos 6 meses?'
df['Y'] = df[col_cuello].apply(lambda x: 1 if str(x).strip().lower() in ['sí','si','1'] else 0)

# 3. ELIMINAR COLUMNAS INNECESARIAS 
cols_drop = [
    col_cuello,
    # nombres exactos como están en el Excel
    '¿Usted ha tenido molestia o dolor en el hombro (de color azul) durante los últimos 6 meses?',
    '¿Usted ha tenido molestia o dolor en la espalda alta (de color morado) durante los últimos 6 meses?',
    '¿Usted ha tenido molestia o dolor en la espalda baja (de color gris) durante los últimos 6 meses?',
    'Escriba el código asignado',
    'PreGlobDMEQ',
    'TotalTDM',
    '¿Cuál es su género?',
    'Delta Ángulo Cruzado Superior',
    'TTT Ang. H. 2 Tilt pélvico',
    'Espo Ángulo de Flexión de Cabeza',
    '¿Qué grado cursa?',
    # variables que casi no aportan
    'Dorsal Curva 1 Lumbar',
    'Espo Ángulo Cruzado Superior',
    'Celu Ángulo de Flexión de Cabeza',
    'Celu Ángulo de Inclinación Vertical del Torso',
    'TTT Ang. V. 1. Posteriorización Cadera',
    'Celu Ángulo Flexión Cuello',
    'Espo Ángulo Anteriorización del Hombro',
    'Celu Ángulo Cruzado Superior',
    'Delta Ángulo Flexión de Cabeza',
    'Delta Ángulo Anteriorización Hombro',
    'Celu Ángulo Anteriorización del Hombro',
]

cols_drop = [c for c in cols_drop if c in df.columns]
X = df.drop(columns=cols_drop + ['Y']).select_dtypes(include=[np.number])
Y = df['Y']

# 4. PREPROCESAMIENTO 
X_imp = pd.DataFrame(SimpleImputer(strategy='median').fit_transform(X), columns=X.columns)
X_scaled = StandardScaler().fit_transform(X_imp)

# 5. TRAIN/TEST SPLIT 
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, Y, test_size=0.25, random_state=42, stratify=Y)

# 6. ENTRENAR 
model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# 7. EVALUAR
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.1f}%")
print(f"AUC-ROC:  {roc_auc_score(y_test, y_proba):.3f}")
print(classification_report(y_test, y_pred, target_names=['Sin dolor','Con dolor']))

from sklearn.model_selection import cross_val_score, StratifiedKFold

# Cross Validation con 5 folds
# StratifiedKFold garantiza que cada fold tenga la misma proporción de dolor/no dolor
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Calculamos AUC en cada fold
scores_auc = cross_val_score(model, X_scaled, Y, cv=cv, scoring='roc_auc')
scores_acc = cross_val_score(model, X_scaled, Y, cv=cv, scoring='accuracy')

print(f"\n# CROSS VALIDATION (5 folds)")
print(f"AUC promedio:      {scores_auc.mean():.3f} (+/- {scores_auc.std():.3f})")
print(f"Accuracy promedio: {scores_acc.mean():.3f} (+/- {scores_acc.std():.3f})")
print(f"AUC por fold:      {scores_auc.round(3)}")

# Importancia de variables según los coeficientes del modelo
coef_df = pd.DataFrame({
    'variable': X.columns,
    'coeficiente': model.coef_[0],
    'importancia': abs(model.coef_[0])
}).sort_values('importancia', ascending=False)

print("\n# TOP 10 VARIABLES MÁS IMPORTANTES")
print(coef_df.head(10).to_string(index=False))

print("\n# VARIABLES QUE CASI NO APORTAN (coef < 0.1)")
print(coef_df[coef_df['importancia'] < 0.1]['variable'].tolist())

# VISUALIZACIONES
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Regresión Logística — Predicción Dolor de Cuello', fontsize=14, fontweight='bold')

# Gráfica 1 — Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Sin dolor', 'Con dolor'],
            yticklabels=['Sin dolor', 'Con dolor'],
            ax=axes[0], cbar=False, annot_kws={'size': 14})
axes[0].set_title('Matriz de Confusión')
axes[0].set_ylabel('Real')
axes[0].set_xlabel('Predicho')

# Gráfica 2 — Curva ROC
fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[1].plot(fpr, tpr, color='steelblue', lw=2, label=f'AUC = {roc_auc_score(y_test, y_proba):.3f}')
axes[1].plot([0,1], [0,1], 'k--', lw=1)
axes[1].fill_between(fpr, tpr, alpha=0.1, color='steelblue')
axes[1].set_xlabel('Falsos Positivos')
axes[1].set_ylabel('Verdaderos Positivos')
axes[1].set_title('Curva ROC')
axes[1].legend()

# Gráfica 3 — Importancia de variables (top 10)
coef_top = coef_df.head(10).sort_values('coeficiente')
colores = ['#e74c3c' if c > 0 else '#2ecc71' for c in coef_top['coeficiente']]
axes[2].barh(coef_top['variable'], coef_top['coeficiente'], color=colores)
axes[2].axvline(x=0, color='black', linewidth=0.8)
axes[2].set_title('Variables más Importantes\n(rojo=aumenta riesgo, verde=protege)')
axes[2].set_xlabel('Coeficiente')

plt.tight_layout()
plt.savefig('resultados_dolor_cuello.png', dpi=150, bbox_inches='tight')
print("\n# Gráficas guardadas en resultados_dolor_cuello.png")
plt.show()