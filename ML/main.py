import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

from data_loader import DataLoader
from modelo_regresion_logistica import ModeloRegresionLogistica
from modelo_arbol_decision import ModeloArbolDecision
from modelo_random_forest import ModeloRandomForest
from modelo_svm import ModeloSVM
from modelo_knn import ModeloKNN
from modelo_naive_bayes import ModeloNaiveBayes
from modelo_gradient_boosting import ModeloGradientBoosting
from modelo_xgboost import ModeloXGBoost
from modelo_lightgbm import ModeloLightGBM


def comparar_modelos(resultados: dict, data_loader):
    print("\n" + "=" * 80)
    print("  COMPARACIÓN FINAL DE TODOS LOS MODELOS")
    print("=" * 80)

    df_res = pd.DataFrame(resultados).T
    df_res = df_res.sort_values('auc_roc', ascending=False)
    df_res.index.name = 'Modelo'

    print("\n  Ranking por AUC-ROC:")
    print("-" * 80)
    for i, (name, row) in enumerate(df_res.iterrows()):
        medal = ["[1]", "[2]", "[3]"][i] if i < 3 else "   "
        print(f"  {medal} {i + 1}. {name:<35} AUC={row['auc_roc']:.3f}  "
              f"Acc={row['accuracy'] * 100:.1f}%  F1={row['f1_score']:.3f}  "
              f"CV-AUC={row['cv_auc_mean']:.3f}(+/-{row['cv_auc_std']:.3f})")

    print("\n  Tabla completa de métricas:")
    print(df_res.round(3).to_string())

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.suptitle('Comparación de Modelos — Predicción Dolor de Cuello',
                 fontsize=16, fontweight='bold')

    metrics_plot = ['auc_roc', 'accuracy', 'f1_score', 'recall']
    titles = ['AUC-ROC', 'Accuracy', 'F1-Score', 'Recall (Sensibilidad)']
    colors = plt.cm.Set3(np.linspace(0, 1, len(df_res)))

    for ax, metric, title in zip(axes.flat, metrics_plot, titles):
        values = df_res[metric].values
        names = df_res.index.tolist()
        bars = ax.barh(range(len(names)), values, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel(title)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlim(0, 1.05)
        for bar, val in zip(bars, values):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{val:.3f}', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('comparacion_metricas.png', dpi=150, bbox_inches='tight')
    print("\n  Gráfica guardada: comparacion_metricas.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title('Comparación de Curvas ROC — Todos los Modelos',
                 fontsize=13, fontweight='bold')

    cmap = plt.cm.tab10
    _, X_test, _, y_test = data_loader.get_train_test()

    return df_res


def comparar_feature_importance(modelos_con_fi: dict, data_loader):
    print("\n" + "=" * 80)
    print("  CONSENSO DE IMPORTANCIA DE VARIABLES (entre modelos basados en árboles)")
    print("=" * 80)

    feature_names = data_loader.get_feature_names()
    consensus = {f: [] for f in feature_names}

    for model_name, fi_list in modelos_con_fi.items():
        fi_dict = {name: imp for name, imp in fi_list}
        for f in feature_names:
            if f in fi_dict:
                consensus[f].append(fi_dict[f])

    consensus_df = pd.DataFrame({
        'variable': feature_names,
        'media_importancia': [np.mean(consensus[f]) if consensus[f] else 0 for f in feature_names],
        'veces_top5': [
            sum(1 for model_fi in modelos_con_fi.values()
                if f in [x[0] for x in sorted(model_fi, key=lambda x: -x[1])[:5]])
            for f in feature_names
        ]
    }).sort_values('media_importancia', ascending=False)

    print(f"\n  {'Rank':<5} {'Variable':<55} {'Media Imp':>10} {'Veces Top5':>10}")
    print(f"  {'-' * 80}")
    for i, (_, row) in enumerate(consensus_df.iterrows()):
        if row['media_importancia'] > 0.01:
            print(f"  {i + 1:<5} {row['variable']:<55} "
                  f"{row['media_importancia']:>10.4f} {int(row['veces_top5']):>10}")

    fig, ax = plt.subplots(figsize=(12, 7))
    top_consensus = consensus_df.head(10)
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(top_consensus)))
    ax.barh(range(len(top_consensus)),
            top_consensus['media_importancia'].values[::-1],
            color=colors)
    ax.set_yticks(range(len(top_consensus)))
    ax.set_yticklabels(top_consensus['variable'].values[::-1], fontsize=9)
    ax.set_xlabel('Importancia Promedio')
    ax.set_title('Consenso entre Modelos — Top 10 Variables más Importantes',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('consenso_features.png', dpi=150, bbox_inches='tight')
    print("\n  Gráfica guardada: consenso_features.png")
    plt.close()

    return consensus_df


def main():
    print("=" * 80)
    print("  ANÁLISIS COMPLETO ML — PREDICCIÓN DOLOR DE CUELLO")
    print("  Entrenamiento y comparación de todos los modelos tradicionales")
    print("=" * 80)

    data = DataLoader()
    data.summary()

    resultados = {}
    modelos_con_fi = {}

    print("\n\n" + "#" * 80)
    print("  1/9  REGRESION LOGISTICA")
    print("#" * 80)
    rl = ModeloRegresionLogistica(data)
    resultados['Regresión Logística'] = rl.run_complete()

    print("\n\n" + "#" * 80)
    print("  2/9  ARBOL DE DECISION")
    print("#" * 80)
    arbol = ModeloArbolDecision(data)
    resultados['Árbol de Decisión'] = arbol.run_complete()
    if arbol.feature_importances:
        modelos_con_fi['Árbol de Decisión'] = arbol.feature_importances

    print("\n\n" + "#" * 80)
    print("  3/9  RANDOM FOREST")
    print("#" * 80)
    rf = ModeloRandomForest(data)
    resultados['Random Forest'] = rf.run_complete()
    if rf.feature_importances:
        modelos_con_fi['Random Forest'] = rf.feature_importances

    print("\n\n" + "#" * 80)
    print("  4/9  SVM")
    print("#" * 80)
    svm = ModeloSVM(data)
    resultados['SVM'] = svm.run_complete()

    print("\n\n" + "#" * 80)
    print("  5/9  KNN")
    print("#" * 80)
    knn = ModeloKNN(data)
    resultados['KNN'] = knn.run_complete()

    print("\n\n" + "#" * 80)
    print("  6/9  NAIVE BAYES")
    print("#" * 80)
    nb = ModeloNaiveBayes(data)
    resultados['Naive Bayes'] = nb.run_complete()

    print("\n\n" + "#" * 80)
    print("  7/9  GRADIENT BOOSTING")
    print("#" * 80)
    gb = ModeloGradientBoosting(data)
    resultados['Gradient Boosting'] = gb.run_complete()
    if gb.feature_importances:
        modelos_con_fi['Gradient Boosting'] = gb.feature_importances

    print("\n\n" + "#" * 80)
    print("  8/9  XGBOOST")
    print("#" * 80)
    xgb = ModeloXGBoost(data)
    resultados['XGBoost'] = xgb.run_complete()
    if xgb.feature_importances:
        modelos_con_fi['XGBoost'] = xgb.feature_importances

    print("\n\n" + "#" * 80)
    print("  9/9  LIGHTGBM")
    print("#" * 80)
    lgbm = ModeloLightGBM(data)
    resultados['LightGBM'] = lgbm.run_complete()
    if lgbm.feature_importances:
        modelos_con_fi['LightGBM'] = lgbm.feature_importances

    df_comparacion = comparar_modelos(resultados, data)
    df_consensus = comparar_feature_importance(modelos_con_fi, data)

    curvas_roc_todos(
        modelos={
            'Regresión Logística': rl,
            'Árbol de Decisión': arbol,
            'Random Forest': rf,
            'SVM': svm,
            'KNN': knn,
            'Naive Bayes': nb,
            'Gradient Boosting': gb,
            'XGBoost': xgb,
            'LightGBM': lgbm,
        },
        data_loader=data
    )

    print("\n\n" + "=" * 80)
    print("  EJECUCIÓN COMPLETADA EXITOSAMENTE")
    print("=" * 80)
    print("  Archivos generados:")
    print("    - resultados_regresion_logistica.png")
    print("    - resultados_rl_coeficientes.png")
    print("    - resultados_arbol_decision.png")
    print("    - resultados_arbol_features.png")
    print("    - resultados_arbol_estructura.png")
    print("    - resultados_random_forest.png")
    print("    - resultados_rf_features.png")
    print("    - resultados_svm.png")
    print("    - resultados_knn.png")
    print("    - resultados_naive_bayes.png")
    print("    - resultados_gradient_boosting.png")
    print("    - resultados_gb_features.png")
    print("    - resultados_xgboost.png")
    print("    - resultados_xgb_features.png")
    print("    - resultados_lightgbm.png")
    print("    - resultados_lgbm_features.png")
    print("    - comparacion_metricas.png")
    print("    - consenso_features.png")
    print("    - curvas_roc_todos.png")


def curvas_roc_todos(modelos: dict, data_loader):
    _, _, _, y_test = data_loader.get_train_test()

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.cm.tab10

    for i, (name, modelo) in enumerate(modelos.items()):
        if modelo.y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, modelo.y_proba)
            auc_val = roc_auc_score(y_test, modelo.y_proba)
            ax.plot(fpr, tpr, color=cmap(i / len(modelos)), lw=2,
                    label=f'{name} (AUC={auc_val:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Aleatorio (AUC=0.500)')
    ax.set_xlabel('Tasa de Falsos Positivos', fontsize=12)
    ax.set_ylabel('Tasa de Verdaderos Positivos', fontsize=12)
    ax.set_title('Curvas ROC — Comparación de Todos los Modelos',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('curvas_roc_todos.png', dpi=150, bbox_inches='tight')
    print("\n  Gráfica guardada: curvas_roc_todos.png")
    plt.close()


if __name__ == '__main__':
    main()












