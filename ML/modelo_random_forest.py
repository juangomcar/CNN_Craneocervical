import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from data_loader import DataLoader
from base_model import BaseModel


class ModeloRandomForest(BaseModel):

    def __init__(self, data_loader):
        super().__init__(data_loader, "Random Forest")
        self.model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        self.best_params = None
        self.feature_importances = None

    def hyperparameter_tuning(self):
        print(f"\n{'=' * 60}")
        print("  RANDOM FOREST — Búsqueda de Hiperparámetros (GridSearchCV)")
        print(f"{'=' * 60}")

        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2'],
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(
            RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1),
            param_grid,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1,
            refit=True
        )

        X_train, _, y_train, _ = self.data.get_train_test()
        grid.fit(X_train, y_train)

        self.best_params = grid.best_params_
        self.best_model = grid.best_estimator_
        self.model = self.best_model

        print(f"\n  Mejores hiperparámetros encontrados:")
        for k, v in self.best_params.items():
            print(f"    {k}: {v}")
        print(f"  Mejor AUC-ROC (CV): {grid.best_score_:.3f}")

        self.y_pred = self.model.predict(self.data.X_test)
        self.y_proba = self.model.predict_proba(self.data.X_test)[:, 1]

        return self.best_params

    def feature_importance_analysis(self):
        print(f"\n{'=' * 60}")
        print("  RANDOM FOREST — Importancia de Variables")
        print(f"{'=' * 60}")

        importances = self.model.feature_importances_
        feature_names = self.data.get_feature_names()
        indices = np.argsort(importances)[::-1]

        self.feature_importances = []
        print(f"\n  {'Rank':<5} {'Variable':<55} {'Importancia':>12}")
        print(f"  {'-' * 72}")
        for i, idx in enumerate(indices):
            imp = importances[idx]
            name = feature_names[idx]
            self.feature_importances.append((name, imp))
            print(f"  {i + 1:<5} {name:<55} {imp:>12.4f}")

        cumulative = np.cumsum(importances[indices])
        n_95 = np.searchsorted(cumulative, 0.95) + 1
        print(f"\n  Variables necesarias para explicar 95% de la varianza: {n_95}")
        print(f"  Variables significativas (importancia > 0.05):")
        for name, imp in self.feature_importances:
            if imp > 0.05:
                print(f"    * {name} ({imp:.4f})")

        return self.feature_importances

    def plot_feature_importance(self, save_path=None):
        importances = self.model.feature_importances_
        feature_names = self.data.get_feature_names()
        indices = np.argsort(importances)[::-1][:15]

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        fig.suptitle('Random Forest — Análisis de Variables', fontsize=14, fontweight='bold')

        names_sorted = [feature_names[i] for i in indices]
        imp_sorted = importances[indices]
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(indices)))
        axes[0].barh(range(len(indices)), imp_sorted[::-1], color=colors[::-1])
        axes[0].set_yticks(range(len(indices)))
        axes[0].set_yticklabels(names_sorted[::-1], fontsize=9)
        axes[0].set_xlabel('Importancia (Gini)')
        axes[0].set_title('Top 15 Variables más Importantes')

        cumulative = np.cumsum(importances[np.argsort(importances)[::-1]])
        axes[1].plot(range(1, len(cumulative) + 1), cumulative, 'b-o', markersize=4)
        axes[1].axhline(y=0.95, color='r', linestyle='--', label='95% varianza explicada')
        axes[1].set_xlabel('Número de Variables')
        axes[1].set_ylabel('Importancia Acumulada')
        axes[1].set_title('Importancia Acumulada')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Gráfica guardada en: {save_path}")
        plt.show()

    def run_complete(self):
        print("\n" + "#" * 60)
        print("#  EJECUCIÓN COMPLETA: RANDOM FOREST")
        print("#" * 60)

        self.train()
        self.evaluate()
        self.hyperparameter_tuning()
        self.evaluate()
        self.feature_importance_analysis()
        self.plot_results(save_path='resultados_random_forest.png')
        self.plot_feature_importance(save_path='resultados_rf_features.png')

        return self.get_metrics()


if __name__ == '__main__':
    data = DataLoader()
    data.summary()
    modelo = ModeloRandomForest(data)
    modelo.run_complete()



