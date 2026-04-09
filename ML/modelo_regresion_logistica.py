import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import matplotlib.pyplot as plt

from data_loader import DataLoader
from base_model import BaseModel


class ModeloRegresionLogistica(BaseModel):

    def __init__(self, data_loader):
        super().__init__(data_loader, "Regresión Logística")
        self.model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced'
        )
        self.best_params = None

    def hyperparameter_tuning(self):
        print(f"\n{'=' * 60}")
        print("  REGRESIÓN LOGÍSTICA — Búsqueda de Hiperparámetros")
        print(f"{'=' * 60}")

        param_grid = {
            'C': [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga'],
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(
            LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'),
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

        print(f"\n  Mejores hiperparámetros:")
        for k, v in self.best_params.items():
            print(f"    {k}: {v}")
        print(f"  Mejor AUC-ROC (CV): {grid.best_score_:.3f}")

        self.y_pred = self.model.predict(self.data.X_test)
        self.y_proba = self.model.predict_proba(self.data.X_test)[:, 1]

        return self.best_params

    def feature_importance_analysis(self):
        print(f"\n{'=' * 60}")
        print("  REGRESIÓN LOGÍSTICA — Coeficientes del Modelo")
        print(f"{'=' * 60}")

        coefs = self.model.coef_[0]
        feature_names = self.data.get_feature_names()
        indices = np.argsort(np.abs(coefs))[::-1]

        print(f"\n  {'Rank':<5} {'Variable':<55} {'Coeficiente':>12}")
        print(f"  {'-' * 72}")
        for i, idx in enumerate(indices):
            print(f"  {i + 1:<5} {feature_names[idx]:<55} {coefs[idx]:>12.4f}")

    def plot_coefficients(self, save_path=None):
        coefs = self.model.coef_[0]
        feature_names = self.data.get_feature_names()
        indices = np.argsort(np.abs(coefs))[::-1][:10]

        names = [feature_names[i] for i in indices]
        vals = coefs[indices]

        fig, ax = plt.subplots(figsize=(10, 6))
        sorted_idx = np.argsort(vals)
        colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in vals[sorted_idx]]
        ax.barh([names[i] for i in sorted_idx], vals[sorted_idx], color=colors)
        ax.axvline(x=0, color='black', linewidth=0.8)
        ax.set_xlabel('Coeficiente')
        ax.set_title('Regresión Logística — Top 10 Variables\n(rojo=aumenta riesgo, verde=protege)',
                      fontsize=12, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Gráfica guardada en: {save_path}")
        plt.show()

    def run_complete(self):
        print("\n" + "#" * 60)
        print("#  EJECUCIÓN COMPLETA: REGRESIÓN LOGÍSTICA")
        print("#" * 60)

        self.train()
        self.evaluate()
        self.hyperparameter_tuning()
        self.evaluate()
        self.feature_importance_analysis()
        self.plot_results(save_path='resultados_regresion_logistica.png')
        self.plot_coefficients(save_path='resultados_rl_coeficientes.png')

        return self.get_metrics()


if __name__ == '__main__':
    data = DataLoader()
    data.summary()
    modelo = ModeloRegresionLogistica(data)
    modelo.run_complete()

