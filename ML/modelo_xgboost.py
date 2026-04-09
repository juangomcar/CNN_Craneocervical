import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from data_loader import DataLoader
from base_model import BaseModel


class ModeloXGBoost(BaseModel):

    def __init__(self, data_loader):
        super().__init__(data_loader, "XGBoost")
        n_pos = (data_loader.Y == 1).sum()
        n_neg = (data_loader.Y == 0).sum()
        self.model = XGBClassifier(
            n_estimators=200,
            random_state=42,
            scale_pos_weight=n_neg / n_pos,
            eval_metric='logloss',
            use_label_encoder=False
        )
        self.best_params = None
        self.feature_importances = None

    def hyperparameter_tuning(self):
        print(f"\n{'=' * 60}")
        print("  XGBOOST — Búsqueda de Hiperparámetros (GridSearchCV)")
        print(f"{'=' * 60}")

        n_pos = (self.data.Y == 1).sum()
        n_neg = (self.data.Y == 0).sum()

        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [2, 3, 5],
            'learning_rate': [0.01, 0.05, 0.1],
            'min_child_weight': [1, 3],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(
            XGBClassifier(
                random_state=42,
                scale_pos_weight=n_neg / n_pos,
                eval_metric='logloss',
                use_label_encoder=False
            ),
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
        print("  XGBOOST — Importancia de Variables")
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

        return self.feature_importances

    def plot_feature_importance(self, save_path=None):
        importances = self.model.feature_importances_
        feature_names = self.data.get_feature_names()
        indices = np.argsort(importances)[::-1][:15]

        fig, ax = plt.subplots(figsize=(10, 6))
        names_sorted = [feature_names[i] for i in indices]
        imp_sorted = importances[indices]
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(indices)))
        ax.barh(range(len(indices)), imp_sorted[::-1], color=colors[::-1])
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels(names_sorted[::-1], fontsize=9)
        ax.set_xlabel('Importancia')
        ax.set_title('XGBoost — Top 15 Variables', fontsize=13, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Gráfica guardada en: {save_path}")
        plt.show()

    def run_complete(self):
        print("\n" + "#" * 60)
        print("#  EJECUCIÓN COMPLETA: XGBOOST")
        print("#" * 60)

        self.train()
        self.evaluate()
        self.hyperparameter_tuning()
        self.evaluate()
        self.feature_importance_analysis()
        self.plot_results(save_path='resultados_xgboost.png')
        self.plot_feature_importance(save_path='resultados_xgb_features.png')

        return self.get_metrics()


if __name__ == '__main__':
    data = DataLoader()
    data.summary()
    modelo = ModeloXGBoost(data)
    modelo.run_complete()

