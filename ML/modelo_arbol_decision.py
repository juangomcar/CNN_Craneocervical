import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from data_loader import DataLoader
from base_model import BaseModel


class ModeloArbolDecision(BaseModel):

    def __init__(self, data_loader):
        super().__init__(data_loader, "Árbol de Decisión")
        self.model = DecisionTreeClassifier(
            random_state=42,
            class_weight='balanced'
        )
        self.best_params = None
        self.feature_importances = None

    def hyperparameter_tuning(self):
        print(f"\n{'=' * 60}")
        print("  ÁRBOL DE DECISIÓN — Búsqueda de Hiperparámetros (GridSearchCV)")
        print(f"{'=' * 60}")

        param_grid = {
            'max_depth': [2, 3, 4, 5, 6, 7, 8, 10, None],
            'min_samples_split': [2, 3, 5, 10, 15],
            'min_samples_leaf': [1, 2, 3, 5, 10],
            'criterion': ['gini', 'entropy'],
            'max_features': ['sqrt', 'log2', None],
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(
            DecisionTreeClassifier(random_state=42, class_weight='balanced'),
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
        print("  ÁRBOL DE DECISIÓN — Importancia de Variables")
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
            if imp > 0:
                print(f"  {i + 1:<5} {name:<55} {imp:>12.4f}")

        significant = [(n, v) for n, v in self.feature_importances if v > 0.05]
        print(f"\n  Variables significativas (importancia > 0.05): {len(significant)}")
        for name, imp in significant:
            print(f"    * {name} ({imp:.4f})")

        return self.feature_importances

    def plot_tree_structure(self, save_path=None):
        feature_names = self.data.get_feature_names()
        fig, ax = plt.subplots(figsize=(24, 12))
        max_depth_display = min(self.model.get_depth(), 4)
        plot_tree(
            self.model,
            feature_names=feature_names,
            class_names=['Sin dolor', 'Con dolor'],
            filled=True,
            rounded=True,
            ax=ax,
            max_depth=max_depth_display,
            fontsize=8,
            proportion=True
        )
        ax.set_title(f'Árbol de Decisión (mostrando {max_depth_display} niveles)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Gráfica del árbol guardada en: {save_path}")
        plt.show()

    def print_tree_rules(self):
        feature_names = self.data.get_feature_names()
        rules = export_text(self.model, feature_names=feature_names, max_depth=5)
        print(f"\n{'=' * 60}")
        print("  REGLAS DEL ÁRBOL DE DECISIÓN")
        print(f"{'=' * 60}")
        print(rules)

    def plot_feature_importance(self, save_path=None):
        importances = self.model.feature_importances_
        feature_names = self.data.get_feature_names()
        mask = importances > 0
        indices = np.argsort(importances[mask])

        fig, ax = plt.subplots(figsize=(10, 6))
        names_plot = [feature_names[i] for i in np.where(mask)[0][indices]]
        imp_plot = importances[mask][indices]
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(names_plot)))
        ax.barh(range(len(names_plot)), imp_plot, color=colors)
        ax.set_yticks(range(len(names_plot)))
        ax.set_yticklabels(names_plot, fontsize=9)
        ax.set_xlabel('Importancia (Gini)')
        ax.set_title('Árbol de Decisión — Variables Utilizadas', fontsize=13, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Gráfica guardada en: {save_path}")
        plt.show()

    def run_complete(self):
        print("\n" + "#" * 60)
        print("#  EJECUCIÓN COMPLETA: ÁRBOL DE DECISIÓN")
        print("#" * 60)

        self.train()
        self.evaluate()
        self.hyperparameter_tuning()
        self.evaluate()
        self.feature_importance_analysis()
        self.print_tree_rules()
        self.plot_results(save_path='resultados_arbol_decision.png')
        self.plot_feature_importance(save_path='resultados_arbol_features.png')
        self.plot_tree_structure(save_path='resultados_arbol_estructura.png')

        return self.get_metrics()


if __name__ == '__main__':
    data = DataLoader()
    data.summary()
    modelo = ModeloArbolDecision(data)
    modelo.run_complete()


