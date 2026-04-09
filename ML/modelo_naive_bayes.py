import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from data_loader import DataLoader
from base_model import BaseModel


class ModeloNaiveBayes(BaseModel):

    def __init__(self, data_loader):
        super().__init__(data_loader, "Naive Bayes (Gaussian)")
        self.model = GaussianNB()
        self.best_params = None

    def hyperparameter_tuning(self):
        print(f"\n{'=' * 60}")
        print("  NAIVE BAYES — Búsqueda de Hiperparámetros (GridSearchCV)")
        print(f"{'=' * 60}")

        param_grid = {
            'var_smoothing': np.logspace(-12, -1, 50)
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(
            GaussianNB(),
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

    def run_complete(self):
        print("\n" + "#" * 60)
        print("#  EJECUCIÓN COMPLETA: NAIVE BAYES")
        print("#" * 60)

        self.train()
        self.evaluate()
        self.hyperparameter_tuning()
        self.evaluate()
        self.plot_results(save_path='resultados_naive_bayes.png')

        return self.get_metrics()


if __name__ == '__main__':
    data = DataLoader()
    data.summary()
    modelo = ModeloNaiveBayes(data)
    modelo.run_complete()

