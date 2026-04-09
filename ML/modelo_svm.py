from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from data_loader import DataLoader
from base_model import BaseModel


class ModeloSVM(BaseModel):

    def __init__(self, data_loader):
        super().__init__(data_loader, "Support Vector Machine (SVM)")
        self.model = SVC(
            kernel='rbf',
            random_state=42,
            class_weight='balanced',
            probability=True
        )
        self.best_params = None

    def hyperparameter_tuning(self):
        print(f"\n{'=' * 60}")
        print("  SVM — Búsqueda de Hiperparámetros (GridSearchCV)")
        print(f"{'=' * 60}")

        param_grid = {
            'C': [0.01, 0.1, 1, 10, 100],
            'kernel': ['rbf', 'linear', 'poly'],
            'gamma': ['scale', 'auto', 0.01, 0.1, 1],
        }

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(
            SVC(random_state=42, class_weight='balanced', probability=True),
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
        print("#  EJECUCIÓN COMPLETA: SVM")
        print("#" * 60)

        self.train()
        self.evaluate()
        self.hyperparameter_tuning()
        self.evaluate()
        self.plot_results(save_path='resultados_svm.png')

        return self.get_metrics()


if __name__ == '__main__':
    data = DataLoader()
    data.summary()
    modelo = ModeloSVM(data)
    modelo.run_complete()


