import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold


class BaseModel:

    def __init__(self, data_loader, model_name: str):
        self.data = data_loader
        self.model_name = model_name
        self.model = None
        self.best_model = None
        self.y_pred = None
        self.y_proba = None
        self.metrics = {}
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def train(self):
        X_train, X_test, y_train, y_test = self.data.get_train_test()
        self.model.fit(X_train, y_train)
        self.y_pred = self.model.predict(X_test)
        if hasattr(self.model, 'predict_proba'):
            self.y_proba = self.model.predict_proba(X_test)[:, 1]
        else:
            self.y_proba = self.model.decision_function(X_test)

    def evaluate(self):
        _, _, _, y_test = self.data.get_train_test()
        X_full, Y_full = self.data.get_full_data()

        acc = accuracy_score(y_test, self.y_pred)
        auc = roc_auc_score(y_test, self.y_proba)
        f1 = f1_score(y_test, self.y_pred)
        prec = precision_score(y_test, self.y_pred)
        rec = recall_score(y_test, self.y_pred)

        cv_auc = cross_val_score(self.model, X_full, Y_full, cv=self.cv, scoring='roc_auc')
        cv_acc = cross_val_score(self.model, X_full, Y_full, cv=self.cv, scoring='accuracy')

        self.metrics = {
            'accuracy': acc,
            'auc_roc': auc,
            'f1_score': f1,
            'precision': prec,
            'recall': rec,
            'cv_auc_mean': cv_auc.mean(),
            'cv_auc_std': cv_auc.std(),
            'cv_acc_mean': cv_acc.mean(),
            'cv_acc_std': cv_acc.std(),
        }

        print(f"\n{'=' * 60}")
        print(f"  {self.model_name}")
        print(f"{'=' * 60}")
        print(f"  Accuracy:  {acc * 100:.1f}%")
        print(f"  AUC-ROC:   {auc:.3f}")
        print(f"  F1-Score:  {f1:.3f}")
        print(f"  Precision: {prec:.3f}")
        print(f"  Recall:    {rec:.3f}")
        print(f"\n  Cross Validation (5 folds):")
        print(f"    AUC promedio:      {cv_auc.mean():.3f} (+/- {cv_auc.std():.3f})")
        print(f"    Accuracy promedio: {cv_acc.mean():.3f} (+/- {cv_acc.std():.3f})")
        print(f"\n{classification_report(y_test, self.y_pred, target_names=['Sin dolor', 'Con dolor'])}")

        return self.metrics

    def plot_results(self, save_path=None):
        _, _, _, y_test = self.data.get_train_test()

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle(f'{self.model_name} — Predicción Dolor de Cuello', fontsize=14, fontweight='bold')

        cm = confusion_matrix(y_test, self.y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Sin dolor', 'Con dolor'],
                    yticklabels=['Sin dolor', 'Con dolor'],
                    ax=axes[0], cbar=False, annot_kws={'size': 14})
        axes[0].set_title('Matriz de Confusión')
        axes[0].set_ylabel('Real')
        axes[0].set_xlabel('Predicho')

        fpr, tpr, _ = roc_curve(y_test, self.y_proba)
        axes[1].plot(fpr, tpr, color='steelblue', lw=2,
                     label=f'AUC = {roc_auc_score(y_test, self.y_proba):.3f}')
        axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
        axes[1].fill_between(fpr, tpr, alpha=0.1, color='steelblue')
        axes[1].set_xlabel('Falsos Positivos')
        axes[1].set_ylabel('Verdaderos Positivos')
        axes[1].set_title('Curva ROC')
        axes[1].legend()

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Gráfica guardada en: {save_path}")
        plt.show()

    def get_metrics(self):
        return self.metrics

