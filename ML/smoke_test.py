import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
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

d = DataLoader()
models = [
    ('RL', ModeloRegresionLogistica(d)),
    ('AD', ModeloArbolDecision(d)),
    ('RF', ModeloRandomForest(d)),
    ('SVM', ModeloSVM(d)),
    ('KNN', ModeloKNN(d)),
    ('NB', ModeloNaiveBayes(d)),
    ('GB', ModeloGradientBoosting(d)),
    ('XGB', ModeloXGBoost(d)),
    ('LGBM', ModeloLightGBM(d)),
]
for name, m in models:
    m.train()
    metrics = m.evaluate()
    print(f'  >> {name} OK: AUC={metrics["auc_roc"]:.3f}')
print('TODOS LOS MODELOS OK')

