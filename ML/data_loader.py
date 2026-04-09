import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


class DataLoader:

    COLS_DROP = [
        '¿Usted ha tenido dolor o molestia en el cuello (de color rojo) durante los últimos 6 meses?',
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

    COL_TARGET = '¿Usted ha tenido dolor o molestia en el cuello (de color rojo) durante los últimos 6 meses?'

    def __init__(self, filepath: str = 'Base_postura.xlsx', test_size: float = 0.25, random_state: int = 42):
        self.filepath = filepath
        self.test_size = test_size
        self.random_state = random_state

        self.df = None
        self.X = None
        self.Y = None
        self.feature_names = None
        self.X_scaled = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.imputer = None

        self._load()
        self._preprocess()
        self._split()

    def _load(self):
        self.df = pd.read_excel(self.filepath)
        self.df['Y'] = self.df[self.COL_TARGET].apply(
            lambda x: 1 if str(x).strip().lower() in ['sí', 'si', '1'] else 0
        )

    def _preprocess(self):
        cols_drop = [c for c in self.COLS_DROP if c in self.df.columns]
        self.X = self.df.drop(columns=cols_drop + ['Y']).select_dtypes(include=[np.number])
        self.Y = self.df['Y']
        self.feature_names = list(self.X.columns)

        self.imputer = SimpleImputer(strategy='median')
        X_imp = pd.DataFrame(self.imputer.fit_transform(self.X), columns=self.feature_names)

        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(X_imp)

    def _split(self):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_scaled, self.Y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.Y
        )

    def get_train_test(self):
        return self.X_train, self.X_test, self.y_train, self.y_test

    def get_full_data(self):
        return self.X_scaled, self.Y

    def get_feature_names(self):
        return self.feature_names

    def summary(self):
        print("=" * 60)
        print("RESUMEN DEL DATASET")
        print("=" * 60)
        print(f"  Archivo:            {self.filepath}")
        print(f"  Muestras totales:   {len(self.Y)}")
        print(f"  Features:           {len(self.feature_names)}")
        print(f"  Clase 0 (sin dolor):{(self.Y == 0).sum()}")
        print(f"  Clase 1 (con dolor):{(self.Y == 1).sum()}")
        print(f"  Ratio desbalance:   {(self.Y == 0).sum() / (self.Y == 1).sum():.1f}:1")
        print(f"  Train size:         {len(self.y_train)}")
        print(f"  Test size:          {len(self.y_test)}")
        print(f"  Features usados:")
        for f in self.feature_names:
            print(f"    - {f}")
        print("=" * 60)

