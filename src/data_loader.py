import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def cargar_y_preprocesar_datos(filepath, strategy_impute='mean', test_size_param=0.25):
    """
    Carga el dataset, imputa valores nulos y escala las características numéricas.
    """
    df = pd.read_csv(filepath)
    
    # Separación de características (X) y variables objetivo (Y)
    features_cols = [c for c in df.columns if c not in ['nota_final', 'aprobado']]
    X = df[features_cols]
    y_reg = df['nota_final']  # Variable continua (Regresión)
    y_cls = df['aprobado']     # Variable discreta (Clasificación)

    # 1. Tratamiento de Valores Nulos en Características
    imputer_x = SimpleImputer(strategy=strategy_impute)
    X_imputed = imputer_x.fit_transform(X)

    # 2. Tratamiento de Valores Nulos en Target de Regresión
    imputer_y = SimpleImputer(strategy='mean')
    y_reg_imputed = imputer_y.fit_transform(y_reg.values.reshape(-1, 1)).ravel()

    # 3. Escalamiento de Características
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # División en conjuntos de Entrenamiento y Prueba
    return train_test_split(
        X_scaled, y_reg_imputed, y_cls, 
        test_size=test_size_param, random_state=42
    )