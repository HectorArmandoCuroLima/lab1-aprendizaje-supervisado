from src.data_loader import cargar_y_preprocesar_datos
from src.regression_model import RegresorNotas
from src.classification_model import ClasificadorAprobacion

def main():
    print("============================================")
    print(" PIPELINE MODULAR DE APRENDIZAJE SUPERVISADO")
    print("============================================")

    # 1. Preprocesamiento de Datos
    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = \
        cargar_y_preprocesar_datos('data/dataset_supervisado.csv')

    # 2. Tarea 1: Regresión Lineal
    print("\n[1] Ejecutando Modelo de Regresión Lineal...")
    regresor = RegresorNotas()
    regresor.entrenar(X_train, y_reg_train)
    mse, rmse, r2, _ = regresor.evaluar(X_test, y_reg_test)
    print(f"-> Mean Squared Error (MSE): {mse:.4f}")
    print(f"-> Root MSE (RMSE):          {rmse:.4f}")
    print(f"-> R2 Score:                 {r2:.4f}")

    # 3. Tarea 2: Clasificación Logística
    print("\n[2] Ejecutando Modelo de Clasificación Logística...")
    clasificador = ClasificadorAprobacion(tipo_modelo='logistic')
    clasificador.entrenar(X_train, y_cls_train)
    acc, cm, _ = clasificador.evaluar(X_test, y_cls_test)
    print(f"-> Accuracy (Precisión):     {acc*100:.2f}%")
    print(f"-> Matriz de Confusión:\n{cm}")
    print("\n============================================")

if __name__ == "__main__":
    main()