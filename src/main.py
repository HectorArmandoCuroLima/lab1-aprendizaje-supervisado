import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data_loader import cargar_y_preprocesar_datos
from src.regression_model import RegresorNotas
from src.classification_model import ClasificadorAprobacion

def main():
    dataset_path = 'data/student_performance_large.csv'
    
    print("==========================================================")
    print("      EXPERIMENTACIÓN MASIVA (PARTE 2 - 1000 REGISTROS)   ")
    print("==========================================================\n")

    # ----------------------------------------------------
    # TAREA 1 & 2: EXPERIMENTO DE REGRESIÓN (IMPUTACIÓN Y TEST SIZE)
    # ----------------------------------------------------
    print("--- TAREA 1 & 2: EXPERIMENTO DE REGRESIÓN ---")
    
    configuraciones = [
        ("Media", "mean", 0.20),
        ("Media", "mean", 0.50),
        ("Mediana", "median", 0.20),
        ("Mediana", "median", 0.50),
    ]

    print(f"{'Imputación':<10} | {'Test Size':<10} | {'MSE':<10} | {'RMSE':<10} | {'R2 Score':<10}")
    print("-" * 60)

    for imp_nombre, imp_strat, t_size in configuraciones:
        X_tr, X_te, y_r_tr, y_r_te, _, _ = cargar_y_preprocesar_datos(
            dataset_path, strategy_impute=imp_strat, test_size_param=t_size
        )
        reg = RegresorNotas()
        reg.entrenar(X_tr, y_r_tr)
        mse, rmse, r2, _ = reg.evaluar(X_te, y_r_te)
        print(f"{imp_nombre:<10} | {t_size:<10.2f} | {mse:<10.4f} | {rmse:<10.4f} | {r2:<10.4f}")

    # ----------------------------------------------------
    # TAREA 3: EXPERIMENTO COMPARATIVO DE CLASIFICACIÓN
    # ----------------------------------------------------
    print("\n--- TAREA 3: EXPERIMENTO DE CLASIFICACIÓN (Test Size = 0.25) ---")
    X_tr, X_te, _, _, y_c_tr, y_c_te = cargar_y_preprocesar_datos(
        dataset_path, strategy_impute='mean', test_size_param=0.25
    )

    for modelo in ['logistic', 'tree']:
        nombre_m = "Regresión Logística" if modelo == 'logistic' else "Árbol de Decisión"
        clf = ClasificadorAprobacion(tipo_modelo=modelo)
        clf.entrenar(X_tr, y_c_tr)
        acc, cm, _ = clf.evaluar(X_te, y_c_te)
        
        print(f"\nModelo: {nombre_m}")
        print(f"-> Accuracy: {acc*100:.2f}%")
        print(f"-> Matriz de Confusión:\n{cm}")

if __name__ == "__main__":
    main()