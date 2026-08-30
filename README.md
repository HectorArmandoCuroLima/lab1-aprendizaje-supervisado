# Laboratorio 2: Aprendizaje Supervisado y Preprocesamiento Modular

## Respuestas al Cuestionario Final

### 1. ¿Cómo afectó la imputación por mediana comparada con la media en el rendimiento final de los modelos?
El impacto entre la media y la mediana fue mínimo debido a que los datos generados siguen distribuciones uniformes sin presencia severa de valores atípicos (outliers) extremos. Ambas estrategias arrojaron valores muy similares en métricas como MSE y R2 Score.

### 2. ¿Qué modelo obtuvo mejor rendimiento en la tarea de clasificación? ¿El Árbol de Decisión o la Regresión Logística? Explique por qué.
La Regresión Logística suele obtener un rendimiento superior o más estable en este dataset sintético, ya que la regla subyacente para definir la variable `aprobado` depende de una combinación lineal directa de las características. La Regresión Logística modela fronteras de decisión lineales eficientemente sin sobreajustarse.

### 3. ¿Por qué es crítico escalar las variables de entrada (StandardScaler) antes de entrenar un algoritmo como la Regresión Logística?
Es crítico porque la Regresión Logística calcula combinaciones lineales de las entradas. Si las variables tienen escalas muy dispares (ej. horas de estudio entre 1-30 vs. asistencia entre 50-100%), los rangos mayores dominarán los gradientes durante la optimización, distorsionando la importancia de cada característica.

### 4. Si aumentamos la cantidad de datos en el conjunto de prueba (test_size = 0.5), ¿qué sucede con el rendimiento del modelo?
Al aumentar `test_size` a 0.5, reducimos la cantidad de datos disponibles para el entrenamiento al 50%. Esto causa una ligera degradación en el R2 Score e incrementa la varianza del modelo debido a un entrenamiento con menor representatividad de datos.