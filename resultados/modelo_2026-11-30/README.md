# Resultados del corte del 30 de noviembre

Esta carpeta conserva la evaluación del primer modelo. El archivo [metricas_test.json](metricas_test.json) corresponde a ese corte.

Para consultar el ensamble final, se abre las [métricas de validación por fold](../../modelado/resultados/final/cv_metricas_por_fold.csv) y selecciona las filas con `modelo = final`. El promedio de sus 100 valores de MAPE es 16,62 %. Las [métricas de prueba](../../modelado/resultados/final/metricas_prueba.json) están en la entrada `metricas.final` y corresponden a 186 viviendas.
