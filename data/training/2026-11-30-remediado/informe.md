# Remediación del dataset de Norte de Quito

**LISTO PARA COLAB**

El maestro reúne 1168 viviendas verificadas. El corte anterior contenía 1689 filas, incluidas las 63 de la franja sur. El inventario reproduce 636 precios norteños concordantes con captura propia. El anexo separa las 63 filas históricas del sur. El ledger concilia 17589 entradas. [Resumen cuantitativo](auditoria/resumen_ejecutivo.json)

Se reexaminaron las fichas de las nueve fuentes con el agente del proyecto, una solicitud concurrente por dominio y un intervalo mínimo configurado de 2 segundos. SQLite registra las respuestas y los eventos que vinculan una redirección con su ficha canónica. La base sellada conserva atributos tipados, marcas de revisión, metadatos e identificadores. Las descripciones, contactos, fotos y HTML de las páginas quedaron fuera de los artefactos. [Embudo por fuente](auditoria/embudo_fuentes.csv) · [Corridas](auditoria/corridas.csv)

La selección revisó la captura más reciente por identidad y contrastó procedencia, operación, precio y metrajes. Se admitieron parroquias completas al norte cuando la ficha daba evidencia inequívoca y faltaba un pin individual fiable. Los conflictos entre dos parroquias íntegramente al norte conservan la parroquia nula si persiste la ambigüedad. Las distancias se derivaron solo con pines individuales. [Casos prioritarios](auditoria/casos_prioritarios.csv)

Se revisaron pares por identidad, proximidad, metraje y similitud textual. Los casos inciertos quedaron separados antes de partir. Los grupos de edificio requieren evidencia directa entre los miembros. Del componente histórico de 95 viviendas, 45 quedan representadas en 45 grupos del nuevo corte. [Decisiones de pares](auditoria/pares_decisiones.csv) · [Componente histórico](auditoria/grupo_historico_95.csv)

La asignación usa semilla 20261125, grupos completos y cuantiles de precio dentro de cada tipo de vivienda. Los grupos históricos elegibles de test conservan su papel. Los grupos nuevos de test carecen de vínculo con viviendas de desarrollo o con anuncios previamente explorados según la evidencia disponible. [Estratos](auditoria/estratos_split.csv)

El Parquet conserva los nulos para el ajuste de transformaciones por fold dentro de Pipeline. La densidad de precio se describe en un diagnóstico de train y queda fuera del maestro y de la lista blanca. La criba de privacidad inspecciona contactos y marcado detectables. La verificación de nombres implícitos depende del contexto del enlace público. La cobertura de cada portal depende de los catálogos y los campos publicados. [Diagnóstico USD/m²](auditoria/diagnostico_usd_m2_train.json) · [Contrato](colab_handoff.json) · [Validación](auditoria/validacion.json)
