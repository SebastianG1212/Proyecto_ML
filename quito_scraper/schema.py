"""Esquema único de las exportaciones normalizada y consolidada."""

import pyarrow as pa

# nombre | tipo | unidad | procedencia / interpretación
SPEC = """
internal_id|str||Clave de captura de la URL durante una corrida
listing_id|str||Clave reproducible del anuncio por portal y URL canónica
source|str||Código del portal del anuncio representativo
source_listing_id|str||Identificador nativo mostrado por el portal
url|str||URL solicitada para obtener esta captura
canonical_url|str||URL estable declarada por la ficha sin seguimiento
scraped_at_utc|str|ISO 8601 UTC|Hora de persistencia de la captura
scraped_at_local|str|ISO 8601 UTC-05|Hora local equivalente en America/Guayaquil
published_at|str|ISO 8601|Fecha de publicación declarada
updated_at|str|ISO 8601|Última modificación declarada
run_id|str||Identificador de la ejecución que leyó la ficha
search_query_id|str||Consulta de descubrimiento asociada a la captura
extractor_version|str||Versión de la extracción
extraction_status|str||Completa si dispone de título, tipo, operación, precio, área y dormitorios
content_hash|str||Huella SHA-256 truncada del contenido inmobiliario saneado
title|str||Título de la ficha con eliminación de cláusulas de contacto
description|str||Descripción publicada saneada antes de persistir
property_type_raw|str||Categoría literal publicada
property_type|str||Categoría interpretada de la ficha
operation_raw|str||Transacción literal de la ficha
operation|str||Operación interpretada
price_raw|str||Importe o etiqueta original de oferta
price_usd|float|USD|Precio total vigente de venta identificable
price_currency|str||Moneda explícita o indicada por el símbolo y contexto ecuatoriano
price_qualifier|str||Naturaleza del precio publicado
construction_area_raw|str||Evidencia textual de superficie construida
usable_area_raw|str||Evidencia textual de superficie útil o habitable
construction_m2|float|m²|Superficie de construcción declarada explícitamente
land_area_raw|str||Evidencia textual de superficie de lote
land_m2|float|m²|Superficie de terreno explícitamente identificada
total_area_raw|str||Superficie global publicada sin desglose
total_m2|float|m²|Superficie total o genérica anunciada; puede incluir anexos
usable_area_m2|float|m²|Superficie útil o habitable explícita
terrace_area_m2|float|m²|Superficie explícita de terraza
patio_area_m2|float|m²|Superficie explícita de patio
storage_area_m2|float|m²|Superficie explícita de bodega
parking_area_m2|float|m²|Superficie explícita de parqueo
bedrooms|int|habitaciones|Dormitorios declarados
bathrooms|float|baños|Número de baños declarado; puede incluir fracción publicada
half_bathrooms|int|medios baños|Cantidad explícita de medios baños; no se suma al total publicado
parking_spaces|int|plazas|Estacionamientos de la unidad
age_raw|str||Expresión de antigüedad o año de la fuente
age_years|int|años|Antigüedad declarada o diferencia con el año de referencia
construction_year|int|año|Año de construcción publicado
floors|int|pisos|Número de plantas de la unidad, si está identificado
property_condition|str||Estado anunciado de construcción o estreno
hoa_monthly_usd|float|USD/mes|Alícuota mensual indicada de forma separada
province|str||Provincia publicada
city|str||Ciudad publicada
parish|str||Parroquia urbana identificada por polígono o texto inequívoco
sector_raw|str||Sector literal publicado por el portal
sector_normalized|str||Barrio reconocido por alias o parroquia de respaldo
neighborhood|str||Barrio publicado por el portal si está identificado
latitude|float|grados|Latitud del pin publicado en WGS84
longitude|float|grados|Longitud del pin publicado en WGS84
location_status|str||Decisión geográfica según la línea de La Y y las parroquias urbanas
location_confidence|str||Grado cualitativo de evidencia de ubicación
location_evidence|str||Motivo espacial y texto de ubicación originales relevantes
location_precision|str||Granularidad de la asignación publicada
features_json|str|JSON|Atributos adicionales explícitos de la ficha
missing_fields|str|JSON|Campos inmobiliarios principales desconocidos
quality_flags|str|JSON|Advertencias de calidad o contradicciones
validation_errors|str|JSON|Regla que detuvo la inclusión
classification_confidence|str||Grado cualitativo de evidencia del tipo y operación
inclusion_status|str||Estado de inclusión en la etapa de validación
exclusion_reason|str||Primera causa de exclusión o revisión pendiente
property_id|str||Clave del grupo de anuncios que representa un inmueble
duplicate_group_id|str||Clave del grupo con más de un anuncio confirmado
is_representative|bool||Indica el anuncio seleccionado para el inmueble
member_listing_ids|str|JSON|Anuncios originales del inmueble consolidado
source_prices_json|str|JSON|Importes publicados por cada anuncio del grupo
"""
AMENITIES = {
    "gated": "conjunto privado",
    "security_24h": "seguridad 24 horas",
    "garden": "jardín",
    "patio": "patio",
    "terrace": "terraza",
    "balcony": "balcón",
    "storage": "bodega",
    "communal_area": "área comunal",
    "elevator": "ascensor",
    "pool": "piscina",
    "gym": "gimnasio",
    "green_areas": "áreas verdes",
    "furnished": "amoblado",
}
FIELDS = {
    k: (typ, unit, definition)
    for k, typ, unit, definition in (line.split("|") for line in SPEC.strip().splitlines())
}
FIELDS.update({k: ("bool", "", "Presencia explícita de " + v) for k, v in AMENITIES.items()})
ARROW = pa.schema(
    [
        (k, {"str": pa.string(), "float": pa.float64(), "int": pa.int64(), "bool": pa.bool_()}[v[0]])
        for k, v in FIELDS.items()
    ]
)
FINAL_ONLY = {
    "property_id",
    "duplicate_group_id",
    "is_representative",
    "member_listing_ids",
    "source_prices_json",
}
CORE = (
    "price_usd",
    "construction_m2",
    "land_m2",
    "total_m2",
    "bedrooms",
    "bathrooms",
    "parking_spaces",
    "age_years",
)
