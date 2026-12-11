#!/bin/bash
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Recorre con el raspador los catálogos encolados de iCasas, Doomos y TuPropiedad, deteniéndose si queda poco espacio en disco"
# Tercera tanda (11/12/2026): recorre los catálogos encolados con enqueue_11.py.
# Ejecutar desde la raíz del repositorio. Se detiene si queda menos de 1 GB libre en disco.
# Si la red usa un proxy con certificado propio, exporta REQUESTS_CA_BUNDLE antes de correrlo.
set -u
mkdir -p logs/2026-12-11
for s in icasas doomos tupropiedad; do
  free=$(df --output=avail -k . | tail -1)
  if [ "$free" -lt 1048576 ]; then echo "STOP disco $free KB"; exit 1; fi
  echo "== $s $(date -u +%H:%M:%S)"
  python -m quito_scraper crawl --source "$s" --mode full --max-pages 40 --limit 300 > "logs/2026-12-11/crawl_$s.log" 2>&1
  echo "fin $s rc=$? $(date -u +%H:%M:%S)"
done
