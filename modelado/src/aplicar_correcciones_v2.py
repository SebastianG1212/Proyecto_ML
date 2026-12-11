"""Aplica un registro de correcciones (acepta campos de texto como area_principal_origen).
Uso: python modelado/src/aplicar_correcciones_v2.py base.csv registro.csv salida.csv"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Igual que aplicar_correcciones, pero aceptando columnas de texto como area_principal_origen"
import sys, pandas as pd, numpy as np
base, log, out = sys.argv[1:4]
d = pd.read_csv(base); c = pd.read_csv(log)
for r in c.itertuples():
    m = d.property_id.eq(r.property_id)
    assert m.sum() == 1 and d.loc[m, "split"].item() == "train", r.property_id
    old = d.loc[m, r.campo].item()
    if r.campo in ('area_principal_origen','property_condition','property_type'):
        assert str(old) == str(r.valor_anterior); d.loc[m, r.campo] = r.valor_nuevo
    else:
        assert (pd.isna(old) and pd.isna(r.valor_anterior)) or abs(float(old) - float(r.valor_anterior))<1e-6, (r.property_id, r.campo, old)
        d.loc[m, r.campo] = np.nan if pd.isna(r.valor_nuevo) else float(r.valor_nuevo)
d.to_csv(out, index=False); print(len(c), "correcciones ->", out)
