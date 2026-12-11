# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Aplica a un CSV del dataset un registro de correcciones celda por celda (property_id, columna, valor nuevo) y guarda un CSV nuevo sin tocar el original"
import sys, pandas as pd, numpy as np
base, log, out = sys.argv[1:4]
d = pd.read_csv(base)
c = pd.read_csv(log)
for r in c.itertuples():
    m = d.property_id.eq(r.property_id)
    assert m.sum() == 1 and d.loc[m, "split"].item() == "train", r.property_id
    v = np.nan if pd.isna(r.valor_nuevo) or r.valor_nuevo == "" else float(r.valor_nuevo)
    old = d.loc[m, r.campo].item()
    assert (pd.isna(old) and pd.isna(r.valor_anterior)) or float(old) == float(r.valor_anterior), (r.property_id, r.campo, old)
    d.loc[m, r.campo] = v
d.to_csv(out, index=False)
print(len(c), "correcciones aplicadas ->", out)
