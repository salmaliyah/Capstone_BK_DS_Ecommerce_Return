"""Usage: python export_overview.py data.csv"""
import json, sys
import pandas as pd
from preprocessing import clean
df = pd.read_csv(sys.argv[1])
d = clean(df.drop_duplicates(subset=[c for c in df.columns if c != "order_id"]))
def by(col):
    g = d.fillna({col: "unknown"}).groupby(col)["return_requested"].agg(["size", "sum"])
    return {str(k): [int(a), int(b)] for k, (a, b) in g.iterrows()}
json.dump({"raw": len(df), "orders": len(d), "returns": int(d.return_requested.sum()), "month": by("order_month"),
           "category": by("product_category"), "status": by("delivery_status")}, open("overview.json", "w"))
