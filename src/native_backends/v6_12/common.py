import json
import pyarrow.parquet as pq
from native_backends.layout import ROOT as DATA, REPO_ROOT as REPO

ROOT = DATA / "dojo"
DELIVERY = ROOT / "delivery"
RAM = DATA / "inputs"
GIB = 1 << 30
