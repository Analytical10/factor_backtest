"""本地路径。只将 BASIC_DATA 指向可信行情目录。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASIC = Path(os.getenv("BASIC_DATA", ROOT.parent / "basic_data"))
MINUTES = Path(os.getenv("MIN_DATA", ROOT.parent / "min_data/min_data_by_l2"))
INDUSTRY = Path(os.getenv("INDUSTRY_FILE", "Z:/jcdev_h5/zx_ind1.h5"))
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results"
