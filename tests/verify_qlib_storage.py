"""验证 Qlib 能正确读取我们生成的 bin 数据（绕开 joblib 多进程）。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qlib
from qlib.config import C
C.joblib_backend = "threading"
C.joblib_parallel_calls = 1
t0 = time.time()
qlib.init(provider_uri="data/qlib", region="cn")
print(f"init: {time.time()-t0:.1f}s")

from qlib.data import D
from qlib.data.storage import CalendarStorage, FeatureStorage
import pandas as pd

# 1. Calendar
cal = CalendarStorage(freq="day", future=False)
cal_list = list(cal.data)
print(f"\n1. Calendar: {len(cal_list)} 天")
print(f"   前 3: {cal_list[:3]}")
print(f"   后 3: {cal_list[-3:]}")

# 2. 茅台 close
fs = FeatureStorage(instrument="600519.SH", field="close", freq="day")
data = fs.data
print(f"\n2. 茅台 close: {len(data)} 天")
print(data.head(3))
print(data.tail(3))

# 3. 多股票多字段
t1 = time.time()
all_codes = D.list_instruments(D.instruments(market="all"))
all_data = {}
for code in all_codes:
    s = FeatureStorage(instrument=code, field="close", freq="day").data
    all_data[code] = s
df = pd.DataFrame(all_data)
print(f"\n3. 10 只 close: {time.time()-t1:.2f}s, shape={df.shape}")
print(df.tail(3).to_string())
