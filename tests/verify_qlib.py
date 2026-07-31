"""验证 Qlib 能正确读取我们生成的 bin 数据。"""
import sys
from pathlib import Path

# 把项目根加到 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.qlib_init import init_qlib
from src.utils.paths import QLIB_DIR
init_qlib(provider_uri=QLIB_DIR, region="cn")

from qlib.data import D

# 1. instruments
insts = D.instruments(market="all")
all_codes = D.list_instruments(insts)
print(f"1. instruments 总数: {len(all_codes)}")
print(f"   全部: {list(all_codes)}")

# 2. 单股票单字段
print("\n2. 贵州茅台 close 2024-01-02 ~ 2024-01-10")
df = D.features(
    instruments=["600519.SH"],
    fields=["$close"],
    start_time="2024-01-02",
    end_time="2024-01-10",
)
print(df.to_string())

# 3. 多股票多字段
print("\n3. 全部 10 只 × 4 字段 × 2 天")
df = D.features(
    instruments=insts,
    fields=["$close", "$amount", "$pe", "$pb"],
    start_time="2024-12-30",
    end_time="2024-12-31",
)
print(df.to_string())

# 4. 复权因子检查
print("\n4. 复权因子片段（茅台 2024-12）")
df = D.features(
    instruments=["600519.SH"],
    fields=["$close", "$adj_factor"],
    start_time="2024-12-25",
    end_time="2024-12-31",
)
print(df.to_string())
