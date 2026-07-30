"""AI 产出代码校验器。

三道安全栏：
1. AST 静态检查：禁危险 import / 危险调用
2. 接口契约检查：函数签名 / 返回类型
3. 沙箱跑通：subprocess + timeout，最简测试输入
"""
from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ============= 危险符号黑名单 =============

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "urllib", "urllib3", "requests",
    "http", "ftplib", "smtplib", "telnetlib", "asyncio",
    "shutil", "pathlib", "tempfile", "io", "openpyxl", "xlrd",
    "paramiko", "fabric", "pexpect",
    "pickle", "marshal", "shelve",
    "ctypes", "cffi", "multiprocessing", "threading",
    "webbrowser", "antigravity", "this",
}

FORBIDDEN_CALLS = {
    "exec", "eval", "compile", "__import__",
    "open", "input", "file", "execfile",  # 文件 IO
    "getattr", "setattr", "delattr",  # 反射
    "globals", "locals", "vars",
    "system", "popen", "spawn",
    "exit", "quit",
    "breakpoint",
}

FORBIDDEN_ATTRS = {
    "__class__", "__bases__", "__subclasses__", "__globals__", "__code__",
    "__reduce__", "__reduce_ex__", "__getattribute__", "__dict__",
}


# ============= 校验结果 =============

@dataclass
class ValidationResult:
    ok: bool
    issues: list[str] = field(default_factory=list)
    parsed: Optional[object] = None  # AST 或提取的对象
    error: str = ""


# ============= AST 检查 =============

def ast_check(code: str) -> ValidationResult:
    """AST 静态检查。"""
    issues = []

    # 1. parse
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return ValidationResult(ok=False, error=f"语法错误: {e}")

    # 2. 遍历所有节点
    for node in ast.walk(tree):
        # 检查 import
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.split(".")[0]
                if mod in FORBIDDEN_IMPORTS:
                    issues.append(f"禁止 import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mod = node.module.split(".")[0]
                if mod in FORBIDDEN_IMPORTS:
                    issues.append(f"禁止 from {node.module} import")

        # 检查调用
        elif isinstance(node, ast.Call):
            func_name = None
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name and func_name in FORBIDDEN_CALLS:
                issues.append(f"禁止调用: {func_name}()")

        # 检查属性访问
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                issues.append(f"禁止访问属性: {node.attr}")

    return ValidationResult(
        ok=len(issues) == 0,
        issues=issues,
        parsed=tree,
    )


# ============= 接口契约检查 =============

def check_function_signature(code: str, func_name: str) -> ValidationResult:
    """检查函数签名。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return ValidationResult(ok=False, error=f"语法错误: {e}")

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return ValidationResult(ok=True, parsed=node)

    return ValidationResult(ok=False, error=f"未找到函数 {func_name}")


def check_class_signature(code: str, class_name: str) -> ValidationResult:
    """检查类定义。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return ValidationResult(ok=False, error=f"语法错误: {e}")

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            # 检查必要方法
            methods = {m.name for m in node.body if isinstance(m, ast.FunctionDef)}
            if "__init__" not in methods:
                return ValidationResult(ok=False, error=f"类 {class_name} 缺少 __init__")
            return ValidationResult(ok=True, parsed=node)

    return ValidationResult(ok=False, error=f"未找到类 {class_name}")


# ============= 沙箱跑通 =============

def sandbox_run(code: str, test_setup: str = "", test_call: str = "",
                timeout: int = 10) -> ValidationResult:
    """在子进程里跑代码（隔离环境 + timeout）。

    Args:
        code: 要跑的代码
        test_setup: 跑前的 setup（如 import pandas, 创建测试 df）
        test_call: 跑测试调用（如 result = factor_func(test_df); assert ...）
        timeout: 超时秒数
    """
    # 不再二次缩进 code / test_call（用户可能已经缩进好了）
    # 但 test_call 必须缩进进 try 块
    indented_test_call = "\n".join(
        ("    " + line) if line.strip() else line
        for line in test_call.splitlines()
    )
    full_code = f"""import sys
{test_setup}

# === 用户代码 ===
{code}

# === 测试调用 ===
try:
{indented_test_call}
    print("SANDBOX_OK")
except Exception as e:
    print(f"SANDBOX_FAIL: {{type(e).__name__}}: {{e}}")
    sys.exit(1)
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, text=True, timeout=timeout,
        )
        output = result.stdout.strip()
        if "SANDBOX_OK" in output:
            return ValidationResult(ok=True)
        else:
            err = result.stderr.strip() or output
            return ValidationResult(ok=False, error=err[:500])
    except subprocess.TimeoutExpired:
        return ValidationResult(ok=False, error="沙箱执行超时")
    except Exception as e:
        return ValidationResult(ok=False, error=f"沙箱异常: {e}")
    finally:
        try:
            Path(tmp_path).unlink()
        except Exception:
            pass


# ============= 完整校验流水线 =============

def validate_expr(code: str) -> ValidationResult:
    """校验 Alpha 表达式（直接是字符串，不需要 AST 完整解析）。"""
    # 表达式就是字符串，检查是否只含允许的字符
    code = code.strip()
    if not code:
        return ValidationResult(ok=False, error="表达式为空")
    # 不允许 `;` 多个语句
    if ";" in code:
        return ValidationResult(ok=False, error="表达式不能含分号")
    # 不允许 import / def / class
    bad = [k for k in ("import", "def ", "class ", "exec", "eval", "open(") if k in code]
    if bad:
        return ValidationResult(ok=False, error=f"表达式含禁用关键字: {bad}")
    return ValidationResult(ok=True)


def validate_factor_func(code: str) -> ValidationResult:
    """校验 Python 因子函数。"""
    # 1. AST 检查
    ast_res = ast_check(code)
    if not ast_res.ok:
        return ast_res

    # 2. 函数签名检查
    sig_res = check_function_signature(code, "factor_func")
    if not sig_res.ok:
        return sig_res

    # 3. 沙箱跑通
    test_setup = """
import pandas as pd
import numpy as np
import sys
# 构造测试 df
idx = pd.MultiIndex.from_product([
    pd.date_range('2024-01-01', periods=30),
    ['A', 'B', 'C']
], names=['datetime', 'instrument'])
np.random.seed(42)
df = pd.DataFrame({
    '$open': np.random.rand(90) * 100,
    '$high': np.random.rand(90) * 100,
    '$low': np.random.rand(90) * 100,
    '$close': np.random.rand(90) * 100,
    '$volume': np.random.rand(90) * 1e6,
    '$amount': np.random.rand(90) * 1e8,
    '$change': np.random.rand(90) * 0.1,
    '$factor': np.ones(90),
    '$turnover_rate': np.random.rand(90),
    '$pe': np.random.rand(90) * 20,
    '$pb': np.random.rand(90) * 5,
}, index=idx)
"""
    test_call = """
result = factor_func(df)
assert isinstance(result, pd.Series), f"返回类型应为 pd.Series，实际是 {type(result)}"
assert len(result) == len(df), f"返回长度应为 {len(df)}，实际是 {len(result)}"
"""
    return sandbox_run(code, test_setup, test_call, timeout=15)


def validate_full_strategy(code: str) -> ValidationResult:
    """校验完整策略类。"""
    # 1. AST 检查
    ast_res = ast_check(code)
    if not ast_res.ok:
        return ast_res

    # 2. 类签名检查（任意继承 Strategy 的类）
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return ValidationResult(ok=False, error=f"语法错误: {e}")

    target_class = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                elif isinstance(b, ast.Attribute):
                    bases.append(b.attr)
            # 接受 Strategy / Signal / 无基类
            if any(b in ("Strategy", "Signal") for b in bases) or not bases:
                target_class = node.name
                break

    if not target_class:
        return ValidationResult(ok=False, error="未找到策略类（应继承 Strategy/Signal 或无基类）")

    # 检查必要方法
    cls_res = check_class_signature(code, target_class)
    if not cls_res.ok:
        return cls_res

    methods = {m.name for m in cls_res.parsed.body if isinstance(m, ast.FunctionDef)}
    if "generate_target" not in methods:
        return ValidationResult(ok=False, error=f"类 {target_class} 缺少 generate_target 方法")

    # 3. 沙箱跑通
    test_setup = """import pandas as pd
import numpy as np
import sys
# 构造测试数据
idx = pd.MultiIndex.from_product([
    pd.date_range('2024-01-01', periods=30),
    ['600519.SH', '000858.SZ', '600276.SH']
], names=['datetime', 'instrument'])
np.random.seed(42)
history = pd.DataFrame({
    '$open': np.random.rand(90) * 100,
    '$high': np.random.rand(90) * 100,
    '$low': np.random.rand(90) * 100,
    '$close': np.random.rand(90) * 100,
    '$volume': np.random.rand(90) * 1e6,
    '$amount': np.random.rand(90) * 1e8,
    '$change': np.random.rand(90) * 0.1,
    '$factor': np.ones(90),
    '$turnover_rate': np.random.rand(90),
    '$pe': np.random.rand(90) * 20,
    '$pb': np.random.rand(90) * 5,
}, index=idx)
"""
    # 注入 Strategy 基类
    test_call = f"""# 提供 Strategy 基类
class Strategy:
    def generate_target(self, trade_date, current_holdings, history, cash):
        raise NotImplementedError

# 测试实例化和调用
strat = {target_class}()
target = strat.generate_target(
    trade_date=pd.Timestamp('2024-01-30'),
    current_holdings={{}},
    history=history,
    cash=1_000_000.0,
)
assert isinstance(target, dict), f"返回类型应为 dict，实际是 {{type(target)}}"
total_w = sum(target.values())
assert total_w <= 1.0 + 1e-6, f"权重之和 {{total_w}} 超过 1.0"
"""
    return sandbox_run(code, test_setup, test_call, timeout=20)
