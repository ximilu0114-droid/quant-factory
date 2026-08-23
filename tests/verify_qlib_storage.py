"""已停用的 Qlib storage 手工验证脚本。

M0 禁止手工脚本绕过 data access gate 直接读取 Qlib 数据。
"""


def main() -> None:
    raise SystemExit("[BLOCKED] M0 禁止直接读取 Qlib 数据；请改用 tests/test_no_d_features.py。")


if __name__ == "__main__":
    main()
