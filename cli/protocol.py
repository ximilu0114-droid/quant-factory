"""ResearchProtocol inspection and immutable sealing CLI."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.research_protocol.io import (
    ProtocolIntegrityError,
    from_yaml,
    read_yaml_mapping,
    write_draft,
)
from src.research_protocol.paths import default_protocol_path, protocol_path
from src.research_protocol.store import revise_protocol, seal_draft
from src.research_protocol.types import OOSWindow, ResearchProtocol
from src.research_protocol.validation import (
    ProtocolValidationError,
    assert_research_ready,
    assert_valid_protocol,
)


def cmd_show(args: argparse.Namespace) -> None:
    protocol = from_yaml(args.protocol)
    print(json.dumps(protocol.to_dict(), indent=2, ensure_ascii=False))
    print(f"\n{protocol.short_summary()}")


def cmd_validate(args: argparse.Namespace) -> None:
    protocol = from_yaml(args.protocol)
    if args.research:
        assert_research_ready(protocol)
        label = "RESEARCH-READY"
    else:
        assert_valid_protocol(protocol)
        label = "DRAFT-VALID" if not protocol.content_hash else "SEALED-VALID"
    print(f"[{label}] {protocol.short_summary()}")


def cmd_seal(args: argparse.Namespace) -> None:
    target = seal_draft(args.protocol, author=args.author)
    print(f"[SEALED] {target}")


def cmd_revise(args: argparse.Namespace) -> None:
    patch = read_yaml_mapping(args.patch)
    target = revise_protocol(
        args.protocol,
        patch,
        author=args.author,
        bump=args.bump,
    )
    print(f"[SEALED] {target}")


def cmd_draft_create(args: argparse.Namespace) -> None:
    """Create a new campaign draft from the repository template."""
    source = from_yaml(default_protocol_path())
    target = _write_campaign_draft(source, args, require_new_name=False)
    print(f"[DRAFT] {target}")


def cmd_draft_clone(args: argparse.Namespace) -> None:
    """Clone constraints into a new campaign without inheriting sealed identity."""
    source = from_yaml(args.protocol)
    target = _write_campaign_draft(source, args, require_new_name=True)
    print(f"[DRAFT] {target}")


def _write_campaign_draft(
    source: ResearchProtocol,
    args: argparse.Namespace,
    *,
    require_new_name: bool,
) -> Path:
    # Validate the identifier before creating parent directories for --output.
    protocol_path(args.name)
    if require_new_name and args.name == source.name:
        raise ProtocolIntegrityError("新研究批次必须使用不同的 protocol name")

    window = _campaign_window_from_args(args)
    draft = replace(
        source,
        name=args.name,
        version="0.0.0",
        content_hash="",
        parent_content_hash="",
        created_at="",
        author="",
        # Never silently reuse a sealed campaign's OOS partition.  Omitting
        # the six options intentionally produces a DEMO-only TBD draft.
        locked_oos_window=window,
    )
    assert_valid_protocol(draft)
    return write_draft(draft, args.output)


def _campaign_window_from_args(args: argparse.Namespace) -> OOSWindow:
    fields = {
        "train_start": args.train_start,
        "train_end": args.train_end,
        "valid_end": args.valid_end,
        "locked_oos_start": args.locked_oos_start,
        "locked_oos_end": args.locked_oos_end,
        "min_effective_n": args.min_effective_n,
    }
    supplied = [name for name, value in fields.items() if value is not None]
    if not supplied:
        return OOSWindow()
    if len(supplied) != len(fields):
        missing = sorted(set(fields) - set(supplied))
        raise ProtocolIntegrityError("研究批次日期必须六项一起提供；缺少: " + ", ".join(missing))
    return OOSWindow(**fields)


def _add_campaign_window_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-start", help="训练区间起点 YYYY-MM-DD")
    parser.add_argument("--train-end", help="训练区间终点 YYYY-MM-DD")
    parser.add_argument("--valid-end", help="验证区间终点 YYYY-MM-DD")
    parser.add_argument("--locked-oos-start", help="该批次锁定 OOS 起点 YYYY-MM-DD")
    parser.add_argument("--locked-oos-end", help="该批次锁定 OOS 终点 YYYY-MM-DD")
    parser.add_argument("--min-effective-n", type=int, help="锁定 OOS 最低有效样本数")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QuantFactory 研究协议：校验、封存和不可变修订")
    sub = parser.add_subparsers(dest="cmd", required=True)

    show = sub.add_parser("show", help="显示草案或已封存协议")
    show.add_argument("--protocol", required=True, help="协议 YAML 路径")
    show.set_defaults(func=cmd_show)

    validate = sub.add_parser("validate", help="校验协议结构或 RESEARCH 就绪状态")
    validate.add_argument("--protocol", required=True, help="协议 YAML 路径")
    validate.add_argument(
        "--research",
        action="store_true",
        help="要求无 TBD、已封存且有签字人",
    )
    validate.set_defaults(func=cmd_validate)

    seal = sub.add_parser("seal", help="将完整 0.0.0 草案封存为不可变首版")
    seal.add_argument("--protocol", required=True, help="未封存协议 YAML 路径")
    seal.add_argument("--author", required=True, help="用户签字人标识")
    seal.set_defaults(func=cmd_seal)

    revise = sub.add_parser("revise", help="从最新已封存协议创建新版本")
    revise.add_argument("--protocol", required=True, help="已封存基线 YAML 路径")
    revise.add_argument("--patch", required=True, help="仅含变更字段的 YAML mapping")
    revise.add_argument("--author", required=True, help="新版本签字人标识")
    revise.add_argument("--bump", choices=["patch", "minor", "major"], default="patch")
    revise.set_defaults(func=cmd_revise)

    draft = sub.add_parser("draft", help="创建独立研究批次草案（日期按批次选择）")
    draft_sub = draft.add_subparsers(dest="draft_cmd", required=True)

    draft_create = draft_sub.add_parser("create", help="从默认模板创建新草案")
    draft_create.add_argument("--name", required=True, help="新协议/研究批次名称")
    draft_create.add_argument("--output", required=True, help="新草案 YAML；拒绝覆盖")
    _add_campaign_window_arguments(draft_create)
    draft_create.set_defaults(func=cmd_draft_create)

    draft_clone = draft_sub.add_parser("clone", help="从现有协议复制约束到新研究批次")
    draft_clone.add_argument("--protocol", required=True, help="源草案或已封存协议")
    draft_clone.add_argument("--name", required=True, help="不同于源协议的新名称")
    draft_clone.add_argument("--output", required=True, help="新草案 YAML；拒绝覆盖")
    _add_campaign_window_arguments(draft_clone)
    draft_clone.set_defaults(func=cmd_draft_clone)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except (ProtocolIntegrityError, ProtocolValidationError, OSError) as exc:
        raise SystemExit(f"[BLOCKED] {exc}") from exc


if __name__ == "__main__":
    main()
