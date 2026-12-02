from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any


class ConfigError(RuntimeError):
    pass


NOTICE01_PATHS = {
    "project_root": "/root/autodl-tmp/SGLDSV_REDO",
    "data": {
        "gsm8k": "/root/autodl-tmp/SGLDSV_DATA/gsm8k_gen",
        "math": "/root/autodl-tmp/SGLDSV_DATA/math_gen7b",
        "svamp": "/root/autodl-tmp/SGLDSV_DATA/svamp_gen",
    },
    "models": {
        "qwen_math_1p5b": "/root/autodl-tmp/SGLDSV_MODELS/backbones/Qwen2.5-Math-1.5B",
        "qwen_math_7b": "/root/autodl-tmp/SGLDSV_MODELS/backbones/Qwen2.5-Math-7B",
        "prm_small": "/root/autodl-tmp/SGLDSV_MODELS/external_prm/ReasonFlux-PRM-1.5B",
        "prm_7b": "/root/autodl-tmp/SGLDSV_MODELS/external_prm/ReasonFlux-PRM-7B",
        "external_orm_small": "/root/autodl-tmp/SGLDSV_MODELS/external_orm/GRM-Gemma2-2B-rewardmodel-ft",
        "external_orm_7b": "/root/autodl-tmp/SGLDSV_MODELS/external_orm/Eurus-RM-7b",
    },
}

DEPRECATED_NOTICE01_KEYS = {"internlm_reward_small", "internlm_reward_7b"}


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if not value:
        return ""
    if value in {"null", "Null", "NULL", "~"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    return value


def load_paths_yaml(path: str | Path) -> dict[str, Any]:
    """Parse the deliberately small mapping-only paths.yaml without PyYAML."""
    source = Path(path)
    if not source.is_file():
        raise ConfigError(f"paths.yaml 不存在: {source}")
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for line_no, original in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not original.strip() or original.lstrip().startswith("#"):
            continue
        if "\t" in original[: len(original) - len(original.lstrip())]:
            raise ConfigError(f"paths.yaml 第 {line_no} 行缩进不能使用 tab")
        indent = len(original) - len(original.lstrip(" "))
        content = original.strip()
        if ":" not in content:
            raise ConfigError(f"paths.yaml 第 {line_no} 行缺少冒号")
        key, raw_value = content.split(":", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"paths.yaml 第 {line_no} 行 key 为空")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ConfigError(f"paths.yaml 第 {line_no} 行缩进非法")
        parent = stack[-1][1]
        if key in parent:
            raise ConfigError(f"paths.yaml 出现重复 key: {key}")
        if raw_value.strip() == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(raw_value)
    return root


def _resolve_path(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"路径必须是非空字符串或 null，实际为: {value!r}")
    if value.strip() == "TODO_MISSING":
        return "TODO_MISSING"
    return str(Path(os.path.expandvars(os.path.expanduser(value))).resolve())


def validate_and_resolve_paths(config: dict[str, Any]) -> dict[str, Any]:
    required_data = ("gsm8k", "math", "svamp")
    required_models = (
        "qwen_math_1p5b",
        "qwen_math_7b",
        "prm_small",
        "prm_7b",
        "external_orm_small",
        "external_orm_7b",
    )
    if "project_root" not in config:
        raise ConfigError("paths.yaml 缺少 project_root")
    if not isinstance(config.get("data"), dict):
        raise ConfigError("paths.yaml 缺少 data mapping")
    if not isinstance(config.get("models"), dict):
        raise ConfigError("paths.yaml 缺少 models mapping")
    deprecated = sorted(DEPRECATED_NOTICE01_KEYS.intersection(config["models"]))
    if deprecated:
        raise ConfigError("NOTICE-01 已废弃以下路径键: " + ", ".join(deprecated))
    resolved = {"project_root": _resolve_path(config["project_root"]), "data": {}, "models": {}}
    for key in required_data:
        if key not in config["data"]:
            raise ConfigError(f"paths.yaml 缺少 data.{key}")
        resolved["data"][key] = _resolve_path(config["data"][key])
    for key in required_models:
        if key not in config["models"]:
            raise ConfigError(f"paths.yaml 缺少 models.{key}")
    for key, value in config["models"].items():
        resolved["models"][key] = _resolve_path(value)
    return resolved


def render_notice01_paths() -> str:
    p = NOTICE01_PATHS
    return (
        "# 这是本项目唯一允许用户按实际机器修改的文件。\n"
        "# NOTICE-01 / CR-11: external ORM 改为 GRM 2B + Eurus RM 7B；旧 InternLM 键已移除。\n"
        f"project_root: {p['project_root']}\n\n"
        "data:\n"
        f"  gsm8k: {p['data']['gsm8k']}\n"
        f"  math: {p['data']['math']}\n"
        f"  svamp: {p['data']['svamp']}\n\n"
        "models:\n"
        f"  qwen_math_1p5b: {p['models']['qwen_math_1p5b']}\n"
        f"  qwen_math_7b: {p['models']['qwen_math_7b']}\n\n"
        "  # external PRM 保持不变；WO-02 不加载、不打分、不审计。\n"
        f"  prm_small: {p['models']['prm_small']}\n"
        f"  prm_7b: {p['models']['prm_7b']}\n\n"
        "  # 目录暂未下载完成属正常；M5 前禁止调用或审计。\n"
        f"  external_orm_small: {p['models']['external_orm_small']}\n"
        f"  external_orm_7b: {p['models']['external_orm_7b']}\n"
    )


def migrate_notice01_paths(path: str | Path, backup_dir: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ConfigError(f"待迁移 paths.yaml 不存在: {source}")
    before = source.read_bytes()
    before_sha = hashlib.sha256(before).hexdigest()
    parsed = load_paths_yaml(source)
    for section in ("data", "models"):
        if not isinstance(parsed.get(section), dict):
            raise ConfigError(f"paths.yaml 缺少 {section} mapping")
    expected = NOTICE01_PATHS
    guards = {
        "project_root": parsed.get("project_root"),
        "data": {key: parsed["data"].get(key) for key in expected["data"]},
        "backbones_and_prm": {
            key: parsed["models"].get(key)
            for key in ("qwen_math_1p5b", "qwen_math_7b", "prm_small", "prm_7b")
        },
    }
    if guards["project_root"] != expected["project_root"]:
        raise ConfigError("NOTICE-01 拒绝覆盖非预期 project_root")
    if guards["data"] != expected["data"]:
        raise ConfigError("NOTICE-01 拒绝覆盖非预期 data 路径")
    expected_core = {key: expected["models"][key] for key in guards["backbones_and_prm"]}
    if guards["backbones_and_prm"] != expected_core:
        raise ConfigError("NOTICE-01 拒绝覆盖非预期 backbone/PRM 路径")
    rendered = render_notice01_paths().encode("utf-8")
    changed = before != rendered
    backup_path: Path | None = None
    if changed:
        backup_root = Path(backup_dir)
        backup_root.mkdir(parents=True, exist_ok=True)
        backup_path = backup_root / f"paths_before_notice01_{before_sha[:12]}.yaml"
        if not backup_path.exists():
            backup_path.write_bytes(before)
        temporary = source.with_name(f".{source.name}.notice01.tmp.{os.getpid()}")
        temporary.write_bytes(rendered)
        os.replace(temporary, source)
    after_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    resolved = validate_and_resolve_paths(load_paths_yaml(source))
    return {
        "status": "PASS",
        "changed": changed,
        "before_sha256": before_sha,
        "after_sha256": after_sha,
        "backup_path": str(backup_path) if backup_path else None,
        "deprecated_keys_absent": True,
        "external_orm_directories_required_now": False,
        "resolved_paths": resolved,
    }
