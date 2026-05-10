"""
Prompt management — load prompts from YAML files.

All system prompts are externalized to YAML files in this directory.
Supports Python string.Template for dynamic variable substitution.

Usage:
    from app.prompts import get_prompt

    prompt = get_prompt("chat.system", provider="deepseek")
    prompt = get_prompt("rag.qa", query="...", context="...")
"""

import logging
from pathlib import Path
from string import Template

import yaml

logger = logging.getLogger(__name__)

_PROMPTS: dict[str, str] = {}

_PROMPTS_DIR = Path(__file__).parent


def _load_all():
    """Load all YAML files in the prompts directory."""
    _PROMPTS.clear()
    for yaml_file in sorted(_PROMPTS_DIR.glob("*.yaml"), key=lambda p: p.name):
        try:
            with open(yaml_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if not data:
                continue
            for key, value in data.items():
                if isinstance(value, str):
                    _PROMPTS[key] = value
                elif isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, str):
                            _PROMPTS[f"{key}.{sub_key}"] = sub_value
            logger.debug("Loaded prompts from %s", yaml_file.name)
        except Exception as e:
            logger.warning("Failed to load %s: %s", yaml_file.name, e)


def get_prompt(key: str, **kwargs) -> str:
    """Get a prompt template by dot-separated key and substitute variables.

    Args:
        key: e.g. "chat.system", "rag.qa"
        **kwargs: Variables to substitute into the template.

    Returns:
        The rendered prompt string. Falls back to a placeholder if not found.
    """
    if not _PROMPTS:
        _load_all()

    template_str = _PROMPTS.get(key)
    if template_str is None:
        logger.warning("Prompt key not found: %s", key)
        return f"[prompt '{key}' not found]"

    if kwargs:
        return Template(template_str).safe_substitute(**kwargs)

    return template_str


def reload():
    """Force reload all prompts from disk (useful for hot-reload in dev)."""
    _load_all()
    logger.info("Prompts reloaded (%d entries)", len(_PROMPTS))


def list_keys() -> list[str]:
    """List all available prompt keys."""
    if not _PROMPTS:
        _load_all()
    return sorted(_PROMPTS.keys())
