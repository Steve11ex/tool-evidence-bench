"""compactor-bench: Lossless-fact tool-output compaction SDK and benchmark."""

from .backends import OpenAICompatBackend, RulesBackend, resolve_provider_config, strip_thinking_and_fences
from .facts import (
    VERIFIER_VERSION,
    check_format_validity,
    classify_forbidden_hits,
    evaluate_compaction,
    extract_critical_facts,
    find_forbidden_claims,
    find_hallucinated_facts,
    find_section_contradictions,
    normalize_for_match,
    parse_contract_sections,
    score_fact_recall,
    score_fact_tuples,
    verify_or_patch,
)
from .prompts import SYSTEM_PROMPT, build_messages, build_user_prompt, escape_control_tokens
from .rules import (
    collapse_progress_and_duplicates,
    compact_rules,
    format_short_deterministic,
    format_short_deterministic_ex,
    strip_ansi,
)
from .sanitizer import sanitize_text
from .tokenizer import count_tokens, estimate_tokens

__all__ = [
    "OpenAICompatBackend",
    "RulesBackend",
    "SYSTEM_PROMPT",
    "VERIFIER_VERSION",
    "build_messages",
    "build_user_prompt",
    "check_format_validity",
    "classify_forbidden_hits",
    "collapse_progress_and_duplicates",
    "compact_rules",
    "count_tokens",
    "escape_control_tokens",
    "estimate_tokens",
    "evaluate_compaction",
    "extract_critical_facts",
    "find_forbidden_claims",
    "find_hallucinated_facts",
    "find_section_contradictions",
    "format_short_deterministic",
    "format_short_deterministic_ex",
    "normalize_for_match",
    "parse_contract_sections",
    "resolve_provider_config",
    "sanitize_text",
    "score_fact_recall",
    "score_fact_tuples",
    "strip_ansi",
    "strip_thinking_and_fences",
    "verify_or_patch",
]
