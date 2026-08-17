"""Static JSON Schema compatibility linter for OpenAI function-calling
``parameters`` payloads (roadmaps/llm_provider_switch_roadmap.md §7 Phase 4).

Pure, dependency-free, no network, no SDK import — mirrors the rest of
``app/services/`` (§7 of CLAUDE.md's own shared-services convention).
Recursively walks an ``input_schema`` dict and flags any JSON Schema
keyword outside the set OpenAI's function-calling ``parameters`` field is
known to accept cleanly.

This does NOT, and cannot, prove a schema is accepted by the live OpenAI
API — only a real call (which this codebase is forbidden from making,
CLAUDE.md §19.1) can prove that conclusively; a model may also simply fail
to *follow* a structurally valid schema reliably, a quality question no
static check can answer. This is a fast, zero-cost regression guard against
one specific, well-understood risk class (composition/reference/pattern-
matching JSON Schema keywords, which behave inconsistently — or are
altogether unsupported — across non-Anthropic function-calling
implementations) so a future schema addition doesn't silently introduce one
between here and the operator's next live-run verification.
"""

# Keywords flagged as risky for OpenAI function-calling `parameters` in
# regular (non-`strict: true`) mode — the mode this codebase's OpenAI
# adapter uses (roadmaps/llm_provider_switch_roadmap.md §7 Phase 2, chosen
# specifically so ordinary JSON Schema constraints like `maxItems`/
# `minItems` never needed a rewrite). Named explicitly, rather than
# "anything not on an allowed list", so a legitimate new keyword this list
# hasn't caught up with yet is never flagged just for being unfamiliar.
RISKY_KEYWORDS: frozenset[str] = frozenset({
    "$ref", "$defs", "definitions", "oneOf", "anyOf", "allOf", "not",
    "if", "then", "else", "const", "contains", "propertyNames",
    "dependentRequired", "dependentSchemas", "unevaluatedProperties",
    "patternProperties", "pattern", "format",
})


def find_risky_keywords(schema: dict) -> list[str]:
    """Recursively walk ``schema``, returning every ``RISKY_KEYWORDS`` hit.

    Args:
        schema: A JSON Schema dict (an ``input_schema`` passed to
            ``call_llm_structured``/``call_llm_structured_with_usage``).

    Returns:
        A list of ``"{keyword}@{dotted.path}"`` strings, one per hit, in
        the order encountered. Empty list means no known-risky keyword was
        found anywhere in the schema.
    """
    found: list[str] = []

    def _walk(node, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in RISKY_KEYWORDS:
                    found.append(f"{key}@{path or '<root>'}")
                _walk(value, f"{path}.{key}" if path else key)
        elif isinstance(node, list):
            for index, item in enumerate(node):
                _walk(item, f"{path}[{index}]")

    _walk(schema, "")
    return found
