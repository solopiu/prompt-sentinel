"""
Deterministic prompt analysis.
Checks for structural components and returns a scored report.
Zero LLM calls.
"""

import re
from dataclasses import dataclass, field


@dataclass
class AnalysisResult:
    score: float                    # 0.0 - 1.0
    present: list[str]              # components found
    missing: list[str]              # components not found
    suggestions: list[str]          # specific fixes
    word_count: int
    char_count: int


# Each check returns (found: bool, suggestion: str)
def _check_goal(text: str) -> tuple[bool, str]:
    goal_patterns = [
        r"\b(i want|i need|i would like|please|help me|create|write|explain|summarize|analyze|generate|make|build|find|tell me)\b",
        r"\b(what|how|why|when|where|who)\b.{5,}",
    ]
    found = any(re.search(p, text, re.I) for p in goal_patterns)
    return found, "Add a clear goal or action verb (e.g. 'write', 'explain', 'analyze')"


def _check_context(text: str) -> tuple[bool, str]:
    context_patterns = [
        r"\b(context|background|situation|currently|working on|project|for|because|since|as a)\b",
        r"\b(i am|i'm|we are|we're|my|our)\b.{10,}",
    ]
    found = any(re.search(p, text, re.I) for p in context_patterns)
    return found, "Add context about your situation or background"


def _check_output_format(text: str) -> tuple[bool, str]:
    format_patterns = [
        r"\b(list|bullet|table|paragraph|essay|report|summary|json|markdown|numbered|format|structure)\b",
        r"\b(in (\d+|a few|several) (words|sentences|paragraphs|points|steps))\b",
        r"\b(short|brief|detailed|concise|comprehensive|step.by.step)\b",
    ]
    found = any(re.search(p, text, re.I) for p in format_patterns)
    return found, "Specify the output format (e.g. 'as a bullet list', 'in 3 paragraphs', 'step by step')"


def _check_constraints(text: str) -> tuple[bool, str]:
    constraint_patterns = [
        r"\b(avoid|don't|do not|without|exclude|only|must|should|limit|no more than|at least|maximum|minimum)\b",
        r"\b(tone|style|language|audience|level|beginner|expert|formal|informal|simple|technical)\b",
    ]
    found = any(re.search(p, text, re.I) for p in constraint_patterns)
    return found, "Add constraints or requirements (e.g. tone, audience, what to avoid)"


def _check_examples(text: str) -> tuple[bool, str]:
    example_patterns = [
        r"\b(for example|e\.g\.|such as|like|similar to|example|instance|sample)\b",
        r"\b(here is|here's an|input:|output:)\b",
    ]
    found = any(re.search(p, text, re.I) for p in example_patterns)
    return found, "Consider adding an example of what you want (optional but helpful)"


def _check_specificity(text: str) -> tuple[bool, str]:
    """Penalize very vague prompts."""
    vague_patterns = [
        r"^(tell me about|what is|explain)\s+\w+\.?$",
        r"^(help|do this|do it|do that)\.?$",
    ]
    too_vague = any(re.match(p, text.strip(), re.I) for p in vague_patterns)
    too_short = len(text.split()) < 5
    found = not too_vague and not too_short
    return found, "Be more specific — add details about what exactly you need"


CHECKS = [
    ("goal",         _check_goal,         True),   # (name, fn, required)
    ("context",      _check_context,      False),
    ("output_format", _check_output_format, False),
    ("constraints",  _check_constraints,  False),
    ("specificity",  _check_specificity,  True),
    ("examples",     _check_examples,     False),
]

WEIGHTS = {
    "goal":          0.30,
    "context":       0.20,
    "output_format": 0.20,
    "constraints":   0.15,
    "specificity":   0.10,
    "examples":      0.05,
}


def analyze(prompt: str) -> AnalysisResult:
    present = []
    missing = []
    suggestions = []
    weighted_score = 0.0

    for name, check_fn, _ in CHECKS:
        found, suggestion = check_fn(prompt)
        if found:
            present.append(name)
            weighted_score += WEIGHTS[name]
        else:
            missing.append(name)
            suggestions.append(suggestion)

    return AnalysisResult(
        score=round(weighted_score, 3),
        present=present,
        missing=missing,
        suggestions=suggestions,
        word_count=len(prompt.split()),
        char_count=len(prompt),
    )
