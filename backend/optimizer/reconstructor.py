"""
Rebuilds a prompt by injecting missing components.
Uses similar high-quality prompts from the store as structural reference.
Zero LLM calls.
"""

from backend.optimizer.analyzer import AnalysisResult


def _extract_patterns(similar: list[dict]) -> dict:
    """Pull structural patterns from top similar prompts."""
    patterns = {"has_format": False, "has_context": False, "has_constraints": False}
    for s in similar[:3]:
        text = s["prompt"].lower()
        if any(w in text for w in ["list", "bullet", "table", "step", "format", "paragraphs"]):
            patterns["has_format"] = True
        if any(w in text for w in ["context:", "background:", "i am", "i'm", "working on"]):
            patterns["has_context"] = True
        if any(w in text for w in ["avoid", "don't", "only", "must", "tone", "audience"]):
            patterns["has_constraints"] = True
    return patterns


def reconstruct(
    original: str,
    analysis: AnalysisResult,
    similar: list[dict],
) -> tuple[str, list[str]]:
    """
    Returns (improved_prompt, list_of_changes).
    Only injects what's actually missing — never removes anything.
    """
    changes = []
    parts = [original.strip()]

    if not analysis.missing:
        return original, []

    patterns = _extract_patterns(similar)

    # inject context hint
    if "context" in analysis.missing:
        parts.insert(0, "[Context: describe your situation or role here]")
        changes.append("Added context placeholder")

    # inject output format
    if "output_format" in analysis.missing and not patterns["has_format"]:
        parts.append("Please structure your response as a clear, organized answer.")
        changes.append("Added output structure hint")

    # inject constraint hint
    if "constraints" in analysis.missing and not patterns["has_constraints"]:
        parts.append("Keep the response concise and focused on what's most relevant.")
        changes.append("Added conciseness constraint")

    # inject specificity nudge for very vague prompts
    if "specificity" in analysis.missing:
        parts.insert(0, "[Be specific: add details about your exact need]")
        changes.append("Added specificity nudge")

    improved = "\n\n".join(p for p in parts if p)
    return improved, changes


def diff(original: str, improved: str) -> list[dict]:
    """Simple line-level diff for UI display."""
    orig_lines = original.split("\n")
    impr_lines = improved.split("\n")
    result = []

    orig_set = set(orig_lines)
    for line in impr_lines:
        if line in orig_set:
            result.append({"type": "unchanged", "text": line})
        else:
            result.append({"type": "added", "text": line})

    return result
