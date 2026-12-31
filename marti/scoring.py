import math
import re


def numeric_reward(answer, gold):
    expected = float(gold)
    if not math.isfinite(expected):
        raise ValueError("invalid numeric label")
    boxes = re.findall(r"\\boxed\s*\{([^{}]*)\}",answer.split("</think>")[-1])
    if not boxes:
        return 0.
    try:
        value = float(boxes[-1].strip())
    except ValueError:
        return 0.
    return float(math.isfinite(value) and (value == expected or abs(value-expected) < .05*abs(expected)))


def six_scores(rows):
    if not rows or any(len(row) != 6 or any(x not in (0,1) for x in row) for row in rows):
        raise ValueError("expected six binary results per question")
    return dict(any6=sum(map(any,rows))/len(rows), mean1=sum(map(sum,rows))/(6*len(rows)))


def math_result(answer, gold):
    """Gold is raw LaTeX, even when it contains no math delimiters."""
    from math_verify import parse, verify
    target = parse(r"\boxed{" + str(gold) + "}", fallback_mode="no_fallback")
    if not target:
        raise ValueError("unparseable math reference")
    pred = parse(answer.split("</think>")[-1], fallback_mode="no_fallback")
    return int(bool(pred) and verify(target, pred)), "math" if pred else "invalid"
