"""Deterministic arithmetic and verification for calculation receipts.

The chat model only *selects* inputs (a number, the exact quote it came from, and a citation).
Everything here is plain Python: it checks each quote against the cited excerpt, checks the number
is really in the quote, normalizes scales, does the arithmetic, and lays out the steps as ASCII math.
"""

import math
import re

from src.validate import TAG_PATTERN

SCALES = {"": 1.0, "thousand": 1e3, "million": 1e6, "billion": 1e9}
SCALE_ALIASES = {"none": "", "unit": "", "units": "", "ones": "", "thousands": "thousand", "k": "thousand",
                 "millions": "million", "mm": "million", "m": "million", "billions": "billion", "bn": "billion", "b": "billion"}
UNIT_ALIASES = {"$": "USD", "usd": "USD", "dollars": "USD", "us dollars": "USD", "%": "%", "percent": "%",
                "shares": "shares", "share": "shares"}

OPERATIONS = {
    "percent_of": {"roles": ("part", "whole"), "description": "part as a percentage of whole (margins, shares of a total)"},
    "percent_change": {"roles": ("new", "old"), "description": "growth or decline from old to new, in percent"},
    "ratio": {"roles": ("numerator", "denominator"), "description": "numerator divided by denominator (times)"},
    "difference": {"roles": ("minuend", "subtrahend"), "description": "minuend minus subtrahend"},
    "sum": {"roles": None, "description": "add 2 to 8 items (role: item)"},
}
MAX_SUM_ITEMS = 8

NUMBER_IN_TEXT = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")


# ----------------------------------------------------------------------------- parsing helpers

def parse_number(value):
    """A finite float from a number or a string like '$1,234.5' or '(12)'; None if it isn't one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if not isinstance(value, str):
        return None
    text = value.strip().replace("$", "").replace(",", "").replace(" ", "").replace("−", "-")
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()")
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return -abs(number) if negative else number


def normalize_text(text):
    """Drop parser layout tags, lowercase, unify dashes/quotes/spaces and collapse whitespace (quote matching)."""
    text = TAG_PATTERN.sub("", str(text)).lower()
    for old, new in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("–", "-"),
                     ("—", "-"), ("−", "-"), (" ", " ")):
        text = text.replace(old, new)
    return " ".join(text.split())


def numbers_in(text):
    return [float(match.replace(",", "")) for match in NUMBER_IN_TEXT.findall(str(text))]


def fmt(number, decimals=6):
    """Thousands separators, at most `decimals` decimals, trailing zeros trimmed: 12195.0 -> '12,195'."""
    text = f"{number:,.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _scale_name(scale):
    scale = str(scale or "").strip().lower()
    scale = SCALE_ALIASES.get(scale, scale)
    return scale if scale in SCALES else None


def _unit_name(unit):
    unit = str(unit or "").strip()
    return UNIT_ALIASES.get(unit.lower(), unit or "units")


# ----------------------------------------------------------------------------- ASCII layout

TIMES = "\u00d7"
INDENT = "  "        # the "= definition" line and the division steps sit two spaces in from the title
STEP_INDENT = "     "  # flat operations (sum, difference) step their evaluation lines further inward


def _center(text, width):
    """Center text in width, putting any odd space on the right (keeps 3.2 and 12.2 decimal-aligned)."""
    left = (width - len(text)) // 2
    return " " * left + text + " " * (width - len(text) - left)


def _bracket(numerator, denominator, indent, suffix=""):
    """A stacked division inside 3-row-tall square brackets, sized to the widest number:

        ┌       ┐
        │  3.2  │
        │ ----- │ × 100
        │ 12.2  │
        └       ┘
    """
    width = max(len(numerator), len(denominator)) + 1
    inner = width + 2
    return [indent + "\u250c" + " " * inner + "\u2510",
            indent + "\u2502 " + _center(numerator, width) + " \u2502",
            indent + "\u2502 " + "-" * width + " \u2502" + suffix,
            indent + "\u2502 " + _center(denominator, width) + " \u2502",
            indent + "\u2514" + " " * inner + "\u2518"]


DEFINITION_WIDTH = 46  # keep formula lines narrow enough for half of a two-column receipt


def _definition(label, terms, operator):
    """The metric title flush left, then '  = A op B', stacked one term per line when too wide for the column."""
    rhs = f"{INDENT}= " + f" {operator} ".join(terms)
    if len(rhs) <= DEFINITION_WIDTH:
        return [label, rhs]
    return [label, f"{INDENT}= {terms[0]}"] + [f"{INDENT}  {operator} {term}" for term in terms[1:]]


def _percent(number, decimals, signed=False):
    return f"{'+' if signed and number > 0 else ''}{fmt(number, decimals)}%"


def _ascii(operation, label, inputs, values, result, rounded, result_unit):
    """Human-readable arithmetic: bracketed sub-fractions for divisions, stepped lines for flat operations."""
    names = [item["name"] for item in inputs]
    shown = [fmt(value) for value in values]
    x100 = f" {TIMES} 100"
    if operation == "percent_of":
        return [*_definition(label, [names[0], names[1] + x100], "/"), "",
                *_bracket(shown[0], shown[1], INDENT, x100), "",
                f"{INDENT}= {fmt(values[0] / values[1])}{x100}",
                f"{INDENT}= {_percent(result, 4)}", f"{INDENT}= {_percent(rounded, 2)}"]
    if operation == "percent_change":
        delta = values[0] - values[1]
        return [*_definition(label, [f"({names[0]} - {names[1]})", names[1] + x100], "/"), "",
                *_bracket(f"{shown[0]} - {shown[1]}", shown[1], INDENT, x100), "",
                f"{INDENT}= {fmt(delta)} / {shown[1]}{x100}", f"{INDENT}= {fmt(delta / values[1])}{x100}",
                f"{INDENT}= {_percent(result, 4)}", f"{INDENT}= {_percent(rounded, 2, signed=True)}"]
    if operation == "ratio":
        return [*_definition(label, names, "/"), "", *_bracket(shown[0], shown[1], INDENT), "",
                f"{INDENT}= {fmt(result)}", f"{INDENT}= {fmt(rounded, 2)}{TIMES}"]
    operator = "-" if operation == "difference" else "+"
    return [*_definition(label, names, operator), f"{STEP_INDENT}= " + f" {operator} ".join(shown),
            f"{STEP_INDENT}= {fmt(result)} {result_unit}"]


def _display(operation, rounded, result_unit):
    """The headline result, written the same way as the last line of the arithmetic."""
    if result_unit == "%":
        return _percent(rounded, 2, signed=operation == "percent_change")
    if operation == "ratio":
        return f"{fmt(rounded, 2)}{TIMES}"
    return f"{fmt(rounded, 2)} {result_unit}".strip()


def _bar(operation, inputs, values, rounded):
    """One proportion for the single-accent bar, with a caption saying what it shows; None if not meaningful."""
    names = [item["name"] for item in inputs]
    if any(value < 0 for value in values):
        return None
    if operation == "percent_of" and values[1] > 0:
        return {"fraction": min(values[0] / values[1], 1.0),
                "caption": f"{names[0]} = {fmt(rounded, 2)}% of {names[1]}"}
    if operation == "percent_change" and min(values) > 0:
        new, old = values
        if new >= old:
            return {"fraction": old / new, "caption": f"{names[1]} = {fmt(old / new * 100, 2)}% of {names[0]}; "
                                                      f"the unfilled part is the {fmt(rounded, 2)}% increase"}
        return {"fraction": new / old, "caption": f"{names[0]} = {fmt(new / old * 100, 2)}% of {names[1]}; "
                                                  f"a {fmt(abs(rounded), 2)}% decrease"}
    if operation == "ratio" and max(values) > 0:
        small, large = sorted(range(2), key=lambda i: values[i])
        return {"fraction": values[small] / values[large],
                "caption": f"{names[small]} = {fmt(values[small] / values[large] * 100, 2)}% of {names[large]}"}
    if operation == "difference" and values[0] > 0 and values[1] <= values[0]:
        return {"fraction": values[1] / values[0],
                "caption": f"{names[1]} = {fmt(values[1] / values[0] * 100, 2)}% of {names[0]}"}
    if operation == "sum" and sum(values) > 0:
        largest = max(range(len(values)), key=lambda i: values[i])
        return {"fraction": values[largest] / sum(values),
                "caption": f"Largest item, {names[largest]} = {fmt(values[largest] / sum(values) * 100, 2)}% of the total"}
    return None


# ----------------------------------------------------------------------------- receipt

def _source_label(ref, matches):
    if isinstance(ref, int) and 1 <= ref <= len(matches):
        return f"[{ref}] p.{matches[ref - 1]['page']}"
    return f"[{ref}]"


def build_receipt(spec, matches):
    """Verify a model-proposed calculation against the retrieved excerpts and compute it.

    spec: dict parsed from the model's JSON (operation, label, inputs, stated_result, reason), or None.
    matches: the retrieved excerpts the model saw, numbered from 1 in this order.
    Returns a JSON-serializable receipt; receipt["verified"] is True only if every check passed.
    """
    receipt = {"operation": None, "label": "", "verified": False, "result": None, "rounded": None,
               "result_unit": "", "display": "", "ascii": "", "checks": [], "inputs": [], "bar": None,
               "stated_result": None, "reason": ""}
    checks = receipt["checks"]

    def check(passed, label, detail="", status=None):
        checks.append({"status": status or ("pass" if passed else "fail"), "label": label, "detail": detail})
        return passed

    if not isinstance(spec, dict):
        receipt["reason"] = "The model did not return a readable calculation (expected one JSON object)."
        check(False, "Model returned a calculation plan", receipt["reason"])
        return receipt
    operation = spec.get("operation")
    receipt["label"] = str(spec.get("label") or "Result").strip()[:80]
    receipt["stated_result"] = parse_number(spec.get("stated_result"))
    if operation is None:
        receipt["reason"] = str(spec.get("reason") or "The question does not ask for a supported calculation.")
        return receipt
    if not check(operation in OPERATIONS, "Operation is supported",
                 f"'{operation}'" + ("" if operation in OPERATIONS else f"; supported: {', '.join(OPERATIONS)}")):
        receipt["reason"] = "Unsupported operation."
        return receipt
    receipt["operation"] = operation

    raw_inputs = spec.get("inputs")
    raw_inputs = [item for item in raw_inputs if isinstance(item, dict)] if isinstance(raw_inputs, list) else []
    roles = OPERATIONS[operation]["roles"]
    if roles:
        by_role = {str(item.get("role", "")).strip().lower(): item for item in raw_inputs}
        if all(role in by_role for role in roles):
            ordered = [by_role[role] for role in roles]
        elif len(raw_inputs) == len(roles):
            ordered = raw_inputs
        else:
            ordered = None
        shape_ok = ordered is not None and len(raw_inputs) == len(roles)
        expected = " and ".join(roles)
    else:
        ordered = raw_inputs
        shape_ok = 2 <= len(raw_inputs) <= MAX_SUM_ITEMS
        expected = f"2 to {MAX_SUM_ITEMS} items"
    if not check(shape_ok, "Inputs match the operation", f"expected {expected}; got {len(raw_inputs)} input(s)"):
        receipt["reason"] = "The inputs do not match the operation."
        return receipt

    inputs = []
    for position, item in enumerate(ordered):
        role = roles[position] if roles else "item"
        ref = item.get("ref")
        ref = int(ref) if isinstance(ref, (int, float)) and not isinstance(ref, bool) and float(ref).is_integer() else ref
        quote = str(item.get("quote") or "").strip()
        stated = parse_number(item.get("value"))
        scale = _scale_name(item.get("scale"))
        match = matches[ref - 1] if isinstance(ref, int) and 1 <= ref <= len(matches) else None
        entry = {"role": role, "name": str(item.get("name") or role).strip()[:80], "value": stated,
                 "scale": scale if scale is not None else str(item.get("scale")), "unit": _unit_name(item.get("unit")),
                 "quote": quote, "ref": ref, "citation": _source_label(ref, matches),
                 "accession": match["accession"] if match else None, "page": match["page"] if match else None,
                 "metadata": match["metadata"] if match else None, "used": None, "used_display": ""}
        inputs.append(entry)
        tag = f"{entry['name']} {entry['citation']}"
        if not check(match is not None, f"{tag}: citation points to a retrieved excerpt",
                     "" if match else f"there are {len(matches)} excerpts"):
            continue
        found = bool(quote) and normalize_text(quote) in normalize_text(match["text"])
        check(found, f"{tag}: quote found word-for-word in the excerpt",
              f"\"{quote[:120]}\"" if quote else "no quote given")
        in_quote = stated is not None and any(math.isclose(abs(stated), number, rel_tol=1e-9, abs_tol=1e-12)
                                              for number in numbers_in(quote))
        check(in_quote, f"{tag}: value appears in the quote",
              f"value {fmt(stated) if stated is not None else repr(item.get('value'))}")
        check(scale is not None, f"{tag}: scale is understood", f"'{item.get('scale') or 'none'}'")
    receipt["inputs"] = inputs

    if any(entry["value"] is None or not isinstance(entry["scale"], str) or entry["scale"] not in SCALES
           for entry in inputs):
        receipt["reason"] = "At least one input has no usable number or scale."
        return receipt
    units = {entry["unit"] for entry in inputs}
    check(len(units) == 1, "All inputs use the same unit", ", ".join(sorted(units)))
    distinct = len({(entry["value"], normalize_text(entry["quote"])) for entry in inputs}) == len(inputs)
    check(distinct, "Inputs are different figures", "" if distinct else "the same quoted number is used twice")

    # Do the math in the smallest scale used, so every input shares one scale and scales cancel visibly.
    base_scale = min((entry["scale"] for entry in inputs), key=lambda name: SCALES[name])
    values = []
    for entry in inputs:
        used = entry["value"] * SCALES[entry["scale"]] / SCALES[base_scale]
        entry["used"] = used
        entry["used_display"] = " ".join(part for part in (fmt(used), base_scale, entry["unit"]) if part)
        values.append(used)
    unit = next(iter(units))
    scale_unit = " ".join(part for part in (base_scale, unit) if part)
    converted = [entry for entry in inputs if entry["scale"] != base_scale]
    if converted:
        check(True, "Scales converted to one common scale",
              "; ".join(f"{e['name']}: {fmt(e['value'])} {e['scale']} = {fmt(e['used'])} {base_scale}" for e in converted))

    divisor = {"percent_of": values[-1], "percent_change": values[-1], "ratio": values[-1]}.get(operation)
    if divisor is not None and not check(divisor != 0, "Divisor is not zero", f"{inputs[-1]['name']} = {fmt(divisor)}"):
        receipt["reason"] = "Division by zero."
        return receipt

    if operation == "percent_of":
        result, result_unit = values[0] / values[1] * 100, "%"
    elif operation == "percent_change":
        result, result_unit = (values[0] - values[1]) / values[1] * 100, "%"
    elif operation == "ratio":
        result, result_unit = values[0] / values[1], "x"
    elif operation == "difference":
        result, result_unit = values[0] - values[1], scale_unit
    else:
        result, result_unit = sum(values), scale_unit
    rounded = round(result, 2)
    check(True, "Arithmetic recomputed in Python", f"unrounded {fmt(result, 6)}; rounded to 2 decimals")
    stated = receipt["stated_result"]
    if stated is None:
        check(True, "Model's own result", "not provided; nothing to compare", status="note")
    else:
        agrees = math.isclose(stated, result, rel_tol=0.005, abs_tol=0.01)
        check(agrees, "Model's own result agrees with Python",
              f"model said {fmt(stated, 4)}; Python got {fmt(result, 4)}", status="pass" if agrees else "note")

    receipt.update(result=result, rounded=rounded, result_unit=result_unit,
                   display=_display(operation, rounded, result_unit),
                   ascii="\n".join(_ascii(operation, receipt["label"], inputs, values, result, rounded, result_unit)),
                   bar=_bar(operation, inputs, values, rounded))
    receipt["verified"] = all(item["status"] != "fail" for item in checks)
    if not receipt["verified"]:
        receipt["reason"] = "; ".join(item["label"] for item in checks if item["status"] == "fail")
    return receipt


def format_text(receipt):
    """Plain-text receipt for the CLI."""
    lines = []
    if receipt["operation"] is None:
        lines.append(f"No calculation: {receipt['reason']}")
    else:
        status = "VERIFIED" if receipt["verified"] else "NOT VERIFIED"
        lines += [f"CALCULATION RECEIPT [{status}]", ""]
        if receipt["ascii"]:
            lines += [receipt["ascii"], ""]
        if receipt["inputs"]:
            lines.append("Inputs:")
            for entry in receipt["inputs"]:
                lines.append(f"  {entry['citation']} {entry['name']} = {entry['used_display'] or entry['value']}"
                             f'   "{entry["quote"]}"')
            lines.append("")
    if receipt["checks"]:
        lines.append("Checks:")
        lines += [f"  [{item['status'].upper():4}] {item['label']}" + (f" - {item['detail']}" if item["detail"] else "")
                  for item in receipt["checks"]]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- answer cross-check

CITATION_LABEL = re.compile(r"\[\d+\]")


def check_against_answer(receipt, answer):
    """Add a note-or-pass check: does the written answer state the result Python computed?

    A number in the answer matches when the computed result rounds to it at the answer's own precision
    (26.2295 matches "26.2%" and "26%"); for amounts, a thousand-fold scale difference is tolerated
    ($810 million vs "$0.81 billion"). It never fails the receipt: the arithmetic is verified on its own.
    """
    result = receipt.get("result")
    if result is None or not answer:
        return receipt
    text = CITATION_LABEL.sub(" ", answer)
    targets = [abs(result)] if receipt["result_unit"] == "%" or receipt["operation"] == "ratio" else \
        [abs(result), abs(result) / 1000, abs(result) * 1000]
    found = []
    for raw in NUMBER_IN_TEXT.findall(text):
        number = float(raw.replace(",", ""))
        tolerance = 0.5 * 10 ** -(len(raw.split(".")[1]) if "." in raw else 0)
        if any(abs(number - target) <= tolerance + 1e-9 for target in targets):
            found.append(raw)
    if found:
        receipt["checks"].append({"status": "pass", "label": "Written answer states this result",
                                  "detail": f"answer says {found[0]}; Python got {fmt(result, 4)}"})
    else:
        receipt["checks"].append({"status": "note", "label": "Written answer states this result",
                                  "detail": f"no matching number in the answer; Python got {fmt(result, 4)}"})
    return receipt
