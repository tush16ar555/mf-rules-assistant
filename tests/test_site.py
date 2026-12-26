"""The web page has its own copy of the checks in JavaScript. Both must give the same result."""
import json
import shutil
import subprocess

import pytest

from mfrules.answer import NOT_FOUND, SYSTEM, build_messages, check

SOURCES = [
    {"document": "D", "label": "para 1.2", "heading": "Payment", "text": "Pay within three working days."},
    {"document": "D", "label": "para 1.3", "heading": "Limit", "text": "Seventy-five per cent of Rs. 1,250 crore, or 2.10%."},
]
ANSWERS = [
    "Within 3 days [1].", "It is 75% of 1250 crore [2].", "It is 2.1% [1, 2].", "It is 9% [2].",
    "Yes [7].", "No source here, 3 days.", NOT_FOUND,
    "The provided sources do not contain this.",
]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_code_agrees_with_python():
    script = """
      import { buildMessages, check, closest } from './site/rules.js';
      const { sources, answers, system } = JSON.parse(process.argv[1]);
      console.log(JSON.stringify({
        checks: answers.map((a) => check(a, sources)),
        messages: buildMessages('Why?', sources, system),
        order: closest([1, 0], Int8Array.from([0, 127, 127, 0, 90, 90]), 2, 3).map((hit) => hit.row),
      }));"""
    given = json.dumps({"sources": SOURCES, "answers": ANSWERS, "system": SYSTEM})
    run = subprocess.run(["node", "--input-type=module", "-e", script, given], capture_output=True, text=True, check=True)
    result = json.loads(run.stdout)
    for text, js in zip(ANSWERS, result["checks"]):
        py = check(text, SOURCES)
        assert (js["refused"], js["cited"], js["invalid"]) == (py["refused"], py["cited"], py["invalid_citations"])
        assert js["unsupported"] == [float(n) for n in py["unsupported_numbers"]]
    assert result["messages"] == build_messages("Why?", SOURCES)
    assert result["order"] == [1, 2, 0]
