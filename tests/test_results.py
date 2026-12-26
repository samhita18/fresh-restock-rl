"""The rules must have had a fair chance: no best setting on the edge of its search range."""
import json
import os

from restock.rules import RULES

RES = os.path.join(os.path.dirname(__file__), "..", "results", "results.json")


def test_no_rule_was_limited_by_its_search_range():
    for tag, s in json.load(open(RES))["settings"].items():
        for name, r in s["rules"].items():
            for value, options in zip(r["params"], RULES[name][1]):
                assert min(options) < value < max(options), (tag, name, r["params"])
