import json
import re
import unittest
from pathlib import Path

from veyra.analysis import ARITIES


ROOT = Path(__file__).resolve().parents[1]


class EditorTests(unittest.TestCase):
    def test_vscode_highlights_all_builtins(self):
        path = ROOT / "editors/vscode/syntaxes/veyra.tmLanguage.json"
        grammar = json.loads(path.read_text(encoding="utf-8"))
        patterns = {rule.get("name"): rule.get("match") for rule in grammar["patterns"]}
        builtin = re.compile(patterns["support.function.veyra"])
        missing = sorted(name for name in ARITIES if not builtin.fullmatch(name))
        self.assertFalse(missing, f"Missing VS Code builtins: {missing}")
