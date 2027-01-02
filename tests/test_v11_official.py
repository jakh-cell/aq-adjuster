"""Tests for AQ Adjuster v1.1 official (aq_formula.py with the opt-in diversity_setup_driven flag).

Checks:
  * the default output equals the v1.0 release (git tag v1.0.0) bit-for-bit, on a dense
    score grid, on random scores, and on every six-score vector stored in examples/;
  * the default CLI output equals the v1.0 CLI output byte-for-byte;
  * the flag only changes the bottleneck trigger when it came from Diversity;
  * the flag has no effect when Diversity is not the minimum;
  * the audit metadata is required and validated;
  * the MCP score_aq tool exposes the flag and keeps its default output unchanged.

Standard library only. Runs offline.
"""
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_formula_v11 as cand  # noqa: E402

DIMS = aq_formula.DIMENSIONS
AUDIT = dict(
    diversity_setup_category="operating_condition_count",
    diversity_setup_reason="Single fixed dynamometer load (1 of 4 test-rig loads)",
    declared_by="Benchmark designer",
)
SCORED_KEYS = ("linear_aq", "bottleneck_adjusted_aq", "bottleneck_triggered", "bottleneck_alert", "band")


def _load_v10_release():
    """Return the aq_formula module as released in tag v1.0.0, or None if git/tag is unavailable."""
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", "v1.0.0:aq_formula.py"],
                             capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if src.returncode != 0:
        return None
    d = tempfile.mkdtemp(prefix="aq-v10-")
    path = os.path.join(d, "aq_formula_v10_release.py")
    with open(path, "wb") as f:
        f.write(src.stdout)
    import importlib.util
    spec = importlib.util.spec_from_file_location("aq_formula_v10_release", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def _example_vectors():
    """Every list of six numbers in 0-100 stored in examples/*.json (candidate score vectors)."""
    out = []
    ex = os.path.join(ROOT, "examples")
    for name in sorted(os.listdir(ex)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(ex, name), encoding="utf-8") as f:
            data = json.load(f)
        stack = [data]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                stack.extend(o.values())
            elif isinstance(o, list):
                if len(o) == 6 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 100
                                       for v in o):
                    out.append([float(v) for v in o])
                stack.extend(o)
    return out


def _grid():
    vals = [0, 10, 20, 30, 34.99, 35, 35.01, 50, 69.99, 70, 85, 100]
    vecs = [list(v) for v in itertools.product([0, 20, 34.99, 35, 60, 100], repeat=6)]
    rng = random.Random(20270101)
    for _ in range(3000):
        vecs.append([round(rng.uniform(0, 100), 2) for _ in range(6)])
    for v in vals:
        vecs.append([v] * 6)
    return vecs


class TestVersion(unittest.TestCase):
    def test_package_version(self):
        self.assertEqual(aq_formula.__version__, "1.1.0")
        self.assertEqual(aq_formula.V1_0_VERSION, "1.0.0")

    def test_constants_unchanged(self):
        self.assertEqual([aq_formula.WEIGHTS[d] for d in DIMS], [18, 12, 22, 18, 16, 14])
        self.assertEqual(aq_formula.BOTTLENECK_THRESHOLD, 35.0)
        self.assertEqual(aq_formula.BOTTLENECK_SLOPE, 0.55)


class TestDefaultEqualsV10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loaded = _load_v10_release()
        cls.v10 = loaded[0] if loaded else None
        cls.v10_path = loaded[1] if loaded else None

    def test_default_results_bit_identical_to_v1_0_release(self):
        if self.v10 is None:
            self.skipTest("git tag v1.0.0 not available")
        self.assertEqual(self.v10.__version__, "1.0.0")
        vecs = _grid() + _example_vectors()
        self.assertGreater(len(vecs), 5000)
        for v in vecs:
            for conf in (None, 0, 42.5, 100):
                a = json.dumps(self.v10.compute_aq(v, conf), sort_keys=False)
                b = json.dumps(aq_formula.compute_aq(v, conf), sort_keys=False)
                self.assertEqual(a, b, v)
                c = json.dumps(aq_formula.compute_aq(v, conf, diversity_setup_driven=False))
                self.assertEqual(a, c, v)
                d = json.dumps(aq_formula.compute_aq(dict(zip(DIMS, v)), conf))
                self.assertEqual(a, d, v)

    def test_default_cli_output_identical_to_v1_0_release(self):
        if self.v10 is None:
            self.skipTest("git tag v1.0.0 not available")
        cases = [
            ["52", "52", "52", "52", "52", "52", "--confidence", "60"],
            ["100", "96", "100", "0", "100", "100", "--confidence", "80", "--json"],
            ["50", "95", "100", "0", "50", "96"],
            ["50", "95", "100", "0", "50", "96", "--json"],
            ["35", "35", "35", "35", "35", "35"],
        ]
        for c in cases:
            old = subprocess.run([sys.executable, self.v10_path, *c], capture_output=True, timeout=60)
            new = subprocess.run([sys.executable, os.path.join(ROOT, "aq_formula.py"), *c],
                                 capture_output=True, timeout=60)
            self.assertEqual(old.returncode, new.returncode)
            self.assertEqual(old.stdout, new.stdout, c)

    def test_default_matches_candidate_default(self):
        for v in _grid()[:2000]:
            a = aq_formula.compute_aq(v)
            b = cand.compute_aq(v)
            for k in SCORED_KEYS + ("weakest_dimension", "evidence_confidence_pct"):
                self.assertEqual(a[k], b[k], (v, k))


class TestFlag(unittest.TestCase):
    def flagged(self, v, conf=None):
        return aq_formula.compute_aq(v, conf, diversity_setup_driven=True, **AUDIT)

    def test_flag_matches_candidate_rule(self):
        kw = dict(diversity_setup_exempt=True, diversity_setup_category=AUDIT["diversity_setup_category"],
                  diversity_setup_reason=AUDIT["diversity_setup_reason"], declared_by=AUDIT["declared_by"])
        for v in _grid():
            a = self.flagged(v)
            b = cand.compute_aq(v, **kw)
            for k in SCORED_KEYS + ("safeguard_min_dimension", "exempted_diversity_below_threshold"):
                self.assertEqual(a[k], b[k], (v, k))

    def test_flag_removes_diversity_trigger(self):
        v = [50, 95, 100, 0, 50, 96]
        base = aq_formula.compute_aq(v)
        self.assertTrue(base["bottleneck_triggered"])
        self.assertEqual(base["bottleneck_alert"], "Diversity & independence (0/100)")
        f = self.flagged(v)
        self.assertFalse(f["bottleneck_triggered"])
        self.assertIsNone(f["bottleneck_alert"])
        self.assertEqual(f["linear_aq"], base["linear_aq"])
        self.assertEqual(f["bottleneck_adjusted_aq"], base["linear_aq"])
        self.assertEqual(f["version"], "AQ v1.1.0")
        self.assertTrue(f["exempted_diversity_below_threshold"])
        self.assertEqual(f["diversity_exemption_audit"]["declared_by"], "Benchmark designer")

    def test_flag_moves_trigger_to_next_weakest_when_another_is_below_35(self):
        v = [50, 20, 90, 10, 90, 90]
        base = aq_formula.compute_aq(v)
        self.assertEqual(base["bottleneck_alert"], "Diversity & independence (10/100)")
        f = self.flagged(v)
        self.assertTrue(f["bottleneck_triggered"])
        self.assertEqual(f["bottleneck_alert"], "Containment (20/100)")
        self.assertEqual(f["safeguard_min_dimension"], "Containment")

    def test_flag_no_effect_when_diversity_is_not_minimum(self):
        checked = 0
        for v in _grid():
            m = min(v)
            if v[3] == m:
                continue  # Diversity is (tied for) the minimum
            checked += 1
            a = aq_formula.compute_aq(v, 55)
            b = self.flagged(v, 55)
            for k in SCORED_KEYS + ("weakest_dimension", "evidence_confidence_pct"):
                self.assertEqual(a[k], b[k], (v, k))
        self.assertGreater(checked, 1000)

    def test_flag_no_effect_when_diversity_tied_minimum_with_earlier_dimension(self):
        # min() picks the first dimension in order, so an earlier tie keeps the same trigger.
        v = [10, 80, 80, 10, 80, 80]
        a = aq_formula.compute_aq(v)
        b = self.flagged(v)
        for k in SCORED_KEYS:
            self.assertEqual(a[k], b[k], k)

    def test_linear_aq_always_includes_diversity(self):
        for v in ([50, 95, 100, 0, 50, 96], [0, 0, 0, 0, 0, 0], [100, 96, 100, 0, 100, 100]):
            self.assertEqual(self.flagged(v)["linear_aq"], aq_formula.compute_aq(v)["linear_aq"])

    def test_confidence_still_separate(self):
        a = self.flagged([50, 95, 100, 0, 50, 96], 10)
        b = self.flagged([50, 95, 100, 0, 50, 96], 95)
        self.assertEqual(a["bottleneck_adjusted_aq"], b["bottleneck_adjusted_aq"])
        self.assertEqual((a["evidence_confidence_pct"], b["evidence_confidence_pct"]), (10, 95))

    def test_audit_required_and_validated(self):
        v = [50, 95, 100, 0, 50, 96]
        with self.assertRaises(ValueError):
            aq_formula.compute_aq(v, diversity_setup_driven=True)
        with self.assertRaises(ValueError):
            aq_formula.compute_aq(v, diversity_setup_driven=True, **dict(AUDIT, diversity_setup_category="behaviour"))
        with self.assertRaises(ValueError):
            aq_formula.compute_aq(v, diversity_setup_driven=True, **dict(AUDIT, diversity_setup_reason="short"))
        with self.assertRaises(ValueError):
            aq_formula.compute_aq(v, diversity_setup_driven=True, **dict(AUDIT, declared_by=" "))
        with self.assertRaises(ValueError):
            aq_formula.compute_aq(v, diversity_setup_driven="yes", **AUDIT)
        with self.assertRaises(ValueError):
            aq_formula.compute_aq(v, diversity_setup_category="operating_condition_count")


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, os.path.join(ROOT, "aq_formula.py"), *args],
                              capture_output=True, text=True, timeout=60)

    def test_version_flag(self):
        p = self.run_cli("--version")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("1.1.0", p.stdout)

    def test_flagged_cli(self):
        p = self.run_cli("50", "95", "100", "0", "50", "96", "--diversity-setup-driven",
                         "--setup-category", "operating_condition_count",
                         "--setup-reason", AUDIT["diversity_setup_reason"],
                         "--declared-by", "Benchmark designer", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        r = json.loads(p.stdout)
        self.assertFalse(r["bottleneck_triggered"])
        self.assertEqual(r["bottleneck_adjusted_aq"], r["linear_aq"])
        self.assertTrue(r["diversity_setup_driven"])

    def test_flagged_cli_without_audit_fails(self):
        p = self.run_cli("50", "95", "100", "0", "50", "96", "--diversity-setup-driven")
        self.assertNotEqual(p.returncode, 0)


def _mcp(msgs):
    inp = "".join(json.dumps(m) + "\n" for m in msgs)
    p = subprocess.run([sys.executable, os.path.join(ROOT, "aq_mcp_server.py")], input=inp,
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    return [json.loads(line) for line in p.stdout.splitlines() if line.strip()]


class TestMcpFlag(unittest.TestCase):
    def call(self, args):
        out = _mcp([{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                     "params": {"name": "score_aq", "arguments": args}}])
        return out[0]["result"]

    def test_schema_lists_flag(self):
        out = _mcp([{"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {}}])
        tools = {t["name"]: t for t in out[0]["result"]["tools"]}
        props = tools["score_aq"]["inputSchema"]["properties"]
        for k in ("diversity_setup_driven", "diversity_setup_category", "diversity_setup_reason", "declared_by"):
            self.assertIn(k, props)
        self.assertEqual(out[1]["result"]["serverInfo"]["version"], "1.1.0")

    def test_default_unchanged_and_flag_works(self):
        args = dict(zip(DIMS, [50, 95, 100, 0, 50, 96]))
        base = self.call(args)["structuredContent"]
        direct = aq_formula.compute_aq([50, 95, 100, 0, 50, 96])
        for k, v in direct.items():
            self.assertEqual(base[k], v)
        self.assertNotIn("diversity_setup_driven", base)
        f = self.call(dict(args, diversity_setup_driven=True, **AUDIT))["structuredContent"]
        self.assertFalse(f["bottleneck_triggered"])
        self.assertFalse(f["bottleneck"]["triggered"])
        self.assertEqual(f["bottleneck"]["penalty_points"], 0.0)
        bad = self.call(dict(args, diversity_setup_driven=True))
        self.assertTrue(bad["isError"])


if __name__ == "__main__":
    unittest.main()
