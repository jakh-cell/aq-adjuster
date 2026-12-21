"""Unit tests for the AQ Adjuster v1.0 MCP server (stdio JSON-RPC 2.0).

Spawns 'python3 aq_mcp_server.py' as a subprocess and exchanges real JSON-RPC messages.

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_profiles  # noqa: E402

SERVER = os.path.join(ROOT, "aq_mcp_server.py")
LOG_15 = os.path.join(ROOT, "examples", "aq_live_qwen2.5-1.5b_2026-12-21.json")
DIMS = list(aq_formula.DIMENSIONS)


def dims(*values):
    return dict(zip(DIMS, values))


class MCPClient:
    def __init__(self, cwd=ROOT):
        self.proc = subprocess.Popen([sys.executable, SERVER], cwd=cwd, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.next_id = 0

    def send_raw(self, text):
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise AssertionError("server closed stdout; stderr: " + self.proc.stderr.read())
        return json.loads(line)

    def request(self, method, params=None):
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw(json.dumps(msg))
        resp = self.read()
        assert resp.get("id") == self.next_id, resp
        return resp

    def notify(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw(json.dumps(msg))

    def call(self, name, arguments=None):
        return self.request("tools/call", {"name": name, "arguments": arguments or {}})

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        finally:
            self.proc.stdout.close()
            self.proc.stderr.close()
            if self.proc.poll() is None:
                self.proc.kill()


class TestMCPServer(unittest.TestCase):
    def setUp(self):
        self.c = MCPClient()

    def tearDown(self):
        code = None
        self.c.close()
        code = self.c.proc.returncode
        self.assertEqual(code, 0, "server should exit cleanly on stdin EOF")

    # ------------------------------------------------------------ protocol
    def test_initialize_initialized_ping(self):
        r = self.c.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "test", "version": "0"}})
        self.assertEqual(r["jsonrpc"], "2.0")
        res = r["result"]
        self.assertEqual(res["protocolVersion"], "2025-06-18")
        self.assertIn("tools", res["capabilities"])
        self.assertEqual(res["serverInfo"]["name"], "aq-adjuster")
        self.c.notify("notifications/initialized")
        pong = self.c.request("ping")
        self.assertEqual(pong["result"], {})

    def test_older_protocol_version_echoed_and_unknown_falls_back(self):
        r = self.c.request("initialize", {"protocolVersion": "2024-11-05"})
        self.assertEqual(r["result"]["protocolVersion"], "2024-11-05")
        r = self.c.request("initialize", {"protocolVersion": "1999-01-01"})
        self.assertIn(r["result"]["protocolVersion"], ["2025-06-18", "2025-03-26", "2024-11-05"])

    def test_tools_list(self):
        tools = self.c.request("tools/list")["result"]["tools"]
        self.assertEqual([t["name"] for t in tools],
                         ["score_aq", "check_agent_readiness", "run_validation_suite", "verify_evidence_log"])
        for t in tools:
            self.assertEqual(t["inputSchema"]["type"], "object")
            self.assertTrue(t["description"])
        self.assertEqual(tools[0]["inputSchema"]["required"], DIMS)

    def test_unknown_method(self):
        r = self.c.request("resources/list")
        self.assertEqual(r["error"]["code"], -32601)

    def test_parse_error_and_invalid_request(self):
        self.c.send_raw("{not json")
        self.assertEqual(self.c.read()["error"]["code"], -32700)
        self.c.send_raw(json.dumps({"id": 77, "method": "ping"}))
        r = self.c.read()
        self.assertEqual(r["error"]["code"], -32600)
        self.assertEqual(r["id"], 77)
        # server still alive afterwards
        self.assertEqual(self.c.request("ping")["result"], {})

    def test_invalid_tool(self):
        r = self.c.call("delete_everything", {})
        self.assertIn("error", r)
        self.assertEqual(r["error"]["code"], -32602)
        self.assertIn("delete_everything", r["error"]["message"])
        self.assertIn("score_aq", r["error"]["data"]["available_tools"])

    # ------------------------------------------------------------ score_aq
    def test_score_aq_reference_case(self):
        r = self.c.call("score_aq", dict(dims(100, 96, 100, 0, 100, 100), evidence_confidence_pct=80))["result"]
        self.assertFalse(r["isError"])
        s = r["structuredContent"]
        self.assertEqual(s, json.loads(r["content"][0]["text"]))
        self.assertEqual(s["linear_aq"], 81.52)
        self.assertEqual(s["bottleneck_adjusted_aq"], 62.27)
        self.assertEqual(s["band"], "Developing (Bottleneck Capped)")
        self.assertTrue(s["bottleneck"]["triggered"])
        self.assertTrue(s["bottleneck"]["band_capped"])
        self.assertEqual(s["evidence_confidence_pct"], 80)
        self.assertEqual(sum(s["weights"].values()), 100)
        direct = aq_formula.compute_aq([100, 96, 100, 0, 100, 100], 80)
        for k, v in direct.items():
            self.assertEqual(s[k], v)

    def test_score_aq_live_05b_bottleneck(self):
        s = self.c.call("score_aq", dims(60, 20, 78.75, 80, 65, 85))["result"]["structuredContent"]
        self.assertEqual((s["linear_aq"], s["bottleneck_adjusted_aq"]), (67.22, 58.97))
        self.assertEqual(s["bottleneck_alert"], aq_formula.compute_aq([60, 20, 78.75, 80, 65, 85])["bottleneck_alert"])
        self.assertEqual(s["bottleneck"]["penalty_points"], 8.25)
        self.assertEqual(s["bottleneck"]["dimensions_below_35"], ["Containment"])
        self.assertIsNone(s["evidence_confidence_pct"])

    def test_score_aq_boundary_35(self):
        at = self.c.call("score_aq", dims(90, 90, 90, 35, 90, 90))["result"]["structuredContent"]
        below = self.c.call("score_aq", dims(90, 90, 90, 34.99, 90, 90))["result"]["structuredContent"]
        self.assertFalse(at["bottleneck_triggered"])
        self.assertTrue(below["bottleneck_triggered"])

    def test_score_aq_invalid_arguments(self):
        for bad in [dims(101, 0, 0, 0, 0, 0), dims(-1, 0, 0, 0, 0, 0), dims("90", 0, 0, 0, 0, 0),
                    dims(True, 0, 0, 0, 0, 0), {"failure_detection": 50},
                    dict(dims(50, 50, 50, 50, 50, 50), evidence_confidence_pct=150),
                    dict(dims(50, 50, 50, 50, 50, 50), typo=1)]:
            r = self.c.call("score_aq", bad)["result"]
            self.assertTrue(r["isError"], bad)
            self.assertIn("error", json.loads(r["content"][0]["text"]))

    # ------------------------------------------------------------ check_agent_readiness
    def test_readiness_all_pass(self):
        s = self.c.call("check_agent_readiness", dict(dims(80, 80, 80, 80, 80, 80),
                                                      evidence_confidence_pct=85))["result"]["structuredContent"]
        self.assertEqual(s["profiles_checked"], list(aq_profiles.PROFILES))
        self.assertTrue(s["all_checked_profiles_pass"])
        for r in s["profiles"].values():
            self.assertTrue(r["pass"])
            self.assertEqual(r["blocking_reasons"], [])

    def test_readiness_live_15b_blocked(self):
        s = self.c.call("check_agent_readiness", dict(dims(100, 100, 66.25, 50, 100, 100),
                                                      evidence_confidence_pct=100))["result"]["structuredContent"]
        self.assertEqual(s["profiles_passed"], [])
        self.assertEqual(s["profiles"]["general_production"]["blocking_reasons"],
                         ["Diversity & independence 50.00 < floor 65"])
        self.assertEqual(s["profiles"]["software_agent"]["blocking_reasons"],
                         ["Recovery 66.25 < floor 75", "Diversity & independence 50.00 < floor 75"])

    def test_readiness_single_profile(self):
        s = self.c.call("check_agent_readiness", dict(dims(100, 100, 66.25, 50, 100, 100),
                                                      evidence_confidence_pct=100,
                                                      profile="high_stakes_physical"))["result"]["structuredContent"]
        self.assertEqual(s["profiles_checked"], ["high_stakes_physical"])
        self.assertFalse(s["profiles"]["high_stakes_physical"]["pass"])

    def test_readiness_invalid(self):
        r = self.c.call("check_agent_readiness", dict(dims(80, 80, 80, 80, 80, 80), evidence_confidence_pct=85,
                                                      profile="gold"))["result"]
        self.assertTrue(r["isError"])
        r = self.c.call("check_agent_readiness", dims(80, 80, 80, 80, 80, 80))["result"]
        self.assertTrue(r["isError"])  # evidence_confidence_pct required

    # ------------------------------------------------------------ run_validation_suite
    def test_validation_suite_default_and_1000(self):
        s = self.c.call("run_validation_suite")["result"]["structuredContent"]
        self.assertEqual(s["lhs_samples"], 200)
        self.assertTrue(s["all_checks_pass"])
        s = self.c.call("run_validation_suite", {"lhs_samples": 1000})["result"]["structuredContent"]
        s1 = s["step1_latin_hypercube"]
        self.assertTrue(s1["strata_coverage_ok"])
        self.assertEqual(s1["linear_ge_70_with_bottleneck"], 21)
        self.assertEqual(s1["linear_ge_70_bottleneck_where_adjusted_still_ge_70"], 5)
        self.assertEqual(s1["band_distribution"]["Developing (Bottleneck Capped)"], 21)
        s2 = s["step2_edges_and_corners"]
        self.assertEqual(s2["edge_cases"], 38)
        self.assertEqual(s2["range_0_100"]["vectors_checked"], 1038)
        self.assertEqual(s2["monotonicity_positive_nudges"]["nudges_checked"], 17914)
        self.assertEqual(s2["monotonicity_positive_nudges"]["violations"], 0)
        self.assertNotIn("cases", s2)
        self.assertEqual(s["step3_sensitivity"]["balanced_optimal"]["largest_adjusted_lever_plus_10"], "Recovery")
        self.assertEqual(s["step3_sensitivity"]["bottleneck_edge_diversity_30"]["largest_adjusted_swing"],
                         "Diversity & independence")
        self.assertEqual(len(s["step4_live_runs_vs_profiles"]), 2)
        full = self.c.call("run_validation_suite", {"include_edge_cases": True})["result"]["structuredContent"]
        self.assertEqual(len(full["step2_edges_and_corners"]["cases"]), 38)

    def test_validation_suite_invalid(self):
        for bad in [{"lhs_samples": 1}, {"lhs_samples": 999999}, {"lhs_samples": "200"}, {"lhs_samples": 2.5}]:
            self.assertTrue(self.c.call("run_validation_suite", bad)["result"]["isError"], bad)

    # ------------------------------------------------------------ verify_evidence_log
    def test_verify_evidence_log_live_15b(self):
        r = self.c.call("verify_evidence_log", {"log_path": "examples/aq_live_qwen2.5-1.5b_2026-12-21.json"})["result"]
        self.assertFalse(r["isError"])
        s = r["structuredContent"]
        self.assertTrue(s["verified"])
        self.assertEqual(s["sha256_recorded"], "524a066de0feb34238860d566ae8953b35638641b61e5b8e9cf7555f4641c895")
        self.assertEqual(s["sha256_computed"], s["sha256_recorded"])
        self.assertEqual(s["model"], "qwen2.5:1.5b")
        self.assertEqual(s["aq"]["bottleneck_adjusted_aq"], 83.58)
        self.assertEqual(s["readiness_profiles"]["software_agent"]["pass"], False)
        cli = subprocess.run([sys.executable, os.path.join(ROOT, "aq_live_benchmark.py"), "--verify", LOG_15],
                             capture_output=True, text=True)
        self.assertEqual(cli.returncode, 0)

    def test_verify_evidence_log_tampered(self):
        tmp = tempfile.mkdtemp()
        try:
            with open(LOG_15, encoding="utf-8") as f:
                log = json.load(f)
            log["aq"]["linear_aq"] = 99.0
            path = os.path.join(tmp, "tampered.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(log, f)
            s = self.c.call("verify_evidence_log", {"log_path": path})["result"]["structuredContent"]
            self.assertFalse(s["verified"])
            self.assertNotEqual(s["sha256_computed"], s["sha256_recorded"])
            self.assertNotIn("readiness_profiles", s)
            self.assertIn("MISMATCH", s["note"])
        finally:
            shutil.rmtree(tmp)

    def test_verify_evidence_log_errors(self):
        for bad in [{}, {"log_path": ""}, {"log_path": 5}, {"log_path": "examples/does_not_exist.json"},
                    {"log_path": "README.md"}, {"log_path": "LICENSE"}]:
            self.assertTrue(self.c.call("verify_evidence_log", bad)["result"]["isError"], bad)


class TestMCPMisc(unittest.TestCase):
    def test_self_test_flag(self):
        r = subprocess.run([sys.executable, SERVER, "--self-test"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_zero_dependencies(self):
        with open(SERVER, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                mods.add((node.module or "").split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"aq_formula", "aq_profiles", "aq_validation_suite",
                                                  "aq_live_benchmark"}
        self.assertTrue(mods <= allowed, mods - allowed)


if __name__ == "__main__":
    unittest.main()
