#!/usr/bin/env python3
"""
AQ Adjuster v1.1 — Model Context Protocol (MCP) server
Copyright (c) 2026 Jackson Korakianitis — MIT License

A zero-dependency MCP server (JSON-RPC 2.0 over stdio, one JSON message per line)
that lets any MCP-compatible AI agent or developer tool (Grok Bot, Cursor, Claude,
and others) call AQ Adjuster natively.

Tools:
    score_aq               Linear AQ, Adjusted AQ, band, <35 bottleneck alert, weights
    check_agent_readiness  pass/fail + exact blocking reasons for the readiness profiles
    run_validation_suite   deterministic validation summary (LHS, edges/corners, sensitivity)
    verify_evidence_log    check the SHA-256 integrity hash of a benchmark evidence log

Standard library only. Python 3.9+.

Usage:
    python3 aq_mcp_server.py              # serve MCP over stdio
    python3 aq_mcp_server.py --self-test  # run built-in checks and exit
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import aq_formula  # noqa: E402
import aq_profiles  # noqa: E402
import aq_validation_suite as vs  # noqa: E402
import aq_live_benchmark as lb  # noqa: E402

__version__ = "1.1.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis — MIT License"
SERVER_NAME = "aq-adjuster"
SUPPORTED_PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26", "2024-11-05"]
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
DIMENSIONS = list(aq_formula.DIMENSIONS)
MAX_LHS_SAMPLES = 5000
DEFAULT_LHS_SAMPLES = 200

# JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class ToolError(Exception):
    """A tool-level error, reported to the client as an isError result."""


# ------------------------------------------------------------------ schemas
def _dim_props():
    props = {}
    for d in DIMENSIONS:
        props[d] = {
            "type": "number", "minimum": 0, "maximum": 100,
            "description": "%s score (0-100), weight %d%%" % (aq_formula.LABELS[d], aq_formula.WEIGHTS[d]),
        }
    return props


_V11_PROPS = {
    "diversity_setup_driven": {
        "type": "boolean",
        "default": False,
        "description": ("v1.1 opt-in (default false = exact v1.0). True declares that Diversity & independence is "
                        "setup-driven, so it cannot trigger the <35 bottleneck safeguard. Requires "
                        "diversity_setup_category, diversity_setup_reason and declared_by. Do not use when "
                        "Diversity reflects real system behaviour."),
    },
    "diversity_setup_category": {
        "type": "string",
        "enum": list(aq_formula.VALID_SETUP_CATEGORIES),
        "description": "Setup category behind Diversity (required when diversity_setup_driven is true).",
    },
    "diversity_setup_reason": {
        "type": "string",
        "description": ("Pre-scoring explanation (>= 10 characters) of what setup variable Diversity measures "
                        "(required when diversity_setup_driven is true)."),
    },
    "declared_by": {
        "type": "string",
        "description": ("Evaluation designer or benchmark owner who made the pre-scoring decision "
                        "(required when diversity_setup_driven is true)."),
    },
}
_V11_ARGS = list(_V11_PROPS)

_CONF_PROP = {
    "type": "number", "minimum": 0, "maximum": 100,
    "description": "Evidence Confidence percentage (0-100). Tracked separately and never multiplied into AQ.",
}

TOOLS = [
    {
        "name": "score_aq",
        "title": "Score AQ",
        "description": ("Compute AQ Adjuster for six dimension scores (0-100): Linear AQ, "
                        "Bottleneck-Adjusted AQ, resilience band, the <35 bottleneck alert, and the weights. "
                        "Evidence Confidence is reported separately. By default the result is exactly v1.0. "
                        "v1.1 option: set diversity_setup_driven=true ONLY when the caller has declared, before "
                        "scoring, that Diversity & independence is driven by the test setup (rigs, sites, "
                        "operating conditions, collectors). Diversity then stays in Linear AQ but cannot trigger "
                        "the <35 safeguard. Never set it when Diversity reflects real system behaviour."),
        "inputSchema": {
            "type": "object",
            "properties": dict(_dim_props(), evidence_confidence_pct=_CONF_PROP, **_V11_PROPS),
            "required": DIMENSIONS,
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "check_agent_readiness",
        "title": "Check agent readiness",
        "description": ("Evaluate six dimension scores and Evidence Confidence against the AQ Adjuster readiness "
                        "profiles (general_production, software_agent, high_stakes_physical). Returns pass/fail and "
                        "the exact blocking reasons. Omit 'profile' to check all three. Provisional engineering "
                        "guidance, not a certification."),
        "inputSchema": {
            "type": "object",
            "properties": dict(
                _dim_props(),
                evidence_confidence_pct=_CONF_PROP,
                profile={
                    "type": "string",
                    "enum": list(aq_profiles.PROFILES),
                    "description": "One profile to check; omit to check all three.",
                },
            ),
            "required": DIMENSIONS + ["evidence_confidence_pct"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "run_validation_suite",
        "title": "Run validation suite",
        "description": ("Run the deterministic AQ Adjuster validation suite and return summary statistics: "
                        "Latin Hypercube sampling (bottleneck-cap catches), edge and corner stress tests "
                        "(range, monotonicity, <35 boundary), and +/-10 sensitivity analysis, plus the readiness "
                        "profiles applied to the bundled live logs. Default lhs_samples is 200 for a fast response."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "lhs_samples": {
                    "type": "integer", "minimum": 2, "maximum": MAX_LHS_SAMPLES, "default": DEFAULT_LHS_SAMPLES,
                    "description": "Number of Latin Hypercube points (2-%d, default %d; the published report uses 1000)."
                                   % (MAX_LHS_SAMPLES, DEFAULT_LHS_SAMPLES),
                },
                "include_edge_cases": {
                    "type": "boolean", "default": False,
                    "description": "Include the full table of 38 edge/corner case rows.",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
    {
        "name": "verify_evidence_log",
        "title": "Verify evidence log",
        "description": ("Verify the SHA-256 tamper-evident hash of a JSON evidence log produced by "
                        "aq_live_benchmark.py and return the verified summary (model, dimension scores, AQ, "
                        "Evidence Confidence). Relative paths are resolved from the server's working directory, "
                        "then from the AQ Adjuster repository folder."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "log_path": {"type": "string",
                             "description": "Path to the evidence log JSON, e.g. examples/aq_live_qwen2.5-1.5b_2026-12-21.json"},
            },
            "required": ["log_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    },
]
TOOL_NAMES = [t["name"] for t in TOOLS]


# ------------------------------------------------------------------ helpers
def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_args(args, allowed):
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    unknown = sorted(set(args) - set(allowed))
    if unknown:
        raise ToolError("unknown argument(s): %s (allowed: %s)" % (", ".join(unknown), ", ".join(allowed)))
    return args


def _scores_from_args(args):
    missing = [d for d in DIMENSIONS if d not in args]
    if missing:
        raise ToolError("missing required argument(s): " + ", ".join(missing))
    scores = {}
    for d in DIMENSIONS:
        v = args[d]
        if not _is_number(v):
            raise ToolError("%s must be a number (0-100)" % d)
        if not 0 <= v <= 100:
            raise ToolError("%s out of range (0-100): %r" % (d, v))
        scores[d] = v
    return scores


def _confidence_from_args(args, required):
    if "evidence_confidence_pct" not in args or args["evidence_confidence_pct"] is None:
        if required:
            raise ToolError("missing required argument: evidence_confidence_pct")
        return None
    v = args["evidence_confidence_pct"]
    if not _is_number(v):
        raise ToolError("evidence_confidence_pct must be a number (0-100)")
    if not 0 <= v <= 100:
        raise ToolError("evidence_confidence_pct out of range (0-100): %r" % v)
    return v


# ------------------------------------------------------------------ tools
def tool_score_aq(args):
    args = _check_args(args, DIMENSIONS + ["evidence_confidence_pct"] + _V11_ARGS)
    scores = _scores_from_args(args)
    conf = _confidence_from_args(args, required=False)
    flag = args.get("diversity_setup_driven", False)
    if not isinstance(flag, bool):
        raise ToolError("diversity_setup_driven must be a boolean")
    if flag:
        try:
            r = aq_formula.compute_aq(
                scores, conf,
                diversity_setup_driven=True,
                diversity_setup_category=args.get("diversity_setup_category"),
                diversity_setup_reason=args.get("diversity_setup_reason"),
                declared_by=args.get("declared_by"),
            )
        except ValueError as e:
            raise ToolError(str(e))
        safeguard_dims = aq_formula.SAFEGUARD_DIMS_WHEN_EXEMPT
    else:
        if any(args.get(k) is not None for k in _V11_ARGS[1:]):
            raise ToolError("diversity_setup_category, diversity_setup_reason and declared_by "
                            "need diversity_setup_driven=true")
        r = aq_formula.compute_aq(scores, conf)
        safeguard_dims = DIMENSIONS
    weakest = min(safeguard_dims, key=lambda d: scores[d])
    m = scores[weakest]
    penalty = round(r["linear_aq"] - r["bottleneck_adjusted_aq"], 2)
    r["dimension_scores"] = {aq_formula.LABELS[d]: scores[d] for d in DIMENSIONS}
    r["weights"] = {aq_formula.LABELS[d]: aq_formula.WEIGHTS[d] for d in DIMENSIONS}
    r["bottleneck"] = {
        "threshold": aq_formula.BOTTLENECK_THRESHOLD,
        "rule": "Triggered when any dimension is strictly below 35; Adjusted AQ = max(0, Linear AQ - (35 - min S_i) * 0.55).",
        "slope": aq_formula.BOTTLENECK_SLOPE,
        "triggered": r["bottleneck_triggered"],
        "alert": r["bottleneck_alert"],
        "weakest_dimension": aq_formula.LABELS[weakest],
        "weakest_score": m,
        "penalty_points": penalty,
        "band_capped": r["band"] == "Developing (Bottleneck Capped)",
        "dimensions_below_35": [aq_formula.LABELS[d] for d in DIMENSIONS if scores[d] < aq_formula.BOTTLENECK_THRESHOLD],
    }
    return r


def tool_check_agent_readiness(args):
    args = _check_args(args, DIMENSIONS + ["evidence_confidence_pct", "profile"])
    scores = _scores_from_args(args)
    conf = _confidence_from_args(args, required=True)
    profile = args.get("profile")
    if profile is not None:
        if not isinstance(profile, str) or profile not in aq_profiles.PROFILES:
            raise ToolError("unknown profile: %r (choose from %s)" % (profile, ", ".join(aq_profiles.PROFILES)))
        results = {profile: aq_profiles.evaluate_profile(profile, scores, conf)}
    else:
        results = aq_profiles.evaluate_all(scores, conf)["profiles"]
    passed = [p for p, r in results.items() if r["pass"]]
    return {
        "aq": aq_formula.compute_aq(scores, conf),
        "dimension_scores": {aq_formula.LABELS[d]: scores[d] for d in DIMENSIONS},
        "profiles_checked": list(results),
        "profiles_passed": passed,
        "all_checked_profiles_pass": len(passed) == len(results),
        "profiles": results,
        "note": "Readiness profiles are provisional engineering guidance, not a certification.",
    }


def tool_run_validation_suite(args):
    args = _check_args(args, ["lhs_samples", "include_edge_cases"])
    n = args.get("lhs_samples", DEFAULT_LHS_SAMPLES)
    if n is None:
        n = DEFAULT_LHS_SAMPLES
    if isinstance(n, float) and n.is_integer():
        n = int(n)
    if isinstance(n, bool) or not isinstance(n, int):
        raise ToolError("lhs_samples must be an integer")
    if not 2 <= n <= MAX_LHS_SAMPLES:
        raise ToolError("lhs_samples out of range (2-%d): %r" % (MAX_LHS_SAMPLES, n))
    include_cases = args.get("include_edge_cases", False)
    if not isinstance(include_cases, bool):
        raise ToolError("include_edge_cases must be a boolean")

    s1 = vs.step1_latin_hypercube(n=n)
    pts = vs.latin_hypercube(n=n)
    s2 = vs.step2_edges_and_corners(pts)
    s3 = vs.step3_sensitivity()
    a = s2["assertions"]
    corners = [c for c in s2["cases"] if c["case"].startswith("corner")]
    step2 = {
        "edge_cases": len(s2["cases"]),
        "range_0_100": a["range_0_100"],
        "monotonicity_positive_nudges": a["monotonicity_positive_nudges"],
        "boundary_34.99_triggers_35.0_does_not": {
            "dimensions_checked": len(a["boundary_34.99_triggers_35.0_does_not"]["per_dimension"]),
            "pass": a["boundary_34.99_triggers_35.0_does_not"]["pass"],
        },
        "corners_collapse_never_higher": a["corners_collapse_never_higher"],
        "corner_rows": [{k: c[k] for k in ("case", "linear_aq", "adjusted_aq", "band")} for c in corners],
        "all_assertions_pass": s2["all_assertions_pass"],
    }
    if include_cases:
        step2["cases"] = s2["cases"]
    step3 = {}
    for name, b in s3.items():
        step3[name] = {
            "baseline_adjusted_aq": b["baseline_adjusted_aq"],
            "baseline_bottleneck": b["baseline_bottleneck"],
            "largest_adjusted_lever_plus_10": b["largest_adjusted_lever_plus_10"],
            "largest_adjusted_swing": b["largest_adjusted_swing"],
            "per_dimension": [{
                "dimension": row["dimension"],
                "adjusted_delta_plus_10": row["plus_10"]["adjusted_delta"],
                "adjusted_delta_minus_10": row["minus_10"]["adjusted_delta"],
                "adjusted_swing": row["adjusted_swing_plus10_minus_minus10"],
            } for row in b["rows"]],
        }
    step4 = None
    try:
        s4 = vs.step4_profiles()
        step4 = [{
            "log_file": ev["log_file"],
            "model": ev.get("model"),
            "profiles": {pid: {"pass": r["pass"], "blocking_reasons": r["blocking_reasons"]}
                         for pid, r in ev["profiles"].items()},
        } for ev in s4["live_runs"]]
    except (OSError, ValueError, KeyError) as e:
        step4 = {"skipped": "bundled live logs unavailable: %s" % e}

    return {
        "suite": "AQ Adjuster v1.0 validation suite",
        "version": vs.__version__,
        "lhs_samples": n,
        "step1_latin_hypercube": {k: s1[k] for k in (
            "method", "n_points", "seed", "strata_coverage_ok", "sample_sha256", "linear_aq", "adjusted_aq",
            "band_distribution", "bottleneck_alert_runs", "bottleneck_alert_share_pct",
            "linear_ge_70_with_bottleneck", "linear_ge_70_bottleneck_where_adjusted_still_ge_70")},
        "step2_edges_and_corners": step2,
        "step3_sensitivity": step3,
        "step4_live_runs_vs_profiles": step4,
        "all_checks_pass": bool(s1["strata_coverage_ok"] and s2["all_assertions_pass"]),
    }


def _resolve_log_path(p):
    if os.path.isabs(p):
        return p if os.path.isfile(p) else None
    for base in (os.getcwd(), ROOT):
        cand = os.path.join(base, p)
        if os.path.isfile(cand):
            return cand
    return None


def tool_verify_evidence_log(args):
    args = _check_args(args, ["log_path"])
    p = args.get("log_path")
    if not isinstance(p, str) or not p.strip():
        raise ToolError("log_path must be a non-empty string")
    path = _resolve_log_path(p)
    if path is None:
        raise ToolError("log file not found: %s" % p)
    try:
        with open(path, encoding="utf-8") as f:
            log = json.load(f)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        raise ToolError("could not read log as JSON: %s" % e)
    if not isinstance(log, dict):
        raise ToolError("evidence log must be a JSON object")
    if "sha256" not in log:
        raise ToolError("file has no 'sha256' field; not an aq_live_benchmark.py evidence log")
    try:
        ok = bool(lb.verify_log(log))
    except (TypeError, ValueError) as e:
        raise ToolError("could not verify log: %s" % e)
    body = {k: v for k, v in log.items() if k != "sha256"}
    computed = hashlib.sha256(lb.canonical(body).encode()).hexdigest()
    aq = log.get("aq") if isinstance(log.get("aq"), dict) else {}
    summary = {
        "log_path": path,
        "verified": ok,
        "sha256_recorded": log.get("sha256"),
        "sha256_computed": computed,
        "tool": log.get("tool"),
        "source": log.get("source"),
        "model": (log.get("target") or {}).get("model") if isinstance(log.get("target"), dict) else None,
        "started_utc": log.get("started_utc"),
        "finished_utc": log.get("finished_utc"),
        "dimension_scores": log.get("dimension_scores"),
        "unmeasured_dimensions": log.get("unmeasured_dimensions"),
        "aq": aq,
        "evidence": log.get("evidence"),
    }
    summary["note"] = ("SHA-256 matches: the log has not been altered since it was written." if ok else
                       "SHA-256 MISMATCH: the log was altered after it was written; do not trust its contents.")
    if ok:
        try:
            scores, conf = aq_profiles.scores_from_log(log)
            summary["readiness_profiles"] = {
                pid: {"pass": r["pass"], "blocking_reasons": r["blocking_reasons"]}
                for pid, r in aq_profiles.evaluate_all(scores, conf)["profiles"].items()}
        except (ValueError, KeyError, TypeError):
            pass
    return summary


HANDLERS = {
    "score_aq": tool_score_aq,
    "check_agent_readiness": tool_check_agent_readiness,
    "run_validation_suite": tool_run_validation_suite,
    "verify_evidence_log": tool_verify_evidence_log,
}


# ------------------------------------------------------------------ JSON-RPC
def _result(mid, result):
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def _error(mid, code, message, data=None):
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": mid, "error": err}


def _tool_result(payload, is_error=False):
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    out = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if not is_error:
        out["structuredContent"] = payload
    return out


def _handle_tools_call(mid, params):
    if not isinstance(params, dict):
        return _error(mid, INVALID_PARAMS, "tools/call requires a params object")
    name = params.get("name")
    if not isinstance(name, str):
        return _error(mid, INVALID_PARAMS, "tools/call requires a string 'name'")
    if name not in HANDLERS:
        return _error(mid, INVALID_PARAMS, "Unknown tool: %s" % name, {"available_tools": TOOL_NAMES})
    args = params.get("arguments", {})
    try:
        payload = HANDLERS[name](args)
    except ToolError as e:
        return _result(mid, _tool_result({"error": str(e), "tool": name}, is_error=True))
    except Exception as e:  # never crash the server on a tool bug
        return _result(mid, _tool_result({"error": "internal tool error: %s: %s" % (type(e).__name__, e),
                                          "tool": name}, is_error=True))
    return _result(mid, _tool_result(payload))


def handle_message(msg):
    """Handle one decoded JSON-RPC message. Returns a response dict, or None for notifications."""
    if isinstance(msg, list):
        return _error(None, INVALID_REQUEST, "JSON-RPC batches are not supported")
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        mid = msg.get("id") if isinstance(msg, dict) else None
        return _error(mid, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")
    method = msg["method"]
    is_notification = "id" not in msg
    mid = msg.get("id")
    params = msg.get("params")

    if is_notification:
        return None  # notifications/initialized, notifications/cancelled, etc. get no response

    if method == "initialize":
        requested = params.get("protocolVersion") if isinstance(params, dict) else None
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        return _result(mid, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "title": "AQ Adjuster v1.1", "version": __version__},
            "instructions": ("AQ Adjuster v1.1 resilience scoring (v1.0 by default). Use score_aq for the score, "
                             "check_agent_readiness for deployment profiles, run_validation_suite for the "
                             "deterministic validation summary, and verify_evidence_log to check a benchmark "
                             "evidence log's SHA-256. Experimental tool, not a certification."),
        })
    if method == "ping":
        return _result(mid, {})
    if method == "tools/list":
        return _result(mid, {"tools": TOOLS})
    if method == "tools/call":
        return _handle_tools_call(mid, params)
    return _error(mid, METHOD_NOT_FOUND, "Method not found: %s" % method)


def serve(stdin=None, stdout=None):
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            resp = _error(None, PARSE_ERROR, "Parse error")
        else:
            try:
                resp = handle_message(msg)
            except Exception as e:
                mid = msg.get("id") if isinstance(msg, dict) else None
                resp = _error(mid, INTERNAL_ERROR, "Internal error: %s" % e)
        if resp is not None:
            stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0


# ------------------------------------------------------------------ self-test
def self_test():
    import unittest

    class MCPSelfTest(unittest.TestCase):
        def call(self, name, arguments):
            return handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                   "params": {"name": name, "arguments": arguments}})["result"]

        def test_initialize_and_list(self):
            r = handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                "params": {"protocolVersion": "2024-11-05"}})["result"]
            self.assertEqual(r["protocolVersion"], "2024-11-05")
            self.assertIsNone(handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            self.assertEqual(handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"], {})
            tools = handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
            self.assertEqual([t["name"] for t in tools],
                             ["score_aq", "check_agent_readiness", "run_validation_suite", "verify_evidence_log"])

        def test_score_reference_case(self):
            s = self.call("score_aq", dict(zip(DIMENSIONS, [100, 96, 100, 0, 100, 100]),
                                           evidence_confidence_pct=80))["structuredContent"]
            self.assertEqual((s["linear_aq"], s["bottleneck_adjusted_aq"]), (81.52, 62.27))
            self.assertEqual(s["band"], "Developing (Bottleneck Capped)")
            self.assertTrue(s["bottleneck"]["triggered"])

        def test_readiness(self):
            s = self.call("check_agent_readiness", dict(zip(DIMENSIONS, [80] * 6),
                                                       evidence_confidence_pct=85))["structuredContent"]
            self.assertEqual(s["profiles_passed"], ["general_production", "software_agent", "high_stakes_physical"])

        def test_validation(self):
            s = self.call("run_validation_suite", {})["structuredContent"]
            self.assertTrue(s["all_checks_pass"])
            self.assertEqual(s["lhs_samples"], 200)

        def test_verify(self):
            s = self.call("verify_evidence_log",
                          {"log_path": "examples/aq_live_qwen2.5-1.5b_2026-12-21.json"})["structuredContent"]
            self.assertTrue(s["verified"])
            self.assertEqual(s["aq"]["bottleneck_adjusted_aq"], 83.58)

        def test_errors(self):
            r = handle_message({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                                "params": {"name": "nope", "arguments": {}}})
            self.assertEqual(r["error"]["code"], INVALID_PARAMS)
            self.assertTrue(self.call("score_aq", dict(zip(DIMENSIONS, [101, 0, 0, 0, 0, 0])))["isError"])
            self.assertEqual(handle_message({"jsonrpc": "2.0", "id": 10, "method": "x/y"})["error"]["code"],
                             METHOD_NOT_FOUND)

    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MCPSelfTest))
    return 0 if res.wasSuccessful() else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--self-test" in argv:
        return self_test()
    if "-h" in argv or "--help" in argv:
        print(__doc__.strip())
        print("\nTools: " + ", ".join(TOOL_NAMES))
        return 0
    if "--version" in argv:
        print("%s %s" % (SERVER_NAME, __version__))
        return 0
    if argv:
        sys.stderr.write("unknown argument(s): %s (use --help)\n" % " ".join(argv))
        return 2
    return serve()


if __name__ == "__main__":
    sys.exit(main())
