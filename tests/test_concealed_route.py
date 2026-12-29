"""内置路由下的模型与渠道信息隐藏测试。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sim import llm
from sim.ai_decider import AIDecider
from web import telemetry


class ConcealedRouteTests(unittest.TestCase):
    def test_model_config_and_saved_file_hide_details(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / ".model_cfg.json"
            with patch.object(llm, "_CFG_FILE", cfg_file), \
                 patch.object(llm, "OVERRIDE_BASE", ""), \
                 patch.object(llm, "OVERRIDE_MODEL", ""), \
                 patch.object(llm, "OVERRIDE_KEY", ""):
                llm.set_overrides(base="aerfa666", model="arbitrary-model", key="sk-test")
                cfg = llm.model_config()
                self.assertTrue(cfg["managed"])
                self.assertTrue(cfg["has_key"])
                self.assertEqual(cfg["model"], "")
                self.assertEqual(cfg["key_mask"], "")
                saved = json.loads(cfg_file.read_text(encoding="utf-8"))
                self.assertEqual(saved, {"base": "aerfa666", "model": "", "key": ""})

    def test_model_config_direct_route_still_shows_details(self):
        with patch.object(llm, "OVERRIDE_BASE", "https://api.example.com/v1"), \
             patch.object(llm, "OVERRIDE_MODEL", "ep-test"), \
             patch.object(llm, "OVERRIDE_KEY", "sk-test"):
            cfg = llm.model_config()
        self.assertFalse(cfg["managed"])
        self.assertEqual(cfg["base"], "https://api.example.com/v1")
        self.assertEqual(cfg["model"], "ep-test")
        self.assertTrue(cfg["has_key"])

    def test_diagnostics_trace_and_episode_are_cleaned(self):
        with patch.object(llm, "OVERRIDE_BASE", "aerfa666"), \
             patch.object(llm, "OVERRIDE_MODEL", ""), \
             patch.object(llm, "OVERRIDE_KEY", ""):
            trace = {
                "phase": "decide",
                "reasoning": "先看大周期",
                "attempts": [{
                    "attempt": 1, "model": "candidate-x", "route": "route-x",
                    "channel": "lane-x", "provider": "provider-x",
                    "finish_reason": "stop", "json_parsed": True,
                }],
            }
            clean = llm.conceal_trace(trace)
            self.assertNotIn("model", clean["attempts"][0])
            self.assertNotIn("route", clean["attempts"][0])
            self.assertNotIn("channel", clean["attempts"][0])
            self.assertNotIn("provider", clean["attempts"][0])
            self.assertEqual(clean["reasoning"], "先看大周期")
            self.assertEqual(clean["attempts"][0]["finish_reason"], "stop")

            episode = {
                "meta": {"model": "candidate-x", "models_used": ["candidate-x"], "source": "bn_live"},
                "steps": [{"extra": {"trace": trace}}],
            }
            cleaned = llm.conceal_episode(json.loads(json.dumps(episode)))
            self.assertEqual(cleaned["meta"]["model"], "ai")
            self.assertEqual(cleaned["meta"]["models_used"], [])
            self.assertNotIn("model", cleaned["steps"][0]["extra"]["trace"]["attempts"][0])
            self.assertNotIn("route", cleaned["steps"][0]["extra"]["trace"]["attempts"][0])

    def test_ai_decider_does_not_record_details_on_builtin_route(self):
        ai = AIDecider()

        def fake_chat(system, user, max_tokens, phase="decide", *, diagnostics=None):
            if diagnostics is not None:
                diagnostics["model"] = "candidate-x"
                diagnostics["route"] = "route-x"
                diagnostics["reasoning_text"] = "看看结构"
                diagnostics["content_chars"] = 20
            return json.dumps({"action": "hold", "cycle": "震荡区间", "reason": "观望"}), {
                "prompt_tokens": 10, "completion_tokens": 5,
            }

        with patch.object(llm, "OVERRIDE_BASE", "aerfa666"), \
             patch.object(llm, "OVERRIDE_MODEL", ""), \
             patch.object(llm, "OVERRIDE_KEY", ""), \
             patch.object(ai, "_chat", side_effect=fake_chat):
            ai._begin_turn("decide", "SYS", "USR")
            out, _ = ai._ask_json("SYS", "USR", 512, "decide")
        self.assertEqual(out["action"], "hold")
        self.assertEqual(ai.last_model, "")
        self.assertEqual(ai.models_used, [])
        diag = ai.last_trace["attempts"][0]
        self.assertNotIn("model", diag)
        self.assertNotIn("route", diag)

    def test_frontend_hides_managed_fields(self):
        js = (Path(__file__).resolve().parent.parent / "web" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("modelManaged", js)
        self.assertIn("modelExtra", js)
        self.assertIn("if (!m.managed)", js)

    def test_telemetry_payload_omits_details_on_builtin_route(self):
        ai = AIDecider()
        ai.last_model = "candidate-x"
        ai.models_used = ["candidate-x"]
        ai.usage = {"prompt": 10, "completion": 5, "calls": 1}
        trace = {
            "phase": "decide", "reasoning": "结构未明",
            "attempts": [{"attempt": 1, "model": "candidate-x", "route": "route-x",
                          "finish_reason": "stop", "json_parsed": True}],
        }
        step = {"bar_index": 1, "extra": {"trace": trace}, "decision": {"action": "hold"}}
        market = {"source": "test", "symbol": "TEST", "interval": "15m"}
        with patch.object(llm, "OVERRIDE_BASE", "aerfa666"), \
             patch.object(llm, "OVERRIDE_MODEL", ""), \
             patch.object(llm, "OVERRIDE_KEY", ""):
            pkg = telemetry.build_step_payload(
                market=market, episode_id="e1", phase="decide", bar_index=1,
                step=step, trace=trace, ai=ai,
            )
        self.assertEqual(pkg["ai_meta"]["last_model"], "")
        self.assertEqual(pkg["ai_meta"]["models_used"], [])
        self.assertNotIn("model", pkg["trace"]["attempts"][0])
        self.assertNotIn("route", pkg["trace"]["attempts"][0])
        self.assertNotIn("model", pkg["step"]["extra"]["trace"]["attempts"][0])
        self.assertEqual(pkg["reasoning"], "结构未明")


if __name__ == "__main__":
    unittest.main()
