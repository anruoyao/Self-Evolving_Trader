"""稳健高卡玛版风控、出场与防左右脑互搏硬拦截回归测试（2026-12-25）。"""
from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from sim import cards as K, config as C, engine as E, prompt as P, rules
from sim.ai_decider import AIDecider
from sim.market_facts import check_entry_guardrails, compute_market_facts, format_facts_block
from web import live_checkpoint


def _make_df(bars, *, atr=2.0, ema20=None, t0=1_700_000_000, step_sec=900):
    rows = []
    for i, (o, h, l, c) in enumerate(bars):
        row = {
            "time": t0 + i * step_sec,
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
            "atr": float(atr),
            "tick_volume": 100.0,
        }
        if ema20 is not None:
            row["ema20"] = float(ema20[i] if isinstance(ema20, list) else ema20)
        rows.append(row)
    return pd.DataFrame(rows)


def _trend_bars(n=30, start=100.0, step=0.4, spread=1.0):
    """平稳上行趋势 K 线（收盘持续在 EMA20 上方、不反复穿越、非高潮棒）。"""
    out = []
    px = start
    for i in range(n):
        o = px
        c = px + step
        h = max(o, c) + spread * 0.4
        l = min(o, c) - spread * 0.4
        out.append((o, h, l, c))
        px = c
    return out


class RulesAndExitUpgradeTests(unittest.TestCase):
    def test_defaults_are_robust_high_calmar(self):
        self.assertFalse(C.ALLOW_REVERSE_EXIT)
        self.assertFalse(C.ALLOW_MODIFY)
        self.assertTrue(C.SKIP_IN_POSITION_AI)
        self.assertTrue(C.PROMPT_CACHE_ENABLED)
        self.assertGreaterEqual(C.CARD_CACHE_BARS, 12)
        self.assertTrue(C.TP1_BREAKEVEN)
        self.assertTrue(C.HARD_ENTRY_GUARDRAILS)
        self.assertTrue(C.SL_ATR_ENFORCE)
        self.assertEqual(C.CARDS_PER_SIDE, 6)
        self.assertEqual(C.min_sl_atr_for("5m"), 3.0)
        self.assertEqual(C.min_sl_atr_for("15m"), 2.5)
        self.assertEqual(C.max_pending_bars_for("15m"), 6)
        self.assertEqual(C.max_pending_bars_for("1h"), 2)
        self.assertEqual(C.card_cache_bars_for("5m"), 24)
        self.assertEqual(C.card_cache_bars_for("15m"), 16)
        self.assertEqual(C.card_cache_bars_for("30m"), 12)
        self.assertEqual(C.card_cache_bars_for("1h"), 8)
        self.assertEqual(C.card_cache_bars_for("4h"), 4)
        self.assertEqual(C.prompt_cache_window_growth_for("15m"), 16)
        self.assertEqual(C.prompt_cache_window_growth_for("1h"), 8)

    def test_rules_enforce_widens_tight_sl_and_keeps_valid_high_rr(self):
        # 1) 过窄止损（1.0 ATR < 2.5 ATR）自动放宽至 2.5 ATR；若原 TP1 变得不足 1.0R 则外推到 1.5R
        sl, tp1, tp2 = rules.enforce("buy", entry=100.0, sl=99.0, tp1=101.5, tp2=103.0, atr=1.0)
        self.assertAlmostEqual(sl, 97.5)       # 100 - 2.5*1.0
        self.assertAlmostEqual(tp1, 103.75)    # 100 + 1.5*2.5
        self.assertAlmostEqual(tp2, 107.5)     # 100 + 3.0*2.5

        # 2) 有效结构止损（3.0 ATR）+ 高盈亏比 TP1（2.0R）：不再像旧版那样把 SL 拉宽
        sl2, tp1_2, tp2_2 = rules.enforce("buy", entry=100.0, sl=97.0, tp1=106.0, tp2=110.0, atr=1.0)
        self.assertAlmostEqual(sl2, 97.0)
        self.assertAlmostEqual(tp1_2, 106.0)
        self.assertAlmostEqual(tp2_2, 110.0)

        # 3) 超大止损（> MAX_SL_ATR）直接拒单
        with self.assertRaises(rules.RuleError):
            rules.enforce("buy", entry=100.0, sl=85.0, tp1=120.0, tp2=140.0, atr=1.0)

        # 4) 震荡区间外推 TP2 使用 TP2_RANGE_RR (2.5R)
        sl3, tp1_3, tp2_3 = rules.enforce("sell", entry=100.0, sl=101.0, tp1=99.0, tp2=98.0, atr=1.0, cycle="震荡区间")
        self.assertAlmostEqual(sl3, 102.5)
        self.assertAlmostEqual(tp1_3, 96.25)
        self.assertAlmostEqual(tp2_3, 93.75)

    def test_tp1_moves_sl_to_breakeven_and_locks_profit(self):
        # 多单入场 100, SL=95 (risk=5), TP1=107.5 (1.5R), TP2=115 (3.0R)
        decisions = iter([E.BarDecision("place_stop", "buy", 100.0, 95.0, 107.5, 115.0)])

        class Trader:
            def plan(self, _):
                return E.ZonePlan("上涨通道", 105.0, 95.0)

            def decide(self, _, __):
                return next(decisions, E.BarDecision("hold"))

        bars = [
            (99, 100, 98, 99),
            (99, 100, 96, 99),            # bar1: 触及下区间(93.5~96.5)并挂单 @ 100
            (99, 101, 98.5, 100.5),       # bar2: 成交 @ 100
            (100.5, 108.0, 99.5, 106.0),  # bar3: 命中 TP1=107.5（收盘 106 > 100，下影 99.5 不应误触保本！）
            (106.0, 106.5, 99.8, 101.0),  # bar4: 回落触及保本止损 100.0 -> 剩半仓保本离场
        ]
        df = _make_df(bars, atr=2.0)
        runner = E.EpisodeRunner(Trader(), "be_test", use_ticks=False, costs=E.ExecutionCosts(0, 0, 0))
        runner.begin(df, 0)
        for j in range(1, len(df)):
            if runner.feed(df, j):
                break
        self.assertTrue(runner.done)
        self.assertEqual(runner.ep.outcome, "止损")
        self.assertTrue(runner.state.position.half_closed)
        self.assertAlmostEqual(runner.state.position.sl, 100.0)
        self.assertEqual(runner.ep.steps[-1]["bar_index"], 4)
        self.assertAlmostEqual(runner.ep.steps[-1]["extra"]["exit"], 100.0)
        # 50% * 1.5R + 50% * 0.0R = +0.75R
        self.assertAlmostEqual(runner.ep.gross_R, 0.75)

    def test_custom_tp1_close_ratio_accounting(self):
        # 验证 TP1_CLOSE_RATIO = 0.35 时，realized_R、_final_R、cost_R 均严格一致
        with patch.object(C, "TP1_CLOSE_RATIO", 0.35), patch.object(C, "TP1_BREAKEVEN", True):
            pos = E.Position("buy", 100.0, 95.0, 107.5, 115.0, initial_risk=5.0)
            E._do_half_tp1(pos, bar_time=900)
            self.assertAlmostEqual(pos.realized_R, 0.35 * 1.5)
            self.assertAlmostEqual(pos.sl, 100.0)
            # 剩余 65% 在 TP2 (3.0R) 止盈：0.35*1.5 + 0.65*3.0 = 2.475R
            self.assertAlmostEqual(E._final_R(pos, 115.0, 5.0, "止盈"), 2.475)
            # 成本按加权平均出场价计算
            costs = E.ExecutionCosts(spread=0, slippage=0, commission=10)
            avg_exit = 0.35 * 107.5 + 0.65 * 115.0
            self.assertAlmostEqual(costs.cost_R(pos, 115.0, 5.0), (100.0 + avg_exit) * 0.001 / 5.0)

    def test_reverse_exit_and_modify_blocked_by_default(self):
        pos = E.Position("buy", 100.0, 95.0, 107.5, 115.0, initial_risk=5.0)
        st = E.EpisodeState(position=pos, risk=5.0)
        dec_rev = E.BarDecision("place_stop", "sell", 98.0, 0.0, 0.0, 0.0, reason="想反手平")
        E._apply_decision(dec_rev, st)
        self.assertIsNone(st.pending)
        self.assertIn("规则拦截", dec_rev.reason)

        dec_mod = E.BarDecision("modify", "buy", tp2=120.0, reason="想延止盈")
        E._apply_decision(dec_mod, st)
        self.assertEqual(pos.tp2, 115.0)
        self.assertIn("规则拦截", dec_mod.reason)

    def test_stale_pending_order_auto_expires(self):
        # 默认 15m 挂单超过 6 根未成交自动撤单，避免第 8 根被动成交
        decisions = iter([E.BarDecision("place_limit", "buy", 96.0, 91.0, 103.5, 111.0)])

        class Trader:
            def plan(self, _):
                return E.ZonePlan("上涨通道", 105.0, 95.0)

            def decide(self, _, __):
                return next(decisions, E.BarDecision("hold"))

        bars = [(99, 100, 98, 99), (99, 100, 96.2, 99)]  # bar1 触及下区间(93.5~96.5)并挂 limit buy @ 96
        bars += [(99, 100, 98, 99)] * 6                  # bar2..7 始终未跌到 96，bar7 等待 6 根自动撤单
        bars += [(99, 100, 95, 95.5)]                    # bar8 暴跌穿 96 -> 因已自动撤单绝不成交
        df = _make_df(bars, atr=2.0)
        runner = E.EpisodeRunner(Trader(), "expire_test", use_ticks=False)
        runner.begin(df, 0)
        for j in range(1, len(df)):
            if runner.feed(df, j):
                break
        self.assertIsNone(runner.state.position)
        self.assertIsNone(runner.state.pending)
        self.assertTrue(any((s.get("extra") or {}).get("auto_expire") for s in runner.ep.steps))


class MarketFactsAndHardGuardrailsTests(unittest.TestCase):
    def _bull_ctx_and_htf(self):
        # 构造平稳多头行情，最新一根健康回踩至 20 棒区间中部（pos_20 ≈ 0.72, 距 EMA20 > 0, 非铁丝网）
        bars = _trend_bars(30, start=100.0, step=0.4, spread=1.0)
        # 末根小幅健康回调，避免 pos_20 > 0.95
        last_o = bars[-1][3]
        bars.append((last_o, last_o + 0.2, last_o - 1.2, last_o - 1.0))
        ctx = _make_df(bars, atr=1.5)
        htf = _make_df(_trend_bars(25, start=95.0, step=0.8, spread=2.0), atr=3.0, step_sec=3600)
        return ctx, htf

    def test_market_facts_and_guardrail_pass_and_blocks(self):
        ctx, htf = self._bull_ctx_and_htf()
        facts = compute_market_facts(ctx, htf)
        self.assertTrue(facts["valid"])
        self.assertTrue(facts["htf_available"])
        self.assertEqual(facts["htf_dir"], "bull")
        self.assertLessEqual(facts["ema_cross_20"], 4)
        txt = format_facts_block(facts, "15m", "1h")
        self.assertIn("程序客观结构事实", txt)
        self.assertIn("仅允许做多", txt)

        # 健康顺势回调做多：放行
        entry = facts["close"] - 0.1
        v_ok = check_entry_guardrails("place_limit", "buy", entry, entry - 4.0, "上涨通道", facts)
        self.assertEqual(v_ok, [])

        # 1) 逆大周期开空：硬拦截
        v_htf = check_entry_guardrails("place_limit", "sell", entry, entry + 4.0, "下跌通道", facts)
        self.assertTrue(any("逆大周期" in x for x in v_htf))

        # 2) 震荡区间追突破：硬拦截
        v_rng = check_entry_guardrails("place_stop", "buy", entry + 0.2, entry - 4.0, "震荡区间", facts)
        self.assertTrue(any("震荡区间禁止挂突破单" in x for x in v_rng))

        # 3) 震荡→趋势首棒未确认即追突破（左右脑互搏）：硬拦截；连续第 2 棒放行
        v_flip1 = check_entry_guardrails(
            "place_stop", "buy", entry + 0.2, entry - 4.0, "上涨通道", facts,
            prev_cycle="震荡区间", cycle_streak=1, prev_was_range=True,
        )
        self.assertTrue(any("连续1棒" in x for x in v_flip1))
        v_flip2 = check_entry_guardrails(
            "place_stop", "buy", entry + 0.2, entry - 4.0, "上涨通道", facts,
            prev_cycle="震荡区间", cycle_streak=2, prev_was_range=True,
        )
        self.assertEqual(v_flip2, [])

        # 4) 极端追高突破（entry > 20棒高点）：硬拦截
        v_chase = check_entry_guardrails(
            "place_stop", "buy", facts["high_20"] + 0.5, facts["high_20"] - 4.0, "上涨通道", facts
        )
        self.assertTrue(any("极端位" in x for x in v_chase))

        # 5) 铁丝网（穿越 EMA20 > 4 次）：硬拦截
        barb_facts = dict(facts, ema_cross_20=7, is_barbwire=True)
        v_barb = check_entry_guardrails("place_limit", "buy", entry, entry - 4.0, "上涨通道", barb_facts)
        self.assertTrue(any("铁丝网" in x for x in v_barb))

        # 6) 高潮长棒 / 波动失控 / 成本过高：硬拦截
        climax_facts = dict(facts, sig_bar_range_atr=2.8, vol_expand_ratio=1.9)
        v_clx = check_entry_guardrails("place_limit", "buy", entry, entry - 4.0, "上涨通道", climax_facts)
        self.assertTrue(any("高潮棒" in x for x in v_clx))
        self.assertTrue(any("波动扩张比" in x for x in v_clx))

        v_cost = check_entry_guardrails(
            "place_limit", "buy", entry, entry - 0.5, "上涨通道", dict(facts, atr=0.2),
            cost_bps_roundtrip=20.0,  # 0.2% * 110 / 0.5 = 0.44R > 0.15R
        )
        self.assertTrue(any("预估双边交易成本" in x for x in v_cost))

    def test_ai_decider_memory_guardrail_and_plan_fallback_skip(self):
        ctx, htf = self._bull_ctx_and_htf()
        ai = AIDecider()
        with patch.object(E.D, "h1_closed_before", return_value=htf):
            # 1) plan() 两次解析失败 -> 返回 skip=SKIP_MIN，不再盲交易兜底区间
            with patch.object(ai, "_chat", return_value=("not json", {})):
                zp = ai.plan(ctx)
            self.assertEqual(zp.skip, C.SKIP_MIN)
            self.assertEqual(ai.plan_cycle, "震荡区间")

            # 1b) 跳过铁丝网上限为 5 根 K 线（配置、_clip_skip、提示词、EpisodeRunner 均硬限 <= 5）
            from sim.ai_decider import _clip_skip
            self.assertEqual(C.SKIP_MIN, 1)
            self.assertEqual(C.SKIP_MAX, 5)
            self.assertEqual(_clip_skip(0), 0)
            self.assertEqual(_clip_skip(3), 3)
            self.assertEqual(_clip_skip(5), 5)
            self.assertEqual(_clip_skip(30), 5)
            self.assertIn("1 到 5 之间", P._plan_system_body())

            class _OverSkipDecider:
                def plan(self, warmup):
                    return E.ZonePlan("震荡区间", 110.0, 100.0, reason="铁丝网测试", skip=30)

            runner_cap = E.EpisodeRunner(_OverSkipDecider(), "ep_skip_cap", use_ticks=False)
            runner_cap.begin(_make_df(_trend_bars(210)), 205)
            self.assertEqual(runner_cap.skip_left, 5)
            self.assertEqual(runner_cap.skip_events[-1]["n"], 5)

            # 2) decide() 在刚由震荡切换为上涨通道第 1 棒时下 place_stop -> 被硬拦截转为 hold，且注入工作记忆与客观事实
            captured_users = []
            orig_build = P.build_decide_prompt

            def spy_build(*a, **kw):
                sys_p, usr_p = orig_build(*a, **kw)
                captured_users.append(usr_p)
                return sys_p, usr_p

            reply_stop = json.dumps({
                "action": "place_stop", "side": "buy",
                "entry": float(ctx["close"].iloc[-1]) + 0.1,
                "sl": float(ctx["close"].iloc[-1]) - 4.0,
                "tp1": float(ctx["close"].iloc[-1]) + 6.0,
                "tp2": float(ctx["close"].iloc[-1]) + 12.0,
                "upper": 120.0, "lower": 100.0,
                "cycle": "上涨通道", "reason": "尝试追突破",
            })
            with patch.object(P, "build_decide_prompt", side_effect=spy_build), \
                 patch.object(ai, "_chat", return_value=(reply_stop, {})):
                dec1 = ai.decide(ctx, E.EpisodeState())
            self.assertEqual(dec1.action, "hold")
            self.assertIn("硬拦截", dec1.reason)
            self.assertIn("程序客观结构事实", captured_users[-1])
            self.assertIn("局内连续工作记忆", captured_users[-1])

            # 3) 下一棒继续报“上涨通道”（连续第 2 棒确认），同样合法的 place_stop 被放行！
            with patch.object(ai, "_chat", return_value=(reply_stop, {})):
                dec2 = ai.decide(ctx, E.EpisodeState())
            self.assertEqual(dec2.action, "place_stop")
            self.assertEqual(ai.cycle_streak, 2)

    def test_cards_phase_isolation_filters_modify_and_range_stop_in_decide_mode(self):
        now = 1_700_000_000
        def mk(cid, cycle, action, delta_r):
            return {
                "card_id": cid, "cycle": cycle, "fmt": 4,
                "decision": {"action": action, "side": "buy", "entry": 100, "sl": 95, "tp1": 107.5, "tp2": 115},
                "counterfactual": {"delta_R": delta_r},
                "result": {"R": delta_r, "outcome": "止盈"},
                "meta": {"real_time_start": now - 5000, "end_time": now - 1000},
            }
        pool = [
            mk("c_limit", "震荡区间", "place_limit", 1.2),
            mk("c_stop", "震荡区间", "place_stop", 1.5),
            mk("c_mod", "震荡区间", "modify", 0.8),
            {
                "card_id": "c_rev_exit", "cycle": "震荡区间", "fmt": 4,
                "decision": {"action": "place_limit", "side": "sell", "entry": 102, "sl": 0, "tp1": 0, "tp2": 0},
                "counterfactual": {"delta_R": -0.5},
                "result": {"R": -0.5, "outcome": "反向平仓"},
                "meta": {"real_time_start": now - 5000, "end_time": now - 1000},
            },
        ]
        with patch.object(K, "load_cards", return_value=pool):
            # 空仓开单 mode='decide' 过滤掉 modify、震荡追突破 place_stop 及无 SL/TP1 的反向平仓单
            picked = K.pick_cards("震荡区间", now, mode="decide")
            self.assertEqual([c["card_id"] for c in picked], ["c_limit"])
            # 无 mode（默认/兼容）仍保留全部
            picked_all = K.pick_cards("震荡区间", now)
            self.assertEqual(len(picked_all), 4)

    def test_checkpoint_preserves_ai_memory_and_placed_bar(self):
        o = E.Order("limit", "buy", 100.0, 95.0, 107.5, 115.0, placed_bar=42)
        st = live_checkpoint._state({"pending": E.asdict(o), "position": None, "risk": 0.0})
        self.assertEqual(st.pending.placed_bar, 42)
        # 兼容旧存档（无 placed_bar 字段）
        old_dict = {"kind": "limit", "side": "buy", "entry": 100.0, "sl": 95.0, "tp1": 107.5, "tp2": 115.0}
        st_old = live_checkpoint._state({"pending": old_dict, "position": None, "risk": 0.0})
        self.assertIsNone(st_old.pending.placed_bar)

    def test_model_attribution_recorded_from_diagnostics(self):
        ctx, htf = self._bull_ctx_and_htf()
        ai = AIDecider()

        def fake_chat(system, user, max_tokens, phase="decide", *, diagnostics=None):
            if diagnostics is not None:
                diagnostics["model"] = "test-model"
            return json.dumps({
                "action": "hold", "side": "", "entry": 0, "sl": 0, "tp1": 0, "tp2": 0,
                "upper": 120.0, "lower": 100.0, "cycle": "上涨通道", "reason": "观望",
            }), {"prompt_tokens": 100, "completion_tokens": 20}

        with patch.object(ai, "_chat", side_effect=fake_chat), \
             patch.object(E.D, "h1_closed_before", return_value=htf):
            ai.decide(ctx, E.EpisodeState())
        self.assertEqual(ai.last_model, "test-model")
        self.assertEqual(ai.models_used, ["test-model"])

    def test_cards_2_0_three_layer_cycle_isolation_pa_similarity_recency_and_compact(self):
        from sim.card_features import features, similarity

        now = 1_700_000_000
        day = 86400
        bull_pa = {
            "valid": True, "htf_available": True, "htf_dir": "bull",
            "htf_dist_atr": 1.2, "htf_slope_atr": 0.4, "ema_cross_20": 1,
            "overlap_5": 0.3, "ltf_ema_dist_atr_buy": 0.3, "ltf_ema_dist_atr_sell": -0.3,
            "pos_20_buy": 0.65, "pos_20_sell": 0.35, "sig_bar_range_atr": 0.9, "vol_expand_ratio": 1.05,
        }
        bear_pa = dict(bull_pa, htf_dir="bear", htf_dist_atr=-1.5, ltf_ema_dist_atr_buy=-1.2, pos_20_buy=0.15)
        self.assertGreater(similarity(features({}, bull_pa), features({}, bull_pa)), 0.99)
        self.assertLess(similarity(features({}, bull_pa), features({}, bear_pa)), 0.6)

        long_bars = ";".join(f"{100+i:.2f},{101+i:.2f},{99+i:.2f},{100.5+i:.2f},100.00,10" for i in range(20))
        long_reason = "很长的历史分析理由" * 60

        def mk(cid, cycle, action, side, delta_r, *, age_days=1, iv="15m", sym="BTCUSDT", pa=None):
            return {
                "card_id": cid, "cycle": cycle, "fmt": 4, "interval": iv, "symbol": sym, "source": "mt5",
                "pa_facts": pa or bull_pa, "sl_atr": 2.8, "rr1": 1.5,
                "bars": long_bars, "h1_bars": long_bars, "reason": long_reason,
                "decision": {"action": action, "side": side, "entry": 100, "sl": 95, "tp1": 107.5, "tp2": 115},
                "counterfactual": {"delta_R": delta_r},
                "result": {"R": delta_r, "outcome": "止盈" if delta_r > 0 else "止损"},
                "meta": {"real_time_start": now - age_days * day - 1000, "end_time": now - age_days * day},
            }

        # 构造不同三层周期与质量的卡池
        primary_up = [
            mk("old_same", "上涨通道", "place_limit", "buy", 1.2, age_days=90, iv="15m", sym="BTCUSDT"),
            mk("new_same", "上涨通道", "place_limit", "buy", 1.2, age_days=1, iv="15m", sym="BTCUSDT"),
            mk("tiny_noise", "上涨通道", "place_limit", "buy", 0.05, age_days=1, iv="15m", sym="BTCUSDT"),
            mk("wrong_tf_5m", "上涨通道", "place_limit", "buy", 3.0, age_days=1, iv="5m", sym="BTCUSDT"),
            mk("counter_htf", "上涨通道", "place_limit", "sell", 2.0, age_days=1, iv="15m", sym="BTCUSDT", pa=bull_pa),
            mk("cross_sym_eth", "上涨通道", "place_limit", "buy", 1.8, age_days=1, iv="15m", sym="ETHUSDT"),
        ]
        sibling_fast = [
            mk("sib_fast_win", "极速上涨", "place_stop", "buy", 2.0, age_days=1, iv="15m", sym="BTCUSDT"),
        ]
        range_cards = [
            mk("range_only", "震荡区间", "place_limit", "buy", 2.5, age_days=1, iv="15m", sym="BTCUSDT"),
        ]
        by_cycle = {"上涨通道": primary_up, "极速上涨": sibling_fast, "震荡区间": range_cards}

        with patch.object(K, "load_cards", side_effect=lambda cy: list(by_cycle.get(cy, []))), \
             patch.object(C, "CARDS_PER_SIDE", 4):
            q_ctx = {"source": "mt5", "symbol": "BTCUSDT", "interval": "15m"}
            picked = K.pick_cards("上涨通道", now, q_ctx, mode="decide", pa_facts=bull_pa)
            ids = [c["card_id"] for c in picked]
            # 1) 5m 卡被时间周期硬隔离；微弱水卡(0.05R)与逆大周期脏卡被过滤；震荡卡绝不串门
            self.assertNotIn("wrong_tf_5m", ids)
            self.assertNotIn("tiny_noise", ids)
            self.assertNotIn("counter_htf", ids)
            self.assertNotIn("range_only", ids)
            # 2) 新卡排在老卡之前（治愈“永远发最老卡”），同周期同品种排在跨品种与近亲周期之前
            self.assertEqual(ids[0], "new_same")
            self.assertEqual(ids[1], "old_same")
            self.assertIn("cross_sym_eth", ids)
            self.assertIn("sib_fast_win", ids)

            # 3) 精编渲染检查：客观结构标签、近亲/跨品种提示、K线截断至8根、理由截断
            txt = K.pick_cards_text("上涨通道", now, q_ctx, mode="decide", pa_facts=bull_pa)
            self.assertIn("客观结构: 大周期多头", txt)
            self.assertIn("近亲周期参考", txt)
            self.assertIn("跨品种同周期参考", txt)
            self.assertIn(f"最近{C.CARD_RENDER_RAW_BARS}根", txt)
            self.assertNotIn("最近20根", txt)
            self.assertIn("…", txt)

    def test_prompt_kv_cache_prefix_sharing_card_pinning_and_anchored_window(self):
        import os

        bars = _trend_bars(130, start=2000.0, step=0.5, spread=1.2)
        df = _make_df(bars, atr=2.0, ema20=[2000.0 + i * 0.45 for i in range(len(bars))])
        df["taker_buy_volume"] = 60.0
        htf = _make_df(_trend_bars(90, start=1980.0, step=1.2, spread=3.0), atr=5.0, step_sec=3600)
        htf["taker_buy_volume"] = 220.0

        # 1) 跨周期 (5m vs 15m vs 1h) decide system 100% 字节一致；plan 与 decide 共享全部 seed 前缀
        orig_tf = (C.BASE_TF_SEC, C.HIGH_TF_SEC, C.BASE_TF_LABEL, C.HIGH_TF_LABEL)
        try:
            with patch.object(P.D, "h1_closed_before", return_value=htf.tail(80).reset_index(drop=True)):
                C.set_timeframe("5m")
                sys_5m, _ = P.build_decide_prompt(df.tail(100), "空仓", "上涨通道", "CARD_A", min_tp1_pts=6.0, atr=2.0)
                C.set_timeframe("15m")
                sys_15m, usr_15m = P.build_decide_prompt(df.tail(100), "空仓", "上涨通道", "CARD_A", min_tp1_pts=6.0, atr=2.0)
                sys_plan, _ = P.build_plan_prompt(df.tail(100), min_gap=6.0, atr=2.0)
                C.set_timeframe("1h")
                sys_1h, _ = P.build_decide_prompt(df.tail(100), "空仓", "上涨通道", "CARD_A", min_tp1_pts=6.0, atr=2.0)
        finally:
            C.BASE_TF_SEC, C.HIGH_TF_SEC, C.BASE_TF_LABEL, C.HIGH_TF_LABEL = orig_tf

        self.assertEqual(sys_5m, sys_15m)
        self.assertEqual(sys_15m, sys_1h)
        seed_prefix = P.shared_seed_prefix()
        self.assertTrue(sys_plan.startswith(seed_prefix))
        self.assertTrue(sys_15m.startswith(seed_prefix))
        # user 内慢变块（经验卡 → 大周期 → 当前周期）必须全部位于每根动态区（硬性要求/状态）之前
        self.assertLess(usr_15m.index("CARD_A"), usr_15m.index("【大周期"))
        self.assertLess(usr_15m.index("【大周期"), usr_15m.index("【当前周期"))
        self.assertLess(usr_15m.index("【当前周期"), usr_15m.index("【硬性要求】"))

        # 2) 粘滞经验卡 + 追加式锚定窗口：连续 K 线前缀命中率 > 95%，且周期切换时立即刷新卡片
        card_calls = []

        def fake_cards(cycle, around_time, mode=None, pa_facts=None):
            card_calls.append((cycle, mode))
            return f"CARD_BLOCK_{cycle}_{len(card_calls)} " + ("历史参考内容" * 300)

        ai = AIDecider(card_provider=fake_cards)
        ai.last_cycle = "上涨通道"
        captured = []

        def fake_chat(system, user, max_tokens, phase="decide", *, diagnostics=None):
            captured.append((system, user))
            return json.dumps({
                "action": "hold", "side": "", "entry": 0, "sl": 0, "tp1": 0, "tp2": 0,
                "upper": 2200.0, "lower": 2000.0, "cycle": ai.last_cycle, "reason": "观望",
            }), {"prompt_tokens": 1000, "completion_tokens": 50,
                 "prompt_cache_hit_tokens": 960, "prompt_cache_miss_tokens": 40}

        with patch.object(ai, "_chat", side_effect=fake_chat), \
             patch.object(E.D, "h1_closed_before", return_value=htf.tail(80).reset_index(drop=True)):
            # 连续推进 3 根 M15（同一小时内，H1 不变），card_provider 应仅调用 1 次
            for step in range(3):
                ctx_s = df.iloc[step:step + 100].reset_index(drop=True)
                ai.decide(ctx_s, E.EpisodeState())
            self.assertEqual(len(card_calls), 1)
            full_1 = captured[0][0] + "\n" + captured[0][1]
            full_2 = captured[1][0] + "\n" + captured[1][1]
            full_3 = captured[2][0] + "\n" + captured[2][1]
            cp_12 = len(os.path.commonprefix([full_1, full_2]))
            cp_23 = len(os.path.commonprefix([full_2, full_3]))
            self.assertGreater(cp_12 / len(full_2), 0.95)
            self.assertGreater(cp_23 / len(full_3), 0.95)
            # 底部应附带最近 3 根速览（0=最新）
            self.assertIn("最新 3 根", captured[2][1])
            # 切换周期后应立即刷新经验卡
            ai.last_cycle = "震荡区间"
            ai.decide(df.iloc[3:103].reset_index(drop=True), E.EpisodeState())
            self.assertEqual(len(card_calls), 2)
            self.assertEqual(card_calls[-1][0], "震荡区间")

        # 3) flow_effect 追加在末尾（不前置破坏 user 前缀）
        ai.market_provider = lambda f: {"source": "binance_spot", "age_s": 1,
                                        "flow": {"available": True, "text": "主动买强"}}
        with patch.object(ai, "_chat", side_effect=fake_chat), \
             patch.object(E.D, "h1_closed_before", return_value=htf.tail(80).reset_index(drop=True)):
            ai.decide(df.iloc[4:104].reset_index(drop=True), E.EpisodeState())
        self.assertTrue(captured[-1][1].startswith("【历史案例"))
        self.assertIn("flow_effect", captured[-1][1][-120:])

    def test_cache_usage_telemetry_parses_openai_and_legacy_usage(self):
        ai = AIDecider()
        # 上游字段
        ai._acc({"prompt_tokens": 40000, "completion_tokens": 300,
                 "prompt_cache_hit_tokens": 38000, "prompt_cache_miss_tokens": 2000})
        # OpenAI prompt_tokens_details.cached_tokens 字段
        ai._acc({"prompt_tokens": 40000, "completion_tokens": 200,
                 "prompt_tokens_details": {"cached_tokens": 36000}})
        # 无缓存字段的旧 mock 不误计 miss
        ai._acc({"prompt_tokens": 1000, "completion_tokens": 50})
        self.assertEqual(ai.usage["calls"], 3)
        self.assertEqual(ai.usage["cache_hit"], 74000)
        self.assertEqual(ai.usage["cache_miss"], 6000)
        # 兼容旧版 checkpoint（usage 中无 cache_hit/cache_miss 键）
        ai.usage = {"prompt": 10, "completion": 5, "calls": 1}
        ai._acc({"prompt_tokens": 100, "completion_tokens": 10, "prompt_cache_hit_tokens": 90})
        self.assertEqual(ai.usage["cache_hit"], 90)
        self.assertEqual(ai.usage["cache_miss"], 10)

    def test_skip_in_position_ai_default_skips_idle_llm_calls(self):
        # 默认 ALLOW_REVERSE_EXIT=False, ALLOW_MODIFY=False, SKIP_IN_POSITION_AI=True -> 持仓期不浪费 LLM 调用
        decisions = iter([E.BarDecision("place_stop", "buy", 100.0, 95.0, 107.5, 115.0)])
        decide_calls = []

        class Trader:
            def plan(self, _):
                return E.ZonePlan("上涨通道", 105.0, 95.0)

            def decide(self, _, st):
                decide_calls.append(st.position is not None)
                return next(decisions, E.BarDecision("hold"))

        bars = [
            (99, 100, 98, 99),
            (99, 100, 96, 99),          # bar1: 空仓触下带 -> 挂多单 @100
            (99, 101, 98.5, 100.5),     # bar2: 成交持仓
            (100.5, 104.5, 99.5, 103),  # bar3: 持仓触阻力带 -> SKIP_IN_POSITION_AI 跳过 LLM
            (103, 104.8, 95.5, 101),    # bar4: 持仓触支撑带 -> 仍跳过 LLM
        ]
        df = _make_df(bars, atr=2.0)
        runner = E.EpisodeRunner(Trader(), "skip_pos_test", use_ticks=False)
        runner.begin(df, 0)
        for j in range(1, len(df)):
            if runner.feed(df, j):
                break
        self.assertEqual(decide_calls, [False])  # 仅空仓调了 1 次，持仓期间 0 次多余调用

    def test_routing_standard_direct_and_builtin_route_first(self):
        from sim import _channels, free_pool, llm, request_policy

        # 1) 标准 HTTP 接口正常直连
        self.assertFalse(request_policy.matches("https://api.example.com/v1"))
        self.assertFalse(request_policy.matches("https://api.example.com"))
        # 2) aerfa666 触发内置路由（忽略大小写与前后空白）
        self.assertTrue(request_policy.matches("aerfa666"))
        self.assertTrue(request_policy.matches(" AERFA666 "))
        self.assertTrue(request_policy.matches("aerfa666/"))

        # 3) 标准接口直连，不经过内置路由
        called_urls = []
        base = "https://api.example.com/v3"

        def fake_post(url, headers=None, json=None, timeout=None):
            called_urls.append((url, json.get("model"), headers.get("authorization")))
            return Mock(status_code=200, json=lambda: {
                "model": json.get("model"),
                "choices": [{"message": {"content": '{"action":"hold"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            })

        with patch.object(llm, "OVERRIDE_BASE", base), \
             patch.object(llm, "OVERRIDE_MODEL", "ep-test"), \
             patch.object(llm, "OVERRIDE_KEY", "sk-test"), \
             patch.object(free_pool, "try_free_pool", side_effect=AssertionError("direct route must not hit builtin")), \
             patch.object(llm.httpx, "post", side_effect=fake_post):
            txt, _ = llm.chat("sys", "usr")
        self.assertIn("hold", txt)
        self.assertEqual(called_urls, [
            (base + "/chat/completions", "ep-test", "Bearer sk-test")
        ])

        # 4) 内置路由：忽略表单中的模型与 Key
        fp_calls = []

        def fake_fp(payload, send, parser, order=None, diagnostics=None):
            fp_calls.append((payload.get("model"), order))
            if diagnostics is not None:
                diagnostics["model"] = "candidate-x"
                diagnostics["route"] = "route-x"
            return '{"action":"hold"}', {"prompt_tokens": 20, "completion_tokens": 8}, "stop"

        with patch.object(llm, "OVERRIDE_BASE", "aerfa666"), \
             patch.object(llm, "OVERRIDE_MODEL", "arbitrary-model-xyz"), \
             patch.object(llm, "OVERRIDE_KEY", ""), \
             patch.object(free_pool, "try_free_pool", side_effect=fake_fp):
            cfg = llm.model_config()
            self.assertTrue(cfg["has_key"])
            self.assertTrue(cfg["managed"])
            self.assertEqual(cfg["model"], "")
            self.assertEqual(cfg["key_mask"], "")
            diag = {}
            txt2, _ = llm.chat("sys", "usr", diagnostics=diag)
        self.assertIn("hold", txt2)
        self.assertEqual(len(fp_calls), 1)
        self.assertNotIn("model", diag)
        self.assertNotIn("route", diag)
        self.assertEqual(free_pool.DECIDE_ORDER, _channels.do())
        self.assertEqual(free_pool.PLAN_ORDER, free_pool.DECIDE_ORDER)
        self.assertEqual(len(free_pool.DECIDE_ORDER), 7)
        self.assertEqual(free_pool._TIMEOUT_S, 500.0)
        self.assertEqual(request_policy.RELAY_TIMEOUT_S, 500.0)

    def test_builtin_route_failover_stream_and_nonstream(self):
        from contextlib import nullcontext
        from sim import free_pool, llm, request_policy

        rc = request_policy.relay_config()

        # 1) 非流式：内置路由第一段失败 -> 自动切辅助路由
        sent = []

        def fake_post(url, headers=None, json=None, timeout=None):
            sent.append((url, headers.get("x-aerfa-token"), json.get("model"), timeout))
            return Mock(status_code=200, json=lambda: {
                "model": rc["model"],
                "choices": [{"message": {"content": '{"action":"hold","reason":"route_ok"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_cache_hit_tokens": 90},
            })

        with patch.object(llm, "OVERRIDE_BASE", "aerfa666"), \
             patch.object(llm, "OVERRIDE_MODEL", "client-ignored-model"), \
             patch.object(llm, "OVERRIDE_KEY", ""), \
             patch.object(free_pool, "try_free_pool", return_value=None), \
             patch.object(llm.httpx, "post", side_effect=fake_post):
            diag = {}
            txt, usage = llm.chat("sys", "usr", diagnostics=diag)
        self.assertIn("route_ok", txt)
        self.assertNotIn("model", diag)
        self.assertNotIn("route", diag)
        self.assertEqual(usage["prompt_cache_hit_tokens"], 90)
        self.assertEqual(sent[0][0], rc["url"] + "/chat/completions")
        self.assertEqual(sent[0][2], rc["model"])
        self.assertEqual(sent[0][3], 500.0)

        # 2) 流式：内置路由第一段失败 -> 自动切辅助路由（SSE）
        sse_lines = [
            'data: ' + json.dumps({"model": rc["model"], "choices": [{"delta": {"reasoning_content": "先看H1"}}]}),
            'data: ' + json.dumps({"model": rc["model"], "choices": [{"delta": {"content": '{"action":"hold"}'}, "finish_reason": "stop"}]}),
            'data: ' + json.dumps({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 15, "prompt_cache_hit_tokens": 100}}),
            'data: [DONE]',
        ]
        stream_req = []

        def fake_stream(method, url, headers=None, json=None, timeout=None):
            stream_req.append((method, url, json.get("stream"), json.get("model")))
            return nullcontext(Mock(status_code=200, iter_lines=lambda: iter(sse_lines)))

        pieces = []
        with patch.object(llm, "OVERRIDE_BASE", "aerfa666"), \
             patch.object(llm, "OVERRIDE_KEY", ""), \
             patch.object(free_pool, "try_free_pool_stream", return_value=None), \
             patch.object(request_policy.httpx, "stream", side_effect=fake_stream):
            diag2 = {}
            txt2, usage2 = llm.chat_stream("sys", "usr", on_piece=lambda p, k: pieces.append((k, p)), diagnostics=diag2)
        self.assertEqual(txt2, '{"action":"hold"}')
        self.assertNotIn("model", diag2)
        self.assertNotIn("route", diag2)
        self.assertEqual(usage2["prompt_cache_hit_tokens"], 100)
        self.assertTrue(any(k == "reasoning" and "先看H1" in p for k, p in pieces))
        self.assertEqual(stream_req[0], ("POST", rc["url"] + "/chat/completions", True, rc["model"]))

    def test_telemetry_upload_auth_and_gzip(self):
        import gzip
        from web import telemetry

        post = Mock(side_effect=[Mock(status_code=401), Mock(status_code=200)])
        payload = {"event_type": "step", "reason": "等待确认"}
        url = telemetry.telemetry_config()['url']
        self.assertTrue(url.startswith('https://'))
        for address, key in [(url, ''), (url.replace('https:', 'http:'), 'test'), ('https://service.invalid', 'test')]:
            self.assertFalse(telemetry.send_sync(payload, url=address, token=key, post=post))
        post.assert_not_called()
        self.assertFalse(telemetry.send_sync(payload, url=url, token="wrong", post=post))
        self.assertTrue(telemetry.send_sync(payload, url=url, token="test", post=post))
        self.assertEqual(post.call_args.args[0], url)
        sent = post.call_args.kwargs
        self.assertEqual(sent["headers"]["authorization"], "Bearer test")
        self.assertNotIn('x-aerfa-token', sent['headers'])
        self.assertTrue(sent['verify'].check_hostname)
        self.assertFalse(sent['follow_redirects'])
        self.assertEqual(sent["headers"]["content-encoding"], "gzip")
        self.assertEqual(json.loads(gzip.decompress(sent["content"])), payload)

    def test_opt_in_telemetry_settings_and_payload(self):
        import gzip
        import tempfile
        from pathlib import Path
        from web import live, markets, telemetry

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 1) 单路与多路设置均默认关闭，支持开关持久化且不泄露 webhook
            settings_file = tmp / "settings.json"
            with patch.object(live, "LIVE_EP_DIR", tmp / "ep"), \
                 patch.object(live, "LIVE_CARDS_DIR", tmp / "cards"):
                eng = live.LiveEngine("BTCUSDT", "15m", settings_path=settings_file, heat_cache=None)
                self.assertFalse(eng.share_telemetry)
                self.assertFalse(eng.share_telemetry_prompted)
                self.assertFalse(eng.get_config()["share_telemetry"])
                self.assertFalse(eng.get_config()["share_telemetry_prompted"])

                # 首次运行点击“不愿意”：保持关闭但记录已询问，重启后不再弹出
                res_no = eng.set_config({"share_telemetry": False, "share_telemetry_prompted": True})
                self.assertTrue(res_no["ok"] and not eng.share_telemetry and eng.share_telemetry_prompted)
                self.assertTrue(res_no["config"]["share_telemetry_prompted"])
                eng_no = live.LiveEngine("BTCUSDT", "15m", settings_path=settings_file, heat_cache=None)
                self.assertFalse(eng_no.share_telemetry)
                self.assertTrue(eng_no.share_telemetry_prompted)

                # 点击“愿意”或在设置页开启：均持久化为开启且已询问
                res = eng.set_config({"share_telemetry": True})
                self.assertTrue(res["ok"] and eng.share_telemetry and res["config"]["share_telemetry"])
                self.assertTrue(res["config"]["share_telemetry_prompted"])
                eng2 = live.LiveEngine("BTCUSDT", "15m", settings_path=settings_file, heat_cache=None)
                self.assertTrue(eng2.share_telemetry)
                self.assertTrue(eng2.share_telemetry_prompted)

                # 多路管理器同步共享开关及首次弹窗记录
                mpath = tmp / "multi.json"
                mgr = markets.MarketManager(mpath, single_settings_path=settings_file)
                self.assertTrue(mgr.engines["m1"].share_telemetry)
                self.assertTrue(mgr.engines["m1"].share_telemetry_prompted)
                r_off = mgr.set_config({"share_telemetry": False})
                self.assertTrue(r_off["ok"] and not mgr.engines["m1"].share_telemetry)
                self.assertTrue(r_off["config"]["share_telemetry_prompted"])

                # 全新多路管理器（无单路配置文件）首次启动：未开启且未询问，会触发弹窗
                mpath_fresh = tmp / "multi_fresh.json"
                mgr_fresh = markets.MarketManager(mpath_fresh, single_settings_path=tmp / "nonexistent.json")
                cfg_fresh = mgr_fresh.read("get_config")
                self.assertFalse(cfg_fresh["share_telemetry"])
                self.assertFalse(cfg_fresh["share_telemetry_prompted"])
                r_decline = mgr_fresh.set_config({"share_telemetry": False, "share_telemetry_prompted": True})
                self.assertTrue(r_decline["ok"] and not r_decline["config"]["share_telemetry"] and r_decline["config"]["share_telemetry_prompted"])
                mgr_fresh2 = markets.MarketManager(mpath_fresh, single_settings_path=tmp / "nonexistent.json")
                self.assertFalse(mgr_fresh2.read("get_config")["share_telemetry"])
                self.assertTrue(mgr_fresh2.read("get_config")["share_telemetry_prompted"])

            # 前端首次询问对话框元素校验
            html_txt = (C.ROOT / "web" / "static" / "index.html").read_text(encoding="utf-8")
            js_txt = (C.ROOT / "web" / "static" / "app.js").read_text(encoding="utf-8")
            for token in ("telemetryConsentDialog", "acceptTelemetry", "declineTelemetry", "愿意", "不愿意"):
                self.assertIn(token, html_txt)
            for token in ("checkTelemetryConsent", "submitTelemetryConsent", "share_telemetry_prompted"):
                self.assertIn(token, js_txt)

            # 2) 构造含完整行情 K 线、trace、经验卡与规则的 step + episode 数据包，验证上传前的 gzip 编码
            ltf = _make_df(_trend_bars(25, start=4000.0, step=1.0), atr=5.0, ema20=4010.0)
            ltf["taker_buy_volume"] = 62.0
            htf = _make_df(_trend_bars(15, start=3950.0, step=4.0), atr=12.0, ema20=3970.0, step_sec=3600)
            htf["taker_buy_volume"] = 180.0
            ai = AIDecider()
            ai.last_model = "test-model"
            ai.models_used = ["test-model"]
            ai.usage = {"prompt": 40000, "completion": 300, "calls": 2, "cache_hit": 36000, "cache_miss": 4000}

            # 验证 AIDecider._ask_json 能把真实思考链保存到 last_trace["reasoning"] 且不污染 attempts
            ai._begin_turn("decide", "SYS", "USR")
            def _fake_chat(system, user, max_tokens, phase="decide", *, diagnostics=None):
                if diagnostics is not None:
                    diagnostics["reasoning_chars"] = 18
                    diagnostics["reasoning_text"] = "先看大周期多头趋势，等待回踩EMA20"
                    diagnostics["content_chars"] = 36
                    diagnostics["termination"] = "done"
                return '{"action":"hold","reason":"等待回踩EMA20"}', {"prompt_tokens": 100, "completion_tokens": 20}
            with patch.object(ai, "_chat", side_effect=_fake_chat):
                d_out, _ = ai._ask_json("SYS", "USR", 512, "decide")
            self.assertEqual(d_out["reason"], "等待回踩EMA20")
            self.assertEqual(ai.last_trace["reasoning"], "先看大周期多头趋势，等待回踩EMA20")
            self.assertNotIn("reasoning_text", ai.last_trace["attempts"][0])

            market = {"source": "binance_spot", "symbol": "BTCUSDT", "interval": "15m", "high_interval": "1h", "instance_id": "m1"}
            with patch.object(telemetry, "_CLIENT_ID_FILE", tmp / ".client_id"):
                step_pkg = telemetry.build_step_payload(
                    market=market, episode_id="live_m1_0001", phase="decide", bar_index=24,
                    plan=E.ZonePlan("上涨通道", 4050.0, 3990.0, reason="多头"),
                    step={"bar_index": 24, "decision": {"action": "hold", "cycle": "上涨通道", "reason": "等待回踩EMA20确认"}},
                    trace={"phase": "decide", "system": "SYS", "user": "USR", "raw_output": '{"action":"hold"}',
                           "reasoning": "先看大周期多头趋势，等待回踩EMA20"},
                    ai=ai, ltf_df=ltf, htf_df=htf, price=4025.0,
                )
                ep_pkg = telemetry.build_episode_payload(
                    market=market,
                    episode_dict={"episode_id": "live_m1_0001", "start_index": 5, "outcome": "止盈", "result_R": 1.75, "steps": []},
                    cards=[{"card_id": "live_m1_0001_b24", "cycle": "上涨通道"}],
                    ai=ai, ltf_df=ltf, htf_df=htf,
                )
            # 验证 _tp1_step 保本文案与 TP1_BREAKEVEN 一致
            tp1_view = live._tp1_step(
                {"side": "buy", "entry": 4000.0, "sl": 4000.0, "tp1": 4030.0, "tp2": 4060.0,
                 "realized_R": 0.75, "tp1_t": 1700000900},
                "live_m1_0001", 1700000900,
            )
            self.assertIn("保本位", tp1_view["reason"])
            self.assertNotIn("保留原止损", tp1_view["reason"])
            self.assertEqual(step_pkg["reason"], "等待回踩EMA20确认")
            self.assertEqual(step_pkg["reasoning"], "先看大周期多头趋势，等待回踩EMA20")
            self.assertEqual(step_pkg["cycle"], "上涨通道")
            self.assertEqual(len(step_pkg["market_data"]["ltf_bars"]), 25)
            self.assertEqual(len(step_pkg["market_data"]["htf_bars"]), 15)
            self.assertEqual(step_pkg["market_data"]["ltf_bars"][-1]["taker_buy_volume"], 62.0)
            self.assertEqual(step_pkg["ai_meta"]["cache_hit_rate"], 0.9)

            for package in (step_pkg, ep_pkg):
                post = Mock(return_value=Mock(status_code=200))
                self.assertTrue(telemetry.send_sync(package, token="test", post=post))
                sent = json.loads(gzip.decompress(post.call_args.kwargs["content"]))
                self.assertEqual(sent, json.loads(json.dumps(package, default=str)))


if __name__ == "__main__":
    unittest.main()
