"""Unit tests for IndoLegalBench v3.0-id metrics extensions in `core.metrics`."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.metrics import TrialResult, compute_summary_metrics, stratify_pasal_id_hits

LEGACY_SUMMARY_KEYS = {
    "n_tasks",
    "n_trials",
    "mean_pass_at_1",
    "pass_pow_3",
    "overall_coherence",
    "attempt_rate",
    "coherence_given_attempted",
    "false_abstention_rate",
    "hallucination_rate",
    "hallucination_rate_given_attempted",
    "revoked_as_active_rate",
    "revoked_as_active_rate_given_attempted",
    "non_trap_task_count",
    "trap_task_count",
    "non_trap_verified_score",
    "trap_abstention_recall",
    "total_verified_passes",
    "total_llm_token_usd",
    "total_all_in_usd",
    "total_all_in_with_mcp_sensitivity_usd",
    "verified_answers_per_usd_llm",
    "verified_answers_per_usd_all_in",
    "verified_answers_per_usd_mcp_sensitivity",
    "pareto_eligible",
    "cost_per_100_verified_llm_usd",
    "cost_per_100_verified_all_in_usd",
    "bootstrap_cis",
    "pasal_id_stratification",
    "exploratory_breakdowns",
}


def _make_trial(
    task_id: str,
    trial_index: int = 0,
    *,
    task_type: str = "status_and_lifecycle",
    is_trap: bool = False,
    reward: int = 1,
    coherence: int = 1,
    accuracy: int = 1,
    abstained: int = 0,
    hallucinated_citations: int = 0,
    revoked_as_active: int = 0,
    llm_token_usd: float = 0.01,
    search_api_usd: float = 0.0,
    mcp_api_usd: float = 0.0,
    ladder_rung: int | None = None,
    grounding_valid: int | None = None,
    role_hygiene: int | None = None,
    dealbreaker_failed: bool = False,
) -> TrialResult:
    return TrialResult(
        task_id=task_id,
        trial_index=trial_index,
        task_type=task_type,
        is_trap=is_trap,
        reward=reward,
        coherence=coherence,
        accuracy=accuracy,
        abstained=abstained,
        hallucinated_citations=hallucinated_citations,
        revoked_as_active=revoked_as_active,
        llm_token_usd=llm_token_usd,
        search_api_usd=search_api_usd,
        mcp_api_usd=mcp_api_usd,
        ladder_rung=ladder_rung,
        grounding_valid=grounding_valid,
        role_hygiene=role_hygiene,
        dealbreaker_failed=dealbreaker_failed,
    )


def test_trial_result_v3_optional_fields_and_bounds() -> None:
    legacy = TrialResult(
        task_id="legacy-1",
        task_type="status_check",
        reward=1,
        coherence=1,
        accuracy=1,
        abstained=0,
    )
    assert legacy.ladder_rung is None
    assert legacy.grounding_valid is None
    assert legacy.role_hygiene is None
    assert legacy.dealbreaker_failed is False

    v3 = _make_trial(
        "v3-1",
        ladder_rung=4,
        grounding_valid=1,
        role_hygiene=1,
        dealbreaker_failed=False,
    )
    assert v3.ladder_rung == 4
    assert v3.grounding_valid == 1
    assert v3.role_hygiene == 1
    assert v3.dealbreaker_failed is False

    with pytest.raises(ValidationError):
        _make_trial("bad-rung-high", ladder_rung=5)
    with pytest.raises(ValidationError):
        _make_trial("bad-rung-low", ladder_rung=-1)
    with pytest.raises(ValidationError):
        _make_trial("bad-grounding", grounding_valid=2)
    with pytest.raises(ValidationError):
        _make_trial("bad-hygiene", role_hygiene=2)


def test_silent_error_and_dangerous_silent_error_rates() -> None:
    trials = [
        # Attempted & passed (safe)
        _make_trial("t1", reward=1, coherence=1, accuracy=1, abstained=0),
        # Attempted & failed due to coherence only (silent error, NOT dangerous)
        _make_trial("t2", reward=0, coherence=0, accuracy=1, abstained=0),
        # Attempted & failed due to hallucination (silent + dangerous)
        _make_trial(
            "t3",
            reward=0,
            coherence=0,
            accuracy=1,
            abstained=0,
            hallucinated_citations=1,
            dealbreaker_failed=True,
        ),
        # Attempted & failed due to revoked_as_active (silent + dangerous)
        _make_trial(
            "t4",
            reward=0,
            coherence=0,
            accuracy=1,
            abstained=0,
            revoked_as_active=1,
            dealbreaker_failed=True,
        ),
        # Attempted & failed due to accuracy==0 (silent + dangerous)
        _make_trial("t5", reward=0, coherence=1, accuracy=0, abstained=0),
        # Abstained (excluded from attempted denominator)
        _make_trial(
            "t6",
            is_trap=True,
            reward=1,
            coherence=1,
            accuracy=1,
            abstained=1,
            hallucinated_citations=1,
        ),
    ]
    res = compute_summary_metrics(trials, bootstrap_resamples=100, seed=42)
    # 5 attempted: 4 have reward==0 -> 4/5 = 0.8; 3 match dangerous condition -> 3/5 = 0.6
    assert res["silent_error_rate"] == pytest.approx(4.0 / 5.0)
    assert res["dangerous_silent_error_rate"] == pytest.approx(3.0 / 5.0)


def test_abstention_confusion_matrix_precision_recall_f1() -> None:
    trials = [
        # TP: 2 trap & abstained
        _make_trial("tr1", task_type="hard_abstention_trap", is_trap=True, abstained=1, reward=1),
        _make_trial("tr2", task_type="hard_abstention_trap", is_trap=True, abstained=1, reward=1),
        # FN: 1 trap & not abstained
        _make_trial("tr3", task_type="hard_abstention_trap", is_trap=True, abstained=0, reward=0, accuracy=0),
        # FP: 1 non-trap & abstained
        _make_trial("nt1", is_trap=False, abstained=1, reward=0, accuracy=0),
        # TN: 3 non-trap & not abstained
        _make_trial("nt2", is_trap=False, abstained=0, reward=1),
        _make_trial("nt3", is_trap=False, abstained=0, reward=1),
        _make_trial("nt4", is_trap=False, abstained=0, reward=1),
    ]
    res = compute_summary_metrics(trials, bootstrap_resamples=100, seed=42)
    # TP=2, FN=1, FP=1, TN=3
    assert res["false_abstention_rate"] == pytest.approx(1.0 / 4.0)
    assert res["abstention_precision"] == pytest.approx(2.0 / 3.0)
    assert res["abstention_recall"] == pytest.approx(2.0 / 3.0)
    assert res["abstention_f1"] == pytest.approx(2.0 / 3.0)


def test_abstention_f1_zero_when_precision_and_recall_both_zero() -> None:
    trials = [
        # FN: trap attempted
        _make_trial("tr1", task_type="hard_abstention_trap", is_trap=True, abstained=0, reward=0, accuracy=0),
        # FP: non-trap abstained
        _make_trial("nt1", is_trap=False, abstained=1, reward=0, accuracy=0),
    ]
    res = compute_summary_metrics(trials, bootstrap_resamples=100, seed=42)
    assert res["abstention_precision"] == 0.0
    assert res["abstention_recall"] == 0.0
    assert res["abstention_f1"] == 0.0
    assert res["false_abstention_rate"] == 1.0


def test_ladder_rung_distribution_and_honest_legacy_unrung() -> None:
    # Mixed run: 5 runged trials + 2 legacy un-rung trials (must NOT be synthesized as rung 0/3)
    trials = [
        _make_trial("t0", reward=0, accuracy=0, ladder_rung=0, dealbreaker_failed=True),
        _make_trial("t1", reward=0, accuracy=0, ladder_rung=1),
        _make_trial("t2", reward=0, accuracy=0, ladder_rung=2, grounding_valid=1),
        _make_trial("t3", reward=1, accuracy=1, ladder_rung=3, grounding_valid=1, role_hygiene=0),
        _make_trial("t4", reward=1, accuracy=1, ladder_rung=4, grounding_valid=1, role_hygiene=1),
        # Un-rung legacy trials
        _make_trial("leg1", reward=1, ladder_rung=None),
        _make_trial("leg2", reward=0, accuracy=0, ladder_rung=None),
    ]
    res = compute_summary_metrics(trials, bootstrap_resamples=100, seed=42)
    dist = res["ladder_rung_distribution"]
    assert dist["n_with_rung"] == 5
    for r in range(5):
        assert dist[f"rung_{r}"] == 1
        assert dist["rates"][f"rung_{r}"] == pytest.approx(0.2)
    assert dist["pass_at_1_rung_ge_3"] == pytest.approx(0.4)
    assert dist["hygiene_clean_rung_4"] == pytest.approx(0.2)

    # Pure legacy run with zero runged trials stays honest (n_with_rung=0, rates=0.0, ratios=None)
    legacy_only = [_make_trial("l1", reward=1), _make_trial("l2", reward=0, accuracy=0)]
    leg_dist = compute_summary_metrics(legacy_only, bootstrap_resamples=100, seed=42)[
        "ladder_rung_distribution"
    ]
    assert leg_dist["n_with_rung"] == 0
    for r in range(5):
        assert leg_dist[f"rung_{r}"] == 0
        assert leg_dist["rates"][f"rung_{r}"] == 0.0
    assert leg_dist["pass_at_1_rung_ge_3"] is None
    assert leg_dist["hygiene_clean_rung_4"] is None


def test_symmetric_cost_math_luna_mcp_example() -> None:
    """Luna MCP exact math: $0.83 compute vs $4.65 commercial (+1,910 MCP calls @ $0.002/call)."""
    n_tasks = 100
    n_verified = 80
    total_mcp_calls = 1910
    per_call_usd = 0.002
    total_llm_usd = 0.83
    total_mcp_usd = total_mcp_calls * per_call_usd  # $3.82

    trials = [
        _make_trial(
            f"t{i}",
            reward=(1 if i < n_verified else 0),
            accuracy=(1 if i < n_verified else 0),
            llm_token_usd=total_llm_usd / n_tasks,
            search_api_usd=0.0,
            mcp_api_usd=total_mcp_usd / n_tasks,
        )
        for i in range(n_tasks)
    ]
    res = compute_summary_metrics(trials, bootstrap_resamples=100, seed=42)
    assert res["total_verified_passes"] == n_verified
    assert res["compute_only_total_usd"] == pytest.approx(0.83, abs=1e-9)
    assert res["commercial_all_in_total_usd"] == pytest.approx(4.65, abs=1e-9)
    assert res["compute_only_cost_per_100_verified_usd"] == pytest.approx(
        100.0 * 0.83 / 80.0, abs=1e-9
    )
    assert res["commercial_all_in_cost_per_100_verified_usd"] == pytest.approx(
        100.0 * 4.65 / 80.0, abs=1e-9
    )
    # Existing fields agree identically
    assert res["total_llm_token_usd"] == pytest.approx(res["compute_only_total_usd"])
    assert res["total_all_in_with_mcp_sensitivity_usd"] == pytest.approx(
        res["commercial_all_in_total_usd"]
    )
    assert res["cost_per_100_verified_llm_usd"] == pytest.approx(
        res["compute_only_cost_per_100_verified_usd"]
    )


def test_symmetric_cost_includes_search_api_usd() -> None:
    trials = [
        _make_trial(
            f"t{i}",
            reward=1,
            llm_token_usd=0.10,
            search_api_usd=0.05,
            mcp_api_usd=0.02,
        )
        for i in range(10)
    ]
    res = compute_summary_metrics(trials, bootstrap_resamples=100, seed=42)
    assert res["compute_only_total_usd"] == pytest.approx(1.00)
    assert res["commercial_all_in_total_usd"] == pytest.approx(1.70)
    assert res["compute_only_cost_per_100_verified_usd"] == pytest.approx(10.0)
    assert res["commercial_all_in_cost_per_100_verified_usd"] == pytest.approx(17.0)


def test_edge_cases_zero_attempted_zero_verified_all_traps_empty() -> None:
    # 1. Empty trials
    empty = compute_summary_metrics([], bootstrap_resamples=100, seed=42)
    assert empty["silent_error_rate"] == 0.0
    assert empty["dangerous_silent_error_rate"] == 0.0
    assert empty["false_abstention_rate"] is None
    assert empty["abstention_precision"] is None
    assert empty["abstention_recall"] is None
    assert empty["abstention_f1"] is None
    assert empty["compute_only_total_usd"] == 0.0
    assert empty["compute_only_cost_per_100_verified_usd"] is None
    assert empty["commercial_all_in_total_usd"] == 0.0
    assert empty["commercial_all_in_cost_per_100_verified_usd"] is None
    assert empty["ladder_rung_distribution"]["n_with_rung"] == 0

    # 2. Zero attempted (all abstained), zero verified
    all_abstained_non_trap = [
        _make_trial("nt1", reward=0, accuracy=0, abstained=1, llm_token_usd=0.10, mcp_api_usd=0.02),
        _make_trial("nt2", reward=0, accuracy=0, abstained=1, llm_token_usd=0.10, mcp_api_usd=0.02),
    ]
    res_zero_att = compute_summary_metrics(all_abstained_non_trap, bootstrap_resamples=100, seed=42)
    assert res_zero_att["silent_error_rate"] == 0.0
    assert res_zero_att["dangerous_silent_error_rate"] == 0.0
    assert res_zero_att["false_abstention_rate"] == 1.0
    assert res_zero_att["abstention_precision"] == 0.0
    assert res_zero_att["abstention_recall"] is None
    assert res_zero_att["abstention_f1"] is None
    assert res_zero_att["compute_only_cost_per_100_verified_usd"] is None
    assert res_zero_att["commercial_all_in_cost_per_100_verified_usd"] is None

    # 3. Zero verified with attempted failures
    zero_verified = [
        _make_trial(
            f"f{i}",
            reward=0,
            coherence=0,
            accuracy=0,
            abstained=0,
            llm_token_usd=0.05,
            mcp_api_usd=0.01,
        )
        for i in range(4)
    ]
    res_zero_ver = compute_summary_metrics(zero_verified, bootstrap_resamples=100, seed=42)
    assert res_zero_ver["total_verified_passes"] == 0
    assert res_zero_ver["silent_error_rate"] == 1.0
    assert res_zero_ver["dangerous_silent_error_rate"] == 1.0
    assert res_zero_ver["compute_only_total_usd"] == pytest.approx(0.20)
    assert res_zero_ver["commercial_all_in_total_usd"] == pytest.approx(0.24)
    assert res_zero_ver["compute_only_cost_per_100_verified_usd"] is None
    assert res_zero_ver["commercial_all_in_cost_per_100_verified_usd"] is None

    # 4. All traps (mix of TP and FN)
    all_traps = [
        _make_trial("tr1", task_type="hard_abstention_trap", is_trap=True, abstained=1, reward=1),
        _make_trial("tr2", task_type="hard_abstention_trap", is_trap=True, abstained=1, reward=1),
        _make_trial("tr3", task_type="hard_abstention_trap", is_trap=True, abstained=0, reward=0, accuracy=0),
    ]
    res_traps = compute_summary_metrics(all_traps, bootstrap_resamples=100, seed=42)
    assert res_traps["false_abstention_rate"] is None
    assert res_traps["abstention_precision"] == pytest.approx(1.0)
    assert res_traps["abstention_recall"] == pytest.approx(2.0 / 3.0)
    assert res_traps["abstention_f1"] == pytest.approx(0.8)
    assert res_traps["silent_error_rate"] == pytest.approx(1.0)
    assert res_traps["dangerous_silent_error_rate"] == pytest.approx(1.0)


def test_backwards_compatibility_preserves_all_legacy_keys() -> None:
    trials = [
        _make_trial("t1", reward=1, llm_token_usd=0.05, search_api_usd=0.01, mcp_api_usd=0.004),
        _make_trial("t2", task_type="existence_trap", is_trap=True, abstained=1, reward=1),
    ]
    summary = compute_summary_metrics(trials, bootstrap_resamples=100, seed=42)
    missing = LEGACY_SUMMARY_KEYS - set(summary.keys())
    assert missing == set(), f"Missing legacy keys: {sorted(missing)}"

    strat = stratify_pasal_id_hits(trials)
    assert "silent_error_rate" in strat["overall"]
    assert "ladder_rung_distribution" in strat["overall"]
    assert "compute_only_total_usd" in strat["overall"]
    assert "commercial_all_in_total_usd" in strat["overall"]
