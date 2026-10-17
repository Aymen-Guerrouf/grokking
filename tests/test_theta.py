from src.choose_theta import select_theta

STEPS = [0, 200, 400, 600]


def test_picks_max_lead_with_tie_to_higher():
    groks = {"name": "a", "t_grok": 1000, "steps": STEPS, "sparsity": [0.1, 0.3, 0.5, 0.8]}
    never = {"name": "b", "t_grok": None, "steps": STEPS, "sparsity": [0.1, 0.2, 0.35, 0.35]}
    theta, table, _ = select_theta([groks, never])
    # theta 0.3 has a 50% false-signal rate -> ineligible; 0.4 and 0.5 tie on lead 600 -> 0.5
    assert theta == 0.5


def test_fallback_when_nothing_qualifies():
    never = {"name": "b", "t_grok": None, "steps": STEPS, "sparsity": [0.1, 0.9, 0.9, 0.9]}
    theta, _, reason = select_theta([never])
    assert theta == 0.7 and "fallback" in reason
