from search_r1_lora.reward import em_check, extract_answer, normalize_answer, outcome_reward


def test_normalize():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"


def test_extract_last_answer():
    assert extract_answer("<answer> a </answer> then <answer> Paris </answer>") == "Paris"
    assert extract_answer("no tags") is None


def test_outcome_reward():
    assert outcome_reward("<think>x</think><answer> the Paris. </answer>", ["Paris"]) == 1.0
    assert outcome_reward("<answer>Lyon</answer>", ["Paris", "City of Light"]) == 0.0
    assert outcome_reward("Paris", ["Paris"]) == 0.0  # no tag -> 0 (strict extraction)
    assert em_check("paris", "Paris") == 1
