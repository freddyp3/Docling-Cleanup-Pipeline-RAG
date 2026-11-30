import pytest

from src.filtering.features import pair_features

ZERO = {
    "page_frac": 0.0, "area": 0.0, "width": 0.0, "repeat_box_share": 0.0, "repeat_hash_share": 0.0,
    "has_caption": 0, "kw_prepared_for": 0, "edge_dist": 0.0, "grey_share": 0.0, "near_credentials": 0,
    "signoff_header": 0, "on_page1": 0, "on_last_page": 0, "real_caption": 0,
}  # fmt: skip

# (pair column, values that make it true at the edge of every threshold, one-change-each values that make it false);
# edges are on the 4-decimal grid the pair rules compare on
CASES = [
    ("pair_l1_early_norepeat", {"page_frac": 0.0574, "repeat_box_share": 0.0781}, [{"page_frac": 0.0575}, {"repeat_box_share": 0.0782}]),
    ("pair_l2_small_nocap_norepeat", {"area": 0.0783, "repeat_box_share": 0.0781}, [{"area": 0.0784}, {"has_caption": 1}, {"repeat_box_share": 0.0782}]),
    ("pair_l4_early_small_nocap", {"page_frac": 0.0574, "area": 0.0783}, [{"page_frac": 0.0575}, {"area": 0.0784}, {"has_caption": 1}]),
    ("pair_l5_early_norepeat_small", {"page_frac": 0.0574, "repeat_box_share": 0.0781, "area": 0.0783},
     [{"page_frac": 0.0575}, {"repeat_box_share": 0.0782}, {"area": 0.0784}]),
    ("pair_l8_prepfor_small_norepeat", {"kw_prepared_for": 1, "area": 0.0783, "repeat_box_share": 0.0781},
     [{"kw_prepared_for": 0}, {"area": 0.0784}, {"repeat_box_share": 0.0782}]),
    ("pair_o1_body_grey", {"edge_dist": 0.1476, "grey_share": 0.9768}, [{"edge_dist": 0.1475}, {"grey_share": 0.9767}]),
    ("pair_o5_creds_small", {"near_credentials": 1, "area": 0.0446}, [{"near_credentials": 0}, {"area": 0.0447}]),
    ("pair_o6_grey_norepeat", {"grey_share": 0.9768, "repeat_hash_share": 0.025}, [{"grey_share": 0.9767}, {"repeat_hash_share": 0.0251}]),
    ("pair_o7_body_creds", {"edge_dist": 0.1476, "near_credentials": 1}, [{"edge_dist": 0.1475}, {"near_credentials": 0}]),
    ("pair_o9_body_grey_small", {"edge_dist": 0.1476, "grey_share": 0.9768, "area": 0.0446},
     [{"edge_dist": 0.1475}, {"grey_share": 0.9767}, {"area": 0.0447}]),
    ("pair_o10_grey_signoff", {"grey_share": 0.9768, "signoff_header": 1}, [{"grey_share": 0.9767}, {"signoff_header": 0}]),
    ("pair_o10_grey_signoff", {"grey_share": 0.9768, "near_credentials": 1}, [{"grey_share": 0.9767}, {"near_credentials": 0}]),
    ("pair_d1_page1_big", {"on_page1": 1, "area": 0.1485}, [{"on_page1": 0}, {"area": 0.1484}]),
    ("pair_d2_page1_wide", {"on_page1": 1, "width": 0.4672}, [{"on_page1": 0}, {"width": 0.4671}]),
    ("pair_d3_coverback_big", {"on_last_page": 1, "area": 0.1485}, [{"on_last_page": 0}, {"area": 0.1484}]),
    ("pair_d4_coverback_wide", {"on_page1": 1, "width": 0.4672}, [{"on_page1": 0}, {"width": 0.4671}]),
    ("pair_d4_coverback_wide", {"on_last_page": 1, "width": 0.4672}, [{"on_last_page": 0}, {"width": 0.4671}]),
    ("pair_d7_big_norepeat_nocap", {"area": 0.1485}, [{"area": 0.1484}, {"repeat_box_share": 0.0001}, {"real_caption": 1}]),
    ("pair_d8_early_wide_norepeat", {"page_frac": 0.0277, "width": 0.4672},
     [{"page_frac": 0.0278}, {"width": 0.4671}, {"repeat_box_share": 0.0001}]),
    ("pair_d11_coverback_wide_norepeat", {"on_last_page": 1, "width": 0.4672},
     [{"on_last_page": 0}, {"width": 0.4671}, {"repeat_box_share": 0.0001}]),
]  # fmt: skip


@pytest.mark.parametrize("col, true_at_edge, breakers", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_pair_edges(col, true_at_edge, breakers):
    row = {**ZERO, **true_at_edge}
    assert pair_features(row)[col] == 1
    for b in breakers:
        assert pair_features({**row, **b})[col] == 0, b


def test_all_pairs_are_0_1_and_a_missing_keyword_column_counts_as_0():
    row = {**ZERO, "area": 0.01, "repeat_box_share": 0.0}
    del row["kw_prepared_for"]
    out = pair_features(row)
    assert len(out) == 18 and set(out.values()) <= {0, 1}
    assert out["pair_l8_prepfor_small_norepeat"] == 0


def test_pair_inputs_are_rounded_like_the_csv():
    # 5 of 64 pages: 0.078125 is 0.0781 in the CSV the cutoffs were measured on, so it counts as not repeated
    row = {**ZERO, "area": 0.0063, "repeat_box_share": 0.078125}
    assert pair_features(row)["pair_l2_small_nocap_norepeat"] == 1
    assert pair_features({**row, "repeat_box_share": 0.07856})["pair_l2_small_nocap_norepeat"] == 0
