"""Appendix C table: the unseen-task sets not shown in Figure 8, as markdown.

Reads the item-52 results written by ocsai-py `scripts/unseen_eval/analyze.py`. Primary scoring as in
the paper: Ocsai 1 (T5) and Ocsai 1.6 top-1, Ocsai 2 weighted@5. The German J. Intelligence AUT set is
left out because it is in Ocsai 1.5's training data.

Run: uv run --project ~/workprojects/ocs/ocsai-py python figures/make_unseen_appendix_table.py
"""

from pathlib import Path

import pandas as pd

RESULTS = Path.home() / "workprojects/ocs/ocsai-py/data/results/unseen_eval/unseen_r_by_dataset.csv"

# dataset id -> (label, task, data link)
LABELS = {
    "cps_luchini": ("Creative problem solving, six problems (Luchini et al.)", "problem solving", "osf.io/45veq"),
    "sctt_hg": ("SCTT, hypothesis generation (Beaty et al.)", "scientific creativity", "osf.io/439zs"),
    "sctt_rq": ("SCTT, research questions (Beaty et al.)", "scientific creativity", "osf.io/439zs"),
    "sctt_ed": ("SCTT, experiment design (Beaty et al.)", "scientific creativity", "osf.io/439zs"),
    "muce_AQTCreativity": ("Alternative questions", "question asking", "MuCE"),
    "muce_Creativity_Lying_Collated_Final_Ratings_Creativ": ("Creative lying", "malevolent problems", "MuCE"),
    "muce_EU_kapoor": ("Kapoor problems, EU", "malevolent problems", "MuCE"),
    "muce_WU_kapoor": ("Kapoor problems, WU", "malevolent problems", "MuCE"),
    "muce_EE_kapoor": ("Kapoor problems, EE", "problem solving", "MuCE"),
    "muce_WE_kapoor": ("Kapoor problems, WE", "problem solving", "MuCE"),
    "muce_averie2024mrwilson": ("Mr. Wilson problem", "problem solving", "MuCE"),
    "muce_Environment_topic_Idea_ratings_unpub_data_M_Baas": ("Environmental ideas (Baas, unpublished)",
                                                              "design solutions", "MuCE"),
    "muce_OE_ratings_scored": ("Design solutions, OE", "design solutions", "MuCE"),
    "muce_Rater_Sheets_RL_MASTER": ("Design solutions, RL", "design solutions", "MuCE"),
    "muce_Half_gravity_responses_categorized_and_rated": ("Half gravity", "consequences", "MuCE"),
    "muce_No_Food_responses_categorized_and_rated": ("No food", "consequences", "MuCE"),
    "muce_No_Sleep_responses_categorized_and_rated_fixed": ("No sleep", "consequences", "MuCE"),
    "muce_No_balance_responses_categorized_and_rated": ("No balance", "consequences", "MuCE"),
    "muce_No_money_responses_categorized_and_rated": ("No money", "consequences", "MuCE"),
    "muce_No_reading_or_writing_responses_categorized_and_rated": ("No reading or writing", "consequences", "MuCE"),
    "muce_MersealDissertation": ("Metaphors (Merseal)", "metaphors", "MuCE"),
    "muce_s5_data_long": ("Associations", "associations", "MuCE"),
}


def fmt(v):
    return "" if pd.isna(v) else f"{v:.2f}".replace("0.", ".", 1) if v >= 0 else f"\u2212{abs(v):.2f}".replace("0.", ".", 1)


def main():
    df = pd.read_csv(RESULTS)
    get = {(r.dataset, r.model, r.score): r for r in df.itertuples()}
    print("| Dataset | Task | Data | *n* | Ocsai 1 | Ocsai 1.6 | Ocsai 2 |")
    print("|---|---|---|---:|---:|---:|---:|")
    for d, (lab, task, link) in LABELS.items():
        o1 = get[(d, "ocsai1_t5", "top1")]
        o16 = get[(d, "ocsai1.6", "top1")]
        o2 = get[(d, "ocsai2", "weighted5")]
        print(f"| {lab} | {task} | {link} | {o2.n:,} | {fmt(o1.r)} | {fmt(o16.r)} | {fmt(o2.r)} |")


if __name__ == "__main__":
    main()
