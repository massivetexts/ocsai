"""Build one standardized table of externally rated responses for the unseen-task evaluation.

Output: PREP/unseen_items.csv with columns
  row_id, dataset, source, task, item, question, language, response, target, target_kind,
  n_raters, participant, construct, include

`target` is the mean of the individual human ratings where the release has them, otherwise the
released human score (factor score) as documented in `target_kind`. Field mappings for the model
prompts (task / item / question / language) are fixed here, before any scoring.
"""
import pandas as pd
import numpy as np

from common import EXT, PREP, fix_mojibake, norm_text

LANG = {"Arabic": "ara", "Chinese": "chi", "Dutch": "dut", "English": "eng", "French": "fre",
        "German": "ger", "Hebrew": "heb", "Italian": "ita", "Polish": "pol", "Russian": "rus",
        "Spanish": "spa"}
STORY_Q = ("Write a creative short story, about five sentences long, that includes the following "
           "three words: {w}.")


def rater_mean(df, cols, min_raters=2):
    r = df[cols].apply(pd.to_numeric, errors="coerce")
    return r.mean(axis=1), r.notna().sum(axis=1)


def stories():
    out = []
    d = EXT / "luchini2025_stories"
    for lang, code in LANG.items():
        f = d / f"{lang}_Story_Rating_fixed.xlsx"
        if not f.exists():
            continue  # Italian has no untranslated file in the OSF release
        x = pd.read_excel(f)
        rc = [c for c in x.columns if c.lower().startswith("rater")]
        x["target"], x["n_raters"] = rater_mean(x, rc)
        out.append(pd.DataFrame({
            "dataset": f"stories_multi_{code}", "source": "Luchini et al. (2025) multilingual FSST",
            "task": "short story", "item": "pen-paper-write",
            "question": STORY_Q.format(w="pen, paper, write"), "language": code,
            "response": x["Story"], "target": x["target"], "n_raters": x["n_raters"],
            "participant": code + "_" + x["ID"].astype(str), "target_kind": "mean of raters (1-5)"}))
    g = pd.read_csv(d / "GCP_RawData.csv")
    rc = ["rating_k", "rating_j", "rating_h", "rating_n"]
    g["target"], g["n_raters"] = rater_mean(g, rc)
    out.append(pd.DataFrame({
        "dataset": "stories_eng1", "source": "Johnson et al. (2023) Study 2 via Luchini et al. (2025)",
        "task": "short story", "item": g["prompt"],
        "question": g["prompt"].map(lambda p: STORY_Q.format(w=", ".join(p.split("-")))),
        "language": "eng", "response": g["Story"], "target": g["target"], "n_raters": g["n_raters"],
        "participant": "eng1_" + g["ID"].astype(str), "target_kind": "mean of raters (1-5)"}))
    return pd.concat(out)


def muce():
    parts = [pd.read_parquet(EXT / "muce_hf" / f"{s}.parquet").assign(muce_split=s)
             for s in ["train", "val", "test", "heldout_item", "heldout_task"]]
    return pd.concat(parts, ignore_index=True)


def cps(m):
    x = pd.read_csv(EXT / "luchini2025_cps" / "CPSTfulldataset2.csv")
    # Problem text is not in the OSF file; recover it from MuCE rows with the same response text.
    mc = m[m.TasksNamesFull.eq("Real-Life Creative Problem Solving") & m.FullPrompt.notna()].copy()
    mc["k"] = mc.Response.map(norm_text)
    key2prompt = mc.drop_duplicates("k").set_index("k")[["Prompt", "FullPrompt"]]
    x["k"] = x.Solutions.map(norm_text)
    x = x.join(key2prompt, on="k")
    # fill unmatched rows with the majority problem text of their RLPS sub-dataset
    maj = x.dropna(subset=["Prompt"]).groupby("Dataset").Prompt.agg(lambda s: s.value_counts().index[0])
    fmaj = x.dropna(subset=["FullPrompt"]).groupby("Dataset").FullPrompt.agg(lambda s: s.value_counts().index[0])
    # Each RLPS sub-dataset has one problem, so use its majority text for every row; a response
    # can match a different problem by chance (one Acme row matched Joan's text).
    x["Prompt"] = x.Dataset.map(maj)
    x["FullPrompt"] = x.Dataset.map(fmaj)
    return pd.DataFrame({
        "dataset": "cps_luchini", "source": "Luchini et al. (2025) creative problem solving",
        "task": "problem solving", "item": x["ProblemID"].str.lower(),
        "question": x["FullPrompt"], "language": "eng", "response": x["Solutions"],
        "target": x["FacScoresO"], "n_raters": np.nan,
        "participant": x["Dataset"] + "_" + x["ID"].astype(str),
        "target_kind": "originality factor score (as released)"})


def sctt():
    x = pd.read_excel(EXT / "beaty2024_sctt" / "study3_sctt-ratings.xlsx")
    rc = [f"Rater{i}" for i in range(1, 8)]
    x["target"], x["n_raters"] = rater_mean(x, rc)
    task = x["type"].map({"HG": "hypothesis generation", "RQ": "research questions",
                          "ED": "experiment design"})
    return pd.DataFrame({
        "dataset": "sctt_" + x["type"].str.lower(), "source": "Beaty et al. (2024) SCTT Study 3",
        "task": task, "item": x["item"], "question": x["question"].map(fix_mojibake),
        "language": "eng", "response": x["response"].map(fix_mojibake),
        "target": x["target"], "n_raters": x["n_raters"], "participant": "s3_" + x["SubjID"].astype(str),
        "target_kind": "mean of raters (1-5)"})


def sctt_german():
    x = pd.read_csv(EXT / "goecke2024_sctt_german" / "Rated_Data_Complete_Scored.csv", sep=";",
                    decimal=",", na_values=["NA"])
    rc = [c for c in x.columns if c.startswith("rater")]
    x["target"], x["n_raters"] = rater_mean(x, rc)
    # Item wording from the preprint (English translation; the German original is not released).
    q = ("In 2000, the room temperature of a classroom was measured for 1 year, and the average "
         "temperature at that time was 18°C. Today, 19 years later, the mean temperature of this "
         "classroom was 22°C. Give as many different reasons as possible why the room temperature "
         "in this classroom is 4°C higher today.")
    return pd.DataFrame({
        "dataset": "sctt_german", "source": "Goecke et al. (2024) scientific creativity, German",
        "task": "hypothesis generation", "item": "classroom temperature", "question": q,
        "language": "ger", "response": x["response"], "target": x["target"], "n_raters": x["n_raters"],
        "participant": x["ident"].str.split("_").str[0] + "_" + x["time"],
        "target_kind": "mean of raters (1-5)"})


def jintel():
    x = pd.read_csv(EXT / "jintel2024_aut" / "creative_quality_ratings.csv", encoding="latin-1")
    rc = [c for c in x.columns if c.startswith("creativeq.rater")]
    x["target"], x["n_raters"] = rater_mean(x, rc)
    art = {"Seil": "ein SEIL", "Büroklammer": "eine BÜROKLAMMER", "Mülltüte": "eine MÜLLTÜTE"}
    return pd.DataFrame({
        "dataset": "aut_german_jintel", "source": "J. Intelligence special-issue AUT dataset (OSF a9qnc)",
        "task": "uses", "item": x["object"].str.lower(),
        "question": x["object"].map(lambda o: f"Was ist eine überraschende Verwendung für {art[o]}?"),
        "language": "ger", "response": x["idea"], "target": x["target"], "n_raters": x["n_raters"],
        "participant": x["subject_id"].astype(str), "target_kind": "mean of raters (1-5)"})


# MuCE public subset: only sub-datasets with no original download here and no Ocsai-training
# provenance. Scores are GRM factor scores on the full-agreement subset, rescaled 10-50.
MUCE_KEEP = {
    "AQTCreativity": "question asking", "Creativity_Lying_Collated_Final_Ratings_Creativ": "malevolent problems",
    "EU_kapoor": "malevolent problems", "WU_kapoor": "malevolent problems",
    "EE_kapoor": "problem solving", "WE_kapoor": "problem solving",
    "averie2024mrwilson": "problem solving",
    "Environment_topic_Idea_ratings_unpub_data_M_Baas": "design solutions",
    "OE_ratings_scored": "design solutions", "Rater_Sheets_RL_MASTER": "design solutions",
    "Half_gravity_responses_categorized_and_rated": "consequences",
    "No_Food_responses_categorized_and_rated": "consequences",
    "No_Sleep_responses_categorized_and_rated_fixed": "consequences",
    "No_balance_responses_categorized_and_rated": "consequences",
    "No_money_responses_categorized_and_rated": "consequences",
    "No_reading_or_writing_responses_categorized_and_rated": "consequences",
    "s5_data_long": "associations", "MersealDissertation": "metaphors",
    # kept only for the overlap table (training provenance suspected), not scored:
    "motesf_0": "uses", "motesf_0_instances": "instances", "motesf_0_completion": "completion",
    "DiStefano2024crj_Meta": "metaphors", "englishAllDFs": "uses",
}
MUCE_OVERLAP_ONLY = {"motesf_0", "motesf_0_instances", "motesf_0_completion",
                     "DiStefano2024crj_Meta", "englishAllDFs"}


def muce_rows(m):
    x = m[m.Dataset.isin(MUCE_KEEP)].copy()
    short = x.Prompt.where(x.Prompt.str.len() <= 40, x.Dataset.str.split("_").str[0].str.lower())
    return pd.DataFrame({
        "dataset": "muce_" + x["Dataset"], "source": "MuCE public subset (Ismayilzada et al., 2025)",
        "task": x["Dataset"].map(MUCE_KEEP), "item": short,
        "question": x["FullPrompt"].fillna(x["Prompt"]), "language": "eng", "response": x["Response"],
        "target": x["facsco_grm_scaled"], "n_raters": np.nan, "participant": np.nan,
        "target_kind": "MuCE GRM factor score, full-agreement subset (10-50)",
        "construct": x["RatingLabel"],
        "include": ~x["Dataset"].isin(MUCE_OVERLAP_ONLY)})


def main():
    m = muce()
    parts = [stories(), cps(m), sctt(), sctt_german(), jintel(), muce_rows(m)]
    d = pd.concat(parts, ignore_index=True)
    d["construct"] = d["construct"].fillna("originality")
    d.loc[d.dataset.str.startswith("sctt") | d.dataset.str.startswith("stories"), "construct"] = "creativity"
    d.loc[d.dataset.isin(["cps_luchini", "sctt_german"]), "construct"] = "originality"  # per the papers
    d["include"] = d["include"].fillna(True).astype(bool)
    d["response"] = d["response"].astype(str).str.strip()
    bad = d.response.isin(["", "nan"]) | d.target.isna()
    d.loc[d.n_raters.notna() & (d.n_raters < 2), "include"] = False  # need >= 2 raters
    d = d[~bad].reset_index(drop=True)
    d.insert(0, "row_id", d.dataset + "-" + d.groupby("dataset").cumcount().astype(str))
    PREP.mkdir(parents=True, exist_ok=True)
    d.to_csv(PREP / "unseen_items.csv", index=False)
    s = d.groupby(["dataset", "language", "task"]).agg(
        n=("row_id", "size"), n_incl=("include", "sum"), items=("item", "nunique"),
        raters=("n_raters", "median"), people=("participant", "nunique"))
    print(s.to_string())
    print("total included", d.include.sum())


if __name__ == "__main__":
    main()
