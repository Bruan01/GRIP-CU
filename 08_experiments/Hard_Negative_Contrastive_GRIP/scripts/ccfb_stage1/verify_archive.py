"""Validate the published tables without a GPU, model files, or access to private predictions."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile

from report import render

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "results/archive/ccfb_stage1_seed2026"
COUNTS = {"wn18rr": (3134, 11), "fb15k237": (10000, 218),
          "nell23k": (4943, 193), "codexm": (10311, 43)}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(x, y):
    return math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10)


def verify_effect(result, a, b):
    up, down = result["gains"], result["regressions"]
    n = a["n"]
    require(up - down == b["correct"] - a["correct"] and
            min(up, down) >= 0 and up <= n - a["correct"] and down <= a["correct"], result)
    require(close(result["delta"], (up - down) / n) and
            close(result["macro_delta"], b["relation_macro_accuracy"] - a["relation_macro_accuracy"]),
            result)
    lo, hi = result["paired_bootstrap_95"]
    require(-1 <= lo <= hi <= 1, result)
    # Independent exact binomial sum using integer arithmetic, including p underflow.
    m = up + down
    term = tail = 1
    for k in range(1, min(up, down) + 1):
        term = (term * (m - k + 1)) // k
        tail += term
    logp = min(0, math.log10(2 * tail) - m * math.log10(2))
    test = result["mcnemar_exact"]
    require(m == test["discordant"] and close(logp, test["log10_p_value"]) and
            close(test["p_value"], 10 ** logp), result)


def verify_summary(data, n, nr):
    rows = list(data["by_relation"].values())
    require(len(rows) == data["n_test_relations"] == nr and
            data["n"] == sum(row["n"] for row in rows) == n and
            all(0 <= r["correct"] <= r["n"] and r["n"] > 0 for r in rows), "relation sizes")
    require(data["correct"] == sum(r["correct"] for r in rows) and
            close(data["micro_accuracy"], data["correct"] / n) and
            close(data["relation_macro_accuracy"], sum(r["correct"]/r["n"] for r in rows) / nr),
            "micro or macro mismatch")
    return {k: v["n"] for k, v in data["by_relation"].items()}


def verify_group(group, gold, n, nr):
    arms = group["arms"]
    require(group["n"] == n and group["n_test_relations"] == nr and arms.keys() == gold.keys(),
            "group shape")
    support = verify_summary(arms["b1"]["greedy"], n, nr)
    for name, data in arms.items():
        g, c = data["greedy"], data.get("candidate_top1")
        require(verify_summary(g, n, nr) == support, name)
        counts = data["official_counts"]
        if n != 4944:
            require(counts == gold[name]["official_counts"], name)
        oov = counts["wrong_out_of_list"]
        require(sum(counts.values()) == n and counts["correct"] == g["correct"] and
                sum(data["oov"].values()) == oov and min(data["oov"].values()) >= 0, name)
        if c is not None:
            require(verify_summary(c, n, nr) == support, name)
            hits = data["candidate_top1_correct_on_greedy_out_of_list"]
            require(hits == sum(data["recovered_by_type"].values()) and
                    all(0 <= v <= data["oov"][t] for t, v in data["recovered_by_type"].items()) and
                    data["oov_recovery_rate"] == (hits / oov if oov else None), name)
            verify_effect(data["greedy_to_closed"], g, c)
    expected = {"b1_to_soft_mix_1"}
    if len(arms) == 4:
        expected |= {"soft_mix_1_to_top_k_hard", "soft_mix_1_to_teacher_shuffled",
                     "teacher_shuffled_to_top_k_hard"}
    require(expected == group["comparisons"].keys(), "pair coverage")
    for names, result in group["comparisons"].items():
        a, b = (arms[x] for x in names.split("_to_"))
        matrix = result["transitions"]
        keys = ("correct", "in_list_error", "out_of_list_error")
        for tag, count in zip(keys, ("correct", "wrong_in_list", "wrong_out_of_list")):
            require(sum(matrix[tag].values()) == a["official_counts"][count] and
                    sum(row[tag] for row in matrix.values()) == b["official_counts"][count], names)
        require(result["greedy"]["regressions"] == a["greedy"]["correct"] - matrix["correct"]["correct"],
                names)
        for kind in ("greedy", "candidate_top1"):
            require((kind in result) == (kind in a and kind in b), names)
            if kind in result:
                verify_effect(result[kind], a[kind], b[kind])


def validate(folder, final=False):
    package = json.loads((folder / "results.json").read_text())
    manifest = json.loads((HERE / "inputs.json").read_text())
    sources = json.loads((HERE / "sources.json").read_text())
    for name in ("inputs", "sources"):
        require(digest(HERE / (name + ".json")) == package[name + "_sha256"], name)
    for item in sources["historical_summaries"]:
        text = (folder / "history" / item["name"]).read_text()
        require(json.loads(text) and '"/home/' not in text and
                digest(folder / "history" / item["name"]) == item["archive_sha256"], item["name"])
    for name in ("compare_candidate_scores.py", "run_candidate_scoring.sh"):
        path = HERE / "reference" / name
        if not path.is_file():
            path = Path(manifest["reference"]) / name
        require(digest(path) ==
                manifest["reference_code_sha256"][manifest["reference"] + "/" + name], name)
    require(package["seed"] == 2026 and package["paired_bootstrap_draws"] == 10000 and
            package["reference_replication"] == "passed", "protocol")
    pairs = arms = 0
    for scope, datasets in (("official", COUNTS), ("nell23k_full", {"nell23k": (4944, 193)})):
        require(set(package[scope]) == {f"{b}/{d}" for b in ("Llama", "Qwen") for d in datasets},
                scope)
        for label, group in package[scope].items():
            b, d = label.split("/")
            gold = {m["arm"]: m for m in manifest["models"]
                    if m["backbone"] == b and m["dataset"] == d}
            verify_group(group, gold, *datasets[d])
            require(group["candidates"] == (11 if d == "wn18rr" else 10), label)
            if scope == "official":
                require(group["excluded"] == manifest["datasets"][d]["exclude"], label)
                pairs += int("candidate_top1" in group["comparisons"]["b1_to_soft_mix_1"])
                arms += sum("candidate_top1" in model for model in group["arms"].values())
            else:
                require(group["excluded"] is None, label)
                for name, data in group["arms"].items():
                    primary = package["official"][label]["arms"][name]
                    require(primary.get("closed_sha256") == data.get("closed_sha256") and
                            all(0 <= count - primary["official_counts"][k] <= 1
                                for k, count in data["official_counts"].items()), label)
    require((pairs, arms) == (package["closed_pairs"], package["closed_arms"]), "coverage")
    if final or package["mode"] == "evidence":
        require((pairs, arms) == (8, 18) and package["mode"] == "evidence", "incomplete evidence")
    with tempfile.TemporaryDirectory() as tmp:
        render(package, Path(tmp))
        for name in ("REPORT.md", "models.csv", "paired.csv"):
            require((folder / name).read_bytes() == (Path(tmp) / name).read_bytes(), name)
    print(f"Validated {package['mode']}: 8 greedy pairs, {pairs}/8 closed pairs, {arms}/18 closed arms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--final", action="store_true", help="Require 8 complete pairs and both controls")
    args = parser.parse_args()
    validate(args.directory, args.final)
