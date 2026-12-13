"""Audit greedy predictions and pair them with original closed-set scores. CPU only."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys

from run import CODE, CONFIG, GRIP, PLAN, ROOT, RUN, command, key, sha256, verify, write_json
from report import render
from verify_archive import validate

SOURCES = json.loads((CODE / "sources.json").read_text())
REF_DIR = ROOT / PLAN["reference"]
for path, digest in PLAN["reference_code_sha256"].items():
    verify(ROOT / path, digest)
sys.path[:0] = [str(REF_DIR), str(ROOT / "src")]
import compare_candidate_scores as ref
from hard_negative_grip.candidates import parse_listed_relations
from hard_negative_grip.official_lists import load_train_relation_order, load_triples
from hard_negative_grip.metrics import summarize_candidate_scores

normalize = ref.normalize_answer
TYPES = ("other_canonical_relation", "unmapped_answer_text", "no_official_answer")
MAIN = ("b1", "soft_mix_1")
CONTROLS = ("teacher_shuffled", "top_k_hard")


def check(condition, description):
    if not condition:
        raise ValueError(description)


def read(path):
    return json.loads(path.read_text())


def original_summaries(destination):
    originals = {}
    destination.mkdir(parents=True, exist_ok=True)
    for item in SOURCES["historical_summaries"]:
        source = ROOT / item["file"]
        verify(source, item["sha256"])
        originals[item["name"]] = read(source)
        # Only project-relative paths are needed in the public historical summaries.
        text = source.read_text().replace(str(ROOT) + "/", "")
        check(not re.search(r'"/(home|Users|private|tmp)/', text), item["name"])
        (destination / item["name"]).write_text(text)
    return originals


def checked_rows(path, samples):
    # load_jsonl is resume-tolerant. Do not silently accept extra, malformed lines.
    with path.open("rb") as f:
        check(sum(1 for _ in f) == len(samples), f"Physical line count: {path}")
    return ref.load_predictions(path, samples)


def dataset(name):
    spec = PLAN["datasets"][name]
    path = ROOT / spec["evaluation"]
    verify(path, spec["sha256"])
    rows = ref.eval_samples(read(path), ("test",))
    samples = {row["question_id"]: row for row in rows}
    check(len(rows) == len(samples) == spec["test_rows"], f"Test size: {name}")
    if spec["exclude"]:
        check(spec["exclude"] in samples, f"Missing exclusion: {name}")
    if name == "nell23k":
        raw = GRIP / "data/raw_datasets/nell23k"
        triples = load_triples(raw / "test.txt")
        check(len(triples) == len(samples), "NELL test size")
        vocabulary = set(load_train_relation_order(raw))
    else:
        mapping = read(ROOT / f"data/raw_datasets/{name}/rel2text.json")
        vocabulary = set(mapping.values())
    relations, candidates, labels = {}, {}, {}
    for qid, row in samples.items():
        gold = row["answer"]
        if name == "nell23k":
            idx = row["source_triple_index"]
            check(qid == f"nell23k:test:{idx}" and
                  triples[idx] == (row["source_node"], gold, row["target_node"]), qid)
            relations[qid] = gold
        else:
            relations[qid] = row["source_relation_id"]
            check(mapping[relations[qid]] == gold, f"Relation mapping: {qid}")
        choices = ref.listed_relations_from_sample(row)
        check(len(choices) == len(set(choices)) == spec["candidates"]
              and gold in choices and set(choices) <= vocabulary
              and choices == parse_listed_relations(row["question"]), f"Candidate list: {qid}")
        candidates[qid] = choices
        labels[qid] = set(map(normalize, choices))
    return samples, relations, candidates, labels, set(map(normalize, vocabulary))


def greedy_audit(rows, labels, vocabulary, relations):
    states, categories = {}, {}
    multiple = dict(total=0, contains_gold=0)
    relaxed = 0
    for qid, row in rows.items():
        answer = "; ".join(re.findall(r"<answer>(.*?)</answer>", row["raw_response"]))
        gold = normalize(row["target"][0])
        check(answer == row["official_response"] and
              (normalize(answer) == gold) == row["official_correct"], f"Official EM: {qid}")
        states[qid] = ref.answer_state(row, labels[qid])
        if states[qid] == "out_of_list_error":
            # Classify official output only. Relaxed recovery is an overlapping diagnostic.
            categories[qid] = ref.outside_type(dict(row, correct=False), vocabulary)
            relaxed += int(row["correct"])
            parts = ref.multiple_listed_answers(row, labels[qid])
            if parts:
                multiple["total"] += 1
                multiple["contains_gold"] += int(gold in parts)
    outcomes = {k: v == "correct" for k, v in states.items()}
    frequencies = Counter(categories.values())
    counts = dict(correct=sum(outcomes.values()), wrong_out_of_list=len(categories),
                  wrong_in_list=sum(v == "in_list_error" for v in states.values()))
    check(sum(counts.values()) == len(rows) and set(frequencies) <= set(TYPES), "OOV partition")
    result = dict(greedy=ref.summarize(outcomes, relations), official_counts=counts,
                  oov={t: frequencies[t] for t in TYPES}, multiple_listed_answers=multiple,
                  relaxed_correct_among_oov=relaxed)
    return result, outcomes, states, categories


def effect(left, right, metrics_a, metrics_b):
    check(left.keys() == right.keys(), "Unpaired question IDs")
    paired = ref.paired_effect(left, right)
    check(math.isclose(paired["delta"], metrics_b["micro_accuracy"] - metrics_a["micro_accuracy"],
                       abs_tol=1e-14), "Paired difference disagrees with totals")
    return dict(**paired, macro_delta=metrics_b["relation_macro_accuracy"]
                - metrics_a["relation_macro_accuracy"])


def ranking(rows, candidates, relations, categories):
    ranked, ties = ref.rank_outcomes(rows, candidates)
    ranks, legacy = [], []
    for qid, row in rows.items():
        scores, gold = row["scores"], row["target"][0]
        check(row["candidate_valid"] and row["in_list"] and scores[gold] == row["gold_score"],
              f"Candidate validity: {qid}")
        # Python sort is stable, including reverse=True.
        ranks.append(sorted(scores, key=scores.get, reverse=True).index(gold) + 1)
        legacy.append(dict(positive_score=scores[gold],
                           negative_scores=[v for k, v in scores.items() if k != gold]))
    n = len(rows)
    exact = {"mrr": sum(1 / r for r in ranks) / n,
             **{f"hits@{k}": sum(r <= k for r in ranks) / n for k in (1, 3, 10)}}
    conservative = summarize_candidate_scores(legacy)
    recovered = sum(ranked[qid] for qid in categories)
    stats = dict(candidate_top1=ref.summarize(ranked, relations), ties_at_top=ties,
                 exact_label_rank=exact,
                 legacy_worst_tie={k: conservative[k] for k in exact},
                 candidate_top1_correct_on_greedy_out_of_list=recovered,
                 oov_recovery_rate=recovered / len(categories) if categories else None,
                 recovered_by_type={t: sum(ranked[k] for k, v in categories.items() if t == v)
                                    for t in TYPES})
    return stats, ranked


def closed_file(model, mode):
    if "reuse_closed_set" in model:
        path = ROOT / model["reuse_closed_set"]
        verify(path, SOURCES["closed_set_sha256"][model["arm"]])
        return path
    output = RUN / key(model)
    done = output / "complete.json"
    if mode == "baseline" or (mode == "available" and not done.exists()):
        return None
    receipt = read(output / "inputs.json")
    check(receipt["manifest_sha256"] == sha256(CONFIG)
          and receipt["command"] == command(model, output), f"Run identity: {output}")
    verify(ROOT / model["adapter"] / "adapter_config.json", receipt["adapter_config_sha256"])
    predictions = output / "predictions_closed_set.jsonl"
    verify(predictions, read(done)["sha256"])
    return predictions


def transitions(left, right):
    counts = Counter((left[k], right[k]) for k in left)
    return {a: {b: counts[a, b] for b in ref.STATES} for a in ref.STATES}


def verify_reference(group, originals):
    audit = originals["llama_fb15k237_generation_audit.json"]
    prior = originals["llama_fb15k237_candidate_results.json"]
    for arm, item in group["arms"].items():
        for field, value in prior["metrics"][arm].items():
            actual = (item["official_counts"]["wrong_out_of_list"]
                      if field == "out_of_list_under_greedy" else item[field])
            check(actual == value, f"Reference mismatch: {arm}/{field}")
        check(audit["greedy"][arm] == item["greedy"], arm)
        check(audit["multiple_listed_answers"][arm] == item["multiple_listed_answers"], arm)
        check(Counter(item["oov"]) == Counter(audit["out_of_list_categories"][arm]), arm)
    pair = group["comparisons"]["b1_to_soft_mix_1"]
    check(pair["transitions"] == audit["transition_counts"], "Reference transitions")
    for kind in ("greedy", "candidate_top1"):
        expected = prior["paired_" + kind]
        check(all(pair[kind][k] == v for k, v in expected.items()), f"Reference paired {kind}")


def group_result(models, data, scope, mode):
    dataset_name = models[0]["dataset"]
    spec = PLAN["datasets"][dataset_name]
    samples, relations, candidates, labels, vocabulary = data
    exclude = spec["exclude"] if scope == "official" else None
    ids = [k for k in samples if k != exclude]
    arms, greedy, closed, states = {}, {}, {}, {}
    for model in models:
        arm = model["arm"]
        greedy_path = ROOT / model["greedy"]
        verify(greedy_path, model["greedy_sha256"])
        raw = checked_rows(greedy_path, samples)
        rows = {k: raw[k] for k in ids}
        stats, greedy[arm], states[arm], oov = greedy_audit(rows, labels, vocabulary, relations)
        arms[arm] = stats
        if scope == "official":
            check(stats["official_counts"] == model["official_counts"],
                  f"Frozen greedy counts: {key(model)} {stats['official_counts']}")
        path = closed_file(model, mode)
        if path is None:
            continue
        verify(ROOT / model["adapter"] / "adapter_model.safetensors", model["adapter_sha256"])
        scored = checked_rows(path, samples)
        metrics, closed[arm] = ranking({k: scored[k] for k in ids}, candidates, relations, oov)
        stats.update(metrics)
        stats["closed_file"] = str(path.relative_to(ROOT))
        stats["closed_sha256"] = sha256(path)
        stats["greedy_to_closed"] = effect(greedy[arm], closed[arm], stats["greedy"],
                                            stats["candidate_top1"])
        if not exclude:
            summary = read(path.parent / "summary_closed_set.json")
            check(summary["candidate_invalid"] == 0 and summary["all"]["count"] == len(ids)
                  and summary["all"]["em"] == metrics["candidate_top1"]["micro_accuracy"]
                  and all(math.isclose(v, summary[k], abs_tol=1e-12)
                          for k, v in metrics["legacy_worst_tie"].items()), str(path))
    comparisons = {}
    names = [MAIN]
    if "top_k_hard" in arms:
        names.extend([("soft_mix_1", a) for a in CONTROLS] + [CONTROLS])
    for left, right in names:
        comparison = {"transitions": transitions(states[left], states[right])}
        for kind, outputs in [("greedy", greedy), ("candidate_top1", closed)]:
            if left in outputs and right in outputs:
                comparison[kind] = effect(outputs[left], outputs[right],
                                          arms[left][kind], arms[right][kind])
        comparisons[f"{left}_to_{right}"] = comparison
    return dict(n=len(ids), excluded=exclude, candidates=spec["candidates"],
                n_test_relations=len({relations[k] for k in ids}),
                normalized_label_collisions=sum(len(labels[k]) < len(candidates[k]) for k in ids),
                arms=arms, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline", action="store_true", help="Only greedy and reused closed pair")
    group.add_argument("--available", action="store_true", help="Preview completed arms only")
    args = parser.parse_args()
    mode = "baseline" if args.baseline else ("available" if args.available else "evidence")
    output = RUN / mode
    for section in ("vocabulary_sha256", "code_sha256"):
        for filename, digest in SOURCES[section].items():
            verify(ROOT / filename, digest)
    originals = original_summaries(output / "history")
    check(PLAN["seed"] == ref.SEED == 2026, "Paired seed")
    grouped = defaultdict(list)
    for model in PLAN["models"]:
        grouped[model["backbone"], model["dataset"]].append(model)
    expected_groups = {(b, d) for b in ("Llama", "Qwen")
                       for d in ("wn18rr", "nell23k", "codexm", "fb15k237")}
    check(grouped.keys() == expected_groups, "2 x 4 coverage")
    official, full = {}, {}
    for name in PLAN["datasets"]:
        data = dataset(name)
        for backbone in ("Llama", "Qwen"):
            models = grouped[backbone, name]
            controls = CONTROLS if (backbone, name) == ("Qwen", "fb15k237") else ()
            check(sorted(m["arm"] for m in models) == sorted(MAIN + controls), str((backbone, name)))
            label = backbone + "/" + name
            result = group_result(models, data, "official", mode)
            if label == "Llama/fb15k237":
                verify_reference(result, originals)
            official[label] = result
            if name == "nell23k":
                full[label] = group_result(models, data, "full", mode)
            print(label, result["n"], [a for a, v in result["arms"].items() if "candidate_top1" in v],
                  flush=True)
    pairs = sum("candidate_top1" in v["comparisons"]["b1_to_soft_mix_1"] for v in official.values())
    arms = sum("candidate_top1" in a for v in official.values() for a in v["arms"].values())
    check(mode != "evidence" or (pairs == 8 and arms == 18), "Incomplete final matrix")
    package = dict(mode=mode, closed_pairs=pairs, closed_arms=arms,
                   inputs_sha256=sha256(CONFIG), sources_sha256=sha256(CODE / "sources.json"),
                   reference_replication="passed", seed=ref.SEED, paired_bootstrap_draws=10000,
                   official=official, nell23k_full=full)
    write_json(output / "results.json", package)
    render(package, output)
    validate(output, final=mode == 'evidence')


if __name__ == "__main__":
    main()
