"""Добавить участника с нулевым весом к файлу весов ансамбля (для regimes.py: веса по режиму могут дать ему
вес в одном режиме — например, модели под бурю). Ничего не обучает и не считает.

  py -3.13 ens_addmember.py --weights results\\ens20a_weights.json --add int23_lgbm_storm --out results\\ens23s_weights.json
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--add", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    with open(a.weights, encoding="utf-8") as f:
        w = json.load(f)
    if a.add in w["members"]:
        raise SystemExit(f"{a.add} уже есть в {a.weights}")
    with open(os.path.join(a.results, f"{a.add}_predstd.json"), encoding="utf-8") as f:
        ps = json.load(f)
    w["members"].append(a.add)
    for i in w["weights"]:
        for h in w["weights"][i]:
            w["weights"][i][h].append(0.0)
    if "kinds" in w:
        w["kinds"].append(ps.get("_kind"))
    if "feats" in w:
        w["feats"].append(ps.get("_feat"))
    w["source"] = f"{a.weights} + {a.add} (вес 0)"
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(w, f, indent=1)
    print(f"{a.out}: участники {', '.join(w['members'])}")


if __name__ == "__main__":
    main()
