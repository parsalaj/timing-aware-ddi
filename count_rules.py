"""count-rule table for the timing-aware DDI pipeline (supplementary table S8).

flags an admission when its mapped medication count reaches a cutoff and reports the
workload measures for each cutoff on the same held-out test set as train_models.py.

usage:
    python count_rules.py --queue rxguardian_risk_queue.csv

output: rxguardian_count_rules.csv (set another path with --out).
use the same --seed as the train_models.py run.

the queue file is the one train_models.py writes with --export_queue on the full cohort.
it holds one row per admission, so keep it on your own machine.
"""

import argparse
import csv

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def read_queue(fh):
    subj,nd,hm=[],[],[]
    for r in csv.DictReader(fh):
        subj.append(int(r["subject_id"]))
        nd.append(int(float(r["n_drugs"])))
        hm.append(int(float(r["has_major"])))
    return np.array(subj), np.array(nd), np.array(hm)


def count_rule_rows(subj, nd, hm, seed=42):
    #same patient-grouped 80/20 split as train_models.py
    gss=GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr,te=next(gss.split(np.zeros(len(subj)), hm, groups=subj))
    ndt,hmt=nd[te],hm[te]
    n,pos=len(te),int(hmt.sum())
    rows=[]
    for k in range(2, int(ndt.max())+1):
        m=(ndt>=k)
        alerts,tp=int(m.sum()),int(hmt[m].sum())
        #cutoffs that catch no major match are left out
        if alerts==0 or tp==0:
            continue
        rows.append({"operating_rule": f"n_drugs >= {k}",
                     "alerts": alerts,
                     "pct_cohort_flagged": round(100*alerts/n, 1),
                     "true_positives_caught": tp,
                     "recall": round(tp/pos, 3),
                     "precision": round(tp/alerts, 3),
                     "alerts_per_true_positive": round(alerts/tp, 2)})
    return rows


def main(argv=None):
    p=argparse.ArgumentParser(description="Count-rule table on the held-out test set.")
    p.add_argument("--queue", required=True)
    p.add_argument("--out", default="rxguardian_count_rules.csv")
    p.add_argument("--seed", type=int, default=42)
    args=p.parse_args(argv)
    with open(args.queue, newline="") as fh:
        rows=count_rule_rows(*read_queue(fh), seed=args.seed)
    with open(args.out, "w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved count rules -> {args.out}")


if __name__=="__main__":
    main()
