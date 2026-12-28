"""Command line: python -m churnops <generate|train|drift|serve>"""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import data, modeling, monitor, report
from .data import FEATURES, TARGET


def cmd_generate(a):
    df = data.generate(a.rows, a.seed, a.drift)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} rows to {a.out} (churn rate {df[TARGET].mean():.3f})")


def cmd_train(a):
    df = pd.read_csv(a.data) if a.data else data.generate(a.rows, a.seed)
    print(f"training on {len(df)} rows")
    model, metrics, run, (tr, va, te, te_p) = modeling.train(df, a.seed, a.registry)
    out = Path(a.out); out.mkdir(exist_ok=True)
    y = te[TARGET].to_numpy()
    report.evaluation_figure(y, te_p, metrics["threshold"], metrics["test_auc"], out)
    top20 = report.gains_figure(y, te_p, out)
    imp = report.importance_figure(model, te, out)
    metrics["top20pct_contacted_reach_share"] = round(top20, 4)
    metrics["permutation_importance"] = imp
    (out / "metrics.json").write_text(json.dumps({"cv": run["cv"], "metrics": metrics}, indent=2))
    modeling.save(model, metrics, tr, a.model)
    m = metrics
    print(f"\nbest model: {m['best_model']}  threshold: {m['threshold']}")
    print(f"test AUC {m['test_auc']}  precision {m['test_precision']}  recall {m['test_recall']}")
    print(f"cost: model {m['test_cost_at_threshold']:.0f} | flag nobody {m['test_cost_flag_nobody']:.0f} "
          f"| flag everybody {m['test_cost_flag_everybody']:.0f}")


def cmd_drift(a):
    ref = modeling.load(a.model)["reference"]
    new = pd.read_csv(a.new) if a.new else data.generate(a.rows, a.seed + 1, a.drift)
    rep = monitor.drift_report(ref, new)
    print(rep.round(3).to_string(index=False))
    Path(a.out).mkdir(exist_ok=True)
    report.drift_figure(rep, a.out)
    rep.to_csv(Path(a.out) / "drift_report.csv", index=False)


def cmd_serve(a):
    from .api import app
    app.run(host=a.host, port=a.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="churnops")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--rows", type=int, default=20000)
    g.add_argument("--seed", type=int, default=0); g.add_argument("--drift", type=float, default=0.0)
    g.add_argument("--out", default="data/customers.csv"); g.set_defaults(f=cmd_generate)
    t = sub.add_parser("train"); t.add_argument("--data"); t.add_argument("--rows", type=int, default=20000)
    t.add_argument("--seed", type=int, default=42); t.add_argument("--out", default="results")
    t.add_argument("--model", default="model.joblib"); t.add_argument("--registry", default="runs")
    t.set_defaults(f=cmd_train)
    d = sub.add_parser("drift"); d.add_argument("--new"); d.add_argument("--rows", type=int, default=5000)
    d.add_argument("--seed", type=int, default=7); d.add_argument("--drift", type=float, default=1.0)
    d.add_argument("--model", default="model.joblib"); d.add_argument("--out", default="results")
    d.set_defaults(f=cmd_drift)
    s = sub.add_parser("serve"); s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5000); s.set_defaults(f=cmd_serve)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
