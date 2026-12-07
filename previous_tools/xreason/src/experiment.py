# The pinned namedlist dependency predates Python 3.10, where the collections
# ABCs moved to collections.abc; alias them back before anything imports it.
import collections
import collections.abc
for _n in ("Mapping", "Sequence", "MutableMapping", "MutableSequence",
           "Iterable", "Hashable", "Set", "MutableSet", "Callable"):
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))

import argparse
import json
import os
import signal
import sys
import time
from functools import reduce

from options import Options
from xgbooster import XGBooster


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-list", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--instances-per-model", type=int, required=True)
    p.add_argument("--time-limit", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--most-general", action="store_true")
    args = p.parse_args()
    if args.most_general:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "infxp"))
        from GiXp import BoosTree
    models = [l.strip() for l in open(args.model_list) if l.strip()]

    # Resume: models already recorded in the output are kept as they are, so
    # a restarted run only pays for what is missing.
    finished = {}
    if os.path.isfile(args.output):
        try:
            with open(args.output) as f:
                finished = {m["model"]: m for m in json.load(f)["models"]}
        except (json.JSONDecodeError, KeyError):
            finished = {}

    options = Options("xreason")
    options.xtype = 'abd'
    options.reduce = 'lin'
    options.solver = 'g3'
    if args.most_general:
        # The GiXp configuration: mx-encoded oracle, maximum inflated AXp.
        options.encode = 'mx'
        options.smallest = True
    else:
        options.encode = 'maxsat'

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    results = {
        "method": "xreason_most_general" if args.most_general else "xreason",
        "time_limit": args.time_limit,
        "instances_per_model": args.instances_per_model,
        "models": [],
    }

    def flush_results():
        with open(args.output, "w") as f:
            json.dump(results, f, indent=1)

    for mi, model in enumerate(models):
        path_base = f"{args.model_dir}/{model}/{model}"

        instances = []
        with open(f"{path_base}.inst.csv") as file:
            for line in file:
                instances.append([float(v.strip()) for v in line.split(',')])
        instances = instances[:args.instances_per_model]

        if model in finished and len(finished[model]["instances"]) >= len(instances):
            results["models"].append(finished[model])
            flush_results()
            print(f"Model {mi + 1}/{len(models)}: {model} already done, kept",
                  flush=True)
            continue

        with open(f"{path_base}.meta.json") as file:
            meta = json.load(file)
            class_names = meta["class_names"]
            feature_names = meta["feature_names"]

        if not args.most_general:
            xgb = XGBooster(options, from_model=f"{path_base}.mod.pkl")
            xgb.encode(test_on=None)

        total_success = 0

        model_json = {
            "model": model,
            "feature_count": len(feature_names),
            "class_count": len(class_names),
            "instances": [],
        }

        for index, instance in enumerate(instances):
            if args.most_general:
                xgb = BoosTree(options, from_model=f"{path_base}.mod.pkl")
                xgb.encode(test_on=None)

            # signal only works on UNIX!
            def signal_handler(signum, frame):
                raise Exception("Timed out")
            signal.signal(signal.SIGALRM, signal_handler)
            signal.alarm(args.time_limit + 1)

            duration = 1e9
            expl = None
            try:
                expl = xgb.explain(instance)[0]
                if xgb.x.time <= args.time_limit:
                    duration = float(xgb.x.time * 1000)
            except Exception:
                pass
            finally:
                signal.alarm(0)

            if duration > 1e9 - 1:
                instance_json = {"index": index, "solved": False, "time_ms": duration}
            else:
                total_success += 1
                if args.most_general:
                    feats = sorted(set(int(i) for i in expl))
                    instance_json = {
                        "index": index,
                        "solved": True,
                        "time_ms": duration,
                        "explanation": 'MOST GENERAL ON ' + ', '.join(
                            feature_names[i] for i in feats),
                        "explanation_features": feats,
                        "explanation_size": len(feats),
                        "coverage": float(xgb.x.coverage(xgb.x.infx)),
                    }
                else:
                    hyps = list(reduce(lambda x, y: x + xgb.x.hypos[y[0]:y[1] + 1],
                                       [xgb.x.fcats[c] for c in expl], []))
                    expl2 = sorted(set(map(lambda v: xgb.x.v2feat[v], hyps)))
                    predicted = class_names[xgb.target_name[xgb.x.out_id]]
                    expl_string = 'IF ' + ' AND '.join(
                        f"{xgb.feature_names[i]} = {instance[i]:.6f}" for i in expl2)
                    expl_string += ' THEN class=' + predicted
                    instance_json = {
                        "index": index,
                        "solved": True,
                        "time_ms": duration,
                        "predicted_class": predicted,
                        "explanation": expl_string,
                        "explanation_features": sorted(int(i) for i in expl2),
                        "explanation_size": len(set(expl2)),
                    }

            model_json["instances"].append(instance_json)
            print(f"Model {mi + 1}/{len(models)}, instance {index + 1}/{len(instances)}: "
                  f"{duration} ms", flush=True)

        model_json["solved"] = total_success
        model_json["total"] = len(model_json["instances"])
        results["models"].append(model_json)
        flush_results()


if __name__ == "__main__":
    main()
