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
import numpy as np
from xrf import XRF, RFSklearn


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
        from GiAXp import INFXRF
    models = [l.strip() for l in open(args.model_list) if l.strip()]

    finished = {}
    if os.path.isfile(args.output):
        try:
            with open(args.output) as f:
                finished = {m["model"]: m for m in json.load(f)["models"]}
        except (json.JSONDecodeError, KeyError):
            finished = {}

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    results = {
        "method": "rfxpl_most_general" if args.most_general else "rfxpl",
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
            j = json.load(file)
            class_names = j["class_names"]
            feature_names = j["feature_names"]

        if args.most_general:
            x_bounds = (np.array(j["feature_min"], dtype=np.float64), np.array(j["feature_max"], dtype=np.float64))

        total_success = 0

        model_json = {
            "model": model,
            "feature_count": len(feature_names),
            "class_count": len(class_names),
            "instances": [],
        }

        for index, instance in enumerate(instances):
            rf = RFSklearn(from_file=f"{path_base}.mod.pkl")
            if args.most_general:
                xrf = INFXRF(rf, rf.feature_names, rf.targets, 0)
            else:
                xrf = XRF(rf, rf.feature_names, rf.targets, 0)

            # signal only works on UNIX!
            def signal_handler(signum, frame):
                raise Exception("Timed out")
            signal.signal(signal.SIGALRM, signal_handler)
            signal.alarm(args.time_limit + 1)

            duration = 1e9
            expl = None
            try:
                if args.most_general:
                    started = time.monotonic()
                    expl = xrf.explain(instance, 'abd', 'maxsat', True, x_bounds)
                    elapsed = time.monotonic() - started
                else:
                    expl = xrf.explain(instance, 'abd', 'maxsat', False)
                    elapsed = xrf.x.time
                if elapsed <= args.time_limit:
                    duration = float(elapsed * 1000)
            except Exception:
                pass
            finally:
                signal.alarm(0)

            if duration > 1e9 - 1:
                instance_json = {"index": index, "solved": False, "time_ms": duration}
            else:
                total_success += 1
                predicted = class_names[xrf.x.target_name[xrf.x.enc.target]]
                if args.most_general:
                    expl_string = 'IF [' + '] AND ['.join(
                        ' OR '.join(f) for f in xrf.x.preamble_expl(xrf.x.infx)) + ']'
                else:
                    expl_string = 'IF ' + ' AND '.join(
                        f"{feature_names[i]} = {instance[i]:.6f}" for i in expl)
                expl_string += " THEN class=" + predicted
                instance_json = {
                    "index": index,
                    "solved": True,
                    "time_ms": duration,
                    "explanation": expl_string,
                    "explanation_features": sorted(int(i) for i in expl),
                    "explanation_size": len(set(expl)),
                }
                if args.most_general:
                    instance_json["coverage"] = float(xrf.x.coverage(xrf.x.infx))
                else:
                    instance_json["predicted_class"] = predicted

            model_json["instances"].append(instance_json)
            print(f"Model {mi + 1}/{len(models)}, instance {index + 1}/{len(instances)}: "
                  f"{duration} ms", flush=True)

        model_json["solved"] = total_success
        model_json["total"] = len(model_json["instances"])
        results["models"].append(model_json)
        flush_results()


if __name__ == "__main__":
    main()
