#include "hitting_set.h"

#include <cmath>
#include <algorithm>
#include <stdexcept>

#include "mip.h"

HittingSetModel::HittingSetModel(
    const TreeEnsemble& ensemble, const std::vector<int>& instance_intervals
)
: ensemble(ensemble), model(MIP::get_grb_env()) {
    feature_vars.resize(ensemble.feature_count);

    for (int i = 0; i < ensemble.feature_count; i++) {
        int splits = (int)ensemble.fthresholds[i].size();
        if (splits == 0) continue;
        int e = instance_intervals[i];

        GRBLinExpr chosen{};
        for (int l = 0; l <= e; l++) {
            for (int u = e; u <= splits; u++) {
                double weight = std::log(ensemble.interval_length(i, l, u) / ensemble.interval_length(i, 0, splits));
                GRBVar var = model.addVar(0, 1, weight, GRB_BINARY);
                feature_vars[i].push_back({l, u, var});
                chosen += var;
            }
        }
        model.addConstr(chosen == 1);
    }

    model.set(GRB_IntAttr_ModelSense, GRB_MAXIMIZE);
    model.set(GRB_DoubleParam_MIPGap, 0.0);
}

bool HittingSetModel::next_candidate(Deadline deadline, std::vector<Bound>& out) {
    model.set(GRB_DoubleParam_TimeLimit, std::max(1, deadline.seconds_remaining()));
    model.optimize();

    if (model.get(GRB_IntAttr_Status) != GRB_OPTIMAL) {
        return false;
    }

    out.assign(ensemble.feature_count, Bound());
    for (int i = 0; i < ensemble.feature_count; i++) {
        for (const IntervalVar& iv : feature_vars[i]) {
            if (iv.var.get(GRB_DoubleAttr_X) > 0.5) {
                out[i] = Bound(iv.lower, iv.upper);
                break;
            }
        }
    }
    return true;
}

void HittingSetModel::block(const std::vector<Bound>& box) {
    GRBLinExpr escapes{};
    for (int i = 0; i < ensemble.feature_count; i++) {
        int splits = (int)ensemble.fthresholds[i].size();
        int low = box[i].lower;
        int high = std::min<int>(box[i].upper, splits);
        for (const IntervalVar& iv : feature_vars[i]) {
            if (iv.upper < low || iv.lower > high) {
                escapes += iv.var;
            }
        }
    }
    model.addConstr(escapes >= 1);
}
