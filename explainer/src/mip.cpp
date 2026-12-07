#include "mip.h"

#include <ctime>

MIP::MIP(const Task& task, bool incremental)
: task(task), incremental(incremental), model(get_grb_env())
{
    if (task.ensemble.split_classes) {
        encode_one_class();
    } else {
        encode_all_classes();
    }

    encode_tree_structure();

    callback = std::make_unique<Callback>(*this);
    model.setCallback(callback.get());
}

void MIP::encode_one_class() {
    GRBLinExpr obj{};
    std::map<int, std::vector<Leaf>> tree_leaves{};

    for (const auto& leaf : task.ensemble.leaves) {
        if (!task.is_relevant(leaf)) continue;
        obj += get_var(leaf.path_index) * task.get_val(leaf);
        tree_leaves[leaf.tree].push_back(leaf);
    }

    for (auto &[tree, leaves] : tree_leaves) {
        GRBLinExpr tree_constraint{};
        for (auto &leaf : leaves) {
            tree_constraint += get_var(leaf.path_index);
        }
        model.addConstr(tree_constraint == 1);
    }

    if (task.options.mip_use_optimization) {
        model.setObjective(obj, GRB_MAXIMIZE);
    } else {
        model.addConstr(obj >= 0);
    }

}

void MIP::encode_all_classes() {
    std::vector<GRBLinExpr> scores(task.ensemble.class_count, GRBLinExpr(0));
    std::map<int, std::vector<Leaf>> tree_leaves{};

    for (const auto& leaf : task.ensemble.leaves) {
        if (!task.is_relevant(leaf)) continue;
        if (task.ensemble.type == RANDOM_FOREST) {
            for (int c = 0; c < task.ensemble.class_count; c++) {
                scores[c] += get_var(leaf.path_index) * leaf.values[c];
            }
        } else if (task.ensemble.type == XGBOOST) {
            int c = (task.ensemble.class_count > 2) ? (leaf.tree % task.ensemble.class_count) : 1;
            scores[c] += get_var(leaf.path_index) * leaf.values[0];
        }
        tree_leaves[leaf.tree].push_back(leaf);
    }

    for (auto &[tree, leaves] : tree_leaves) {
        GRBLinExpr tree_constraint{};
        for (auto &leaf : leaves) {
            tree_constraint += get_var(leaf.path_index);
        }
        model.addConstr(tree_constraint == 1);
    }

    if (task.options.mip_use_optimization && task.ensemble.class_count == 2) {
        int alternative = 1 - task.correct;
        model.setObjective(scores[alternative] - scores[task.correct], GRB_MAXIMIZE);
        return;
    }

    GRBLinExpr card{};
    const float M = 1000000000;
    for (int alternative = 0; alternative < task.ensemble.class_count; alternative++) {
        if (alternative == task.correct) continue;
        GRBVar guard = model.addVar(0, 1, 0, GRB_BINARY);
        model.addConstr(M - M*guard + scores[alternative] >= scores[task.correct]);
        card += guard;
    }
    model.addConstr(card == 1);
}

void MIP::encode_tree_structure() {
    threshold_vars.assign(task.ensemble.feature_count, {});
    for (int i = 0; i <  task.ensemble.feature_count; i++) {
        for (int j = 0; j < task.ensemble.fthresholds[i].size(); j++) {
            threshold_vars[i].push_back(model.addVar(0, 1, 0, GRB_BINARY));
        }
    }

    for (int i = 0; i < task.ensemble.feature_count; i++) {
        if (!task.ensemble.fthresholds[i].size()) continue;
        for (int j = 0; j < task.ensemble.fthresholds[i].size() - 1; j++) {
            model.addConstr((1 - threshold_vars[i][j]) + threshold_vars[i][j+1] >= 1);
        }
    }

    if (!incremental) {
        for (int i = 0; i < task.ensemble.feature_count; i++) {
            for (int j = 0; j < task.ensemble.fthresholds[i].size(); j++) {
                if (j < task.assignments[i].lower) {
                    model.addConstr(1 - threshold_vars[i][j] >= 1);
                }
                if (j >= task.assignments[i].upper) {
                    model.addConstr(threshold_vars[i][j] >= 1);
                }
            }
        }
    }

    for (const auto& leaf : task.ensemble.leaves) {
        if (!task.is_relevant(leaf)) continue;

        GRBLinExpr expr{};
        for (uint32_t n = task.ensemble.path_starts[leaf.path_index];
             n < task.ensemble.path_starts[leaf.path_index + 1]; n++) {
            const Node& node = task.ensemble.path_nodes[n];
            if (node.lessthan) {
                expr += 1 - threshold_vars[node.feature][node.threshold];
            } else {
                expr += threshold_vars[node.feature][node.threshold];
            }
        }
        expr += get_var(leaf.path_index);
        model.addConstr(expr >= 1);

        for (uint32_t n = task.ensemble.path_starts[leaf.path_index];
             n < task.ensemble.path_starts[leaf.path_index + 1]; n++) {
            const Node& node = task.ensemble.path_nodes[n];
            if (node.lessthan) {
                model.addConstr(threshold_vars[node.feature][node.threshold] + (1 - get_var(leaf.path_index)) >= 1);
            } else {
                model.addConstr((1 - threshold_vars[node.feature][node.threshold]) + (1 - get_var(leaf.path_index)) >= 1);
            }
        }
    }
}

void MIP::set_assignment(const std::vector<Bound>& assignments) {
    std::vector<GRBVar> changed;
    std::vector<double> lbs;
    std::vector<double> ubs;

    for (int i = 0; i < task.ensemble.feature_count; i++) {
        if (task.assignments[i].lower == assignments[i].lower
            && task.assignments[i].upper == assignments[i].upper) {
            continue;
        }
        for (size_t j = 0; j < task.ensemble.fthresholds[i].size(); j++) {
            changed.push_back(threshold_vars[i][j]);
            lbs.push_back(j >= assignments[i].upper ? 1.0 : 0.0);
            ubs.push_back(j < assignments[i].lower ? 0.0 : 1.0);
        }
    }
    task.assignments = assignments;

    if (changed.empty()) return;
    model.set(GRB_DoubleAttr_LB, changed.data(), lbs.data(), (int)changed.size());
    model.set(GRB_DoubleAttr_UB, changed.data(), ubs.data(), (int)changed.size());
}

bool MIP::solve(Deadline deadline) {
    callback->setDeadline(deadline);
    model.optimize();
    if (deadline.has_passed()) {
        return false;
    }

    int status = model.get(GRB_IntAttr_Status);
    if (task.ensemble.split_classes
        || (task.options.mip_use_optimization && task.ensemble.class_count == 2)) {
        if ((status != GRB_OPTIMAL && status != GRB_INTERRUPTED) || model.get(GRB_DoubleAttr_ObjVal) < 0) {
            return false;
        }
    } else {
        if (status == GRB_INFEASIBLE) {
            return false;
        }
    }
    return true;
}

std::vector<Bound> MIP::witness_box() const {
    if (model.get(GRB_IntAttr_SolCount) == 0) {
        throw std::runtime_error("witness_box() without a solution");
    }
    std::vector<Bound> box = task.assignments;
    for (const auto& [path_index, var] : vars) {
        if (var.get(GRB_DoubleAttr_X) < 0.5) continue;
        for (uint32_t n = task.ensemble.path_starts[path_index]; n < task.ensemble.path_starts[path_index + 1]; n++) {
            const Node& node = task.ensemble.path_nodes[n];
            Bound& b = box[node.feature];
            if (node.lessthan) {
                if (node.threshold < b.upper) {
                    b.upper = node.threshold;
                }
            } else {
                if (node.threshold + 1 > b.lower) {
                    b.lower = node.threshold + 1;
                }
            }
        }
    }
    return box;
}

MIP::Callback::Callback(MIP& mip)
: mip(mip)
, has_deadline(false) {

}

void MIP::Callback::setDeadline(Deadline deadline) {
    this->has_deadline = true;
    this->deadline = deadline;
    this->last_check = std::clock() / (double)CLOCKS_PER_SEC;
}

void MIP::Callback::callback() {
    if (where == GRB_CB_MIP) {
        if (has_deadline) {
            double now = std::clock() / (double)CLOCKS_PER_SEC;
            if ((now - last_check) > 1 && deadline.has_passed()) {
                abort();
            }
            last_check = now;
        }
    }

    if (mip.task.options.mip_use_optimization && where == GRB_CB_MIPSOL) {
        double obj = getDoubleInfo(GRB_CB_MIPSOL_OBJ);
        if (obj >= 0) {
            abort();
        }
    }
}

GRBVar MIP::get_var(int path_index) {
    if (!vars.count(path_index)) {
        vars[path_index] = model.addVar(0, 1, 0, GRB_BINARY);
    }
    return vars[path_index];
}

GRBEnv* MIP::get_grb_env() {
    static std::unique_ptr<GRBEnv> grb_env = []() {
        auto env = std::make_unique<GRBEnv>(true);
        env->set(GRB_IntParam_OutputFlag, 0);
        env->start();
        return env;
    }();
    return grb_env.get();
}
