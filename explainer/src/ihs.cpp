#include "ihs.h"

using namespace CaDiCaL;

SATOracle::SATOracle(const Task& task)
: solver(Solver()) {
    const auto& ensemble = task.ensemble;
    int current_var = 1;

    threshold_bases = std::vector<int>(ensemble.feature_count);
    for (int i = 0; i < ensemble.feature_count; i++) {
        threshold_bases[i] = current_var;
        current_var += ensemble.fthresholds[i].size();

        if (!ensemble.fthresholds[i].size()) continue;
        for (int j = 0; j < ensemble.fthresholds[i].size() - 1; j++) {
            solver.add(-get_threshold_var(i, j));
            solver.add(get_threshold_var(i, j+1));
            solver.add(0);
        }
    }

    for (int i = 0; i < ensemble.feature_count; i++) {
        for (int j = 0; j < ensemble.fthresholds[i].size(); j++) {
            if (j < task.assignments[i].lower) {
                solver.clause(-get_threshold_var(i, j));
            }
            if (j >= task.assignments[i].upper) {
                solver.clause(get_threshold_var(i, j));
            }
        }
    }

    leaves_base = current_var;
    for (const auto& leaf : ensemble.leaves) {
        if (!task.is_relevant(leaf)) continue;

        for (const Node& node : ensemble.paths[leaf.path_index]) {
            int sign = node.lessthan ? -1 : 1;
            solver.add(sign * get_threshold_var(node.feature, node.threshold));
        }
        solver.add(get_leaf_var(leaf.path_index));
        solver.add(0);

        for (const Node& node : ensemble.paths[leaf.path_index]) {
            int sign = node.lessthan ? 1 : -1;
            solver.add(sign * get_threshold_var(node.feature, node.threshold));
            solver.add(-get_leaf_var(leaf.path_index));
            solver.add(0);
        }
    }

}

void SATOracle::get_cores(const LeafSet& leaves, std::vector<LeafSet>& out_cores, Deadline deadline) {
    std::set<int> leaf_assumptions{};
    for (const auto& [index, value] : leaves) {
        leaf_assumptions.insert((value ? 1 : -1) * get_leaf_var(index));
    }

    while(true) {
        for (int assumption : leaf_assumptions) {
            solver.assume(assumption);
        }

        solver.limit("time", deadline.seconds_remaining()+3);
        if (solver.solve() == SATISFIABLE) {
            break;
        }

        LeafSet core{};
        for (auto it = leaf_assumptions.begin(); it != leaf_assumptions.end();) {
            if (solver.failed(*it)) {
                core.push_back({abs(*it) - leaves_base, *it > 0});
                it = leaf_assumptions.erase(it);
            } else {
                ++it;
            }
        }
        out_cores.push_back(core);
    }
}

int SATOracle::get_leaf_var(int leaf) const {
    return leaves_base + leaf;
}

int SATOracle::get_threshold_var(int feature, int treshold) const {
    return threshold_bases[feature] + treshold;
}

struct Bound2 : public Bound {
    int lower_reason = -1;
    int upper_reason = -1;
    
    Bound2() = default;
    Bound2(const Bound& bound) : Bound(bound) { }
};

BnbOracle::BnbOracle(const Task& task): task(task) { }

void BnbOracle::get_cores(const LeafSet& leaves, std::vector<LeafSet>& out_cores) {
    std::vector<Bound2> bounds(task.ensemble.feature_count);
    for (int i = 0; i < task.ensemble.feature_count; i++) {
        bounds[i] = task.assignments[i];
    }

    for (const auto& x : leaves) {
        if (!x.second) {
            continue;
        }

        for (const Node& node : task.ensemble.paths[x.first]) {
            if (node.lessthan && bounds[node.feature].lower > node.threshold) {
                if (bounds[node.feature].lower_reason != -1) {
                    out_cores.push_back({ x, { bounds[node.feature].lower_reason, true } });
                } else {
                    out_cores.push_back({ x });
                }
            }
            else if (node.lessthan && bounds[node.feature].upper > node.threshold) {
                bounds[node.feature].upper = node.threshold;
                bounds[node.feature].upper_reason = x.first;
            }

            if (!node.lessthan && bounds[node.feature].upper <= node.threshold) {
                if (bounds[node.feature].upper_reason != -1) {
                    out_cores.push_back({ x, { bounds[node.feature].upper_reason, true } });
                } else {
                    out_cores.push_back({ x });
                }
            }
            else if (!node.lessthan && bounds[node.feature].lower < node.threshold+1) {
                bounds[node.feature].lower = node.threshold+1;
                bounds[node.feature].lower_reason = x.first;
            }
        }
    };
}

MIP::MIP(const Task& task) 
: task(task), model(get_grb_env())
{
    if (task.options.split_classes) {
        encode_one_class();
    } else {
        encode_all_classes();
    }

    if (task.options.method == Method::MIP) {
        encode_tree_structure();
    }

    early_stop = std::make_unique<EarlyStopCallback>(task.options.use_optimization);
    model.setCallback(early_stop.get());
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

    if (task.options.use_optimization) {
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
    std::vector<std::vector<GRBVar>> threshold_vars(task.ensemble.feature_count);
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

    for (const auto& leaf : task.ensemble.leaves) {
        if (!task.is_relevant(leaf)) continue;

        GRBLinExpr expr{};
        for (const Node& node : task.ensemble.paths[leaf.path_index]) {
            if (node.lessthan) {
                expr += 1 - threshold_vars[node.feature][node.threshold];
            } else {
                expr += threshold_vars[node.feature][node.threshold];
            }
        }
        expr += get_var(leaf.path_index);
        model.addConstr(expr >= 1);

        for (const Node& node : task.ensemble.paths[leaf.path_index]) {
            if (node.lessthan) {
                model.addConstr(threshold_vars[node.feature][node.threshold] + (1 - get_var(leaf.path_index)) >= 1);
            } else {
                model.addConstr((1 - threshold_vars[node.feature][node.threshold]) + (1 - get_var(leaf.path_index)) >= 1);
            }
        }
    }
}

bool MIP::solve(Deadline deadline) {
    early_stop->setDeadline(deadline);
    model.optimize();
    if (deadline.has_passed()) {
        return false;
    }

    int status = model.get(GRB_IntAttr_Status);
    if (task.options.split_classes) {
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

std::vector<std::pair<int, bool>> MIP::get_guess(Deadline deadline) {
    early_stop->setDeadline(deadline);
    model.optimize();
    if (deadline.has_passed()) {
        return {};
    }

    int status = model.get(GRB_IntAttr_Status);
    if ((status != GRB_OPTIMAL && status != GRB_INTERRUPTED) || model.get(GRB_DoubleAttr_ObjVal) < 0) {
        return {};
    }

    std::vector<std::pair<int, bool>> leaves;
    for (const auto &[coding_index, var] : vars) {
        leaves.push_back({ coding_index, (bool)var.get(GRB_DoubleAttr_X) });
    }
    return leaves;
}

void MIP::add_cores(const std::vector<LeafSet>& cores) {
    for (const LeafSet& core : cores) {
        GRBLinExpr expr{};
        for (auto [leaf_index, value] : core) {
            if (value) {
                expr += vars[leaf_index];
            } else {
                expr += (1 - vars[leaf_index]);
            }
        }
        model.addConstr(expr <= core.size() - 1);
    }
}

MIP::EarlyStopCallback::EarlyStopCallback(bool use_optimization)
: use_optimization(use_optimization)
, has_deadline(false) { 

}

void MIP::EarlyStopCallback::setDeadline(Deadline deadline) {
    this->has_deadline = true;
    this->deadline = deadline;
    this->last_check = std::clock() / (double)CLOCKS_PER_SEC;
}

void MIP::EarlyStopCallback::callback() {
    if (has_deadline && where == GRB_CB_MIP) {
        double now = std::clock() / (double)CLOCKS_PER_SEC;
        if ((now - last_check) > 1 && deadline.has_passed()) {
            abort();
        }
        last_check = now;
    }

    if (use_optimization && where == GRB_CB_MIPSOL) {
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

IHS::IHS(const Task& task, bool use_sat_oracle, bool use_bnb_oracle)
: use_sat_oracle(use_sat_oracle)
, use_bnb_oracle(use_bnb_oracle)
, mip(task) {
    assert(use_sat_oracle || use_bnb_oracle);
    if (use_sat_oracle) {
        sat_oracle = std::make_unique<SATOracle>(task);
    }
    if (use_bnb_oracle) {
        bnb_oracle = std::make_unique<BnbOracle>(task);
    }
}

bool IHS::solve(Deadline deadline) {
    while (true) {
        if (deadline.has_passed()) {
            return false;
        }

        auto guess = mip.get_guess(deadline);
        if (guess.empty() || deadline.has_passed()) {
            return false;
        }

        std::vector<LeafSet> cores{};
        if (use_sat_oracle) {
            sat_oracle->get_cores(guess, cores, deadline);
        }
        if (use_bnb_oracle) {
            bnb_oracle->get_cores(guess, cores);
        }

        if (cores.size() == 0) {
            return true;
        }
        mip.add_cores(cores);
    }
}
