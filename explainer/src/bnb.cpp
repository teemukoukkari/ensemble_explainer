#include "bnb.h"

#include <iostream>
#include <random>
#include <ctime>
#include <algorithm>
#include <cmath>
#include <limits>

#include "task.h"

using namespace std;

BNB::BNB(const Task& task): task(task) {
    all_leaves = {};
    tree_leaves = std::vector(task.ensemble.tree_count, std::vector<Leaf>(0));
    for (const Leaf& leaf : task.ensemble.leaves) {
        if (!task.is_class_relevant(leaf)) {
            continue;
        }
        if (task.options.bnb_preprocessing && task.options.ignore_unreachable
            && path_conflicts(task.ensemble, task.assignments, leaf.path_index)) {
            continue;
        }
        all_leaves.push_back(leaf);
        tree_leaves[leaf.tree].push_back(leaf);
    }

    if (task.ensemble.type == XGBOOST && task.ensemble.class_count != 2) {
        std::vector<std::vector<Leaf>> new_tree_leaves{};
        for (int i = 0; i < tree_leaves.size(); i++) {
            if (!tree_leaves[i].empty()) {
                new_tree_leaves.push_back(tree_leaves[i]);
            }
        }
        tree_leaves = std::move(new_tree_leaves);
    }
    tree_count = tree_leaves.size();

    if (task.options.bnb_preprocessing) {
        for (std::vector<Leaf>& leaves : tree_leaves) {
            std::sort(leaves.begin(), leaves.end(), [&task](const Leaf& a, const Leaf& b) {
                return task.get_val(a) > task.get_val(b);
            });
        }
    }

}

bool BNB::solve_recursive(
    Deadline deadline, int tree, double value, int empty_count,
    std::vector<Bound>& bounds, Potentials& potentials
) const {
    if (tree == tree_count) {
        if (value >= 0 && empty_count == 0) {
            if (witness) *witness = bounds;
            return true;
        }
        return false;
    }

    static int counter = 0;
    if (counter++ % 1000 == 0 &&deadline.has_passed()) return true;

    const double base_potential =
        task.options.bnb_bounds == BnbBounds::DYNAMIC ? calc_potential(potentials, tree + 1)
        : task.options.bnb_bounds == BnbBounds::STATIC ? static_suffix[tree + 1]
        : std::numeric_limits<double>::infinity();

    for (const Leaf& leaf : tree_leaves[tree]) {
        if (task.options.bnb_reachability && has_conflicts(bounds, leaf.path_index)) continue;

        std::vector<std::pair<size_t, Bound>> changed_bounds;
        std::vector<PotentialUndo> changed_potentials;
        uint64_t changed_mask = 0;
        int new_empties = 0;
        double potential = base_potential;
        bool bounds_changed = update_bounds_delta(
            bounds, leaf.path_index, changed_bounds, changed_mask, new_empties);
        if (task.options.bnb_bounds == BnbBounds::DYNAMIC
            && (bounds_changed || potentials.path[tree] == -1)) {
            potential = update_potentials_delta(
                bounds, potentials, tree + 1, changed_mask, changed_potentials);
        }

        double new_value = value + task.get_val(leaf);

        if (new_value + potential >= 0) {
            if (witness) chosen[tree] = leaf.path_index;
            if (solve_recursive(deadline, tree + 1, new_value, empty_count + new_empties,
                                bounds, potentials)) {
                return true;
            }
        }

        for (auto it = changed_bounds.rbegin(); it != changed_bounds.rend(); ++it) {
            bounds[it->first] = it->second;
        }
        for (auto it = changed_potentials.rbegin(); it != changed_potentials.rend(); ++it) {
            potentials.value[it->index] = it->value;
            potentials.path[it->index] = it->path;
            potentials.mask[it->index] = it->mask;
        }
    }

    return false;
}


bool BNB::solve(Deadline deadline, std::vector<Bound>* witness) {
    this->witness = witness;
    if (witness) witness->clear();

    std::vector<Bound> bounds(task.ensemble.feature_count, Bound());
    for (int i = 0; i < task.ensemble.feature_count; i++) {
        bounds[i] = task.assignments[i];
    }

    if (task.options.bnb_bounds == BnbBounds::STATIC) {
        static_suffix.assign(tree_count + 1, 0.0);
        for (int t = tree_count - 1; t >= 0; t--) {
            double best_val = -1e9;
            for (const Leaf& leaf : tree_leaves[t]) {
                if (path_conflicts(task.ensemble, bounds, leaf.path_index)) continue;
                best_val = std::max(best_val, task.get_val(leaf));
            }
            static_suffix[t] = static_suffix[t + 1] + best_val;
        }
    }

    Potentials initial_potentials;
    initial_potentials.value.assign(tree_count, 0.0);
    initial_potentials.path.assign(tree_count, -1);
    initial_potentials.mask.assign(tree_count, ~(uint64_t)0);
    if (witness) chosen.assign(tree_count, -1);
    bool found = solve_recursive(deadline, 0, .0f, 0, bounds, initial_potentials);
    if (found && witness && !witness->empty() && task.options.bnb_margin_sweep) {
        improve_witness_margin(*witness);
    }
    return found;
}

void BNB::apply_path(std::vector<Bound>& bounds, int path_index) const {
    for (uint32_t i = task.ensemble.path_starts[path_index];
         i < task.ensemble.path_starts[path_index + 1]; i++) {
        const Node& node = task.ensemble.path_nodes[i];
        Bound& b = bounds[node.feature];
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

void BNB::improve_witness_margin(std::vector<Bound>& box) const {
    std::vector<int> current(tree_count, -1);
    for (int t = 0; t < tree_count; t++) {
        const auto& leaves = tree_leaves[t];
        for (int i = 0; i < (int)leaves.size(); i++) {
            if (leaves[i].path_index == chosen[t]) {
                current[t] = i;
                break;
            }
        }
    }

    bool changed = true;
    for (int pass = 0; pass < 3 && changed; pass++) {
        changed = false;
        for (int t = 0; t < tree_count; t++) {
            std::vector<Bound> others(task.assignments);
            for (int s = 0; s < tree_count; s++) {
                if (s != t) apply_path(others, tree_leaves[s][current[s]].path_index);
            }
            const auto& leaves = tree_leaves[t];
            int best = current[t];
            double best_val = task.get_val(leaves[best]);
            for (int i = 0; i < (int)leaves.size(); i++) {
                double val = task.get_val(leaves[i]);
                if (val <= best_val) continue;
                if (!path_conflicts(task.ensemble, others, leaves[i].path_index)) {
                    best = i;
                    best_val = val;
                }
            }
            if (best != current[t]) {
                current[t] = best;
                changed = true;
            }
        }
    }

    box = task.assignments;
    for (int t = 0; t < tree_count; t++) {
        apply_path(box, tree_leaves[t][current[t]].path_index);
    }
}


bool BNB::has_conflicts(const std::vector<Bound>& bounds, int new_leaf) const {
    return path_conflicts(task.ensemble, bounds, new_leaf);
}

double BNB::calc_potential(const Potentials& potentials, int tree) const {
    double potential = 0;
    for (int i = tree; i < tree_count; i++) {
        potential += potentials.value[i];
    }
    return potential;
}

bool BNB::update_bounds_delta(
    std::vector<Bound>& bounds, int new_leaf,
    std::vector<std::pair<size_t, Bound>>& changes, uint64_t& changed_mask,
    int& new_empties
) const {
    bool changed = false;
    for (uint32_t i = task.ensemble.path_starts[new_leaf];
         i < task.ensemble.path_starts[new_leaf + 1]; i++) {
        const Node& node = task.ensemble.path_nodes[i];
        size_t feature = node.feature;
        const Bound old = bounds[feature];
        if (node.lessthan && node.threshold <= old.upper) {
            changes.push_back({feature, old});
            bounds[feature].upper = node.threshold;
            changed = true;
        } else if (!node.lessthan && node.threshold + 1 > old.lower) {
            changes.push_back({feature, old});
            bounds[feature].lower = node.threshold + 1;
            changed = true;
        } else {
            continue;
        }
        if (old.lower <= old.upper && bounds[feature].lower > bounds[feature].upper) {
            new_empties++;
        }
        if (feature < 64) {
            changed_mask |= (uint64_t)1 << feature;
        }
    }
    return changed;
}

double BNB::update_potentials_delta(
    const std::vector<Bound>& bounds, Potentials& potentials, int tree,
    uint64_t changed_mask, std::vector<PotentialUndo>& changes
) const {
    double potential = 0;
    for (int i = tree; i < tree_count; i++) {
        int old_path = task.options.bnb_bound_caching ? potentials.path[i] : -1;
        if (old_path != -1) {
            if (!(changed_mask & potentials.mask[i])) {
                potential += potentials.value[i];
                continue;
            }
            if (!path_conflicts_after(task.ensemble, bounds, old_path, changed_mask)) {
                potential += potentials.value[i];
                continue;
            }
        }

        double best_val = -1e9;
        int best_path = -1;
        for (const Leaf& leaf : tree_leaves[i]) {
            if (leaf.path_index == old_path || has_conflicts(bounds, leaf.path_index)) continue;
            double val = task.get_val(leaf);
            if (val > best_val) {
                best_val = val;
                best_path = leaf.path_index;
            }
        }

        if (potentials.value[i] != best_val || potentials.path[i] != best_path) {
            changes.push_back({i, potentials.value[i], potentials.path[i], potentials.mask[i]});
            potentials.value[i] = best_val;
            potentials.path[i] = best_path;
            potentials.mask[i] = mask_of(best_path);
        }
        potential += potentials.value[i];
    }
    return potential;
}
