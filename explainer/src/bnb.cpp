#include "bnb.h"

#include <iostream>
#include <random>
#include <ctime>
#include <algorithm>

#include "task.h"

using namespace std;

BNB::BNB(const Task& task): task(task) {
    all_leaves = {};
    tree_leaves = std::vector(task.ensemble.tree_count, std::vector<Leaf>(0));
    for (const Leaf& leaf : task.ensemble.leaves) {
        if (!task.is_relevant(leaf)) {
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
}

bool BNB::solve_recursive(
    Deadline deadline, int tree, double value,
    std::vector<Bound>& bounds, std::vector<Potential>& potentials
) const {
    if (tree == tree_count) return value >= 0;

    static int counter = 0;
    if (counter++ % 1000 == 0 &&deadline.has_passed()) return true;

    for (const Leaf& leaf : tree_leaves[tree]) {
        if (has_conflicts(bounds, leaf.path_index)) continue;

        std::vector<std::pair<size_t, Bound>> changed_bounds;
        std::vector<std::pair<size_t, Potential>> changed_potentials;
        if (update_bounds_delta(bounds, leaf.path_index, changed_bounds) || potentials[tree].second == -1) {
            update_potentials_delta(bounds, potentials, tree + 1, changed_potentials);
        }

        double new_value = value + task.get_val(leaf);
        double potential = calc_potential(potentials, tree + 1);

        if (new_value + potential >= 0) {
            if (solve_recursive(deadline, tree + 1, new_value, bounds, potentials)) {
                return true;
            }
        }

        for (auto it = changed_bounds.rbegin(); it != changed_bounds.rend(); ++it) {
            bounds[it->first] = it->second;
        }
        for (auto it = changed_potentials.rbegin(); it != changed_potentials.rend(); ++it) {
            potentials[it->first] = it->second;
        }
    }

    return false;
}


bool BNB::solve(Deadline deadline) {
    std::vector<Bound> bounds(task.ensemble.feature_count, Bound());
    for (int i = 0; i < task.ensemble.feature_count; i++) {
        bounds[i] = task.assignments[i];
    }
    std::vector<Potential> initial_potentials(tree_count, { 0.f, -1 });
    return solve_recursive(deadline, 0, .0f, bounds, initial_potentials);
}


bool BNB::has_conflicts(const std::vector<Bound>& bounds, int new_leaf) const {
    for (const Node& node : task.ensemble.paths[new_leaf]) {
        if (node.lessthan && bounds[node.feature].lower > node.threshold) {
            return true;
        }
        if (!node.lessthan && bounds[node.feature].upper <= node.threshold) {
            return true;
        }
    }
    return false;
}

double BNB::calc_potential(const std::vector<Potential>& potentials, int tree) const {
    double potential = 0;
    for (int i = tree; i < tree_count; i++) {
        potential += potentials[i].first;
    }
    return potential;
}

bool BNB::update_bounds_delta(
    std::vector<Bound>& bounds, int new_leaf,
    std::vector<std::pair<size_t, Bound>>& changes
) const {
    bool changed = false;
    for (const Node& node : task.ensemble.paths[new_leaf]) {
        size_t feature = node.feature;
        if (node.lessthan && node.threshold <= bounds[feature].upper) {
            changes.push_back({feature, bounds[feature]});
            bounds[feature].upper = node.threshold;
            changed = true;
        } else if (!node.lessthan && node.threshold + 1 > bounds[feature].lower) {
            changes.push_back({feature, bounds[feature]});
            bounds[feature].lower = node.threshold + 1;
            changed = true;
        }
    }
    return changed;
}

void BNB::update_potentials_delta(
    const std::vector<Bound>& bounds, std::vector<Potential>& potentials, int tree,
    std::vector<std::pair<size_t, Potential>>& changes
) const {
    for (int i = tree; i < tree_count; i++) {
        int old_path = potentials[i].second;
        if (old_path != -1 && !has_conflicts(bounds, old_path)) {
            continue;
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

        if (potentials[i].first != best_val || potentials[i].second != best_path) {
            changes.push_back({i, potentials[i]});
            potentials[i] = { best_val, best_path };
        }
    }
}