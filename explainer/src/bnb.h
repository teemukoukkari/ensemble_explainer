#pragma once

#include <map>
#include <set>
#include <memory>
#include <vector>
#include <queue>
#include <stdint.h>
#include <array>
#include <bitset>

#include "ensemble.h"
#include "task.h"
#include "deadline.h"

class BNB {
public:
    BNB(const Task& task);
    bool solve(Deadline deadline, std::vector<Bound>* witness = nullptr);

private:
    struct Potentials {
        std::vector<double> value;
        std::vector<int> path;
        std::vector<uint64_t> mask;
    };

    struct PotentialUndo {
        int index;
        double value;
        int path;
        uint64_t mask;
    };

    const Task& task;
    std::vector<Leaf> all_leaves;
    std::vector<std::vector<Leaf>> tree_leaves;
    int tree_count;

    std::vector<double> static_suffix;

    std::vector<Bound>* witness = nullptr;

    mutable std::vector<int> chosen;
    void improve_witness_margin(std::vector<Bound>& box) const;
    void apply_path(std::vector<Bound>& bounds, int path_index) const;

    uint64_t mask_of(int path_index) const {
        return (path_index == -1) ? ~(uint64_t)0 : task.ensemble.path_masks[path_index];
    }
    
    bool solve_recursive(
        Deadline deadline, int tree, double value, int empty_count,
        std::vector<Bound>& bounds, Potentials& potentials
    ) const;

    bool has_conflicts(const std::vector<Bound>& bounds, int new_leaf) const;
    double calc_potential(const Potentials& potentials, int tree) const;

    bool update_bounds_delta(
        std::vector<Bound>& bounds, int new_leaf,
        std::vector<std::pair<size_t, Bound>>& changes, uint64_t& changed_mask,
        int& new_empties
    ) const;
    double update_potentials_delta(
        const std::vector<Bound>& bounds, Potentials& potentials, int tree,
        uint64_t changed_mask, std::vector<PotentialUndo>& changes
    ) const;
};
