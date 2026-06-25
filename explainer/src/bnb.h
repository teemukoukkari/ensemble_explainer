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
    bool solve(Deadline deadline);

private:
    typedef std::pair<double, int> Potential;

    const Task& task;
    std::vector<Leaf> all_leaves;
    std::vector<std::vector<Leaf>> tree_leaves;
    int tree_count;

    bool solve_recursive(
        Deadline deadline, int tree, double value,
        std::vector<Bound>& bounds, std::vector<Potential>& potentials
    ) const;

    bool has_conflicts(const std::vector<Bound>& bounds, int new_leaf) const;
    double calc_potential(const std::vector<Potential>& potentials, int tree) const;

    bool update_bounds_delta(
        std::vector<Bound>& bounds, int new_leaf,
        std::vector<std::pair<size_t, Bound>>& changes
    ) const;
    void update_potentials_delta(
        const std::vector<Bound>& bounds, std::vector<Potential>& potentials, int tree,
        std::vector<std::pair<size_t, Potential>>& changes
    ) const;
};