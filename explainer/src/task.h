#pragma once

#include <vector>

#include "ensemble.h"
#include "options.h"

struct Bound {
    uint16_t lower;
    uint16_t upper;

    Bound() : Bound(0, 65535) { }
    Bound(int val) : Bound(val, val) { }
    Bound(int lower, int upper) : lower(lower), upper(upper) { }
};

inline bool path_conflicts(
    const TreeEnsemble& ensemble, const std::vector<Bound>& bounds, int path_index
) {
    for (uint32_t i = ensemble.path_bound_starts[path_index];
         i < ensemble.path_bound_starts[path_index + 1]; i++) {
        const PathBound& pb = ensemble.path_bound_nodes[i];
        const Bound& b = bounds[pb.feature];
        if (b.lower > pb.upper || b.upper < pb.lower) {
            return true;
        }
    }
    return false;
}

inline bool path_conflicts_after(
    const TreeEnsemble& ensemble, const std::vector<Bound>& bounds,
    int path_index, uint64_t changed_mask
) {
    for (uint32_t i = ensemble.path_bound_starts[path_index];
         i < ensemble.path_bound_starts[path_index + 1]; i++) {
        const PathBound& pb = ensemble.path_bound_nodes[i];
        if (pb.feature < 64 && !(changed_mask & ((uint64_t)1 << pb.feature))) {
            continue;
        }
        const Bound& b = bounds[pb.feature];
        if (b.lower > pb.upper || b.upper < pb.lower) {
            return true;
        }
    }
    return false;
}

struct Task {
    const Options& options;
    const TreeEnsemble& ensemble;
    
    std::vector<Bound> assignments;
    int correct;
    int alternative;

    bool is_relevant(const Leaf& leaf) const;
    bool is_class_relevant(const Leaf& leaf) const;
    double get_val(const Leaf& leaf) const;
};