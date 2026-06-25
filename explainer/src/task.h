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

struct Task {
    const Options& options;
    const TreeEnsemble& ensemble;
    
    std::vector<Bound> assignments;
    int correct;
    int alternative;

    bool is_relevant(const Leaf& leaf) const;
    double get_val(const Leaf& leaf) const;
};