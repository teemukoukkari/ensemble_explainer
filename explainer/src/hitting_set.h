#pragma once

#include <vector>

#include "lib/gurobi_c++.h"

#include "ensemble.h"
#include "task.h"
#include "deadline.h"

class HittingSetModel {
public:
    HittingSetModel(const TreeEnsemble& ensemble, const std::vector<int>& instance_intervals);

    bool next_candidate(Deadline deadline, std::vector<Bound>& out);
    void block(const std::vector<Bound>& box);

private:
    struct IntervalVar {
        int lower;
        int upper;
        GRBVar var;
    };

    const TreeEnsemble& ensemble;
    GRBModel model;
    
    std::vector<std::vector<IntervalVar>> feature_vars;
};
