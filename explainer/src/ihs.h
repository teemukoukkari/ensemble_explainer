#pragma once

#include <vector>
#include <map>
#include <memory>

#include "lib/gurobi_c++.h"
#include "lib/cadical.hpp"

#include "deadline.h"
#include "task.h"

typedef std::vector<std::pair<int, bool>> LeafSet;

class SATOracle {
public:
    SATOracle(const Task& task);
    void get_cores(const LeafSet& leaves, std::vector<LeafSet>& out_cores, Deadline deadline);
        
private:
    CaDiCaL::Solver solver;

    std::vector<int> threshold_bases;
    int get_threshold_var(int feature, int treshold) const;

    int leaves_base;
    int get_leaf_var(int leaf) const;
};

class BnbOracle {
public:
    BnbOracle(const Task& task);
    void get_cores(const LeafSet& leaves, std::vector<LeafSet>& out_cores);

private:
    const Task& task;
};

class MIP {
public:
    MIP(const Task& task);
    bool solve(Deadline deadline);

    std::vector<std::pair<int, bool>> get_guess(Deadline deadline);
    void add_cores(const std::vector<LeafSet>& cores);

private:
    class EarlyStopCallback : public GRBCallback {
    public:
        EarlyStopCallback(bool use_optimization);
        void setDeadline(Deadline deadline);
        void callback() override;        

    private:
        const bool use_optimization;
        bool has_deadline;
        Deadline deadline;
        double last_check;
    };

    const Task& task;

    GRBModel model;
    std::unique_ptr<EarlyStopCallback> early_stop;
    std::map<int, GRBVar> vars;
    GRBVar get_var(int path_index);

    void encode_tree_structure();
    void encode_one_class();
    void encode_all_classes();
    GRBEnv* get_grb_env();
};

class IHS {
public:
    IHS(
        const Task& task,
        bool use_sat_oracle = true,
        bool use_bnb_oracle = false
    );
    bool solve(Deadline deadline);

private:
    const bool use_sat_oracle;
    const bool use_bnb_oracle;

    MIP mip;
    std::unique_ptr<SATOracle> sat_oracle;
    std::unique_ptr<BnbOracle> bnb_oracle;
};