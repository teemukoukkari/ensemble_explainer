#pragma once

#include <vector>
#include <map>
#include <memory>

#include "lib/gurobi_c++.h"

#include "deadline.h"
#include "task.h"

class MIP {
public:
    MIP(const Task& task, bool incremental = false);
    bool solve(Deadline deadline);

    std::vector<Bound> witness_box() const;
    void set_assignment(const std::vector<Bound>& assignments);

    static GRBEnv* get_grb_env();

private:
    class Callback : public GRBCallback {
    public:
        Callback(MIP& mip);
        void setDeadline(Deadline deadline);
        void callback() override;

    private:
        MIP& mip;
        bool has_deadline;
        Deadline deadline;
        double last_check;
    };

    Task task;
    const bool incremental;

    GRBModel model;
    std::vector<std::vector<GRBVar>> threshold_vars;
    std::unique_ptr<Callback> callback;
    std::map<int, GRBVar> vars;
    GRBVar get_var(int path_index);

    void encode_tree_structure();
    void encode_one_class();
    void encode_all_classes();
};
