#pragma once

#include <memory>
#include <set>
#include <string>
#include <vector>

#include "ensemble.h"
#include "task.h"
#include "options.h"
#include "deadline.h"

struct ExplainerResult {
    bool success;
    float time_ms;
    int correct_class;
    std::set<int> explanation;
    std::string explanation_string;

    std::vector<Bound> region;
    double coverage = 0;
    int hs_iterations = 0;
};

class Explainer {
public:
    Explainer(const Options& options, const TreeEnsemble& ensemble);

    ExplainerResult compute_axp(const std::vector<double>& instance);

private:
    const Options& options;
    const TreeEnsemble& ensemble;

    Deadline deadline;
    std::vector<double> instance;
    int correct;

    mutable std::vector<std::unique_ptr<class MIP>> mip_cache;

    bool has_counterexample(const std::vector<Bound>& assignments,
                            std::vector<Bound>* witness = nullptr,
                            int* witness_class = nullptr) const;
    std::set<int> extract_axp(const std::vector<int>& base_features) const;

    bool correct_reachable(const std::vector<Bound>& bounds, int cex_class) const;
    void inflate_witness(std::vector<Bound>& box, int cex_class) const;
    std::vector<Bound> inflate_axp(const std::set<int>& axp) const;
    std::vector<Bound> extract_most_general(int& iterations) const;

    std::set<int> region_features(const std::vector<Bound>& region) const;
    double region_coverage(const std::vector<Bound>& region) const;

    std::string get_explanation_string(const std::set<int>& explanation) const;
    std::string get_region_string(const std::vector<Bound>& region) const;
};