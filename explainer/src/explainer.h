#pragma once

#include <set>
#include <string>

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

    bool has_counterexample(const std::vector<Bound>& assignments) const;
    std::set<int> extract_axp(const std::vector<int>& base_features) const;
    std::string get_explanation_string(const std::set<int>& explanation) const;
};