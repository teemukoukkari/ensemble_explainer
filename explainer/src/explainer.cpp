#include "explainer.h"

#include <iostream>
#include <vector>
#include <sstream>

#include "ihs.h"
#include "bnb.h"
#include "ts_explainer.h"

Explainer::Explainer(const Options& options, const TreeEnsemble& ensemble)
: options(options), ensemble(ensemble) {}

bool Explainer::has_counterexample(const std::vector<Bound>& assignments) const {
    for (int alternative = 0; alternative < ensemble.class_count; alternative++) {
        if (deadline.has_passed()) {
            return false;
        }

        if (alternative == correct) {
            continue;
        }
        
        Task task = {
            .options = options,
            .ensemble = ensemble,
            .assignments = assignments,
            .correct = correct,
            .alternative = alternative
        };

        if (options.method == Method::BNB && BNB(task).solve(deadline)) {
            return true;
        }
        if (options.method == Method::IHS_SAT && IHS(task, true, false).solve(deadline)) {
            return true;
        }
        if (options.method == Method::IHS_BNB && IHS(task, false, true).solve(deadline)) {
            return true;
        }
        if (options.method == Method::IHS_HYBRID && IHS(task, true, true).solve(deadline)) {
            return true;
        }
        if (options.method == Method::MIP && MIP(task).solve(deadline)) {
            return true;
        }

        if (options.method != Method::BNB && !options.split_classes) { // All classes were already encoded
            return false;
        }
    }
    return false;
}

std::set<int> Explainer::extract_axp(const std::vector<int>& base_features) const {
    std::set<int> explanation{};
    std::vector<Bound> bounds(ensemble.feature_count);
    for (int i : base_features) {
        explanation.insert(i);
        bounds[i] = Bound(ensemble.get_interval(i, instance[i]));
    }
    for (int i : base_features) {
        explanation.erase(i);
        Bound bound = bounds[i];
        bounds[i] = Bound();
        if (has_counterexample(bounds)) {
            explanation.insert(i);
            bounds[i] = bound;
        }
    }
    return explanation;
}

std::string Explainer::get_explanation_string(const std::set<int>& explanation) const {
    std::vector<int> expl(explanation.begin(), explanation.end());
    std::ostringstream oss;

    oss << std::fixed << std::setprecision(6);
    oss << "IF ";
    for (size_t i = 0; i < expl.size(); ++i) {
        int feature = expl[i];
        oss << ensemble.feature_names[feature] << " = " << instance[feature];
        if (i + 1 < expl.size()) {
            oss << " AND ";
        }
    }
    oss << " THEN class=" << ensemble.class_names[correct];

    return oss.str();
}

ExplainerResult Explainer::compute_axp(const std::vector<double>& instance)
{
    this->deadline = Deadline(options.time_limit);
    this->instance = instance;
    this->correct = ensemble.classify(instance);

    auto base_features = ensemble.used_features;
    auto start = std::chrono::high_resolution_clock::now();
#ifdef BUILD_TS_EXPLAINER
    if (options.use_ts_explainer && ensemble.type == EnsembleType::XGBOOST) {
        base_features = ensemble.ts_explainer->explain(instance, 1000, 0);
    }
#endif
    auto explanation = extract_axp(base_features);
    auto end = std::chrono::high_resolution_clock::now();
    float time_ms = std::chrono::duration<float, std::milli>(end - start).count();

    if (!deadline.has_passed()) {
        return ExplainerResult {
            .success = true,
            time_ms,
            correct,
            explanation,
            get_explanation_string(explanation)
        };
    } else {
        return ExplainerResult {
            .success = false,
            1e9,
            correct,
            {},
            "TIME LIMIT EXCEEDED"
        };
    }
}
