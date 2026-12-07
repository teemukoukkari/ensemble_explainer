#include "explainer.h"

#include <iostream>
#include <vector>
#include <sstream>

#include <algorithm>

#include "mip.h"
#include "bnb.h"
#include "hitting_set.h"
#include "ts_explainer.h"

Explainer::Explainer(const Options& options, const TreeEnsemble& ensemble)
: options(options), ensemble(ensemble) {}

bool Explainer::has_counterexample(const std::vector<Bound>& assignments,
                                   std::vector<Bound>* witness,
                                   int* witness_class) const {
    for (int alternative = 0; alternative < ensemble.class_count; alternative++) {
        if (alternative == correct) {
            continue;
        }
        if (deadline.has_passed()) {
            return false;
        }

        Task task = {
            .options = options,
            .ensemble = ensemble,
            .assignments = assignments,
            .correct = correct,
            .alternative = alternative
        };

        bool found = false;
        if (options.method == Method::BNB && BNB(task).solve(deadline, witness)) {
            found = true;
        }
        if (options.method == Method::MIP) {
            if (options.mip_incremental) {
                std::unique_ptr<MIP>& cached = mip_cache[alternative];
                if (!cached) {
                    Task unrestricted = {
                        .options = options,
                        .ensemble = ensemble,
                        .assignments = std::vector<Bound>(ensemble.feature_count),
                        .correct = correct,
                        .alternative = alternative
                    };
                    cached = std::make_unique<MIP>(unrestricted, true);
                }
                cached->set_assignment(assignments);
                if (cached->solve(deadline)) {
                    if (witness) *witness = cached->witness_box();
                    found = true;
                }
            } else {
                MIP mip(task);
                if (mip.solve(deadline)) {
                    if (witness) *witness = mip.witness_box();
                    found = true;
                }
            }
        }

        if (found) {
            if (witness_class) {
                *witness_class = alternative;
                if (options.method == Method::MIP && !ensemble.split_classes
                    && witness && !witness->empty()) {
                    std::vector<int> sample_point(ensemble.feature_count);
                    for (int i = 0; i < ensemble.feature_count; i++) {
                        sample_point[i] = (*witness)[i].lower;
                    }
                    *witness_class = ensemble.classify_intervals(sample_point);
                }
            }
            return true;
        }

        if (options.method != Method::BNB && !ensemble.split_classes) {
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

std::vector<Bound> Explainer::inflate_axp(const std::set<int>& axp) const {
    std::vector<Bound> bounds(ensemble.feature_count);
    for (int i : axp) {
        bounds[i] = Bound(ensemble.get_interval(i, instance[i]));
    }

    for (int i : axp) {
        int low = 0;
        int high = bounds[i].lower;
        while (low < high) {
            int mid = (low + high) / 2;
            bounds[i].lower = mid;
            if (has_counterexample(bounds)) low = mid + 1; else high = mid;
        }
        bounds[i].lower = low;

        low = bounds[i].upper;
        high = (int)ensemble.fthresholds[i].size();
        while (low < high) {
            int mid = (low + high + 1) / 2;
            bounds[i].upper = mid;
            if (has_counterexample(bounds)) high = mid - 1; else low = mid;
        }
        bounds[i].upper = low;

        if (deadline.has_passed()) return bounds;
    }
    return bounds;
}

bool Explainer::correct_reachable(const std::vector<Bound>& bounds,
                                  int cex_class) const {
    Task task = {
        .options = options,
        .ensemble = ensemble,
        .assignments = bounds,
        .correct = cex_class,
        .alternative = correct
    };
    return BNB(task).solve(deadline);
}

void Explainer::inflate_witness(std::vector<Bound>& box, int cex_class) const {
    if (cex_class < 0 || cex_class == correct) return;

    for (int i = 0; i < ensemble.feature_count; i++) {
        int splits = (int)ensemble.fthresholds[i].size();
        if (splits == 0) continue;

        int low = 0;
        int high = box[i].lower;
        while (low < high) {
            int mid = (low + high) / 2;
            box[i].lower = mid;
            if (correct_reachable(box, cex_class)) low = mid + 1; else high = mid;
        }
        box[i].lower = low;

        low = std::min<int>(box[i].upper, splits);
        high = splits;
        box[i].upper = low;
        while (low < high) {
            int mid = (low + high + 1) / 2;
            box[i].upper = mid;
            if (correct_reachable(box, cex_class)) high = mid - 1; else low = mid;
        }
        box[i].upper = low;

        if (deadline.has_passed()) return;
    }
}

std::vector<Bound> Explainer::extract_most_general(int& iterations) const {
    std::vector<int> instance_intervals(ensemble.feature_count);
    for (int i = 0; i < ensemble.feature_count; i++) {
        instance_intervals[i] = ensemble.get_interval(i, instance[i]);
    }
    HittingSetModel candidates(ensemble, instance_intervals);

    std::vector<Bound> candidate;
    std::vector<Bound> witness;
    iterations = 0;
    while (true) {
        iterations++;
        if (deadline.has_passed() || !candidates.next_candidate(deadline, candidate)) {
            return {};
        }
        int witness_class = -1;
        if (!has_counterexample(candidate, &witness, &witness_class)) {
            if (deadline.has_passed()) return {};
            return candidate;
        }

        if (witness.empty()) return {};
        if (options.witness_inflation) {
            inflate_witness(witness, witness_class);
        }
        candidates.block(witness);
    }
}

std::set<int> Explainer::region_features(const std::vector<Bound>& region) const {
    std::set<int> features;
    for (int i = 0; i < ensemble.feature_count; i++) {
        int splits = (int)ensemble.fthresholds[i].size();
        if (splits == 0) continue;
        if (region[i].lower > 0 || region[i].upper < splits) {
            features.insert(i);
        }
    }
    return features;
}

double Explainer::region_coverage(const std::vector<Bound>& region) const {
    double coverage = 1.0;
    for (int i = 0; i < ensemble.feature_count; i++) {
        int splits = (int)ensemble.fthresholds[i].size();
        if (splits == 0) continue;
        int upper = std::min<int>(region[i].upper, splits);
        if (ensemble.has_feature_bounds()) {
            coverage *= ensemble.interval_length(i, region[i].lower, upper)
                        / ensemble.interval_length(i, 0, splits);
        } else {
            coverage *= (double)(upper - region[i].lower + 1) / (splits + 1);
        }
    }
    return coverage;
}

std::string Explainer::get_region_string(const std::vector<Bound>& region) const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "IF ";

    bool first = true;
    for (int i : region_features(region)) {
        if (!first) oss << " AND ";
        first = false;

        int splits = (int)ensemble.fthresholds[i].size();
        int lower = region[i].lower;
        int upper = std::min<int>(region[i].upper, splits);
        oss << ensemble.feature_names[i] << " in ";
        if (lower > 0) {
            oss << ((ensemble.type == RANDOM_FOREST) ? "(" : "[") << ensemble.fthresholds[i][lower - 1];
        } else {
            oss << "(-inf";
        }
        oss << ", ";
        if (upper < splits) {
            oss << ensemble.fthresholds[i][upper] << ((ensemble.type == RANDOM_FOREST) ? "]" : ")");
        } else {
            oss << "inf)";
        }
    }
    oss << " THEN class=" << ensemble.class_names[correct];

    return oss.str();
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
    mip_cache.clear();
    mip_cache.resize(ensemble.class_count);

    auto base_features = ensemble.used_features;
    auto start = std::chrono::high_resolution_clock::now();
#ifdef BUILD_TS_EXPLAINER
    if (options.use_ts_explainer && ensemble.type == EnsembleType::XGBOOST) {
        base_features = ensemble.ts_explainer->explain(instance, 1000, 0);
    }
#endif
    std::set<int> explanation;
    std::vector<Bound> region;
    int hs_iterations = 0;
    bool failed = false;

    if (options.explanation == Explanation::MOST_GENERAL) {
        region = extract_most_general(hs_iterations);
        failed = region.empty();
        if (!failed) explanation = region_features(region);
    } else {
        explanation = extract_axp(base_features);
        if (options.explanation == Explanation::INFLATED) {
            region = inflate_axp(explanation);
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    float time_ms = std::chrono::duration<float, std::milli>(end - start).count();

    if (!failed && !deadline.has_passed()) {
        return ExplainerResult {
            .success = true,
            time_ms,
            correct,
            explanation,
            region.empty() ? get_explanation_string(explanation) : get_region_string(region),
            region,
            region.empty() ? 0.0 : region_coverage(region),
            hs_iterations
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
