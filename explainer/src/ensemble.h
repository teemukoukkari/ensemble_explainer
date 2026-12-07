#pragma once

#include <vector>
#include <stdint.h>
#include <string>
#include <cassert>
#include <set>
#include <map>
#include <iostream>

#include "lib/json.hpp"

#include "ts_explainer.h"
#include "options.h"

struct Node {
    uint32_t feature : 15;
    uint32_t threshold : 16;
    uint32_t lessthan : 1;

    bool operator<(const Node& other) const {
        if (feature != other.feature)
            return feature < other.feature;
        if (threshold != other.threshold)
            return threshold < other.threshold;
        return lessthan < other.lessthan;
    }
};

struct Leaf {
    int tree;
    int path_index;
    std::vector<double> values;
};

struct PathBound {
    uint16_t feature;
    uint16_t lower;
    uint16_t upper;
};

enum EnsembleType {
    RANDOM_FOREST,
    XGBOOST
};

struct EnsembleMeta {
    EnsembleType type;
    int feature_count;
    std::vector<std::string> feature_names;
    int class_count;
    std::vector<std::string> class_names;
};

class TreeEnsemble : public EnsembleMeta {
public:
    std::vector<std::vector<double>> fthresholds;
    std::vector<std::map<double, int>> ithresholds;
    int max_threshold_count;

    std::vector<double> feature_min, feature_max;
    bool has_feature_bounds() const { return !feature_min.empty(); }

    double interval_length(int feature, int l, int u) const;

    std::vector<Leaf> leaves;
    std::vector<std::vector<Node>> paths;
    int tree_count;
    int node_count;
    int instance_size;

    std::vector<Node> path_nodes;
    std::vector<uint32_t> path_starts;
    std::vector<PathBound> path_bound_nodes;
    std::vector<uint32_t> path_bound_starts;
    std::vector<uint64_t> path_masks;

    std::vector<int> used_features;
    bool split_classes;

#ifdef BUILD_TS_EXPLAINER
    std::unique_ptr<TSExplainer> ts_explainer;
#endif

    int get_interval(int feature, double value) const;
    int classify_intervals(const std::vector<int>& intervals) const;
    int classify(const std::vector<double>& instance) const;

    TreeEnsemble(const Options& options, const std::string& mod_file, const std::string& meta_file);

private:
    void init_thresholds(const nlohmann::json& root);
    void init_leaves_dfs(const nlohmann::json& node, int tree_number, std::vector<Node>& path);
    void init_better_paths();

    bool combine_paths;
    std::map<std::vector<Node>, int> path_indices;
};