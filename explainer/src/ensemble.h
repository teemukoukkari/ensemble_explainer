#pragma once

#include <vector>
#include <string>
#include <cassert>
#include <set>
#include <map>
#include <iostream>

#include "lib/json.hpp"

#include "ts_explainer.h"
#include "options.h"

struct Node {
    int feature;
    int threshold;
    bool lessthan;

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

    std::vector<std::vector<Node>> paths;
    std::vector<Leaf> leaves;
    int tree_count;
    int node_count;
    int instance_size;

    std::vector<int> used_features;

#ifdef BUILD_TS_EXPLAINER
    std::unique_ptr<TSExplainer> ts_explainer;
#endif

    int get_interval(int feature, double value) const;
    int classify(const std::vector<double>& instance) const;

    TreeEnsemble(const Options& options, const std::string& mod_file, const std::string& meta_file);

private:
    void init_thresholds(const nlohmann::json& root);
    void init_leaves_dfs(const nlohmann::json& node, int tree_number, std::vector<Node>& path);

    bool combine_paths;
    std::map<std::vector<Node>, int> path_indices;
};