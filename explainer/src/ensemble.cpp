#include "ensemble.h"

#include <iostream>
#include <cassert>
#include <fstream>
#include <algorithm>
#include <set>
#include <stdexcept>

#include "lib/json.hpp"

using namespace std;
using json = nlohmann::json;

int TreeEnsemble::get_interval(int feature, double value) const {
    for (int i = 0; i < fthresholds[feature].size(); i++) {
        if (type == XGBOOST && value < fthresholds[feature][i]) {
            return i;
        }
        if (type == RANDOM_FOREST && value <= fthresholds[feature][i]) {
            return i;
        }
    }
    return fthresholds[feature].size();
}


double TreeEnsemble::interval_length(int feature, int lower, int upper) const {
    const std::vector<double>& t = fthresholds[feature];
    double low = (lower == 0) ? feature_min[feature] : t[lower - 1];
    double high = (upper >= (int)t.size()) ? feature_max[feature] : t[upper];
    return high-low;
}

int TreeEnsemble::classify(const std::vector<double>& instance) const {
    std::vector<int> intervals(feature_count);
    for (int i = 0; i < feature_count; i++) {
        intervals[i] = get_interval(i, instance[i]);
    }
    return classify_intervals(intervals);
}

int TreeEnsemble::classify_intervals(const std::vector<int>& intervals) const {
    std::vector<double> scores(class_count, 0);
    for (const Leaf& leaf : leaves) {
        bool failed = false;
        for (const Node& node : paths[leaf.path_index]) {
            bool condition = node.lessthan
                ? intervals[node.feature] > node.threshold
                : intervals[node.feature] <= node.threshold;
            if (condition) {
                failed = true;
                break;
            }
        }
        if (failed) continue;

        if (type == XGBOOST) {
            if (class_count == 2) {
                scores[0] -= leaf.values[0];
                scores[1] += leaf.values[0];
            } else {
                scores[leaf.tree % class_count] += leaf.values[0];
            }
        }

        if (type == RANDOM_FOREST) {
            for (int c = 0; c < class_count; c++) {
                scores[c] += leaf.values[c];
            }
        }
    }

    double best_score = -1e9;
    int best_class = -1;
    for (int c = 0; c < class_count; c++) {
        if (scores[c] > best_score) {
            best_score = scores[c];
            best_class = c;
        }
    }
    return best_class;
}

void TreeEnsemble::init_thresholds(const json& data) {
    std::vector<std::set<double>> thresholds(feature_count);
 
    std::vector<json> stack {};
    for (const auto& tree : data) {
        stack.push_back(tree);
    }
    
    while (!stack.empty()) {
        json node = stack.back();
        stack.pop_back();

        if (node.contains("values")) {
            continue;
        }

        int feature = node["feature"].get<int>();
        double threshold = node["threshold"].get<double>();
        thresholds[feature].insert(threshold);

        for (const auto& child : node["children"]) {
            stack.push_back(child);
        }
    }

    max_threshold_count = 0;
    for (int i = 0; i < feature_count; i++) {
        fthresholds.push_back(std::vector<double>(
            thresholds[i].begin(), thresholds[i].end()
        ));
        std::sort(fthresholds[i].begin(), fthresholds[i].end());

        ithresholds.push_back({});
        for (int j = 0; j < fthresholds[i].size(); j++) {
            ithresholds[i][fthresholds[i][j]] = j;
        }
        max_threshold_count = max(max_threshold_count, (int)fthresholds[i].size());
    }
}

void TreeEnsemble::init_leaves_dfs(const json& node, int tree_number, std::vector<Node>& path) {
    node_count++;
    if (node.contains("values")) {
        auto path_copy = path;
        std::sort(path_copy.begin(), path_copy.end());

        int path_index;
        if (combine_paths) {
            auto [it, inserted] = path_indices.emplace(path_copy, paths.size());        
            path_index = it->second;
            if (inserted) {
                paths.push_back(path_copy);
            }
        } else {
            path_index = paths.size();
            paths.push_back(path_copy);
        }

        leaves.push_back(Leaf {
            .tree = tree_number,
            .path_index = path_index,
            .values = node["values"].get<std::vector<double>>()
        });
    } else {
        int feature = node["feature"].get<int>();
        double fthreshold = node["threshold"].get<double>();

        if (feature >= (1 << 15) || ithresholds[feature][fthreshold] >= (1 << 16)) {
            throw std::runtime_error("Model exceeds limits for feature or threshold count.");
        }
        path.push_back(Node {
            .feature = feature,
            .threshold = ithresholds[feature][fthreshold],
            .lessthan = true
        });
        init_leaves_dfs(node["children"][0], tree_number, path);
        path.back().lessthan = false;
        init_leaves_dfs(node["children"][1], tree_number, path);
        path.pop_back();
    }
}

void TreeEnsemble::init_better_paths() {
    size_t total_nodes = 0;
    for (const auto& path : paths) {
        total_nodes += path.size();
    }
    
    path_starts.reserve(paths.size() + 1);
    path_nodes.reserve(total_nodes);
    for (const auto& path : paths) {
        path_starts.push_back((uint32_t)path_nodes.size());
        path_nodes.insert(path_nodes.end(), path.begin(), path.end());
    }
    path_starts.push_back((uint32_t)path_nodes.size());

    path_bound_starts.reserve(paths.size() + 1);
    for (const auto& path : paths) {
        path_bound_starts.push_back((uint32_t)path_bound_nodes.size());
        for (size_t i = 0; i < path.size(); ) {
            uint32_t feature = path[i].feature;
            PathBound bound { (uint16_t)feature, 0, 65535 };
            while (i < path.size() && path[i].feature == feature) {
                if (path[i].lessthan) {
                    if (path[i].threshold < bound.upper) {
                        bound.upper = (uint16_t)path[i].threshold;
                    }
                } else if (path[i].threshold + 1 > bound.lower) {
                    bound.lower = (uint16_t)(path[i].threshold + 1);
                }
                i++;
            }
            path_bound_nodes.push_back(bound);
        }
    }
    path_bound_starts.push_back((uint32_t)path_bound_nodes.size());

    used_features = {};
    std::set<int> s{};
    for (const auto& path : paths) {
        for (const auto& node : path) {
            s.insert(node.feature);
        }
    }
    for (int x : s) {
        used_features.push_back(x);
    }

    path_masks.reserve(paths.size());
    if (feature_count <= 64) {
        for (size_t i = 0; i < paths.size(); i++) {
            uint64_t mask = 0;
            for (const Node& node : paths[i]) {
                mask |= (uint64_t)1 << node.feature;
            }
            path_masks[i] = mask;
        }
    } else {
        for (size_t i = 0; i < paths.size(); i++) {
            path_masks[i] = ~(uint64_t)0;
        }
    }
}

TreeEnsemble::TreeEnsemble(const Options& options, const std::string& mod_file, const std::string& meta_file)
: combine_paths(options.combine_paths) {
    
    ifstream meta_stream(meta_file);
    if (!meta_stream.is_open()) {
        throw runtime_error("Could not open meta file: " + meta_file);
    }
    json meta_json = json::parse(meta_stream);
    feature_count = meta_json["feature_count"].get<int>();
    feature_names = meta_json["feature_names"].get<std::vector<std::string>>();
    class_count = meta_json["class_count"].get<int>();
    class_names = meta_json["class_names"].get<std::vector<std::string>>();
    if (meta_json.contains("feature_min")) {
        feature_min = meta_json["feature_min"].get<std::vector<double>>();
        feature_max = meta_json["feature_max"].get<std::vector<double>>();
    }
    auto type_s = meta_json["type"].get<std::string>();
    if (type_s == "xg") {
        type = XGBOOST;
    } else if (type_s == "rf") {
        type = RANDOM_FOREST;
    }
    
    switch (options.mip_split_classes) {
        case SplitClasses::ON:   split_classes = true; break;
        case SplitClasses::OFF:  split_classes = false; break;
        case SplitClasses::AUTO: split_classes = (type == XGBOOST && class_count > 2); break;
    }

    // Init ensemble
    ifstream mod_stream(mod_file);
    if (!mod_stream.is_open()) {
        throw runtime_error("Could not open module file: " + meta_file);
    }
    json data = json::parse(mod_stream);

    init_thresholds(data);

    node_count = 0;
    tree_count = 0;
    std::vector<Node> path{};
    for (const auto& tree : data) {
        init_leaves_dfs(tree, tree_count++, path);
    }

#ifdef BUILD_TS_EXPLAINER
    if (options.use_ts_explainer) {
        ts_explainer = std::make_unique<TSExplainer>(data, class_count, feature_count);
    }
#endif

    init_better_paths();
}
