#pragma once

#include <vector>
#include <string>

enum class Method {
    BNB,
    MIP
};

enum class SplitClasses {
    AUTO,
    ON,
    OFF
};
enum class Explanation {
    AXP,
    INFLATED,
    MOST_GENERAL
};

enum class BnbBounds {
    DYNAMIC,
    STATIC,
    NONE
};

class Options {
public:
    Options(int argc, char* argv[]);

    bool is_experiment;
    Method method;
    Explanation explanation;
    int time_limit;
    bool use_ts_explainer;

    bool combine_paths;
    bool ignore_unreachable;
    bool mip_use_optimization;
    SplitClasses mip_split_classes;

    bool bnb_preprocessing;
    BnbBounds bnb_bounds;
    bool bnb_reachability;
    bool bnb_bound_caching;
    bool bnb_margin_sweep;

    bool mip_incremental;
    bool witness_inflation;

    std::vector<double> instance;
    std::string meta;
    std::string model;

    std::string model_list;
    std::string model_dir;
    std::string result_dir;
    std::string result_prefix;
    int instances_per_model;
};
