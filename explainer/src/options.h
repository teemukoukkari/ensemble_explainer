#pragma once

#include <vector>
#include <string>

enum class Method {
    BNB,
    IHS_SAT,
    IHS_BNB,
    IHS_HYBRID,
    MIP
};

class Options {
public:
    Options(int argc, char* argv[]);

    // Basics
    bool is_experiment;
    Method method;
    int time_limit;
    bool use_ts_explainer;

    // Variations
    bool combine_paths;
    bool ignore_unreachable;
    bool use_optimization;
    bool split_classes;

    // For solving one instance (command-line)
    std::vector<double> instance;
    std::string meta;
    std::string model;

    // For solving multiple instances (i.e. experiment)
    std::string model_list;
    std::string model_dir;
    std::string result_dir;
    std::string result_prefix;
    int instances_per_model;
};
