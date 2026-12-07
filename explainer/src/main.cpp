#include <iostream>
#include <string>
#include <vector>
#include <set>
#include <sstream>
#include <filesystem>
#include <fstream>

#include "lib/json.hpp"

#include "options.h"
#include "ensemble.h"
#include "task.h"
#include "deadline.h"
#include "bnb.h"
#include "mip.h"
#include "explainer.h"
#include "ts_explainer.h"

std::vector<std::vector<double>> read_instance_file(const std::string& filename) {
    std::vector<std::vector<double>> instances;
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }
    std::string line;
    while (std::getline(infile, line)) {
        std::vector<double> instance;
        std::stringstream ss(line);
        std::string value;
        while (std::getline(ss, value, ',')) {
            instance.push_back(std::stod(value));
        }
        instances.push_back(instance);
    }
    infile.close();
    return instances;
}

std::vector<std::string> read_model_list(const std::string& filename) {
    std::vector<std::string> models;
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        throw std::runtime_error("Unable to open file: " + filename);
    }
    std::string line;
    while (std::getline(infile, line)) {
        models.push_back(line);
    }
    infile.close();
    return models;
}

std::string method_name(Method method) {
    switch (method) {
        case Method::BNB: return "bnb";
        case Method::MIP: return "pure_mip";
    }
    return "unknown";
}

std::string split_classes_name(SplitClasses split_classes) {
    switch (split_classes) {
        case SplitClasses::AUTO: return "auto";
        case SplitClasses::ON: return "on";
        case SplitClasses::OFF: return "off";
    }
    return "unknown";
}

std::string explanation_name(Explanation explanation) {
    switch (explanation) {
        case Explanation::AXP: return "axp";
        case Explanation::INFLATED: return "inflated";
        case Explanation::MOST_GENERAL: return "most_general";
    }
    return "unknown";
}

std::string bnb_bounds_name(BnbBounds bnb_bounds) {
    switch (bnb_bounds) {
        case BnbBounds::DYNAMIC: return "dynamic";
        case BnbBounds::STATIC: return "static";
        case BnbBounds::NONE: return "none";
    }
    return "unknown";
}

void run_experiment(const Options& options) {
    auto model_list = read_model_list(options.model_list);

    std::filesystem::path result_dir(options.result_dir);
    std::filesystem::create_directory(result_dir);
    auto results_path = result_dir / (options.result_prefix + "results.json");

    nlohmann::json results;
    results["method"] = method_name(options.method);
    results["time_limit"] = options.time_limit;
    results["instances_per_model"] = options.instances_per_model;
    results["model_list"] = options.model_list;
    results["options"] = {
        {"explanation", explanation_name(options.explanation)},
        {"mip_split_classes", split_classes_name(options.mip_split_classes)},
        {"mip_use_optimization", options.mip_use_optimization},
        {"combine_paths", options.combine_paths},
        {"ignore_unreachable", options.ignore_unreachable},
        {"mip_incremental", options.mip_incremental},
        {"bnb_preprocessing", options.bnb_preprocessing},
        {"bnb_bounds", bnb_bounds_name(options.bnb_bounds)},
        {"bnb_reachability", options.bnb_reachability},
        {"bnb_bound_caching", options.bnb_bound_caching},
    };
    results["models"] = nlohmann::json::array();

    std::filesystem::path models_dir(options.model_dir);
    for (int i = 0; i < model_list.size(); i++) {
        auto model_path = models_dir / model_list[i];
        auto instances = read_instance_file(model_path / (model_list[i] + ".inst.csv"));
        auto ensemble = TreeEnsemble(
            options,
            model_path / (model_list[i] + ".mod.json"),
            model_path / (model_list[i] + ".meta.json")
        );
        auto explainer = Explainer(options, ensemble);

        int total_solved = 0;

        nlohmann::json model_json;
        model_json["model"] = model_list[i];
        model_json["feature_count"] = ensemble.feature_count;
        model_json["class_count"] = ensemble.class_count;
        model_json["node_count"] = ensemble.node_count;
        model_json["tree_count"] = ensemble.tree_count;
        model_json["split_classes"] = ensemble.split_classes;
        model_json["instances"] = nlohmann::json::array();

        int instance_count = std::min(instances.size(), (size_t)options.instances_per_model);
        for (int j = 0; j < instance_count; j++) {
            auto result = explainer.compute_axp(instances[j]);
            std::cout << "Model " << i+1 << "/" << model_list.size()
                << ", instance " << j+1 << "/" << instance_count
                << ": " << (result.success ? result.time_ms : 1e9) << " ms" << std::endl;
       
            if (result.success) {
                total_solved++;
            }

            nlohmann::json instance_json;
            instance_json["index"] = j;
            instance_json["solved"] = result.success;
            instance_json["time_ms"] = result.time_ms;
            instance_json["predicted_class"] = ensemble.class_names[result.correct_class];
            if (result.success) {
                instance_json["explanation"] = result.explanation_string;
                instance_json["explanation_features"] =
                    std::vector<int>(result.explanation.begin(), result.explanation.end());
                instance_json["explanation_size"] = result.explanation.size();
                if (!result.region.empty()) {
                    instance_json["coverage"] = result.coverage;
                    if (options.explanation == Explanation::MOST_GENERAL) {
                        instance_json["hs_iterations"] = result.hs_iterations;
                    }
                    auto region_json = nlohmann::json::array();
                    for (int f : result.explanation) {
                        int splits = (int)ensemble.fthresholds[f].size();
                        int upper = std::min<int>(result.region[f].upper, splits);
                        region_json.push_back({
                            {"feature", f},
                            {"lower", result.region[f].lower},
                            {"upper", upper},
                        });
                    }
                    instance_json["region"] = region_json;
                }
            }
            model_json["instances"].push_back(instance_json);
        }

        model_json["solved"] = total_solved;
        model_json["total"] = instance_count;
        results["models"].push_back(model_json);

        std::ofstream(results_path) << results.dump(1) << std::endl;
    }
}

int main(int argc, char* argv[]) {
    Options options(argc, argv);

#ifdef BUILD_TS_EXPLAINER
    if (options.use_ts_explainer) {
        TSExplainer::init_static();
    }
#endif

    if (options.is_experiment) {
        run_experiment(options);
    } else {
        auto ensemble = TreeEnsemble(options, options.model, options.meta);
        auto explainer = Explainer(options, ensemble);
        auto result = explainer.compute_axp(options.instance);
        if (result.success) {
            std::cout << "Explanation: " << result.explanation_string << std::endl;
            if (!result.region.empty()) {
                std::cout << "Coverage: " << result.coverage << std::endl;
            }
            std::cout << "Time taken: " << result.time_ms << " ms" << std::endl;
        } else {
            std::cout << "TIME LIMIT EXCEEDED" << std::endl;
        }
    }

    #ifdef BUILD_TS_EXPLAINER
        if (options.use_ts_explainer) {
            TSExplainer::cleanup_static();
        }
    #endif
}
