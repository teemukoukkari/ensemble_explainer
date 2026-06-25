#include "options.h"

#include <stdexcept>
#include <sstream>
#include <iostream>

int parse_int(const std::string& s) {
    return std::stoi(s);
}

Method parse_method(const std::string& s) {
    if (s == "bnb") return Method::BNB;
    if (s == "ihs_sat") return Method::IHS_SAT;
    if (s == "ihs_bnb") return Method::IHS_BNB;
    if (s == "ihs_hybrid") return Method::IHS_HYBRID;
    if (s == "pure_mip") return Method::MIP;
    throw std::invalid_argument("Unknown method: " + s);
}

std::vector<double> parse_instance(const std::string& s) {
    std::stringstream ss(s);
    std::string item;
    std::vector<double> instance;
    try {
        while (std::getline(ss, item, ',')) {
            instance.push_back(std::stod(item));
        }
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument("Error parsing instance: invalid number format in '" + s + "'");
    } catch (const std::out_of_range& e) {
        throw std::out_of_range("Error parsing instance: number out of range in '" + s + "'");
    }
    return instance;
}

Options::Options(int argc, char* argv[]) {
    is_experiment = false;
    time_limit = 0;
    use_ts_explainer = false;
    combine_paths = true;
    ignore_unreachable = true;
    use_optimization = false;
    split_classes = false;
    instances_per_model = 10;

    bool method_found = false;
    bool instance_found = false;
    bool meta_found = false;
    bool model_found = false;
    bool model_list_found = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--method" && i + 1 < argc) {
            method = parse_method(argv[++i]);
            method_found = true;
        } else if (arg == "--time-limit" && i + 1 < argc) {
            time_limit = parse_int(argv[++i]);
        } else if (arg == "--use-ts-explainer") {
            use_ts_explainer = true;  
        } else if (arg == "--instance" && i + 1 < argc) {
            instance = parse_instance(argv[++i]);
            instance_found = true;
        } else if (arg == "--meta" && i + 1 < argc) {
            meta = argv[++i];
            meta_found = true;
        } else if (arg == "--model" && i + 1 < argc) {
            model = argv[++i];
            model_found = true;
        } else if (arg == "--use-optimization") {
            use_optimization = true;
        } else if (arg == "--split-classes") {
            split_classes = true;
        } else if (arg == "--disable-combine-paths") {
            combine_paths = false;
        } else if (arg == "--disable-ignore-unreachable") {
            ignore_unreachable = false;
        } else if (arg == "--model-list") {
            model_list = argv[++i];
            is_experiment = true;
        } else if (arg == "--model-dir") {
            model_dir = argv[++i];
        } else if (arg == "--result-dir") {
            result_dir = argv[++i];
        } else if (arg == "--result-prefix") {
            result_prefix = argv[++i];
        } else if (arg == "--instances-per-model") {
            instances_per_model = parse_int(argv[++i]);
        } else {
            throw std::invalid_argument("ERROR: Unrecognized argument: " + arg);
        }
    }

    if (!method_found) throw std::invalid_argument("ERROR: Required parameter method not set");
    if (!is_experiment)  {
        if (!instance_found) throw std::invalid_argument("ERROR: Required parameter instance not set");
        if (!meta_found) throw std::invalid_argument("ERROR: Required parameter meta not set");
        if (!model_found) throw std::invalid_argument("ERROR: Required parameter model not set");
    } else {
        if (instance_found || meta_found || model_found) {
            std::cout << "WARNING: Parameters --instance, --meta and --model are ignored when using --model-list" << std::endl;
        }
    }

    if (use_optimization && !split_classes) {
        throw std::invalid_argument("ERROR: --use-optimization can't be used without --split-classes");
    }

    if (method == Method::IHS_SAT || method == Method::IHS_BNB || method == Method::IHS_HYBRID) {
        if (!use_optimization) {
            std::cout << "WARNING: --use-optimization is not set, but it usually improves IHS performance." << std::endl;
        }
        if (!split_classes) {
            std::cout << "WARNING: --split-classes is not set, but it usually boosts IHS performance tremendously." << std::endl;
        }
    } else if (method == Method::BNB) {
        if (use_optimization) {
            use_optimization = false;
            std::cout << "WARNING: --use-optimization is set, but not used in B&B." << std::endl;
        }
        if (split_classes) {
            split_classes = false;
            std::cout << "WARNING: --split-classes is set, but not used in B&B." << std::endl;
        }
    }

    #ifndef BUILD_TS_EXPLAINER
    if (use_ts_explainer) {
        throw std::runtime_error("ERROR: --use-ts-explainer is set, but project wasn't built with BUILD_TS_EXPLAINER.");
    }
    #endif

    if (!result_prefix.empty() && result_prefix.back() != '_') {
        result_prefix += "_";
    }
}
