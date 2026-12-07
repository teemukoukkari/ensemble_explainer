#include "options.h"

#include <stdexcept>
#include <sstream>
#include <iostream>

int parse_int(const std::string& s) {
    return std::stoi(s);
}

Method parse_method(const std::string& s) {
    if (s == "bnb") return Method::BNB;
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
    explanation = Explanation::AXP;
    time_limit = 0;
    use_ts_explainer = false;
    combine_paths = true;
    ignore_unreachable = true;
    mip_use_optimization = false;
    bnb_preprocessing = true;
    bnb_bounds = BnbBounds::DYNAMIC;
    bnb_reachability = true;
    bnb_bound_caching = true;
    bnb_margin_sweep = true;
    mip_split_classes = SplitClasses::AUTO;
    mip_incremental = false;
    witness_inflation = true;
    instances_per_model = 10;

    bool method_found = false;
    bool bnb_static_bounds = false;
    bool bnb_no_bounds = false;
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
        } else if (arg == "--inflate") {
            if (explanation == Explanation::MOST_GENERAL)
                throw std::invalid_argument("ERROR: --inflate and --most-general are mutually exclusive");
            explanation = Explanation::INFLATED;
        } else if (arg == "--most-general") {
            if (explanation == Explanation::INFLATED)
                throw std::invalid_argument("ERROR: --inflate and --most-general are mutually exclusive");
            explanation = Explanation::MOST_GENERAL;
        } else if (arg == "--mip-use-optimization") {
            mip_use_optimization = true;
        } else if (arg == "--mip-split-classes") {
            mip_split_classes = SplitClasses::ON;
        } else if (arg == "--mip-no-split-classes") {
            mip_split_classes = SplitClasses::OFF;
        } else if (arg == "--mip-incremental") {
            mip_incremental = true;
        } else if (arg == "--disable-witness-inflation") {
            witness_inflation = false;
        } else if (arg == "--disable-combine-paths") {
            combine_paths = false;
        } else if (arg == "--disable-ignore-unreachable") {
            ignore_unreachable = false;
        } else if (arg == "--bnb-disable-preprocessing") {
            bnb_preprocessing = false;
        } else if (arg == "--bnb-static-bounds") {
            bnb_static_bounds = true;
        } else if (arg == "--bnb-disable-bounds") {
            bnb_no_bounds = true;
        } else if (arg == "--bnb-disable-reachability") {
            bnb_reachability = false;
        } else if (arg == "--bnb-disable-bound-caching") {
            bnb_bound_caching = false;
        } else if (arg == "--bnb-disable-margin-sweep") {
            bnb_margin_sweep = false;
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

    if (explanation != Explanation::AXP && mip_use_optimization) {
        throw std::invalid_argument(
            "ERROR: --inflate/--most-general can't be used with --mip-use-optimization");
    }

    if (bnb_static_bounds && bnb_no_bounds) {
        throw std::invalid_argument(
            "ERROR: --bnb-static-bounds and --bnb-disable-bounds are mutually exclusive");
    }
    if (bnb_static_bounds) bnb_bounds = BnbBounds::STATIC;
    if (bnb_no_bounds) bnb_bounds = BnbBounds::NONE;

    if (method == Method::BNB) {
        if (mip_use_optimization) {
            mip_use_optimization = false;
            std::cout << "WARNING: --mip-use-optimization is set, but not used in B&B." << std::endl;
        }
        if (mip_split_classes != SplitClasses::AUTO) {
            mip_split_classes = SplitClasses::AUTO;
            std::cout << "WARNING: --mip-split-classes/--mip-no-split-classes is set, but not used in B&B." << std::endl;
        }
        if (mip_incremental) {
            mip_incremental = false;
            std::cout << "WARNING: --mip-incremental is set, but not used in B&B." << std::endl;
        }
    } else {
        if (!bnb_preprocessing || bnb_bounds != BnbBounds::DYNAMIC || !bnb_reachability
            || !bnb_bound_caching || !bnb_margin_sweep) {
            bnb_preprocessing = true;
            bnb_bounds = BnbBounds::DYNAMIC;
            bnb_reachability = true;
            bnb_bound_caching = true;
            bnb_margin_sweep = true;
            std::cout << "WARNING: --bnb-* flags are set, but not used outside B&B." << std::endl;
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
