#include <iostream>
#include <string>
#include <vector>
#include <set>
#include <sstream>
#include <filesystem>
#include <fstream>

#include "options.h"
#include "ensemble.h"
#include "task.h"
#include "deadline.h"
#include "ihs.h"
#include "bnb.h"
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

void run_experiment(const Options& options) {
    auto model_list = read_model_list(options.model_list);

    std::filesystem::path result_dir(options.result_dir);
    std::filesystem::create_directory(result_dir);
    auto summary_file = std::ofstream(result_dir / (options.result_prefix + "summary.csv"));
    auto expl_file = std::ofstream(result_dir / (options.result_prefix + "explanations.txt"));
    auto times_file = std::ofstream(result_dir / (options.result_prefix + "times.txt"));

    summary_file << std::fixed << std::setprecision(2);
    times_file << std::fixed << std::setprecision(2);

    summary_file << "model,#features,#classes,#nodes,#solved,min(ms),avg(ms),max(ms)" << std::endl;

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
        float total_time = 0;
        float min_time = 1e9;
        float max_time = 0;

        int instance_count = std::min(instances.size(), (size_t)options.instances_per_model);
        for (int j = 0; j < instance_count; j++) {
            auto result = explainer.compute_axp(instances[j]);
            std::cout << "Model " << i+1 << "/" << model_list.size()
                << ", instance " << j+1 << "/" << instance_count
                << ": " << (result.success ? result.time_ms : 1e9) << " ms" << std::endl;
       
            if (result.success) {
                total_solved++;
                total_time += result.time_ms;
                min_time = std::min(min_time, result.time_ms);
                max_time = std::max(max_time, result.time_ms);
            }

            expl_file << result.explanation_string << std::endl;
            times_file << (result.success ? result.time_ms : 1e9) << ",";
        }

        summary_file << model_list[i] << "," 
            << ensemble.feature_count << ","
            << ensemble.class_count << ","
            << ensemble.node_count << ","
            << total_solved << "/" << instance_count << ",";
        if (total_solved) {
            summary_file << min_time << "," << (total_time / total_solved) << "," << max_time << std::endl;
        } else {
            summary_file << "N/A,N/A,N/A" << std::endl;
        }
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
