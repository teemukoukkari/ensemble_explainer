#pragma once

#ifdef BUILD_TS_EXPLAINER
#include <vector>

#include "lib/json.hpp"
#include <Python.h>

class TSExplainer {
public:
    TSExplainer(const nlohmann::json& data, int class_count, int feature_count);
    ~TSExplainer();

    std::vector<int> explain(const std::vector<double>& instance, int n_iterations, int time_limit);

    static void init_static();
    static void cleanup_static();

private:
    const int class_count;
    const int feature_count;
    PyObject* explainer_obj;

    PyObject* build_node_dfs(const nlohmann::json& node);
    PyObject* build_tree(const nlohmann::json& node, int feature_count, int class_index);
    PyObject* build_ensemble(const nlohmann::json& data, int feature_count, int class_count);

    void set_instance(const std::vector<double>& instance);
    PyObject* compute_abductive_reason(int n_iterations, int time_limit);
    PyObject* reduce_instance(PyObject* abductive);

    static PyObject* importName;
    static PyObject* import; 
    static PyObject* DecisionNodeClass;
    static PyObject* DecisionTreeClass;
    static PyObject* TypeTreeClass;
    static PyObject* BoostedTreesClass;
    static PyObject* ExplainerBTClass;
    static PyObject* ReasonExpressivityClass;
    static PyObject* TypeTree_WEIGHT;
    static PyObject* Reason_Features;
};
#endif