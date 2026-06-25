#include "ts_explainer.h"

#include <iostream>
#include <stdexcept>

PyObject* TSExplainer::importName;
PyObject* TSExplainer::import; 
PyObject* TSExplainer::DecisionNodeClass;
PyObject* TSExplainer::DecisionTreeClass;
PyObject* TSExplainer::TypeTreeClass;
PyObject* TSExplainer::BoostedTreesClass;
PyObject* TSExplainer::ExplainerBTClass;
PyObject* TSExplainer::ReasonExpressivityClass;
PyObject* TSExplainer::TypeTree_WEIGHT;
PyObject* TSExplainer::Reason_Features;

TSExplainer::TSExplainer(const nlohmann::json& data, int class_count, int feature_count)
: class_count(class_count), feature_count(feature_count) {
    PyObject* BTs = build_ensemble(data, feature_count, class_count);
    PyObject* args = PyTuple_Pack(1, BTs);
    Py_XDECREF(BTs);

    explainer_obj = PyObject_Call(ExplainerBTClass, args, NULL);
    Py_XDECREF(args);

    if (PyErr_Occurred()) {
        PyErr_Print();
        throw std::runtime_error("Python error occurred during TSExplainer initialization");
    }
}

TSExplainer::~TSExplainer() {
    Py_XDECREF(explainer_obj);
}

std::vector<int> TSExplainer::explain(const std::vector<double>& instance, int n_iterations, int time_limit) {
    set_instance(instance);

    PyObject* abductive = compute_abductive_reason(n_iterations, time_limit);
    PyObject* reduced = reduce_instance(abductive);
    Py_XDECREF(abductive);

    std::vector<int> reason {};
    Py_ssize_t size = PyList_Size(reduced);
    for (Py_ssize_t i = 0; i < size; ++i) {
        PyObject* item = PyList_GetItem(reduced, i); // borrows ref
        reason.push_back(PyLong_AsLong(item));
    }
    Py_XDECREF(reduced);

    if (PyErr_Occurred()) {
        PyErr_Print();
        throw std::runtime_error("Python error occurred during TSExplainer explaining");
    }

    return reason;
}

PyObject* TSExplainer::build_node_dfs(const nlohmann::json& node) {
    if (node.contains("values")) {
        return PyFloat_FromDouble(node["values"][0].get<double>());
    } else {
        PyObject* feature = PyLong_FromLong(node["feature"].get<int>());
        PyObject* threshold = PyFloat_FromDouble(node["threshold"].get<double>());
        PyObject* args = PyTuple_Pack(2, feature, threshold);
        Py_XDECREF(feature);
        Py_XDECREF(threshold);

        PyObject* left_child = build_node_dfs(node["children"][0]);
        PyObject* right_child = build_node_dfs(node["children"][1]);
        PyObject* kwargs = PyDict_New();
        PyDict_SetItemString(kwargs, "left", left_child);
        PyDict_SetItemString(kwargs, "right", right_child);
        Py_XDECREF(left_child);
        Py_XDECREF(right_child);

        PyObject* node_obj = PyObject_Call(DecisionNodeClass, args, kwargs);
        Py_XDECREF(args);
        Py_XDECREF(kwargs);

        return node_obj;
    }
}

PyObject* TSExplainer::build_tree(const nlohmann::json& tree, int feature_count, int class_index) {
    PyObject* root_node = build_node_dfs(tree);
    if (PyFloat_Check(root_node)) { // Fix broken root
        PyObject* feature = PyLong_FromLong(0);
        PyObject* threshold = PyFloat_FromDouble(0);
        PyObject* args = PyTuple_Pack(2, feature, threshold);
        Py_XDECREF(feature);
        Py_XDECREF(threshold);

        PyObject* kwargs = PyDict_New();
        PyDict_SetItemString(kwargs, "left", root_node);
        PyDict_SetItemString(kwargs, "right", root_node);
        Py_XDECREF(root_node);

        root_node = PyObject_Call(DecisionNodeClass, args, kwargs);
        Py_XDECREF(args);
        Py_XDECREF(kwargs);
    }

    PyObject* feature_count_obj = PyLong_FromLong(feature_count);
    PyObject* args = PyTuple_Pack(3, TypeTree_WEIGHT, feature_count_obj, root_node);
    Py_XDECREF(root_node);
    Py_XDECREF(feature_count_obj);

    PyObject* class_index_obj = PyLong_FromLong(class_index);
    PyObject* kwargs = PyDict_New();
    PyDict_SetItemString(kwargs, "target_class", class_index_obj);
    Py_XDECREF(class_index_obj);

    PyObject* tree_obj = PyObject_Call(DecisionTreeClass, args, kwargs);
    Py_XDECREF(args);
    Py_XDECREF(kwargs);

    return tree_obj;
}

PyObject* TSExplainer::build_ensemble(const nlohmann::json& data, int feature_count, int class_count) {
    int tree_index = 0;
    PyObject* tree_list = PyList_New(0);
    for (const auto& tree : data) {
        PyObject* tree_obj = build_tree(tree, feature_count, tree_index++ % class_count);
        if (PyErr_Occurred()) {
            PyErr_Print();
            throw std::runtime_error("Python error occurred during TSExplainer initialization");
        }
        PyList_Append(tree_list, tree_obj);
        Py_XDECREF(tree_obj);
    }
    PyObject* args = PyTuple_Pack(1, tree_list);
    Py_XDECREF(tree_list);

    PyObject* class_count_obj = PyLong_FromLong(class_count);
    PyObject* kwargs = PyDict_New();
    PyDict_SetItemString(kwargs, "n_classes", class_count_obj);
    Py_XDECREF(class_count_obj);

    PyObject* ensemble = PyObject_Call(BoostedTreesClass, args, kwargs);
    Py_XDECREF(args);
    Py_XDECREF(kwargs);

    return ensemble;
}

void TSExplainer::set_instance(const std::vector<double>& instance) {
    PyObject* instance_obj = PyTuple_New(feature_count);
    for (int i = 0; i < instance.size(); i++) {
        PyTuple_SetItem(instance_obj, i, PyFloat_FromDouble(instance[i])); // steals reference
    }
    PyObject* method_name = PyUnicode_FromString("set_instance");
    PyObject* result = PyObject_CallMethodObjArgs(explainer_obj, method_name, instance_obj, NULL);
    Py_XDECREF(instance_obj);
    Py_XDECREF(method_name);
    Py_XDECREF(result);
}

PyObject* TSExplainer::compute_abductive_reason(int n_iterations, int time_limit) {
    PyObject* n_iterations_obj = PyLong_FromLong(n_iterations);
    PyObject* time_limit_obj = PyLong_FromLong(time_limit);
    PyObject* kwargs = PyDict_New();
    PyDict_SetItemString(kwargs, "n_iterations", n_iterations_obj);
    PyDict_SetItemString(kwargs, "time_limit", time_limit_obj);
    PyDict_SetItemString(kwargs, "reason_expressivity", Reason_Features);
    Py_XDECREF(n_iterations_obj);
    Py_XDECREF(time_limit_obj);

    PyObject* method = PyObject_GetAttrString(explainer_obj, "compute_abductive_reason");
    PyObject* args = PyTuple_New(0);
    PyObject* abductive = PyObject_Call(method, args, kwargs);
    Py_XDECREF(method);
    Py_XDECREF(args);
    Py_XDECREF(kwargs);
    
    return abductive;
}


PyObject* TSExplainer::reduce_instance(PyObject* abductive) {
    PyObject* method = PyObject_GetAttrString(explainer_obj, "reduce_instance");
    PyObject* args = PyTuple_Pack(1, abductive);
    PyObject* reduced = PyObject_Call(method, args, NULL);
    Py_XDECREF(method);
    Py_XDECREF(args);

    return reduced;
}

void TSExplainer::init_static() {
    Py_Initialize();

    PyObject* sys_path = PySys_GetObject("path");
    PyObject* path = PyUnicode_FromString("/home/temppa/Documents/ensemble_explainer/explainer");
    PyList_Append(sys_path, path);
    Py_XDECREF(path);

    importName = PyUnicode_FromString("PyLearningExplainer");
    import = PyImport_Import(importName);

    if (!import) {
        PyErr_Print();
        throw std::runtime_error("Failed to import Python module 'PyLearningExplainer'");
    }

    DecisionNodeClass = PyObject_GetAttrString(import, "DecisionNode");
    DecisionTreeClass = PyObject_GetAttrString(import, "DecisionTree");
    TypeTreeClass = PyObject_GetAttrString(import, "TypeTree");
    BoostedTreesClass = PyObject_GetAttrString(import, "BoostedTrees");
    ExplainerBTClass = PyObject_GetAttrString(import, "ExplainerBT");
    ReasonExpressivityClass = PyObject_GetAttrString(import, "ReasonExpressivity");

    if (!DecisionNodeClass || !DecisionTreeClass || !TypeTreeClass || !BoostedTreesClass || !ExplainerBTClass || !ReasonExpressivityClass) {
        PyErr_Print();
        throw std::runtime_error("Failed to retrieve required Python classes from 'PyLearningExplainer'");
    }

    TypeTree_WEIGHT = PyObject_GetAttrString(TypeTreeClass, "WEIGHT");
    Reason_Features = PyObject_GetAttrString(ReasonExpressivityClass, "Features");

    if (!TypeTree_WEIGHT || !Reason_Features) {
        PyErr_Print();
        throw std::runtime_error("Failed to retrieve required Python enums from 'PyLearningExplainer'");
    }
}

void TSExplainer::cleanup_static() {
    Py_XDECREF(DecisionNodeClass);
    Py_XDECREF(DecisionTreeClass);
    Py_XDECREF(TypeTreeClass);
    Py_XDECREF(BoostedTreesClass);
    Py_XDECREF(ExplainerBTClass);
    Py_XDECREF(ReasonExpressivityClass);
    Py_XDECREF(TypeTree_WEIGHT);
    Py_XDECREF(Reason_Features);
    Py_XDECREF(import);
    Py_XDECREF(importName);

    Py_Finalize();
}