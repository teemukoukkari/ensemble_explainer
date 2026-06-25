#include "task.h"

#include "ensemble.h"

bool Task::is_relevant(const Leaf& leaf) const {
    if (options.split_classes || options.method == Method::BNB) {
        if (ensemble.type == XGBOOST
            && ensemble.class_count != 2
            && leaf.tree % ensemble.class_count != correct
            && leaf.tree % ensemble.class_count != alternative) {

            return false;
        }
    }
    
    if (options.ignore_unreachable) {
        for (const Node &node :ensemble.paths[leaf.path_index]) {
            if (node.lessthan && assignments[node.feature].lower > node.threshold) {
                return false;
            }
            if (!node.lessthan && assignments[node.feature].upper <= node.threshold) {
                return false;
            }
        }
    }
    
    return true;
}

double Task::get_val(const Leaf& leaf) const {
    if (ensemble.type == XGBOOST) {
        if (ensemble.class_count == 2) {
            int sign = (correct == 0) ? 1 : -1;
            return sign * leaf.values[0];
        } else if (leaf.tree % ensemble.class_count == correct) {
            return -leaf.values[0];
        } else if (leaf.tree % ensemble.class_count == alternative) {
            return leaf.values[0];
        } else {
            return 0;
        }
    }
    if (ensemble.type == RANDOM_FOREST) {
        return leaf.values[alternative] - leaf.values[correct];
    }
    assert(false);
}

