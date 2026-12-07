#include "task.h"

#include "ensemble.h"

bool Task::is_class_relevant(const Leaf& leaf) const {
    if (ensemble.split_classes || options.method == Method::BNB) {
        if (ensemble.type == XGBOOST
            && ensemble.class_count != 2
            && leaf.tree % ensemble.class_count != correct
            && leaf.tree % ensemble.class_count != alternative) {

            return false;
        }
    }

    return true;
}

bool Task::is_relevant(const Leaf& leaf) const {
    if (!is_class_relevant(leaf)) {
        return false;
    }

    if (options.ignore_unreachable && path_conflicts(ensemble, assignments, leaf.path_index)) {
        return false;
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

