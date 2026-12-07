import csv
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import json
import pickle
from xgboost import XGBClassifier
import random
import pathlib
import os

class Dataset:
    def __init__(self, csv_file):
        data = None
        with open(csv_file, "r") as f:
            reader = csv.reader(f)
            data = list(reader)
        
        header = data[0]
        rows = data[1:]

        self.X = [row[:-1] for row in rows]
        self.y = [row[-1] for row in rows]

        self.X = np.array(self.X, dtype=float)
        self.y = np.array(self.y)

        le = LabelEncoder()
        self.y = le.fit_transform(self.y)

        self.X_train, self.X_test, self.y_train, self.y_test \
            = train_test_split(self.X, self.y, test_size=0.2)

        self.feature_names = header[:-1]
        self.class_names = list(le.classes_)
        self.target_name = list(range(len(self.class_names)))

  
    def create_sample_instances(self, file_prefix, sample_size=100):
        sample_size = min(100, self.X.shape[0])
        random_indices = np.random.choice(self.X.shape[0], size=sample_size, replace=False)
        X_sampled = self.X[random_indices]
        np.savetxt(file_prefix + ".inst.csv", X_sampled, delimiter=",", fmt="%.6f")
    
    def create_meta_file(self, file_prefix, ensemble_type):
        with open(file_prefix + ".meta.json", "w") as f:
            f.write(json.dumps({
                'type': ensemble_type,
                'feature_count': len(self.feature_names),
                'feature_names': self.feature_names,
                'class_count': len(self.class_names),
                'class_names': self.class_names,
                'feature_min': [float(v) for v in self.X.min(axis=0)],
                'feature_max': [float(v) for v in self.X.max(axis=0)],
            }))

def create_xg(dataset, trees_per_class, max_depth, sample_count, file_prefix):
    params = {}
    params['n_estimators'] = trees_per_class
    params['max_depth'] = max_depth
    if len(dataset.class_names) == 2:
        params['objective'] = 'binary:logistic'
        params['eval_metric'] = 'error'
        tree_count = trees_per_class
    else:
        params['objective'] = 'multi:softprob'
        params['eval_metric'] = 'merror'
        tree_count = trees_per_class * len(dataset.class_names)
    
    model = XGBClassifier(**params)
    model = XGBClassifier(**params)
    model.fit(dataset.X_train, dataset.y_train)

    print("Trained XGBoost model " + file_prefix)
    print("Train accuracy: ", accuracy_score(model.predict(dataset.X_train), dataset.y_train))
    print("Test accuracy: ", accuracy_score(model.predict(dataset.X_test), dataset.y_test))
    print("=================================")

    def tree_to_dict_dfs(tree_df, node_id):
        node = tree_df[tree_df['ID'] == node_id]
        feature = node["Feature"].values[0]
        split = node["Split"].values[0]
        yes = node["Yes"].values[0]
        no = node["No"].values[0]

        is_split_node = node['Feature'].values[0] != 'Leaf'
        if is_split_node:
            feature = node["Feature"].values[0]
            split = node["Split"].values[0]
            return {
                'feature': int(feature[1:]) if isinstance(feature, str) and feature.startswith('f') else int(feature),
                'threshold': float(split),
                'children': [
                    tree_to_dict_dfs(tree_df, yes),
                    tree_to_dict_dfs(tree_df, no)
                ]
            }
        else:
            gain = node["Gain"].values[0]
            return {
                'values': [float(gain)]
            }
    
    with open(file_prefix + ".mod.json", "w") as f:
        trees_df = model.get_booster().trees_to_dataframe()
        trees = []
        for x in range(tree_count):
            tree_df = trees_df[trees_df['Tree'] == x]
            trees.append(tree_to_dict_dfs(tree_df, str(x) + "-0"))
        f.write(json.dumps(trees))
    
    dataset.create_meta_file(file_prefix, "xg")
    dataset.create_sample_instances(file_prefix, sample_count)
    
    with open(file_prefix + ".mod.pkl", "wb") as f:
        pickle.dump(model, f)

    with open(file_prefix + ".mod.pkl.splitdata.pkl", "wb") as f:
        samples = {}
        samples["X"] = dataset.X
        samples["Y"] = dataset.y
        samples["X_train"] = dataset.X_train
        samples["Y_train"] = dataset.y_train
        samples["X_test"] = dataset.X_test
        samples["Y_test"] = dataset.y_test
        samples["feature_names"] = dataset.feature_names
        samples["target_name"] = dataset.target_name
        samples["num_class"] = len(dataset.class_names)
        samples["categorical_features"] = []
        samples["categorical_names"] = []
        samples["encoder"] = []
        samples["use_categorical"] = False
        pickle.dump(samples, f)
    
def create_rf(dataset, tree_count, max_depth, sample_count, file_prefix):
    model = RandomForestClassifier(n_estimators=tree_count, max_depth=max_depth)
    model.fit(dataset.X_train, dataset.y_train)

    print("Trained RF model " + file_prefix)
    print("Train accuracy: ", accuracy_score(model.predict(dataset.X_train), dataset.y_train))
    print("Test accuracy: ", accuracy_score(model.predict(dataset.X_test), dataset.y_test))
    print("=================================")

    def tree_to_dict_dfs(tree, node_id):
        is_split_node = tree.children_left[node_id] != tree.children_right[node_id]
        if is_split_node:
            return {
                'feature': int(tree.feature[node_id]),
                'threshold': float(tree.threshold[node_id]),
                'children': [
                    tree_to_dict_dfs(tree, tree.children_left[node_id]),
                    tree_to_dict_dfs(tree, tree.children_right[node_id])
                ]
            }
        else:
            values = tree.value[node_id].ravel()
            normalizer = values.sum() or 1.0
            probs = values / normalizer
            return {
                'values': probs.tolist()
            }
    
    with open(file_prefix + ".mod.json", "w") as f:
        trees = [tree_to_dict_dfs(estimator.tree_, 0) for estimator in model.estimators_]
        f.write(json.dumps(trees))
    
    with open(file_prefix + ".mod.pkl", "wb") as f:
        pickle.dump(model, f)
    
    dataset.create_sample_instances(file_prefix, sample_count)
    dataset.create_meta_file(file_prefix, "rf")


def train_medium():
    random.seed(1234)
    np.random.seed(1234)

    def train_medium_rf(dataset_name, tree_count, max_depth):
        dataset = Dataset(f"datasets/{dataset_name}/{dataset_name}.csv")
        model_name = f"{dataset_name}_rf_n{tree_count}_d{max_depth}"
        pathlib.Path(f"./models/medium/{model_name}").mkdir(parents=True, exist_ok=True)
        create_rf(dataset, tree_count, max_depth, 100, f"./models/medium/{model_name}/{model_name}")

    def train_medium_xg(dataset_name, tree_count, max_depth):
        dataset = Dataset(f"datasets/{dataset_name}/{dataset_name}.csv")
        model_name = f"{dataset_name}_xg_n{tree_count}_d{max_depth}"
        pathlib.Path(f"./models/medium/{model_name}").mkdir(parents=True, exist_ok=True)
        create_xg(dataset, tree_count, max_depth, 100, f"./models/medium/{model_name}/{model_name}")

    train_medium_rf("ann-thyroid", 50, 4)
    train_medium_rf("appendicitis", 50, 6)
    train_medium_rf("banknote", 50, 4)
    train_medium_rf("biodegradation", 50, 5)
    train_medium_rf("divorce", 50, 3) #
    train_medium_rf("ecoli", 50, 6)
    train_medium_rf("glass2", 50, 5)
    train_medium_rf("heart-c", 50, 5)
    train_medium_rf("ionosphere", 50, 5)
    train_medium_rf("iris", 50, 3)
    train_medium_rf("karhunen", 50, 5)
    train_medium_rf("magic", 50, 6)
    train_medium_rf("mofn-3-7-10", 50, 6)
    train_medium_rf("new-thyroid", 50, 4)
    train_medium_rf("pendigits", 50, 6)
    train_medium_rf("phoneme", 50, 6)
    train_medium_rf("promoters", 50, 3) #
    train_medium_rf("ring", 50, 5)
    train_medium_rf("segmentation", 50, 4)
    train_medium_rf("shuttle", 50, 3)
    train_medium_rf("sonar", 50, 4)
    train_medium_rf("spambase", 50, 5)
    train_medium_rf("spectf", 50, 4)
    train_medium_rf("texture", 50, 5)
    train_medium_rf("threeOf9", 50, 3)
    train_medium_rf("twonorm", 50, 5)
    train_medium_rf("vowel", 50, 6)
    train_medium_rf("waveform-21", 50, 5)
    train_medium_rf("waveform-40", 50, 5)
    train_medium_rf("wdbc", 50, 4)
    train_medium_rf("wine-recog", 50, 3)
    train_medium_rf("wpbc", 50, 4)
    train_medium_rf("xd6", 50, 6)
    train_medium_rf("zoo", 50, 4)

    train_medium_xg("ann-thyroid", 50, 3)
    train_medium_xg("appendicitis", 50, 4)
    train_medium_xg("banknote", 50, 3)
    train_medium_xg("biodegradation", 50, 4)
    train_medium_xg("divorce", 50, 3) #
    train_medium_xg("ecoli", 50, 3)
    train_medium_xg("glass2", 50, 4)
    train_medium_xg("heart-c", 50, 4)
    train_medium_xg("ionosphere", 50, 4)
    train_medium_xg("iris", 50, 3)
    train_medium_xg("karhunen", 50, 4)
    train_medium_xg("magic", 50, 4)
    train_medium_xg("mofn-3-7-10", 50, 3)
    train_medium_xg("new-thyroid", 50, 3)
    train_medium_xg("pendigits", 50, 4)
    train_medium_xg("phoneme", 50, 4)
    train_medium_xg("promoters", 50, 3) #
    train_medium_xg("ring", 50, 4)
    train_medium_xg("segmentation", 50, 3)
    train_medium_xg("shuttle", 50, 3)
    train_medium_xg("sonar", 50, 3)
    train_medium_xg("spambase", 50, 4)
    train_medium_xg("spectf", 50, 3)
    train_medium_xg("texture", 50, 4)
    train_medium_xg("threeOf9", 50, 3)
    train_medium_xg("twonorm", 50, 4)
    train_medium_xg("vowel", 50, 4)
    train_medium_xg("waveform-21", 50, 4)
    train_medium_xg("waveform-40", 50, 4)
    train_medium_xg("wdbc", 50, 3)
    train_medium_xg("wine-recog", 50, 3)
    train_medium_xg("wpbc", 50, 3)
    train_medium_xg("xd6", 50, 3)
    train_medium_xg("zoo", 50, 3)

def train_large():
    random.seed(1234)
    np.random.seed(1234)

    def train_large_rf(dataset_name, tree_count, max_depth):
        dataset = Dataset(f"datasets/{dataset_name}/{dataset_name}.csv")
        model_name = f"{dataset_name}_rf_n{tree_count}_d{max_depth}"
        pathlib.Path(f"./models/large/{model_name}").mkdir(parents=True, exist_ok=True)
        create_rf(dataset, tree_count, max_depth, 10, f"./models/large/{model_name}/{model_name}")

    def train_large_xg(dataset_name, tree_count, max_depth):
        dataset = Dataset(f"datasets/{dataset_name}/{dataset_name}.csv")
        model_name = f"{dataset_name}_xg_n{tree_count}_d{max_depth}"
        pathlib.Path(f"./models/large/{model_name}").mkdir(parents=True, exist_ok=True)
        create_xg(dataset, tree_count, max_depth, 10, f"./models/large/{model_name}/{model_name}")

    def train_large_helper(n, d):
        train_large_rf("magic", n, d)
        train_large_rf("phoneme", n, d)
        train_large_rf("ring", n, d)
        train_large_rf("pendigits", n, d)

    train_large_rf("letter", 500, 5)
    train_large_rf("magic", 500, 5)
    train_large_rf("pendigits", 500, 5)
    train_large_rf("phoneme", 500, 5)
    train_large_rf("ring", 500, 5)
    train_large_rf("twonorm", 500, 5)
    train_large_rf("waveform-21", 500, 5)
    train_large_rf("waveform-40", 500, 5)

    train_large_rf("letter", 50, 12)
    train_large_rf("magic", 50, 12)
    train_large_rf("pendigits", 50, 12)
    train_large_rf("phoneme", 50, 12)
    train_large_rf("ring", 50, 12)
    train_large_rf("twonorm", 50, 12)
    train_large_rf("waveform-21", 50, 12)
    train_large_rf("waveform-40", 50, 12)

    train_large_xg("letter", 500, 5)
    train_large_xg("magic", 500, 5)
    train_large_xg("pendigits", 500, 5)
    train_large_xg("phoneme", 500, 5)
    train_large_xg("ring", 500, 5)
    train_large_xg("twonorm", 500, 5)
    train_large_xg("waveform-21", 500, 5)
    train_large_xg("waveform-40", 500, 5)

    train_large_xg("letter", 50, 12)
    train_large_xg("magic", 50, 12)
    train_large_xg("pendigits", 50, 12)
    train_large_xg("phoneme", 50, 12)
    train_large_xg("ring", 50, 12)
    train_large_xg("twonorm", 50, 12)
    train_large_xg("waveform-21", 50, 12)
    train_large_xg("waveform-40", 50, 12)


def add_feature_bounds(model_root="./models"):
    """Patch feature_min/feature_max into every existing meta.json in place.

    The bounds only depend on the dataset, so existing models do not need to
    be retrained when the meta format gains them. Idempotent.
    """
    bounds_cache = {}
    patched = 0
    for meta_path in sorted(pathlib.Path(model_root).rglob("*.meta.json")):
        meta = json.loads(meta_path.read_text())
        if "feature_min" in meta:
            continue
        model_name = meta_path.name[:-len(".meta.json")]
        dataset_name = model_name.split("_rf_")[0].split("_xg_")[0]
        if dataset_name not in bounds_cache:
            dataset = Dataset(f"datasets/{dataset_name}/{dataset_name}.csv")
            bounds_cache[dataset_name] = (
                [float(v) for v in dataset.X.min(axis=0)],
                [float(v) for v in dataset.X.max(axis=0)])
        meta["feature_min"], meta["feature_max"] = bounds_cache[dataset_name]
        meta_path.write_text(json.dumps(meta))
        patched += 1
    print(f"patched {patched} meta.json files under {model_root}")


if __name__ == "__main__":
    train_medium()
    train_large()