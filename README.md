# Scalable Computation of Abductive Explanations for Tree Ensembles

Code, benchmark models, datasets and raw results for the paper.

## Table of Contents
1. [Folder Structure](#folder-structure)
2. [Prerequisites](#prerequisites)
3. [Compiling](#compiling)
4. [Usage](#usage)
5. [Reproducing results](#reproducing-results)
6. [Training the models](#training-the-models)
7. [Running the baseline tools](#running-the-baseline-tools)
8. [Changes to the baseline tools](#changes-to-the-baseline-tools)


## Folder Structure

├── **supplement.pdf** — The integer programming encoding, the proof of Proposition 2, additional examples, and per-dataset benchmark details and running times.  
├── **explainer/** — Contains the source code for our tool  
├── **previous_tools/** — Includes the source code of [**RFxpl**](https://github.com/izzayacine/RFxpl) and [**xreason**](https://github.com/alexeyignatiev/xreason). The sources have been modified slightly; see [Changes to the baseline tools](#changes-to-the-baseline-tools).  
├── **datasets/** — Contains the [UCI](https://archive.ics.uci.edu/datasets) and [PMLB](https://github.com/EpistasisLab/pmlb) datasets used for training the models.  
├── **models/** — Stores the trained models (both our format and python pickle format)
├── **results/** — Holds one `<run>_results.json` for each run reported in the paper and the supplement.  
├── **train_models.py** — The script that trained the models from the datasets.  
└── **requirements.txt** — Lists the Python dependencies required to run `train_models.py`.



### Prerequisites
Before compiling and running the project, ensure the following dependencies are installed:
- **[CMake](https://cmake.org/download/)** ≥ 3.5 and a C++17 compiler
- **[Gurobi Optimizer](https://www.gurobi.com/)** with a valid license (we used Gurobi 12.0.3) - Free academic licenses are available [here](https://www.gurobi.com/academia/academic-program-and-licenses/).
    - The gurobi_c.h and gurobi_c++.h files of your Gurobi installation should be placed in the `explainer/lib/` directory


###  Compiling
Run the following commands from the `explainer` directory: 
```
cmake -B build
cmake --build build
cp ./build/explainer explainer
``` 

### Usage
The input format is the same as in our pretrained models, and `train_models.py` can be straightforwardly modified to generate custom models. For example, from the `explainer` directory:

```
./explainer --method bnb --time-limit 100 \
    --meta  ../models/medium/iris_rf_n50_d3/iris_rf_n50_d3.meta.json \
    --model ../models/medium/iris_rf_n50_d3/iris_rf_n50_d3.mod.json \
    --instance "5.1,3.5,1.4,0.2"
```

The options available are
|Option|Description|
|-|-|
|`--method <method>`|Specifies the IS-W-EXPL instantiation to use: <br>`bnb`: Branch-and-bound approach described in the main paper<br>`pure_mip`: Pure optimizer approach described in the main paper|
|`--time-limit <seconds>`|Per-instance time limit in seconds|
|`--instance "<x1>,<x2>,...,<xn>"`|Instance to explain (e.g. `"1.4,5.2,6.4"`)|
|`--meta <path>`|Path to the model metadata file (`.meta.json`)|
|`--model <path>`|Path to the model file (`.mod.json`)|
|`--inflate`|Computes an inflated explanation|
|`--most-general`|Computes a most general explanation|
|`--bnb-disable-preprocessing`|Ablation "No preprocessing"|
|`--bnb-disable-bound-caching`|Ablation "No bound caching"|
|`--bnb-static-bounds`|Ablation "Static score bounds"|
|`--bnb-disable-bounds`|Ablation "No score bounds"|
|`--bnb-disable-reachability`|Ablation "No reachability test"|
|`--mip-use-optimization`|Enables optimization in Gurobi instead of a feasibility check. Cannot be combined with `--inflate` or `--most-general`|
|`--mip-split-classes`|Forces separate encodings for each class instead of a Big-M encoding. By default the choice is made per model: on for multiclass XGBoost, off everywhere else.|
|`--mip-no-split-classes`|Forces the Big-M encoding for every model|
|`--mip-incremental`|Keeps one MIP per (instance, alternative class) alive across oracle calls|
|`--disable-combine-paths`|Disables the combine-paths heuristic|
|`--disable-ignore-unreachable`|Disables the ignore-unreachable heuristic|
|`--model-list`|Alternative to `--meta`, `--model`, and `--instance`. Each entry (i.e. line) should be a directory that contains `.meta.json`, `.mod.json` and `.inst.csv` files, all named after the directory.
|`--model-dir <path>`|Directory in which to look for models when using  `--model-list`|
|`--result-dir <path>`|Directory in which to save result files when using `--model-list`|
|`--result-prefix <string>`|Prefix for result files when using `--model-list`|
|`--instances-per-model <int>`| Number of instances to explain per model when using `--model-list`|

#### Output files

A `--model-list` run writes a single file into `--result-dir`,
`<prefix>results.json`, recording every instance as its own object:

```json
{
  "method": "bnb", "time_limit": 100, "instances_per_model": 100,
  "options": {"mip_split_classes": "auto", "ignore_unreachable": true, ...},
  "models": [
    {"model": "iris_rf_n50_d3", "feature_count": 4, "class_count": 3,
     "node_count": 420, "tree_count": 50, "split_classes": false,
     "solved": 2, "total": 2,
     "instances": [
       {"index": 0, "solved": true, "time_ms": 0.1799,
        "predicted_class": "Setosa",
        "explanation": "IF petal.width = 0.200000 THEN class=Setosa",
        "explanation_features": [3], "explanation_size": 1}
     ]}
  ]
}
```


## Reproducing results
The commands used for our experiments are listed below. The explainer commands are run from the `explainer` directory; the baseline tools need the setup described in [Running the baseline tools](#running-the-baseline-tools). To match our setup, restrict Gurobi to one thread by placing a file `gurobi.env` containing the line `Threads 1` in the `explainer` directory.

<details>
<summary>Figure 2 (left)</summary>

```
./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_bnb_

./explainer \
    --method pure_mip --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_mip_
```
</details>

<details>
<summary>Figure 2 (right)</summary>

```
./explainer \
    --method bnb --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_bnb_

./explainer \
    --method pure_mip --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_mip_
```
</details>

<details>
<summary>Table 1 (ablations of B&B)</summary>

The "Full B&B" row is the B&B run of Figure 2.

```
./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_bnb_noprep_ \
    --bnb-disable-preprocessing

./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_bnb_nocache_ \
    --bnb-disable-bound-caching

./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_bnb_static_ \
    --bnb-static-bounds

./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_bnb_nobounds_ \
    --bnb-disable-bounds

./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_bnb_noreach_ \
    --bnb-disable-reachability

./explainer \
    --method bnb --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_bnb_noprep_ \
    --bnb-disable-preprocessing

./explainer \
    --method bnb --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_bnb_nocache_ \
    --bnb-disable-bound-caching

./explainer \
    --method bnb --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_bnb_static_ \
    --bnb-static-bounds

./explainer \
    --method bnb --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_bnb_nobounds_ \
    --bnb-disable-bounds

./explainer \
    --method bnb --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_bnb_noreach_ \
    --bnb-disable-reachability
```
</details>

<details>
<summary>Figure 3 (left)</summary>

B&B is the medium-set run of Figure 2 (left).

```
# from previous_tools/RFxpl
python experiment.py --model-list ../../models/medium_rf.txt --model-dir ../../models/medium \
    --instances-per-model 100 --time-limit 100 \
    --output ../../results/mediumrf_rfxpl_results.json

# from previous_tools/xreason/src
python experiment.py --model-list ../../../models/medium_xg.txt --model-dir ../../../models/medium \
    --instances-per-model 100 --time-limit 100 \
    --output ../../../results/mediumxg_xreason_results.json
```
</details>

<details>
<summary>Figure 3 (right)</summary>

```
./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_bnb_mostgen_ \
    --most-general

./explainer \
    --method pure_mip --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_mip_mostgen_ \
    --most-general

# from previous_tools/RFxpl
python experiment.py --model-list ../../models/medium_rf.txt --model-dir ../../models/medium \
    --instances-per-model 100 --time-limit 100 --most-general \
    --output ../../results/mediumrf_rfxpl_mostgen_results.json

# from previous_tools/xreason/src
python experiment.py --model-list ../../../models/medium_xg.txt --model-dir ../../../models/medium \
    --instances-per-model 100 --time-limit 100 --most-general \
    --output ../../../results/mediumxg_xreason_mostgen_results.json
```
</details>

<details>
<summary>Supplement: single-class and multiclass integer programs</summary>

```
./explainer \
    --method pure_mip --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_mip_split_ \
    --mip-split-classes

./explainer \
    --method pure_mip --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium.txt --model-dir ../models/medium \
    --result-dir ../results --result-prefix medium_mip_bigm_ \
    --mip-no-split-classes

./explainer \
    --method pure_mip --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_mip_split_ \
    --mip-split-classes

./explainer \
    --method pure_mip --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models/large \
    --result-dir ../results --result-prefix large_mip_bigm_ \
    --mip-no-split-classes
```
</details>

### Result files

Every file in `results/` comes from one of the runs above.

| File | Method | Extra flags | Model list | Instances/model | Limit (s) | Solved/tasks |
|---|---|---|---|---|---|---|
| `medium_bnb_results.json` | `bnb` | | `medium.txt` | 100 | 100 | 6800/6800 |
| `medium_mip_results.json` | `pure_mip` | | `medium.txt` | 100 | 100 | 6800/6800 |
| `large_bnb_results.json` | `bnb` | | `large.txt` | 25 | 300 | 779/800 |
| `large_mip_results.json` | `pure_mip` | | `large.txt` | 25 | 300 | 774/800 |
| `medium_bnb_noprep_results.json` | `bnb` | `--bnb-disable-preprocessing` | `medium.txt` | 100 | 100 | 6800/6800 |
| `medium_bnb_nocache_results.json` | `bnb` | `--bnb-disable-bound-caching` | `medium.txt` | 100 | 100 | 6800/6800 |
| `medium_bnb_static_results.json` | `bnb` | `--bnb-static-bounds` | `medium.txt` | 100 | 100 | 6615/6800 |
| `medium_bnb_nobounds_results.json` | `bnb` | `--bnb-disable-bounds` | `medium.txt` | 100 | 100 | 5026/6800 |
| `medium_bnb_noreach_results.json` | `bnb` | `--bnb-disable-reachability` | `medium.txt` | 100 | 100 | 5288/6800 |
| `large_bnb_noprep_results.json` | `bnb` | `--bnb-disable-preprocessing` | `large.txt` | 25 | 300 | 774/800 |
| `large_bnb_nocache_results.json` | `bnb` | `--bnb-disable-bound-caching` | `large.txt` | 25 | 300 | 769/800 |
| `large_bnb_static_results.json` | `bnb` | `--bnb-static-bounds` | `large.txt` | 25 | 300 | 594/800 |
| `large_bnb_nobounds_results.json` | `bnb` | `--bnb-disable-bounds` | `large.txt` | 25 | 300 | 400/800 |
| `large_bnb_noreach_results.json` | `bnb` | `--bnb-disable-reachability` | `large.txt` | 25 | 300 | 332/800 |
| `medium_mip_split_results.json` | `pure_mip` | `--mip-split-classes` | `medium.txt` | 100 | 100 | 6800/6800 |
| `medium_mip_bigm_results.json` | `pure_mip` | `--mip-no-split-classes` | `medium.txt` | 100 | 100 | 6800/6800 |
| `large_mip_split_results.json` | `pure_mip` | `--mip-split-classes` | `large.txt` | 25 | 300 | 784/800 |
| `large_mip_bigm_results.json` | `pure_mip` | `--mip-no-split-classes` | `large.txt` | 25 | 300 | 768/800 |
| `medium_bnb_mostgen_results.json` | `bnb` | `--most-general` | `medium.txt` | 100 | 100 | 2608/6800 |
| `medium_mip_mostgen_results.json` | `pure_mip` | `--most-general` | `medium.txt` | 100 | 100 | 2723/6800 |
| `mediumrf_rfxpl_results.json` | RFxpl | | `medium_rf.txt` | 100 | 100 | 3373/3400 |
| `mediumxg_xreason_results.json` | XReason | | `medium_xg.txt` | 100 | 100 | 3373/3400 |
| `mediumrf_rfxpl_mostgen_results.json` | RFxpl | `--most-general` | `medium_rf.txt` | 100 | 100 | 842/3400 |
| `mediumxg_xreason_mostgen_results.json` | XReason | `--most-general` | `medium_xg.txt` | 100 | 100 | 1431/3400 |


## Training the models

The models in `models/` are the ones used in the paper, so training is only needed to check how they were produced. From the root with Python 3.9 run

```
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python train_models.py
```

## Running the baseline tools

Each tool has pinned dependencies (Python 3.9, scikit-learn 1.1.3, xgboost 1.7.5, gurobipy 12.0.3):

```
cd previous_tools/RFxpl            # or previous_tools/xreason/src
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
```

Then, from the same directory:

```
python experiment.py --model-list ../../models/medium_rf.txt --model-dir ../../models/medium \
    --instances-per-model 100 --time-limit 100 \
    --output ../../results/mediumrf_rfxpl_results.json
```

For XReason, run from `previous_tools/xreason/src` with `../../../models/medium_xg.txt`, `../../../models/medium` and `../../../results/mediumxg_xreason_results.json`. Add `--most-general` for the most general runs.

## Changes to the baseline tools

The tools are the public versions of [RFxpl](https://github.com/izzayacine/RFxpl) and [XReason](https://github.com/alexeyignatiev/xreason), each under its own license (see the `LICENSE` file in its directory). We changed the following:

- Both tools: added `experiment.py`, which runs a model list with a time limit per instance and writes the results format above.
- Both tools, most general explanations: the counterexample box is now widened only over ranges in which every point is a counterexample (`previous_tools/xreason/src/infxp/GiXp.py`, lines 426–460; `previous_tools/RFxpl/infxp/grbxplainer.py`, lines 566–594). This follows a fix to XReason provided by its authors, which we applied to RFxpl as well.
- RFxpl, most general explanations: the oracle uses the weighted-vote semantics of scikit-learn random forests (`previous_tools/RFxpl/infxp/grbxplainer.py`, lines 25–61 and 150–154).
- Both tools, most general explanations: the optimizer is run with a zero optimality gap (as in our tool).
