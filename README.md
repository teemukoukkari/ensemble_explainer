## Table of Contents
1. [Folder Structure](#folder-structure)
2. [Prerequisites](#prerequisites)
3. [Compiling](#compiling)
4. [Usage](#usage)
5. [Reproducing results](#reproducing-results)


## Folder Structure

├── **explainer/** — Contains the source code for our tool
├── **previous_tools/** — Includes the source code of [**RFxpl**](https://github.com/izzayacine/RFxpl) and [**xreason**](https://github.com/alexeyignatiev/xreason), along with the `experiment.py` files we created for our experiments. These sources have been slightly modified to ensure the same explanations and correct output formatting.  
├── **datasets/** — Contains the [UCI](https://archive.ics.uci.edu/datasets) and [PMLB](https://github.com/EpistasisLab/pmlb) datasets used for training the models.  
├── **models/** — Stores the trained models (in `.json` format) and the explanation tasks (in `.csv` format).  
├── **results/** — Holds summary files, time dumps, and extracted explanations for each run used to generate our figures.  
└── **requirements.txt** — Lists all Python 3.9.5 dependencies required to run `train_models.py`, `xreason`, and `RFxpl`.



### Prerequisites
Before compiling and running the project, ensure the following dependencies are installed:
- **[CMake](https://cmake.org/download/)** ≥ 3.5
- **[Gurobi Optimizer](https://www.gurobi.com/)** with a valid license - Free academic licenses are available [here](https://www.gurobi.com/academia/academic-program-and-licenses/).
    - The gurobi_c.h and gurobi_c++.h files should be placed in the `lib/` directory
- **[CaDiCaL](https://github.com/arminbiere/cadical/releases/tag/rel-2.1.3)** library (version 2.3.1)
    - The compiled static library `libcadical.a` should be placed in the `lib/` directory.


###  Compiling
Run the following commands from the `explainer` directory: 
```
cmake -B build
cmake --build build
cp ./build/explainer explainer
``` 

### Usage
The input format is the same as in our pretrained models, and `train_models.py` can be straightforwardly modified to generate custom models.

The options available are
|Option|Description|
|-|-|
|`--method <method>`|Specifies the IS-W-EXPL instantiation to use: <br>`bnb`: Branch-and-bound approach described in the main paper<br>`ihs_sat`: IHS approach described in the main paper<br>`ihs_bnb`: IHS with domain-specific core extractor described detailed in the appendix<br>`pure_mip`: Pure optimizer approach described in the main paper|
|`--time-limit <seconds>`|Per-instance time limit in seconds|
|`--instance "<x1>,<x2>,...,<xn>"`|Instance to explain (e.g. `"1.4,5.2,6.4"`)|
|`--meta <path>`|Path to the model metadata file (`.meta.json`)|
|`--model <path>`|Path to the model file (`.mod.json`)|
|`--use-optimization`|Enables optimization in Gurobi with split classes|
|`--split-classes`|Uses separate encodings for each class instead of a Big-M encoding|
|`--disable-combine-paths`|Disables the combine-paths heuristic|
|`--disable-ignore-unreachable`|Disables the ignore-unreachable heuristic|
|`--model-list`|Alternative to `--meta`, `--model`, and `--instance`. Each entry (i.e. line) should be a directory that contains `.meta.json`, `.mod.json` and `.inst.csv` files, all named after the directory.
|`--model-dir <path>`|Directory in which to look for models when using  `--model-list`|
|`--result-dir <path>`|Directory in which to save result files when using `--model-list`|
|`--result-prefix <string>`|Prefix for result files when using `--model-list`|
|`--instances-per-model <int>`| Number of instances to explain per model when using `--model-list`|


## Reproducing results
The `train_models.py` contains the source code used for generating the models. All required Python 3.9.5 dependencies are listed in the requirements.txt file.

The commands used for each experiment of the empirical evaluation are listed below, grouped by the section of the thesis they belong to. The complete SLURM batch scripts we ran on the cluster are also provided in the [jobs/](jobs/) directory (one script per command). All commands that use an integer-programming solver (`ihs_sat`, `ihs_bnb`, `pure_mip`) require Gurobi to be available; on our cluster we made it available with `module load Gurobi/12.0.1-GCCcore-13.3.0`.

### Overall scalability
The medium set (`medium_rf.txt` and `medium_xg.txt`, 100 instances per model, 100 s timeout) and the large set (`large.txt`, 25 instances per model, 300 s timeout), evaluated with the **B&B**, **IHS** and **IP** approaches in their default configurations.

<details>
<summary>Medium set</summary>

```
# Random-forest models
./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium_rf.txt --model-dir ../models \
    --result-dir ../results --result-prefix medium_rf_bnb_

./explainer \
    --method ihs_sat --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium_rf.txt --model-dir ../models \
    --result-dir ../results --result-prefix medium_rf_ihs_ \
    --split-classes --use-optimization

./explainer \
    --method pure_mip --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium_rf.txt --model-dir ../models \
    --result-dir ../results --result-prefix medium_rf_mip_ \
    --split-classes

# Boosted-tree models
./explainer \
    --method bnb --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium_xg.txt --model-dir ../models \
    --result-dir ../results --result-prefix medium_xg_bnb_

./explainer \
    --method ihs_sat --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium_xg.txt --model-dir ../models \
    --result-dir ../results --result-prefix medium_xg_ihs_ \
    --split-classes --use-optimization

./explainer \
    --method pure_mip --time-limit 100 --instances-per-model 100 \
    --model-list ../models/medium_xg.txt --model-dir ../models \
    --result-dir ../results --result-prefix medium_xg_mip_ \
    --split-classes
```
</details>

<details>
<summary>Large set</summary>

```
./explainer \
    --method bnb --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models \
    --result-dir ../results --result-prefix large_bnb_

./explainer \
    --method ihs_sat --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models \
    --result-dir ../results --result-prefix large_ihs_ \
    --use-optimization --split-classes

./explainer \
    --method pure_mip --time-limit 300 --instances-per-model 25 \
    --model-list ../models/large.txt --model-dir ../models \
    --result-dir ../results --result-prefix large_mip_ \
    --split-classes
```
</details>

### Evaluation of the design choices
All of the following runs use the sampled set (`mixed.txt`, the first 10 instances per ensemble, 300 s timeout), totalling 1000 explanation tasks. Each design choice is evaluated by comparing a configuration with the feature enabled against one with it disabled; the relevant runs are grouped by feature below.

<details>
<summary>Ignore-unreachable preprocessing</summary>

```
# IHS: with (default) vs. without ignore-unreachable
./explainer \
    --method ihs_sat --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_ihs_split_ignore_ \
    --split-classes --use-optimization

./explainer \
    --method ihs_sat --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_ihs_split_noignore_ \
    --split-classes --use-optimization \
    --disable-ignore-unreachable

# IP: with (default) vs. without ignore-unreachable
./explainer \
    --method pure_mip --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_mip_split_ignore_ \
    --split-classes

./explainer \
    --method pure_mip --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_mip_split_noignore_ \
    --split-classes \
    --disable-ignore-unreachable

# B&B: with (default) vs. without ignore-unreachable
./explainer \
    --method bnb --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_bnb_ignore_

./explainer \
    --method bnb --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_bnb_noignore_ \
    --disable-ignore-unreachable
```
</details>

<details>
<summary>Split-classes variant</summary>

The split-classes runs (`mixed_ihs_split_ignore_`, `mixed_ihs_split_ignore_nooptimize_` and `mixed_mip_split_ignore_`) are listed under the other features; the additional no-split baselines are below.

```
# IHS without split-classes (shared baseline for both split-classes IHS rows)
./explainer \
    --method ihs_sat --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_ihs_nosplit_ignore_

# IP without split-classes
./explainer \
    --method pure_mip --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_mip_nosplit_ignore_
```
</details>

<details>
<summary>Use-optimization heuristic (IHS)</summary>

Compared against the default IHS run (`mixed_ihs_split_ignore_`, listed above under ignore-unreachable).

```
# IHS with split-classes but use-optimization disabled
./explainer \
    --method ihs_sat --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_ihs_split_ignore_nooptimize_ \
    --split-classes
```
</details>

<details>
<summary>Choice of oracle (interval-propagation vs. SAT)</summary>

Compared against the default SAT-based IHS run (`mixed_ihs_split_ignore_`, listed above under ignore-unreachable).

```
# IHS with the interval-propagation (domain-specific core extractor) oracle
./explainer \
    --method ihs_bnb --time-limit 300 --instances-per-model 10 \
    --model-list ../models/mixed.txt --model-dir ../models \
    --result-dir ../results --result-prefix mixed_ihs_split_ignore_bnb_ \
    --split-classes --use-optimization
```
</details>



<details>
<summary>Comparison against previous work</summary>

The previous tools are run through the `experiment.py` scripts we added to each tool; see [previous_tools/xreason/src/](previous_tools/xreason/src/) and [previous_tools/RFxpl/](previous_tools/RFxpl/).

```
# XReason (boosted trees)
cd ../previous_tools/xreason/src && python3 experiment.py

# RFxpl (random forests)
cd ../previous_tools/RFxpl && python3 experiment.py
```

</details>