from options import Options
from xgbooster import XGBooster
import os
from functools import reduce
import json
import signal

models = [
    "ann-thyroid_xg_n50_d3",
    "appendicitis_xg_n50_d4",
    "banknote_xg_n50_d3",
    "biodegradation_xg_n50_d4",
    "divorce_xg_n50_d3",
    "ecoli_xg_n50_d3",
    "glass2_xg_n50_d4",
    "heart-c_xg_n50_d4",
    "ionosphere_xg_n50_d4",
    "iris_xg_n50_d3",
    "karhunen_xg_n50_d4",
    "magic_xg_n50_d4",
    "mofn-3-7-10_xg_n50_d3",
    "new-thyroid_xg_n50_d3",
    "pendigits_xg_n50_d4",
    "phoneme_xg_n50_d4",
    "promoters_xg_n50_d3",
    "ring_xg_n50_d4",
    "segmentation_xg_n50_d3",
    "shuttle_xg_n50_d3",
    "sonar_xg_n50_d3",
    "spambase_xg_n50_d4",
    "spectf_xg_n50_d3",
    "texture_xg_n50_d4",
    "threeOf9_xg_n50_d3",
    "twonorm_xg_n50_d4",
    "vowel_xg_n50_d4",
    "waveform-21_xg_n50_d4",
    "waveform-40_xg_n50_d4",
    "wdbc_xg_n50_d3",
    "wine-recog_xg_n50_d3",
    "wpbc_xg_n50_d3",
    "xd6_xg_n50_d3",
    "zoo_xg_n50_d3"
]

#models = [
#    "letter_xg_n500_d5",
#    "magic_xg_n500_d5",
#    "pendigits_xg_n500_d5",
#    "phoneme_xg_n500_d5",
#    "ring_xg_n500_d5",
#    "twonorm_xg_n500_d5",
#    "waveform-21_xg_n500_d5",
#    "waveform-40_xg_n500_d5",
#    "letter_xg_n50_d12",
#    "magic_xg_n50_d12",
#    "pendigits_xg_n50_d12",
#    "phoneme_xg_n50_d12",
#    "ring_xg_n50_d12",
#    "twonorm_xg_n50_d12",
#    "waveform-21_xg_n50_d12",
#    "waveform-40_xg_n50_d12"
#]

options = Options("xreason")
options.xtype = 'abd'
options.reduce = 'lin'
options.encode = 'maxsat'
options.solver = 'g3'

os.makedirs("../../../results", exist_ok=True)
summary = open("../../../results/medium_xg_py_summary.csv", "w")
all_points = open("../../../results/medium_xg_py_times.txt", "w")
explanations = open("../../../results/medium_xg_py_explanations.txt", "w")
#summary = open("../../../results/large_xg_py_summary.csv", "w")
#all_points = open("../../../results/large_xg_py_times.txt", "w")
#explanations = open("../../../results/large_xg_py_explanations.txt", "w")

total_duration = 0.0
total_backend = 0.0

summary.write("dataset,#S,min,max,avg\n")
for model in models:
    path_base = f"../../../models/{model}/{model}"

    instances = []
    with open(f"{path_base}.inst.csv") as file:
        for line in file:
            instances.append([float(v.strip()) for v in line.split(',')])
    
    class_names = []
    with open(f"{path_base}.meta.json") as file:
        class_names = json.load(file)["class_names"]
    
    xgb = XGBooster(options, from_model=f"{path_base}.mod.pkl")
    xgb.encode(test_on=None)
    
    total_calls = 0.0
    total_success = 0.0
    min_time = 1000000000.0
    max_time = 0.0
    total_time = 0.0
    for instance in instances:
        if total_calls >= 10:
        #if total_calls >= 10:
            break
        total_calls += 1

        # signal only works on UNIX!
        def signal_Handler(signum, frame):
            raise Exception("Timed out")
        signal.signal(signal.SIGALRM, signal_Handler)
        signal.alarm(101) # Time limit
        #signal.alarm(303)

        duration = 1e9
        try:
            expl = xgb.explain(instance)[0]
            if xgb.x.time <= 100:
            #if xgb.x.time <= 300:
                duration = float(xgb.x.time*1000)
                backend_time = float(xgb.x.backend_time*1000)
                total_duration += duration
                total_backend += backend_time
                print("backend/total", total_backend, "/", total_duration, "=", total_backend/total_duration)
        except Exception:
            pass

        if (duration > 1e9-1):
            expl_string = "TIME LIMIT EXCEEDED"
        else:
            min_time = min(min_time, duration)
            max_time = max(max_time, duration)
            total_time += duration
            total_success += 1
            hyps = list(reduce(lambda x, y: x + xgb.x.hypos[y[0]:y[1]+1], [xgb.x.fcats[c] for c in expl], []))
            expl2 = sorted(set(map(lambda v: xgb.x.v2feat[v], hyps)))
            expl_string = 'IF ' + ' AND '.join([f"{xgb.feature_names[i]} = {instance[i]:.6f}" for i in expl2])
            expl_string = expl_string + ' THEN class=' + class_names[xgb.target_name[xgb.x.out_id]]

        all_points.write(f"{duration:.2f},")
        all_points.flush()
        explanations.write(f"{expl_string}\n")
        explanations.flush()
        #print(expl_string)
    
    if total_success != 0:
        summary.write(f"{model},{total_success}/{total_calls},{min_time:.2f},{max_time:.2f},{(total_time/total_success):.2f}\n")
    else:
        summary.write(f"{model},0/{total_calls},N/A,N/A,N/A\n")

    summary.flush()
    break

summary.close()
all_points.close()
explanations.close()