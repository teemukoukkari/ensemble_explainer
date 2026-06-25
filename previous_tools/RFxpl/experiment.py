from options import Options
from xrf import XRF, Dataset
from xrf import RFBreiman, RFSklearn
import os
import json
import signal

models = [
    "ann-thyroid_rf_n50_d4",
    "appendicitis_rf_n50_d6",
    "banknote_rf_n50_d4",
    "biodegradation_rf_n50_d5",
    "divorce_rf_n50_d3",
    "ecoli_rf_n50_d6",
    "glass2_rf_n50_d5",
    "heart-c_rf_n50_d5",
    "ionosphere_rf_n50_d5",
    "iris_rf_n50_d3",
    "karhunen_rf_n50_d5",
    "magic_rf_n50_d6",
    "mofn-3-7-10_rf_n50_d6",
    "new-thyroid_rf_n50_d4",
    "pendigits_rf_n50_d6",
    "phoneme_rf_n50_d6",
    "promoters_rf_n50_d3",
    "ring_rf_n50_d5",
    "segmentation_rf_n50_d4",
    "shuttle_rf_n50_d3",
    "sonar_rf_n50_d4",
    "spambase_rf_n50_d5",
    "spectf_rf_n50_d4",
    "texture_rf_n50_d5",
    "threeOf9_rf_n50_d3",
    "twonorm_rf_n50_d5",
    "vowel_rf_n50_d6",
    "waveform-21_rf_n50_d5",
    "waveform-40_rf_n50_d5",
    "wdbc_rf_n50_d4",
    "wine-recog_rf_n50_d3",
    "wpbc_rf_n50_d4",
    "xd6_rf_n50_d6",
    "zoo_rf_n50_d4"
]

#models = [
#    "letter_rf_n500_d5",
#    "magic_rf_n500_d5",
#    "pendigits_rf_n500_d5",
#    "phoneme_rf_n500_d5",
#    "ring_rf_n500_d5",
#    "twonorm_rf_n500_d5",
#    "waveform-21_rf_n500_d5",
#    "waveform-40_rf_n500_d5",
#    "letter_rf_n50_d12",
#    "magic_rf_n50_d12",
#    "pendigits_rf_n50_d12",
#    "phoneme_rf_n50_d12",
#    "ring_rf_n50_d12",
#    "twonorm_rf_n50_d12",
#    "waveform-21_rf_n50_d12",
#    "waveform-40_rf_n50_d12"
#]


os.makedirs("../../results", exist_ok=True)
summary = open("../../results/medium_rf_py_summary.csv", "w")
all_points = open("../../results/medium_rf_py_times.txt", "w")
explanations = open("../../results/medium_rf_py_explanations.txt", "w")
#summary = open("../../results/large_rf_py_summary.csv", "w")
#all_points = open("../../results/large_rf_py_times.txt", "w")
#explanations = open("../../results/large_rf_py_explanations.txt", "w")

summary.write("dataset,#S,min,max,avg\n")
for model in models:
    path_base = f"../../models/{model}/{model}"

    instances = []
    with open(f"{path_base}.inst.csv") as file:
        for line in file:
            instances.append([float(v.strip()) for v in line.split(',')])

    class_names = []
    feature_names = []
    with open(f"{path_base}.meta.json") as file:
        j = json.load(file)
        class_names = j["class_names"]
        feature_names = j["feature_names"]
    
    total_calls = 0.0
    total_success = 0.0
    min_time = 1000000000.0
    max_time = 0.0
    total_time = 0.0

    for instance in instances:
        if (total_calls >= 100):
        #if (total_calls >= 10):
            break
        total_calls += 1

        rf = RFSklearn(from_file=f"{path_base}.mod.pkl")
        xrf = XRF(rf, rf.feature_names, rf.targets, 0)

        # signal only works on UNIX!
        def signal_Handler(signum, frame):
            raise Exception("Timed out")
        signal.signal(signal.SIGALRM, signal_Handler)
        signal.alarm(101) # Time limit
        #signal.alarm(303) # Time limit

        duration = 1e9
        try:
            expl = xrf.explain(instance, 'abd', 'maxsat', False)
            if xrf.x.time <= 100:
            #if xrf.x.time <= 300:
                duration = float(xrf.x.time*1000)
        except Exception:
            pass

        if (duration > 1e9-1):
            expl_string = "TIME LIMIT EXCEEDED"
        else:
            min_time = min(min_time, duration)
            max_time = max(max_time, duration)
            total_time += duration
            total_success += 1
            expl_string = 'IF ' + ' AND '.join([f"{feature_names[i]} = {instance[i]:.6f}" for i in expl])
            expl_string = expl_string + " THEN class=" + class_names[xrf.x.target_name[xrf.x.enc.target]]
        
        all_points.write(f"{duration:.2f},")
        all_points.flush()
        explanations.write(f"{expl_string}\n")
        explanations.flush()
        print(expl_string)
    
    if total_success != 0:
        summary.write(f"{model},{total_success}/{total_calls},{min_time:.2f},{max_time:.2f},{(total_time/total_success):.2f}\n")
    else:
        summary.write(f"{model},{total_success}/0,N/A,N/A,N/A\n")
    summary.flush()

summary.close()
all_points.close()
explanations.close()