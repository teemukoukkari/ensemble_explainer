#!/usr/bin/env python3
import csv
import subprocess
import re

# Paths and fixed arguments
MODEL_PATH = "../training/models/iris_rf_n2_d2/iris_rf_n2_d2.mod.pkl"
DATASET_PATH = "../training/datasets/iris/iris.csv"
RFXP_SCRIPT = "./RFxp.py"
FIXED_ARGS = ["-v", "-X", "abd", "-e", "mx"]

# Input and output files
INPUT_CSV = "test.csv"
OUTPUT_CSV = "out.csv"

# Regular expression to extract the explanation
EXPLANATION_PATTERN = re.compile(r'explanation:\s+"(.+)"')

def run_rfxp_for_instance(values):
    """Run RFxp.py for a given instance and return the explanation string."""
    # Format the -x argument
    x_arg = ",".join(f"{float(v):.6f}" for v in values)

    # Build the command
    cmd = [RFXP_SCRIPT, *FIXED_ARGS, "-x", x_arg, MODEL_PATH, DATASET_PATH]

    # Run and capture output
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout
    # Find explanation
    match = EXPLANATION_PATTERN.search(output)
    return match.group(1) if match else ""

def main():
    # Read test.csv
    with open(INPUT_CSV, newline="") as infile:
        reader = csv.reader(infile)
        header = next(reader)  # keep header if needed
        rows = list(reader)

    # Run for each row
    results = []
    for row in rows:
        explanation = run_rfxp_for_instance(row)
        results.append(row + [explanation])

    # Write out.csv
    with open(OUTPUT_CSV, "w", newline="") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(header + ["Explanation"])
        writer.writerows(results)

if __name__ == "__main__":
    main()
