import os
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default=None)
    parser.add_argument('--model_class', type=str, default=None)
    args = parser.parse_args()

    model_name = args.model_name
    model_class = args.model_class

    # Testing v1
    output_dir = "./experiments/test_results/v1"
    dataset_paths = [
        "vidore/arxivqa_test_subsampled", 
        "vidore/docvqa_test_subsampled", 
        "vidore/infovqa_test_subsampled", 
        "vidore/tabfquad_test_subsampled", 
        "vidore/tatdqa_test", 
        "vidore/shiftproject_test", 
        "vidore/syntheticDocQA_artificial_intelligence_test", 
        "vidore/syntheticDocQA_energy_test", 
        "vidore/syntheticDocQA_healthcare_industry_test", 
        "vidore/syntheticDocQA_government_reports_test"
    ]

    cmd = [
        "vidore-benchmark",
        "evaluate-retriever",
        "--model-class", model_class,
        "--model-name", model_name,
        "--save-name", os.path.basename(run_name),
        "--dataset-format", "qa",
        "--split", "test",
        "--output-dir", output_dir,
        "--batch-query", "1",
        "--batch-passage", "1",
        "--mode", "force",
    ]
    for dataset in dataset_paths:
        cmd.extend(["--dataset-names", dataset])
    cmd = " ".join(cmd)
    print(cmd)

    os.system(cmd)

    # Testing v2
    output_dir = "./experiments/test_results/v2"
    dataset_paths = dataset_paths = [
        "vidore/biomedical_lectures_v2", 
        "vidore/esg_reports_v2", 
        "vidore/esg_reports_human_labeled_v2", 
        "vidore/economics_reports_v2"
    ]

    cmd = [
        "vidore-benchmark",
        "evaluate-retriever",
        "--model-class", model_class,
        "--model-name", model_name,
        "--save-name", os.path.basename(run_name),
        "--dataset-format", "beir",
        "--split", "test",
        "--output-dir", output_dir,
        "--batch-query", "1",
        "--batch-passage", "1",
        "--mode", "force",
    ]
    for dataset in dataset_paths:
        cmd.extend(["--dataset-names", dataset])
    cmd = " ".join(cmd)
    print(cmd)

    os.system(cmd)
