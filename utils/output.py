import os
import pandas as pd

# 获取当前时间戳
from datetime import datetime
timestamp = datetime.now().strftime('%m%d_%H%M')
def save_metrics_and_accuracies(class_accuracies, OA, AA, Kappa, Train_time, Test_time, args, run_log, run, output_folder="output/ablation_exp"):
    
    output_folder = os.path.join(output_folder, f"{args.dataset}_{timestamp}_A")
    os.makedirs(output_folder, exist_ok=True)

    df_class_acc = pd.DataFrame([class_accuracies], columns=[f"Class_{i + 1}_Accuracy" for i in range(len(class_accuracies))])
    df_metrics = pd.DataFrame({
        'Overall Accuracy (OA)': [OA],
        'Average Accuracy (AA)': [AA],
        'Kappa Coefficient': [Kappa]
    })
    df_time = pd.DataFrame({
        'Training Time': [Train_time],
        'Testing Time': [Test_time]
    })
    df_run_log = pd.DataFrame([run_log], columns=[f"epoch_{i + 1}" for i in range(len(run_log))])

    df_final = pd.concat([df_class_acc, df_metrics, df_time], axis=1)

    output_file = os.path.join(output_folder, f"{run}_acc_.csv")

    df_final.T.to_csv(output_file, header=False)
    df_run_log.T.to_csv(output_file, header=False, mode='a')

    print(f"Results saved to {output_file}")

    return output_file

def save_final(final_results, args, output_folder="output/ablation_exp"):
    
    output_folder = os.path.join(output_folder, f"{args.dataset}_{timestamp}_A")
    os.makedirs(output_folder, exist_ok=True)

    results = final_results[0]
    df_metrics = pd.DataFrame({
    'Overall Accuracy (OA)': [results[0]],
    'OA_std': [results[1]],
    'Average Accuracy (AA)': [results[2]],
    'AA_std': [results[3]],
    'Kappa Coefficient': [results[4]],
    'Kappa_std': [results[5]]
    })
    df_class_acc = pd.DataFrame([final_results[1]], columns=[f"Class_{i + 1}_Accuracy" for i in range(len(final_results[1]))])

    output_file = os.path.join(output_folder, f"final_results.csv")
    df_final = pd.concat([df_metrics, df_class_acc], axis=1)
    df_final.T.to_csv(output_file, header=False)

    print(f"Results saved to {output_file}")

    return output_file
