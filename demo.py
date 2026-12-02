import torch
import argparse
import torch.nn as nn
import torch.utils.data as Data
from scipy.io import loadmat
import numpy as np
import time
import os
from utils.dataprocess import load_data, normalize, traintwo_patch, split_train_test_labels, padpatch, loadtrandte_data

from utils.evulate import calculate_metrics
from utils.output import timestamp
import statistics
from torchvision import transforms


run_log = []
# import random

# -------------------------------------------------------------------------------
# Configuration Parameters
parser = argparse.ArgumentParser("G_Mamba") 
parser.add_argument('--seed', type=int, default=3407, choices=[0, 42, 3407], help='Random seed for reproducibility')
parser.add_argument('--test_freq', type=int, default=10, help='Evaluation frequency in epochs')
parser.add_argument('--epoches', type=int, default=500, help='Total training epochs')
parser.add_argument('--lr', type=float, default=1e-4, choices=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3], help='Learning rate')
parser.add_argument('--Stat_lr', type=float, default=0.05, help='State learning rate.')   #初始时0.05
parser.add_argument('--gamma', type=float, default=0.9, help='Learning rate decay factor')
parser.add_argument('--weight_decay_fuse', type=float, default=0.01, help='Weight decay for optimizer')
parser.add_argument('--use_plateau', action='store_true', default=False, help='Use ReduceLROnPlateau scheduler (monitor val loss)')
parser.add_argument('--clip_norm', type=float, default=0.0, help='Gradient clipping max norm (0 to disable)')

parser.add_argument('--dataset', default='Trento', choices=['Muufl', 'Trento', 'Houston', 'Augsburg'], help='Dataset selection')
parser.add_argument('--num_classes', type=int, default=6, choices=[11, 6, 15, 7], help='Number of classes')
parser.add_argument('--train_num', type=int, default=30, help='Number of training samples per class')
parser.add_argument('--batch_size', type=int, default=64, help='Training batch size')
parser.add_argument('--patches1', type=int, default=9, choices=[5, 7, 9, 11, 13, 15, 17], help='Patch size for HSI data')
parser.add_argument('--more0', action='store_true', default=False, help='Flag for additional data processing')
parser.add_argument('--patience', type=int, default=1100, help='Number of epochs to wait for improvement')
parser.add_argument('--runs', type=int, default=5, help='Number of runs for independent experiments')

# GCN_mamba parameters
parser.add_argument('--temp', type=float, default=0.01, help='Temperature parameter for GCN_mamba')
parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay for optimizer')
# parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning rate')
parser.add_argument('--dropout', type=float, default=0.6, help='dropout for neural networks.')
parser.add_argument('--d_model', type=int, default=64, help='hidden units.')
parser.add_argument('--d_inner', type=int, default=64, help='')
parser.add_argument('--dt_rank', type=int, default=4, help='')
parser.add_argument('--d_state', type=int, default=4, help='')
parser.add_argument('--bias', type=bool, default=True, help='')
parser.add_argument('--mamba_dropout', type=float, default=0.8, help='')
parser.add_argument('--layer_num', type=int, default=1, help='')
parser.add_argument('--d_conv', type=int, default=4, help='')

args = parser.parse_args()
print("start run----------------")
print(f"dataset: {args.dataset}")

def data_augmentation(patch1, patch2, label, class_num, target_num):
    
    # 定义简单的数据增强流水线
    augmentation_pipeline = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
        transforms.RandomRotation(degrees=90),  # 随机旋转90度
        # transforms.RandomCrop(size=(13, 13), pad_if_needed=True),  # 随机裁剪到13x13
    ])

    for cls in range(class_num):
        patch1_new = []
        patch2_new = []
        label_new = []
 
        # 获取当前类的所有样本索引
        cls_indices = (label == cls).nonzero(as_tuple=True)[0]
        count = cls_indices.size(0)

        # 如果该类样本数小于目标数量，则进行增强
        if count < target_num:
            needed = target_num - count
            if count > 0:
                # 随机选择需要复制的样本索引
                random_indices = torch.randint(0, count, (needed,))
                selected_indices = cls_indices[random_indices]
                
                for idx in selected_indices:
                    patch1_new.append(augmentation_pipeline(patch1[idx]))
                    patch2_new.append(augmentation_pipeline(patch2[idx]))
                    label_new.append(label[idx])
        
        if len(patch1_new) > 0:
            patch1 = torch.cat([patch1, torch.stack(patch1_new)], dim=0)
            patch2 = torch.cat([patch2, torch.stack(patch2_new)], dim=0)
            label = torch.cat([label, torch.stack(label_new)], dim=0)
        
    return patch1, patch2, label

def create_dataloader():
    """Create data loaders for training and testing"""
    # Load dataset based on configuration
    if args.dataset != 'Muufl': #Houston and Trento, Augsburg
        Data1, Data2, gt, train_labels, test_labels = load_data(args.dataset)
        train_labels, val_labels = split_train_test_labels(
            train_labels, args.train_num, args.dataset
        )
        # train_labels, test_labels = split_train_test_labels(
        #     gt, args.train_num, args.dataset
        # )
        # val_labels, test_labels= split_train_test_labels(
        #     test_labels, args.train_num*3, args.dataset
        # )
    else:   #Muufl
        Data1, Data2, gt = load_data(args.dataset)
        train_labels, test_labels = split_train_test_labels(
            gt, args.train_num, args.dataset
        )
        val_labels, test_labels= split_train_test_labels(
            test_labels, args.train_num*3, args.dataset
        )
    

    Data1 = normalize(Data1.astype(np.float32))
    # pca = PCA(n_components=64)
    # Data1 = pca.fit_transform(Data1.reshape(-1, Data1.shape[2])).reshape(Data1.shape[0], Data1.shape[1], 64)
    Data2 = normalize(Data2.astype(np.float32))

    pad_width = args.patches1 // 2
    TrainPatch1, TrainPatch2, TrainLabel = traintwo_patch(
        Data1, Data2, args.patches1, pad_width, train_labels, args.more0
    )
    TestPatch1, TestPatch2, TestLabel = traintwo_patch(
        Data1, Data2, args.patches1, pad_width, test_labels, args.more0
    )
    ValPatch1, ValPatch2, ValLabel = traintwo_patch(
        Data1, Data2, args.patches1, pad_width, val_labels, args.more0
    )
    # # 示例：在数据加载时应用增强
    # TrainPatch1, TrainPatch2, TrainLabel = data_augmentation(TrainPatch1, TrainPatch2, TrainLabel, args.num_classes, args.train_num)
    # ValPatch1, ValPatch2, ValLabel = data_augmentation(ValPatch1, ValPatch2, ValLabel, args.num_classes, args.train_num*3)
    

    # Create PyTorch datasets
    train_dataset = Data.TensorDataset(TrainPatch1, TrainPatch2, TrainLabel)
    test_dataset = Data.TensorDataset(TestPatch1, TestPatch2, TestLabel)
    val_dataset = Data.TensorDataset(ValPatch1, ValPatch2, ValLabel)


    print(f"训练集样本数量: {len(train_dataset)}")
    print(f"验证集集样本数量: {len(val_dataset)}")
    print(f"测试集样本数量: {len(test_dataset)}")
    run_log.append(f"训练集样本数量: {len(train_dataset)}")
    run_log.append(f"验证集集样本数量: {len(val_dataset)}") 
    run_log.append(f"测试集样本数量: {len(test_dataset)}")


    # Create data loaders
    train_loader = Data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = Data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=True
    )

    test_loader = Data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=True
    )

    # return train_loader,valid_loader, test_loader
    return train_loader, test_loader, val_loader

def evaluate(model, data_loader, criterion, device):
    """Return (avg_loss, accuracy_percent) on given loader."""
    model.eval()
    total, correct = 0, 0
    running_loss = 0.0
    with torch.no_grad():
        for hsi, lidar, labels in data_loader:
            hsi, lidar, labels = hsi.to(device), lidar.to(device), labels.to(device)
            outputs = model(hsi, lidar)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    avg_loss = running_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    return avg_loss, acc

def train(model, optimizer, criterion, scheduler, train_loader, valid_loader, device, use_plateau=False, clip_norm=0.0):
    best_val_acc = float('-inf')
    best_model_path = os.path.join(args.dataset, f"best_model_{timestamp}.pth")
    train_losses = []

    # Early stopping parameters
      
    patience_counter = 0
    

    for epoch in range(args.epoches):
        model.train()
        training_loss = 0.0
        correct_train, total_train = 0, 0

        for hsi, lidar, labels in train_loader:   #每一个batch
            hsi, lidar, labels = hsi.to(device), lidar.to(device), labels.to(device)

            optimizer.zero_grad()
            # args.temp = max(0.01, 1.0 - epoch / args.epoches) 
            
            outputs = model(hsi, lidar)
            loss = criterion(outputs, labels)   #crossentropyloss
            loss.backward()
            if clip_norm and clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()

            training_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        avg_train_loss = training_loss / max(1, len(train_loader))
        train_acc = 100.0 * correct_train / max(1, total_train)
        train_losses.append(avg_train_loss)
        

        if (epoch + 1) % args.test_freq == 0:
            val_loss, val_acc = evaluate(model, valid_loader, criterion, device)


            print(f"Epoch [{epoch + 1}/{args.epoches}] | "
                  f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            train_log = f"Epoch [{epoch + 1}/{args.epoches}] | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%"
            val_log = f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
            run_log.append(train_log + val_log)

            # Early stopping check
            if val_acc > best_val_acc:
                os.makedirs(args.dataset, exist_ok=True)
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_model_path)
                print(f"↓ New best model saved (Val acc {best_val_acc:.4f})")
                patience_counter = 0  # Reset patience counter
            else:
                patience_counter += 1

            if patience_counter >= args.patience or best_val_acc >= 100.0:
                print("Early stopping triggered.")
                run_log.append(f"{epoch+1}: Early stopping triggered.")
                break
        
        # scheduler.step()
            # Step scheduler with validation loss if using Plateau
            if use_plateau:
                try:
                    scheduler.step(val_loss)
                except Exception:
                    pass
        else:
            # If not validating this epoch and not using Plateau, step standard scheduler
            if not use_plateau:
                scheduler.step()

        # If using StepLR and validation happened above, ensure stepping once per epoch
        if not use_plateau and (epoch + 1) % args.test_freq == 0:
            # already stepped above in else branch; nothing to do
            pass

    return train_losses, best_model_path


def test(model, test_loader, best_model_path, num_classes, device):
    """Model evaluation procedure"""
    model.load_state_dict(torch.load(best_model_path,weights_only=True))
    model.eval()

    total, correct = 0, 0
    confusion_matrix = np.zeros((num_classes, num_classes))

    with torch.no_grad():
        for hsi, lidar, labels in test_loader:
            hsi, lidar, labels = hsi.to(device), lidar.to(device), labels.to(device)

            outputs = model(hsi, lidar)
            _, predicted = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Update confusion matrix
            for t, p in zip(labels, predicted):
                confusion_matrix[t.item(), p.item()] += 1

    # Calculate metrics
    OA, AA, Kappa, class_accuracy = calculate_metrics(
        confusion_matrix, total, correct
    )

    print(f"\nOverall Accuracy (OA): {OA:.2f}%")
    print(f"Average Accuracy (AA): {AA:.2f}%")
    print(f"Kappa Coefficient: {Kappa:.4f}")

    for i, acc in enumerate([acc * 100 for acc in class_accuracy]):
        print(f"Class {i + 1} Accuracy: {acc:.2f}%")

    return confusion_matrix, class_accuracy, OA, AA, Kappa


def main():
    # Device configuration
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Model initialization based on dataset
    dataset_config = {
        'Houston': (144, 1),
        'Trento': (63, 1),
        'Muufl': (64, 2),
        'Augsburg': (180, 4)
    }
    band1, band2 = dataset_config[args.dataset]

    # Store results for multiple runs
    all_results = []

    for run in range(args.runs):  # Number of independent runs

        model = GCN_mamba_Net(band1, band2, args, args.num_classes).to(device)

        # Data preparation
        train_loader, test_loader, val_loader = create_dataloader()

        # Training setup: use focal loss to emphasize hard examples
        # criterion = FocalLoss(gamma=2.0)
        

        # Collect all parameters in the model
        all_params = set(model.parameters())
        

        # # Collect explicitly specified parameters
        specified_params = set()  
        specified_params.update(model.mamba1.in_act_net.parameters())
        specified_params.update(model.mamba1.out_act_net.parameters())

        # # Calculate the remaining parameters
        remaining_params = all_params - specified_params

        optimizer = torch.optim.Adam([
            {'params': list(remaining_params), 'weight_decay': args.weight_decay_fuse, 'lr': args.lr},
            {'params': model.mamba1.in_act_net.parameters(), 'weight_decay': args.weight_decay, 'lr': args.Stat_lr},
            {'params': model.mamba1.out_act_net.parameters(), 'weight_decay': args.weight_decay, 'lr': args.Stat_lr},
        ])

        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.epoches // 10,
            gamma=args.gamma
        )

        # Training process
        torch.cuda.synchronize()
        start_time = time.time()
        train_losses, best_model_path = train(
            model, optimizer, criterion, scheduler,
            train_loader, val_loader, device
        )
        torch.cuda.synchronize()
        train_time = time.time() - start_time

        # Evaluation process
        torch.cuda.synchronize()
        start_time = time.time()
        results = test(model, test_loader, best_model_path, args.num_classes, device)
        torch.cuda.synchronize()
        test_time = time.time() - start_time

        # Save results for this run
        all_results.append(results)
    
    output_folder = "output/G_lidar_hsi_results"
    os.makedirs(output_folder, exist_ok=True)
    output_file = os.path.join(output_folder, f"{args.dataset}_{timestamp}_lidar_only.txt")
    for r in range(args.runs):
        class_accuracies = all_results[r][1]
        OA = all_results[r][2]
        AA = all_results[r][3]
        Kappa = all_results[r][4]
        with open(output_file, 'a') as f:
            f.write(f"{args.dataset}_{timestamp}_lidar_only\n")
            f.write("@@@@@@\n")
            f.write(f"Run {r + 1}:\n")
            f.write(f"\nOverall Accuracy (OA): {OA:.2f}%\n")
            f.write(f"Average Accuracy (AA): {AA:.2f}%\n")
            f.write(f"Kappa Coefficient: {Kappa:.4f}\n\n")
            f.write("Per-Class Accuracies:\n")
            f.write(f"Class Accuracy: {class_accuracies}\n")

    if args.runs > 1:
        # Calculate average and standard deviation across runs
        avg_OA = statistics.mean([res[2] for res in all_results])
        std_OA = statistics.stdev([res[2] for res in all_results])

        avg_AA = statistics.mean([res[3] for res in all_results])
        std_AA = statistics.stdev([res[3] for res in all_results])

        avg_Kappa = statistics.mean([res[4] for res in all_results])
        std_Kappa = statistics.stdev([res[4] for res in all_results])
        # final_results.append((avg_OA, std_OA, avg_AA, std_AA, avg_Kappa, std_Kappa))

        # Calculate per-class average accuracy
        num_classes = len(all_results[0][1])
        avg_class_accuracies = [
            statistics.mean([res[1][cls_idx] for res in all_results])
            for cls_idx in range(num_classes)
        ]
        std_class_accuracies = [
            statistics.stdev([res[1][cls_idx] for res in all_results])
            for cls_idx in range(num_classes)
        ]

        with open(output_file, 'a') as f:
            f.write("_________________________________________\n")
            f.write(f"Average across {args.runs} runs:\n")
            f.write(f"Overall Accuracy (OA): {avg_OA:.2f}% ± {std_OA:.2f}%\n")
            f.write(f"Average Accuracy (AA): {avg_AA:.2f}% ± {std_AA:.2f}%\n")
            f.write(f"Kappa Coefficient: {avg_Kappa:.4f} ± {std_Kappa:.4f}\n")
            f.write(f"Class Accuracy: {avg_class_accuracies}\n")
            f.write(f"Class Std Dev: {std_class_accuracies}\n")

    print(f"Final results saved to {output_file}")

if __name__ == "__main__":
    datasets = ['Muufl', 'Trento', 'Houston']
    layers = [3, 3, 1]
    num_classes_list = [11, 6, 15]
    criterion = nn.CrossEntropyLoss()
    for dataset, layer, num_classes in zip(datasets, layers, num_classes_list):
        args.dataset = dataset
        args.layer_num = layer
        args.num_classes = num_classes  
        main()

    