import os
import torch
import numpy as np
import argparse
import pandas as pd # 用于美化输出表格

# 引入自定义模块
from models_flex_amcot import FlexAMCOT
from data import load_and_preprocess_data, create_loaders
from utils import seed_everything
from metrics import compute_metrics

def parse_args():
    parser = argparse.ArgumentParser(description='Flex-AMCOT Testing')
    # 只需指定路径和设备，其他参数从 checkpoint 加载
    parser.add_argument('--checkpoint_path', type=str, default='./saves/best_flex_amcot.pth')
    parser.add_argument('--data_path', type=str, default='./ADNI_Master_Dataset.csv', 
                        help='Ideally same CSV used for training to ensure consistent Test Split')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=8) # 测试时可以大一点
    return parser.parse_args()

def main():
    test_args = parse_args()
    device = torch.device(f'cuda:{test_args.device}' if torch.cuda.is_available() else 'cpu')
    
    print(f"--- [Test] Loading Checkpoint: {test_args.checkpoint_path} ---")
    
    if not os.path.exists(test_args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {test_args.checkpoint_path}")
        
    # 1. 加载 Checkpoint
    checkpoint = torch.load(test_args.checkpoint_path, map_location=device)
    train_args = checkpoint['args']        # 恢复训练时的参数
    data_stats = checkpoint['data_stats']  # 恢复训练集的均值方差
    input_dims = checkpoint['input_dims']  # 恢复输入维度
    
    # 强制覆盖数据路径和BatchSize (允许在不同机器上测试)
    train_args.data_path = test_args.data_path
    train_args.batch_size = test_args.batch_size
    train_args.num_workers = 0 
    
    print(f"Restored Args: Tasks={train_args.tasks}, HiddenDim={train_args.hidden_dim}")

    # 2. 数据准备 (只需加载测试集)
    # 注意：这里我们必须重新走一遍 load_and_preprocess_data 来获取 Test ID 
    # 理想情况下，Split 信息应该保存在 CSV 里，否则每次随机 Split 可能导致测试集不一致。
    # 我们假设 CSV 里有 'Split' 列，或者 seed_everything 保证了复现。
    seed_everything(train_args.seed)
    
    modality_dict = {'image': 0}
    data_dict, labels, label_masks, train_ids, valid_ids, test_ids, _, _ = \
        load_and_preprocess_data(train_args, modality_dict)
    
    # 创建 Test Loader
    _, _, test_loader = create_loaders(
        train_args, data_dict, labels, label_masks, train_ids, valid_ids, test_ids
    )

    # 3. 模型初始化与权重加载
    model = FlexAMCOT(train_args, num_modalities=len(modality_dict), input_dims=input_dims)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 4. 推理
    print("Running Inference on Test Set...")
    all_preds = []
    all_targets = []
    all_masks = []

    with torch.no_grad():
        for batch_data, batch_labels, batch_masks, _, batch_observed in test_loader:
            batch_labels = batch_labels.float().to(device)
            batch_masks = batch_masks.float().to(device)
            batch_inputs = {k: v.to(device) for k, v in batch_data.items()}
            batch_observed = batch_observed.to(device)

            preds, _, _ = model(batch_inputs, batch_observed)
            
            all_preds.append(preds)
            all_targets.append(batch_labels)
            all_masks.append(batch_masks)

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    masks = torch.cat(all_masks, dim=0)

    # 5. 全局评估
    global_metrics = compute_metrics(preds, targets, masks, data_stats)
    print("\n" + "="*40)
    print(f"Global Test Metrics (Average across all tasks):")
    print(f"RMSE : {global_metrics['RMSE']:.4f}")
    print(f"nMSE : {global_metrics['nMSE']:.4f}")
    print(f"wR   : {global_metrics['wR']:.4f}")
    print("="*40 + "\n")

    # 6. 分任务详细评估 (Detailed Report)
    # 反归一化用于展示
    mean = data_stats['mean'].to(device)
    std = data_stats['std'].to(device)
    preds_raw = preds * std + mean
    targets_raw = targets * std + mean
    
    num_tasks = len(train_args.tasks)
    num_time = len(train_args.timepoints)
    
    # 重塑 [N, Time * Tasks] -> [N, Time, Tasks]
    # Data.py 的生成顺序是: m06_T1, m06_T2, ..., m12_T1...
    # 所以 View 的时候是 [N, Time, Task]
    
    p_reshaped = preds_raw.view(-1, num_time, num_tasks)
    t_reshaped = targets_raw.view(-1, num_time, num_tasks)
    m_reshaped = masks.view(-1, num_time, num_tasks)
    
    # 构建详细报表
    report_data = []
    
    for t_idx, tp_name in enumerate(train_args.timepoints):
        for k_idx, task_name in enumerate(train_args.tasks):
            p_sub = p_reshaped[:, t_idx, k_idx]
            t_sub = t_reshaped[:, t_idx, k_idx]
            m_sub = m_reshaped[:, t_idx, k_idx]
            
            # 只有 mask > 0 的才算
            valid_mask = m_sub > 0
            if valid_mask.sum() == 0:
                continue
                
            p_val = p_sub[valid_mask]
            t_val = t_sub[valid_mask]
            
            # RMSE
            mse_val = ((p_val - t_val)**2).mean()
            rmse_val = torch.sqrt(mse_val).item()
            
            # nMSE (Var of THIS specific sub-task)
            var_val = torch.var(t_val, unbiased=False)
            nmse_val = (mse_val / (var_val + 1e-8)).item()
            
            # Correlation
            vp_np = p_val.cpu().numpy()
            vt_np = t_val.cpu().numpy()
            if len(vp_np) > 1 and np.std(vp_np) > 1e-9 and np.std(vt_np) > 1e-9:
                corr_val = np.corrcoef(vp_np, vt_np)[0, 1]
            else:
                corr_val = 0.0
                
            report_data.append({
                'Timepoint': tp_name,
                'Task': task_name,
                'RMSE': rmse_val,
                'nMSE': nmse_val,
                'R': corr_val
            })
            
    df_report = pd.DataFrame(report_data)
    print("Detailed Performance per Output:")
    print(df_report.to_string(index=False, float_format="%.4f"))
    print("="*40)
    
    # 可选：保存结果到 CSV
    df_report.to_csv(os.path.join(os.path.dirname(test_args.checkpoint_path), 'test_results.csv'), index=False)
    print(f"Results saved to {os.path.dirname(test_args.checkpoint_path)}/test_results.csv")

if __name__ == '__main__':
    main()