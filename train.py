import os
import torch
import numpy as np
import argparse
import pandas as pd
import random
from tqdm import trange

# 引入自定义模块
from models_flex_amcot import FlexAMCOT
from amcot import AMCOTManager
from data import load_and_preprocess_data, create_loaders
from utils import seed_everything
from metrics import compute_metrics 

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    parser = argparse.ArgumentParser(description='Flex-AMCOT Training & Testing')
    
    # 基础配置
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_dir', type=str, default='./saves')
    
    # 数据配置
    parser.add_argument('--data_path', type=str, default='./ADNI_Master_Dataset.csv')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=0)
    
    # 任务配置
    parser.add_argument('--tasks', nargs='+', default=['CDRSB', 'MMSE', 'ADAS13'])
    parser.add_argument('--timepoints', nargs='+', default=['m06', 'm12', 'm24'])
    
    # 模型架构配置
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--patch_size', type=int, default=16, help="3D Patch Size") 
    parser.add_argument('--num_experts', type=int, default=8)
    parser.add_argument('--top_k', type=int, default=2)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers_fus', type=int, default=2)
    
    # 优化参数
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--train_epochs', type=int, default=50)
    parser.add_argument('--gate_loss_weight', type=float, default=0.01)
    
    # AMCOT 正则化参数
    parser.add_argument('--lambda_1', type=float, default=0.01)
    parser.add_argument('--lambda_2', type=float, default=0.01)
    parser.add_argument('--lambda_3', type=float, default=0.1)
    
    return parser.parse_args()

def masked_mse_loss(preds, targets, masks):
    """只计算有标签数据的 MSE 损失"""
    diff = (preds - targets) ** 2
    masked_diff = diff * masks
    loss = masked_diff.sum() / (masks.sum() + 1e-8)
    return loss

def run_inference(model, loader, device):
    """推理通用函数"""
    model.eval()
    all_preds = []
    all_targets = []
    all_masks = []

    with torch.no_grad():
        for batch_data, batch_labels, batch_masks, _, batch_observed in loader:
            batch_labels = batch_labels.float().to(device)
            batch_masks = batch_masks.float().to(device)
            batch_inputs = {k: v.to(device) for k, v in batch_data.items()}
            batch_observed = batch_observed.to(device)

            preds, _, _ = model(batch_inputs, batch_observed)
            
            all_preds.append(preds)
            all_targets.append(batch_labels)
            all_masks.append(batch_masks)

    return torch.cat(all_preds, dim=0), torch.cat(all_targets, dim=0), torch.cat(all_masks, dim=0)

def generate_detailed_report(preds, targets, masks, args, data_stats, device):
    """生成详细的每个时间点、每个任务的评估报告"""
    # 反归一化
    mean = data_stats['mean'].to(device)
    std = data_stats['std'].to(device)
    preds_raw = preds * std + mean
    targets_raw = targets * std + mean
    
    num_tasks = len(args.tasks)
    num_time = len(args.timepoints)
    
    # 重塑 [N, Time * Tasks] -> [N, Time, Tasks]
    p_reshaped = preds_raw.view(-1, num_time, num_tasks)
    t_reshaped = targets_raw.view(-1, num_time, num_tasks)
    m_reshaped = masks.view(-1, num_time, num_tasks)
    
    report_data = []
    
    for t_idx, tp_name in enumerate(args.timepoints):
        for k_idx, task_name in enumerate(args.tasks):
            p_sub = p_reshaped[:, t_idx, k_idx]
            t_sub = t_reshaped[:, t_idx, k_idx]
            m_sub = m_reshaped[:, t_idx, k_idx]
            
            valid_mask = m_sub > 0
            if valid_mask.sum() == 0:
                continue
                
            p_val = p_sub[valid_mask]
            t_val = t_sub[valid_mask]
            
            # Metrics
            mse_val = ((p_val - t_val)**2).mean()
            rmse_val = torch.sqrt(mse_val).item()
            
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
            
    return pd.DataFrame(report_data)

def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*50}")
    print(f"🚀 Flex-AMCOT 启动 | 设备: {device}")
    print(f"{'='*50}")
    
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    # 1. 数据加载与预处理
    modality_dict = {'image': 0, 'clinical': 1} 
    data_dict, labels, label_masks, train_ids, valid_ids, test_ids, input_dims, data_stats = \
        load_and_preprocess_data(args, modality_dict)
    
    print(f"📊 输入维度: {input_dims}")
    
    # 获取三个 Loader
    train_loader, val_loader, test_loader = create_loaders(
        args, data_dict, labels, label_masks, train_ids, valid_ids, test_ids
    )

    args.num_tasks = len(args.tasks)
    args.num_timepoints = len(args.timepoints)

    # 2. AMCOT 矩阵生成
    print("🔄 生成 AMCOT 关系矩阵...")
    amcot_manager = AMCOTManager(args.num_tasks, args.num_timepoints, device)
    try:
        amcot_manager.generate_relation_matrix(train_loader)
    except ValueError as e:
        print(f"⚠️ 警告: {e}")

    # 3. 模型初始化
    model = FlexAMCOT(args, num_modalities=len(data_dict), input_dims=input_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.train_epochs)
    
    # 4. 训练循环
    print(f"\n🏋️ 开始训练 (共 {args.train_epochs} 轮)...")
    best_val_rmse = float('inf')
    best_model_path = os.path.join(args.save_dir, 'best_flex_amcot.pth')
    
    epochs_pbar = trange(args.train_epochs, desc="训练进度", unit="epoch")

    for epoch in epochs_pbar:
        model.train()
        train_loss_epoch = 0
        
        for batch_data, batch_labels, batch_masks, _, batch_observed in train_loader:
            batch_labels = batch_labels.float().to(device)
            batch_masks = batch_masks.float().to(device)
            batch_inputs = {k: v.to(device) for k, v in batch_data.items()}
            batch_observed = batch_observed.to(device)

            preds, aux_loss, W = model(batch_inputs, batch_observed)
            
            task_loss = masked_mse_loss(preds, batch_labels, batch_masks)
            reg_loss = amcot_manager.compute_penalty(W.t(), args.lambda_1, args.lambda_2, args.lambda_3)
            
            loss = task_loss + args.gate_loss_weight * aux_loss + reg_loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_epoch += loss.item()

        scheduler.step()
        
        # 验证
        preds_val, targets_val, masks_val = run_inference(model, val_loader, device)
        val_metrics = compute_metrics(preds_val, targets_val, masks_val, data_stats)
        
        # 保存最佳模型
        if val_metrics['RMSE'] < best_val_rmse:
            best_val_rmse = val_metrics['RMSE']
            torch.save({
                'model_state_dict': model.state_dict(),
                'args': args,            
                'data_stats': data_stats, 
                'input_dims': input_dims  
            }, best_model_path)
            
        epochs_pbar.set_postfix({
            'Loss': f"{train_loss_epoch/len(train_loader):.2f}", 
            'vRMSE': f"{val_metrics['RMSE']:.2f}",
            'vR': f"{val_metrics['wR']:.2f}"
        })

    print(f"\n✅ 训练完成! 最佳验证集 RMSE: {best_val_rmse:.4f}")
    
    # ==========================================
    # 5. 测试阶段 (无需重新加载数据)
    # ==========================================
    print(f"\n{'='*50}")
    print("🧪 开始测试评估 (加载最佳模型权重)...")
    print(f"{'='*50}")
    
    # 加载最佳权重
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 运行推理
    preds_test, targets_test, masks_test = run_inference(model, test_loader, device)
    
    # 全局指标
    global_metrics = compute_metrics(preds_test, targets_test, masks_test, data_stats)
    print(f"\n🏆 [测试集全局指标]")
    print(f"RMSE : {global_metrics['RMSE']:.4f}")
    print(f"nMSE : {global_metrics['nMSE']:.4f}")
    print(f"wR   : {global_metrics['wR']:.4f} (相关系数)")
    
    # 生成详细报表
    df_report = generate_detailed_report(preds_test, targets_test, masks_test, args, data_stats, device)
    
    print("\n📄 [分任务详细报表]")
    print(df_report.to_string(index=False, float_format="%.4f"))
    
    # 保存结果
    csv_save_path = os.path.join(args.save_dir, 'test_results.csv')
    df_report.to_csv(csv_save_path, index=False)
    print(f"\n💾 详细结果已保存至: {csv_save_path}")

if __name__ == '__main__':
    main()