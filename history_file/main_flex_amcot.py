import os
import torch
import numpy as np
import argparse
import random
from tqdm import trange
from copy import deepcopy

# 引入自定义模块
from models_flex_amcot import FlexAMCOT
from amcot import AMCOTManager
from data import load_and_preprocess_data, create_loaders
from utils import seed_everything # 如果没有 utils.py，请把这行注释掉，用下面的 seed_everything 函数

# ==========================================
# [修复] 添加 str2bool 工具函数
# ==========================================
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

# 如果没有 utils.py，使用这个简单的随机种子函数
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

def parse_args():
    parser = argparse.ArgumentParser(description='Flex-AMCOT Training Script')
    
    # 基础配置
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_dir', type=str, default='./saves')
    
    # 数据相关
    parser.add_argument('--data_path', type=str, default='./ADNI_Master_Dataset.csv', 
                        help='Path to the integrated CSV file')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=0) # Windows下设为0通常更稳定，Linux可设为4
    
    # [修复] 使用 str2bool 解析布尔值
    parser.add_argument('--preprocessed', type=str2bool, default=False, 
                        help='If False, uses CNN for MRI. If True, expects vectors.')
    
    # AMCOT 任务配置
    parser.add_argument('--tasks', nargs='+', default=['CDRSB', 'MMSE', 'ADAS13'], 
                        help='List of cognitive tasks')
    parser.add_argument('--timepoints', nargs='+', default=['m06', 'm12', 'm24'], 
                        help='List of future timepoints')
    
    # 模型超参数
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_patches', type=int, default=16) 
    parser.add_argument('--num_experts', type=int, default=8)
    parser.add_argument('--top_k', type=int, default=2)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers_fus', type=int, default=1)
    
    # 训练超参数
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--train_epochs', type=int, default=50)
    parser.add_argument('--gate_loss_weight', type=float, default=0.01)
    
    # AMCOT 正则化参数
    parser.add_argument('--lambda_1', type=float, default=0.01)
    parser.add_argument('--lambda_2', type=float, default=0.01)
    parser.add_argument('--lambda_3', type=float, default=0.1)
    
    return parser.parse_args()

def masked_mse_loss(preds, targets, masks):
    """
    计算 MSE Loss，但忽略掩码为 0 (缺失) 的数据
    """
    diff = (preds - targets) ** 2
    masked_diff = diff * masks
    loss = masked_diff.sum() / (masks.sum() + 1e-8)
    return loss

# [修改] 增加 data_stats 参数用于反归一化
def evaluate(model, loader, device, num_tasks, num_timepoints, data_stats=None):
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

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    masks = torch.cat(all_masks, dim=0)
    
    # [关键步骤] 反归一化：变回原始分数 (0-85, 0-30 等)
    if data_stats is not None:
        mean = data_stats['mean'].to(device)
        std = data_stats['std'].to(device)
        # Preds = Preds_Norm * Std + Mean
        preds = preds * std + mean
        targets = targets * std + mean
        # 注意：Loss计算时我们不需要反归一化，但RMSE评估时我们需要真实的物理意义

    # 1. 计算总 RMSE (此时是真实刻度的误差)
    mse = masked_mse_loss(preds, targets, masks)
    rmse = torch.sqrt(mse).item()
    
    return rmse

def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    
    print(f"--- Running Flex-AMCOT on {device} ---")
    print(f"Data: {args.data_path}")
    print(f"Preprocessed Mode: {args.preprocessed}") 

    # 1. 数据准备
    modality_dict = {'image': 0} 
    
    # [修改] 接收 data_stats
    data_dict, labels, label_masks, train_ids, valid_ids, test_ids, input_dims, data_stats = \
        load_and_preprocess_data(args, modality_dict)
    
    # [重要] 如果 args.preprocessed 为 False，说明我们要用 CNN 处理原始图像
    # 此时 input_dims['image'] 实际上是 CNN 输出的特征维度 (即 args.hidden_dim)
    # 而不是原始图像的像素数。我们需要手动修正这个维度，否则 PatchEmbeddings 会出错。
    if not args.preprocessed:
        input_dims['image'] = args.hidden_dim
    
    train_loader, val_loader, test_loader = create_loaders(
        args, data_dict, labels, label_masks, train_ids, valid_ids, test_ids
    )

    num_tasks = len(args.tasks)
    num_timepoints = len(args.timepoints)
    args.num_tasks = num_tasks
    args.num_timepoints = num_timepoints

    # 2. AMCOT 初始化
    amcot_manager = AMCOTManager(num_tasks, num_timepoints, device)
    try:
        amcot_manager.generate_relation_matrix(train_loader)
    except ValueError as e:
        print(f"Warning: {e}. Training will verify if this persists.")

    # 3. 模型初始化
    # 注意：这里传入修正后的 input_dims
    model = FlexAMCOT(args, num_modalities=len(modality_dict), input_dims=input_dims).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # 4. 训练循环
    best_val_rmse = float('inf')
    
    # 创建保存目录
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

# [优化] 使用 tqdm 对象，手动控制显示信息
    epochs_pbar = trange(args.train_epochs, desc="Training", unit="epoch")

    for epoch in epochs_pbar:
        model.train()
        train_loss_epoch = 0
        task_loss_epoch = 0
        reg_loss_epoch = 0
        
        for batch_data, batch_labels, batch_masks, _, batch_observed in train_loader:
            batch_labels = batch_labels.float().to(device)
            batch_masks = batch_masks.float().to(device)
            batch_inputs = {k: v.to(device) for k, v in batch_data.items()}
            batch_observed = batch_observed.to(device)

            # Forward
            preds, aux_loss, W = model(batch_inputs, batch_observed)
            
            # Loss
            task_loss = masked_mse_loss(preds, batch_labels, batch_masks)
            
            reg_loss = amcot_manager.compute_penalty(
                W.t(), args.lambda_1, args.lambda_2, args.lambda_3
            )
            
            loss = task_loss + args.gate_loss_weight * aux_loss + reg_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss_epoch += loss.item()
            task_loss_epoch += task_loss.item()
            reg_loss_epoch += reg_loss.item()

        avg_train_loss = train_loss_epoch / len(train_loader)
        avg_task_loss = task_loss_epoch / len(train_loader)
        
        # 5. 验证
        val_rmse = evaluate(model, val_loader, device, num_tasks, num_timepoints, data_stats)
        
        # [优化] 更新进度条后缀，固定在一行显示
        epochs_pbar.set_postfix({
            'Loss': f"{avg_train_loss:.3f}", 
            'Task': f"{avg_task_loss:.3f}",
            'Val RMSE': f"{val_rmse:.3f}"
        })
        
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            save_path = os.path.join(args.save_dir, 'best_flex_amcot.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_rmse': best_val_rmse,
                'R_matrix': amcot_manager.R
            }, save_path)
            # 可选：如果打破记录想提示，可以用 tqdm.write，不会破坏进度条
            # epochs_pbar.write(f"  [New Best] RMSE: {best_val_rmse:.4f}")

    # 6. 测试
    print("\n--- Starting Testing ---")
    if os.path.exists(os.path.join(args.save_dir, 'best_flex_amcot.pth')):
        checkpoint = torch.load(os.path.join(args.save_dir, 'best_flex_amcot.pth'))
        model.load_state_dict(checkpoint['model_state_dict'])
    
    test_rmse = evaluate(model, test_loader, device, num_tasks, num_timepoints)
    # 重新编写一个详细的 Test Evaluation
# 重新编写一个详细的 Test Evaluation
    model.eval()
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

    # [新增] 反归一化
    if data_stats is not None:
        mean = data_stats['mean'].to(device)
        std = data_stats['std'].to(device)
        preds = preds * std + mean
        targets = targets * std + mean

    # 1. 总 RMSE
    total_mse = masked_mse_loss(preds, targets, masks)
    print(f"Final Test RMSE (Total): {torch.sqrt(total_mse):.4f}")

    # 2. 分任务 RMSE
    p_r = preds.view(-1, num_timepoints, num_tasks)
    t_r = targets.view(-1, num_timepoints, num_tasks)
    m_r = masks.view(-1, num_timepoints, num_tasks)
    
    task_names = args.tasks 
    print("-" * 30)
    print(f"{'Task':<10} | {'RMSE':<10}")
    print("-" * 30)
    
    for i, name in enumerate(task_names):
        p_task = p_r[:, :, i]
        t_task = t_r[:, :, i]
        m_task = m_r[:, :, i]
        
        mse_task = ((p_task - t_task)**2 * m_task).sum() / (m_task.sum() + 1e-8)
        rmse_task = torch.sqrt(mse_task).item()
        print(f"{name:<10} | {rmse_task:.4f}")
    print("-" * 30)

if __name__ == '__main__':
    main()