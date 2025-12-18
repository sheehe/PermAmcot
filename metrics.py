import torch
import numpy as np

def compute_metrics(preds, targets, masks, data_stats=None):
    """
    计算 RMSE, nMSE, wR (Pearson Correlation)。
    支持反归一化 (如果提供了 data_stats)。
    
    preds, targets, masks: [N, Total_Outputs]
    """
    results = {}
    
    # 1. 反归一化 (如果在 Normalized 空间计算 nMSE 会不准，通常建议在原始空间计算)
    if data_stats is not None:
        mean = data_stats['mean'].to(preds.device)
        std = data_stats['std'].to(preds.device)
        preds_raw = preds * std + mean
        targets_raw = targets * std + mean
    else:
        preds_raw = preds
        targets_raw = targets

    # 确保不计算 Mask=0 (缺失) 的部分
    # 展平以便统一计算 Global Metrics，或者按列计算 Task Metrics
    # 这里我们计算 Global 的平均指标
    
    # --- RMSE ---
    diff = (preds_raw - targets_raw) ** 2
    mse = (diff * masks).sum() / (masks.sum() + 1e-8)
    rmse = torch.sqrt(mse).item()
    results['RMSE'] = rmse
    
    # --- nMSE (Normalized MSE) ---
    # nMSE = MSE / Var(Target). 衡量预测误差相对于数据本身波动的大小。
    # 计算 Target 的方差 (仅针对有效 Mask 的数据)
    target_mean = (targets_raw * masks).sum() / (masks.sum() + 1e-8)
    target_var = (((targets_raw - target_mean) ** 2) * masks).sum() / (masks.sum() + 1e-8)
    
    nmse = mse / (target_var + 1e-8)
    results['nMSE'] = nmse.item()
    
    # --- wR (Weighted R / Pearson Correlation) ---
    # 计算预测值和真实值的相关系数
    # 由于存在 Mask，我们需要逐个任务(列)计算，然后取平均
    num_tasks = preds.shape[1]
    correlations = []
    
    for i in range(num_tasks):
        p_col = preds_raw[:, i]
        t_col = targets_raw[:, i]
        m_col = masks[:, i].bool()
        
        # 只取有效值
        valid_p = p_col[m_col]
        valid_t = t_col[m_col]
        
        if len(valid_p) > 1:
            # 转换为 numpy 计算 corrcoef
            vp_np = valid_p.detach().cpu().numpy()
            vt_np = valid_t.detach().cpu().numpy()
            
            # 避免标准差为0导致的 NaN
            if np.std(vp_np) > 1e-9 and np.std(vt_np) > 1e-9:
                corr = np.corrcoef(vp_np, vt_np)[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
                else:
                    correlations.append(0.0)
            else:
                correlations.append(0.0)
    
    if len(correlations) > 0:
        avg_r = sum(correlations) / len(correlations)
    else:
        avg_r = 0.0
        
    results['wR'] = avg_r # 这里 wR 指代平均 Pearson R
    
    return results