import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os  # <--- 必须导入 os

# === 配置 (自动获取当前脚本所在路径) ===
# 获取 step3_merge.py 所在的文件夹路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 使用 os.path.join 拼接路径
CLINICAL_FILE = os.path.join(CURRENT_DIR, 'clinical_scores.csv')
IMAGE_FILE = os.path.join(CURRENT_DIR, 'image_paths.csv')
OUTPUT_FILE = os.path.join(CURRENT_DIR, './ADNI_Master_Dataset.csv')
# ============

def main():
    print("--- Step 3: 合并与划分数据 ---")
    
    # 1. 读取文件
    print("1. 读取 CSV 文件...")
    try:
        df_scores = pd.read_csv(CLINICAL_FILE)
        df_images = pd.read_csv(IMAGE_FILE)
    except FileNotFoundError as e:
        print(f"❌ 错误: 找不到文件 {e.filename}。请先运行 step1 和 step2。")
        return

    # 2. 合并数据 (Inner Join)
    # 只有同时存在于 step1 (临床有效) 和 step2 (有影像) 的 PTID 才会被保留
    print("2. 合并临床信息与影像路径...")
    df_master = pd.merge(df_images, df_scores, on='PTID', how='inner')
    
    # 去重：防止 step2 中同一个 PTID 产生了多行导致数据膨胀
    # 假设我们只取每个病人的一条记录
    if df_master.duplicated(subset=['PTID']).any():
        print(f"   ⚠️ 检测到重复 PTID，保留第一条记录。")
        df_master = df_master.drop_duplicates(subset=['PTID'], keep='first')

    # 3. 筛选规则
    print("3. 执行筛选规则...")
    initial_len = len(df_master)
    
    # 规则 A: 必须有 Path_T1
    if 'Path_T1' in df_master.columns:
        df_master = df_master.dropna(subset=['Path_T1'])
    else:
        print("❌ 严重错误：image_paths.csv 中缺少 'Path_T1' 列！")
        return

    # 规则 B: 确保 Path_AV45 和 Path_Tau 列存在 (可选模态)
    # 如果 CSV 里没有这两列，或者某些行是 NaN，保持原样即可
    for col in ['Path_AV45', 'Path_Tau']:
        if col not in df_master.columns:
            print(f"   提示: 缺少 {col} 列，已自动补充为 None (视为缺失模态)。")
            df_master[col] = None

    # 4. 数据统计
    final_len = len(df_master)
    print("-" * 30)
    print(f"数据筛选统计:")
    print(f"  初始合并数量: {initial_len}")
    print(f"  剔除无T1后数量: {final_len}")
    print("-" * 30)
    
    if final_len == 0:
        print("❌ 错误：筛选后样本量为 0！请检查 step2 是否正确提取了 T1 路径。")
        return

    # 统计模态缺失情况
    n_av45 = df_master['Path_AV45'].notna().sum()
    n_tau = df_master['Path_Tau'].notna().sum()
    n_full = df_master.dropna(subset=['Path_T1', 'Path_AV45', 'Path_Tau']).shape[0]

    print(f"最终样本概况 (Total: {final_len}):")
    print(f"  - 拥有 AV45 PET: {n_av45} ({n_av45/final_len:.1%})")
    print(f"  - 拥有 Tau PET:  {n_tau} ({n_tau/final_len:.1%})")
    print(f"  - 三模态齐全:    {n_full} ({n_full/final_len:.1%})")
    print("-" * 30)

    # 5. 数据集划分 (Train/Val/Test)
    # 目标比例: Train 70%, Val 15%, Test 15%
    print("4. 划分数据集 (Train/Val/Test)...")
    
    # 辅助列：用于分层的类别标签 (DX_bl)
    # 如果 DX_bl 有缺失，填为 'Unknown' 以免报错
    if 'DX_bl' in df_master.columns:
        df_master['DX_bl'] = df_master['DX_bl'].fillna('Unknown')
        stratify_col = df_master['DX_bl']
    else:
        stratify_col = None
        print("   ⚠️ 未找到 DX_bl 列，将使用随机划分。")

    try:
        # 第一刀：切出 Test (15%)
        # 剩余 85% 留给 Train+Val
        train_val, test = train_test_split(
            df_master, 
            test_size=0.15, 
            random_state=42, 
            stratify=stratify_col
        )
        
        # 第二刀：从 Train+Val 中切出 Val
        # Val 占总数的 15%，即占 (Train+Val) 的 15/85 ≈ 0.1765
        # 重新获取 stratify 列 (因为 train_val 是切片)
        stratify_col_2 = train_val['DX_bl'] if stratify_col is not None else None
        
        train, val = train_test_split(
            train_val,
            test_size=0.17647, 
            random_state=42,
            stratify=stratify_col_2
        )
        print("   ✅ 成功执行分层划分 (Stratified Split)。")

    except ValueError as e:
        print(f"   ⚠️ 分层划分失败 (可能是某类样本太少): {e}")
        print("   🔄 回退到随机划分 (Random Split)。")
        
        # 回退逻辑：不带 stratify 参数
        train_val, test = train_test_split(df_master, test_size=0.15, random_state=42)
        train, val = train_test_split(train_val, test_size=0.17647, random_state=42)

    # 6. 打标签并保存
    df_master['Split'] = 'discard' # 默认值，理论上不会保留
    df_master.loc[train.index, 'Split'] = 'train'
    df_master.loc[val.index, 'Split'] = 'val'
    df_master.loc[test.index, 'Split'] = 'test'

    # 保存
    df_master.to_csv(OUTPUT_FILE, index=False)
    
    print("-" * 30)
    print(f"划分结果:")
    print(df_master['Split'].value_counts())
    print("-" * 30)
    print(f"🎉 处理完成！最终文件已保存为: {OUTPUT_FILE}")
    print("后续步骤：请运行 main_flex_amcot.py 开始训练。")

if __name__ == '__main__':
    main()