import pandas as pd
import numpy as np
import os  # <--- 1. 必需导入 os 模块

# === 配置 (自动获取当前脚本所在路径) ===
# 获取 step1_clinical.py 文件所在的文件夹绝对路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 使用 os.path.join 拼接路径，这样无论你在哪里运行命令都能找到文件
INPUT_FILE = os.path.join(CURRENT_DIR, 'ADNIMERGE.csv')
OUTPUT_FILE = os.path.join(CURRENT_DIR, 'clinical_scores.csv')

# 增加 APOE4
EXTRA_COLS = ['AGE', 'PTGENDER', 'PTEDUCAT', 'DX_bl', 'APOE4'] 
# 定义目标
TIMEPOINTS = [0, 6, 12, 24] 
SCORES = ['CDRSB', 'MMSE', 'ADAS13']
# =================================

print(f"正在读取文件: {INPUT_FILE}") # 打印一下路径确认

# 下面的代码保持不变...
try:
    df = pd.read_csv(INPUT_FILE, low_memory=False)
except FileNotFoundError:
    print(f"❌ 依然找不到文件！请确认 '{INPUT_FILE}' 路径是否正确。")
    exit()

# 确保 Month 列存在
if 'Month' not in df.columns:
    if 'Month_bl' in df.columns:
        df['Month'] = df['Month_bl']
    else:
        print("⚠️ 警告: 找不到 Month 列，程序退出")
        exit()

results = []
unique_ids = df['PTID'].unique()
print(f"正在扫描 {len(unique_ids)} 个病人...")

count_valid = 0

for ptid in unique_ids:
    pt_data = df[df['PTID'] == ptid]
    
    # 1. 提取基线
    bl_data = pt_data[pt_data['VISCODE'] == 'bl']
    if len(bl_data) == 0:
        bl_data = pt_data[pt_data['Month'] == 0]
        if len(bl_data) == 0:
            continue
            
    bl_row = bl_data.iloc[0]
    
    new_row = {'PTID': ptid}
    for col in EXTRA_COLS:
        if col in bl_row:
            new_row[col] = bl_row[col]
        else:
            new_row[col] = np.nan

    # 2. 提取分数
    has_any_future_score = False
    
    for tp in TIMEPOINTS:
        tp_str = 'bl' if tp == 0 else f'm{tp:02d}'
        
        if tp == 0:
            row = bl_row
        else:
            mask = (pt_data['Month'] >= tp - 2) & (pt_data['Month'] <= tp + 2)
            candidates = pt_data[mask]
            
            if len(candidates) > 0:
                candidates = candidates.copy()
                candidates['diff'] = abs(candidates['Month'] - tp)
                row = candidates.sort_values('diff').iloc[0]
            else:
                row = None
        
        for score in SCORES:
            col_name = f"{score}_{tp_str}"
            val = np.nan
            
            if row is not None and score in row:
                raw_val = row[score]
                val = pd.to_numeric(raw_val, errors='coerce')
            
            new_row[col_name] = val
            
            if tp > 0 and not np.isnan(val):
                has_any_future_score = True

    # 3. 筛选逻辑
    if has_any_future_score:
        results.append(new_row)
        count_valid += 1

df_final = pd.DataFrame(results)
# 填充 APOE4 的缺失值
if 'APOE4' in df_final.columns:
    df_final['APOE4'] = df_final['APOE4'].fillna(0)

df_final.to_csv(OUTPUT_FILE, index=False)
print(f"✅ 临床数据处理完成！样本量提升至: {len(df_final)}")
print(f"文件已保存至: {OUTPUT_FILE}")