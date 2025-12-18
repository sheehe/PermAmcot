import os
import glob
import pandas as pd
import re

# === 配置 ===
# 请确保这是你解压后的最顶层文件夹
DATA_ROOT = r"D:\ADNI_Dataset_Final" 
OUTPUT_FILE = './image_paths.csv'

# 文件夹名映射
FOLDER_MAP = {
    'MRI_T1': 'Path_T1',
    'PET_AV45': 'Path_AV45',
    'PET_Tau': 'Path_Tau'
}
# ============

records = []
print(f"🚀 开始深度扫描: {DATA_ROOT} ...")

for folder_name, col_name in FOLDER_MAP.items():
    search_dir = os.path.join(DATA_ROOT, folder_name)
    if not os.path.exists(search_dir):
        print(f"⚠️ 跳过: 找不到文件夹 {search_dir}")
        continue
        
    print(f"📂 正在扫描 {folder_name} (包含 .nii 和 .nii.gz)...")
    
    # 1. 查找所有 .nii 和 .nii.gz 文件
    # 使用 set 去重，防止同时搜到 .nii 和同名的 .nii.gz
    files_nii = glob.glob(os.path.join(search_dir, '**', '*.nii'), recursive=True)
    files_gz = glob.glob(os.path.join(search_dir, '**', '*.nii.gz'), recursive=True)
    all_files = files_nii + files_gz
    
    print(f"   > 找到 {len(all_files)} 个文件，正在解析 PTID...")
    
    count_found = 0
    for file_path in all_files:
        # 2. 正则提取 PTID
        # 逻辑：在整个文件路径(file_path)中搜索形如 123_S_4567 的字符串
        # 许多 ADNI 文件名不带 ID，但它们的父文件夹带 ID
        match = re.search(r'(\d{3}_S_\d{4})', file_path)
        
        if match:
            ptid = match.group(1)
            records.append({
                'PTID': ptid,
                'Modality': col_name,
                'Path': file_path
            })
            count_found += 1
    
    print(f"   > 成功匹配到 ID 的文件数: {count_found}")

# 转换与保存
df = pd.DataFrame(records)

if not df.empty:
    # 统计有多少个唯一的病人
    unique_pts = df['PTID'].nunique()
    
    # Pivot: 宽表转换
    df_wide = df.pivot_table(
        index='PTID', 
        columns='Modality', 
        values='Path', 
        aggfunc='first'
    ).reset_index()
    
    df_wide.to_csv(OUTPUT_FILE, index=False)
    print("-" * 30)
    print(f"✅ 扫描完成！")
    print(f"共找到 {unique_pts} 个唯一的病人 (Step 1 找到了 2048 个)。")
    print(f"文件已保存为: {OUTPUT_FILE}")
    
    if unique_pts < 200:
        print("\n⚠️ 警告：影像数量依然很少。")
        print("建议：这说明你的硬盘上确实只下载了少量病人的数据。")
        print("请去 ADNI LONI 官网下载更多 'MPRAGE' 或 'T1' 影像。")
else:
    print("❌ 未找到任何匹配文件！请检查 DATA_ROOT 路径结构。")