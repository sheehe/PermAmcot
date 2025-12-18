import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from scipy.ndimage import zoom
import os

# ==========================================
# 1. Dataset 类 (支持 Image + Clinical)
# ==========================================
class MultiModalDataset(Dataset):
    def __init__(self, data_dict, labels, label_masks, ids, transforms=None):
        """
        data_dict: 包含 'image', 'clinical' 等键
        labels: [N, Output_Dim]
        label_masks: [N, Output_Dim]
        ids: 数据集划分后的索引列表
        """
        # 根据 ids 筛选数据
        self.data_dict = {k: v[ids] for k, v in data_dict.items()}
        self.labels = labels[ids]
        self.label_masks = label_masks[ids]
        self.ids = ids
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sample_data = {}
        
        # 1. 加载模态数据
        for modality, data in self.data_dict.items():
            mod_data = data[idx] 
            # 转换为 Tensor
            if not isinstance(mod_data, torch.Tensor):
                mod_data = torch.tensor(mod_data, dtype=torch.float32)
            sample_data[modality] = mod_data

        # 2. 获取标签和掩码
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        label_mask = torch.tensor(self.label_masks[idx], dtype=torch.float32)

        # 3. 构造 Flex-MoE 所需的辅助变量
        # observed_mask: [N_modalities] (例如: [1, 1, 0, 0] 表示有 Image 和 Clinical)
        # 这里的顺序由 load_and_preprocess_data 中的 modality_dict 决定
        # 假设顺序是 ['image', 'clinical']
        observed = torch.zeros(4, dtype=torch.bool) # 预留4个位置
        
        # 检查当前样本各模态是否存在 (这里简化逻辑：如果数据非空/非全0则认为存在)
        # 对于 Clinical，如果有数据就算存在；对于 Image，如果不是 dummy_img 就算存在
        # 在本代码中，预处理阶段已经处理了缺失，所以这里默认 ids 里的都有数据
        # 实际项目中应根据具体缺失情况动态赋值
        observed[0] = 1 # Image
        observed[1] = 1 # Clinical (基线数据我们强制填补了，所以认为永远存在)

        # Modality Combination Index (用于 Flex-MoE 的 S-Router)
        # 简单起见，Full Modality = 0
        mc = 0 

        return sample_data, label, label_mask, mc, observed

# ==========================================
# 2. Collate Function (堆叠 Batch)
# ==========================================
def collate_fn(batch):
    sample_list, labels, label_masks, mcs, observeds = zip(*batch)
    
    collated_data = {}
    keys = sample_list[0].keys()
    for key in keys:
        collated_data[key] = torch.stack([s[key] for s in sample_list])
    
    labels = torch.stack(labels)
    label_masks = torch.stack(label_masks)
    mcs = torch.tensor(mcs, dtype=torch.long)
    observeds = torch.stack(observeds)
    
    return collated_data, labels, label_masks, mcs, observeds

# ==========================================
# 3. 核心数据处理函数 (重写重点)
# ==========================================
def load_and_preprocess_data(args, modality_dict):
    """
    加载 MRI 图像 和 Clinical 基线数据。
    """
    csv_path = args.data_path
    print(f"Loading data from {csv_path}...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at {csv_path}")

    df = pd.read_csv(csv_path)
    
    # ---------------------------------------------------------
    # A. 准备 Target Labels (预测目标: m06, m12, m24...)
    # ---------------------------------------------------------
    target_cols = []
    tasks = args.tasks if isinstance(args.tasks, list) else ['CDRSB', 'MMSE', 'ADAS13']
    timepoints = args.timepoints if isinstance(args.timepoints, list) else ['m06', 'm12', 'm24']
    
    for tp in timepoints:
        for task in tasks:
            col_name = f"{task}_{tp}" # e.g. CDRSB_m06
            target_cols.append(col_name)
            if col_name not in df.columns:
                print(f"Warning: Target column {col_name} missing, filling with NaN")
                df[col_name] = np.nan
    
    labels_df = df[target_cols]
    label_masks = (~labels_df.isna()).astype(int).values
    labels = labels_df.fillna(0.0).values # 缺失处填0，由mask控制不计算loss

    # ---------------------------------------------------------
    # B. 准备 Clinical Input Features (基线分数 + 人口学) - [关键新增]
    # ---------------------------------------------------------
    print("Processing Clinical Baseline Features...")
    
    # 1. 必须包含的基线认知分数 (Input)
    # 假设 CSV 中基线列名为: CDRSB_bl, MMSE_bl, ADAS13_bl
    baseline_cols = [f"{task}_bl" for task in tasks] 
    
    # 2. 必须包含的人口学/基因信息
    # 即使 CSV 列名不同，请在此处修改映射
    demo_cols = ['AGE', 'PTGENDER', 'PTEDUCAT', 'APOE4'] 
    
    # 检查列是否存在
    clinical_feature_cols = []
    for c in baseline_cols + demo_cols:
        if c in df.columns:
            clinical_feature_cols.append(c)
        else:
            print(f"⚠️ Warning: Critical clinical feature '{c}' missing in CSV! Model performance will suffer.")
    
    # 提取 Clinical 数据
    clin_df = df[clinical_feature_cols].copy()
    
    # --- 简单的清洗与数值化 ---
    # 性别转数值: Female/Male -> 0/1
    if 'PTGENDER' in clin_df.columns:
        clin_df['PTGENDER'] = clin_df['PTGENDER'].map({'Female': 0, 'Male': 1, 'F': 0, 'M': 1})
        # 填补性别缺失 (众数)
        mode_gender = clin_df['PTGENDER'].mode()[0]
        clin_df['PTGENDER'] = clin_df['PTGENDER'].fillna(mode_gender)

    # 强制转为 float
    clin_df = clin_df.apply(pd.to_numeric, errors='coerce')
    
    # 填补 Clinical 特征的缺失值 (使用均值填充)
    # 注意：这只是为了保证 Input 不报错。Flex-MoE 的 Missing Bank 是更高级的处理，
    # 但作为 Baseline 特征，均值填充是标准做法。
    clin_mean = clin_df.mean()
    clin_df = clin_df.fillna(clin_mean)
    clin_df = clin_df.fillna(0) # 以防万一全是NaN
    
    # Z-score 归一化 Clinical Features
    clin_std = clin_df.std()
    clin_std[clin_std == 0] = 1.0 # 防止除0
    clin_df = (clin_df - clin_mean) / clin_std
    
    clinical_data = clin_df.values.astype(np.float32) # [N, Num_Clin_Features]
    print(f"Clinical Data Shape: {clinical_data.shape}")

    # ---------------------------------------------------------
    # C. Label Z-score Normalization (保持不变)
    # ---------------------------------------------------------
    if 'Split' in df.columns:
        train_indices = np.where(df['Split'] == 'train')[0]
    else:
        train_indices = np.arange(int(len(df) * 0.8))

    n_targets = labels.shape[1]
    label_mean = np.zeros(n_targets, dtype=np.float32)
    label_std = np.ones(n_targets, dtype=np.float32)
    
    train_vals = labels[train_indices]
    train_masks = label_masks[train_indices]
    
    for i in range(n_targets):
        valid_data = train_vals[:, i][train_masks[:, i] == 1]
        if len(valid_data) > 1:
            label_mean[i] = valid_data.mean()
            label_std[i] = valid_data.std() + 1e-8
            
    labels = (labels - label_mean) / label_std
    labels = labels * label_masks
    data_stats = {'mean': torch.tensor(label_mean), 'std': torch.tensor(label_std)}

    # ---------------------------------------------------------
    # D. Image Processing (保持不变，但增加异常处理)
    # ---------------------------------------------------------
    image_list = []
    print("Loading MRI images...")
    target_shape = (96, 96, 96)
    
    for idx, row in df.iterrows():
        # 如果是测试调试，为了快，可以只加载部分数据，这里默认全部加载
        path = str(row.get('Path_T1', '')).strip()
        try:
            if not os.path.exists(path):
                raise FileNotFoundError
            nii = nib.load(path)
            img = nii.get_fdata()
            img = np.nan_to_num(img)
            # Normalize
            if img.std() > 1e-5: img = (img - img.mean()) / img.std()
            else: img = img - img.mean()
            # Resize
            scale = [t / s for t, s in zip(target_shape, img.shape)]
            img = zoom(img, scale, order=1)
            image_list.append(img[np.newaxis, ...])
        except:
            # print(f"Warning: Image load failed for idx {idx}, using zeros.")
            image_list.append(np.zeros((1, *target_shape), dtype=np.float32))
            label_masks[idx, :] = 0 # 图像坏了也不计算Loss

    image_data = np.array(image_list, dtype=np.float32)
    print(f"Image Data Shape: {image_data.shape}")

    # ---------------------------------------------------------
    # E. Pack Data & Split
    # ---------------------------------------------------------
    # 现在 data_dict 有两个模态
    data_dict = {
        'image': image_data,
        'clinical': clinical_data
    }
    
    # 记录维度信息，传给模型
    input_dims = {
        'image': 128, # 这里只是个占位，实际上由 PatchEmbed 决定
        'clinical': clinical_data.shape[1] # 自动获取 Clinical 特征数量
    }

    all_indices = np.arange(len(df))
    if 'Split' in df.columns:
        train_ids = all_indices[df['Split'] == 'train']
        valid_ids = all_indices[df['Split'] == 'val']
        test_ids = all_indices[df['Split'] == 'test']
    else:
        np.random.shuffle(all_indices)
        n = len(all_indices)
        train_ids = all_indices[:int(0.8*n)]
        valid_ids = all_indices[int(0.8*n):int(0.9*n)]
        test_ids = all_indices[int(0.9*n):]

    return data_dict, labels, label_masks, train_ids, valid_ids, test_ids, input_dims, data_stats

# ==========================================
# 4. Create Loaders (保持不变)
# ==========================================
def create_loaders(args, data_dict, labels, label_masks, train_ids, valid_ids, test_ids):
    train_dataset = MultiModalDataset(data_dict, labels, label_masks, train_ids)
    valid_dataset = MultiModalDataset(data_dict, labels, label_masks, valid_ids)
    test_dataset = MultiModalDataset(data_dict, labels, label_masks, test_ids)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers)
    
    return train_loader, val_loader, test_loader