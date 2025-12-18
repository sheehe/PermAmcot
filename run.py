import os
import sys
import subprocess

def run_full_pipeline():
    """
    Flex-AMCOT 启动脚本 (中文版)
    功能：直接调用 train.py 完成 训练 + 自动测试
    """
    # ================= 1. 全局配置区域 =================
    # 路径配置
    data_path = "./process_dataset/ADNI_Master_Dataset.csv"
    save_dir = "./saves"  # 模型保存路径
    
    # 训练参数
    batch_size = "8"
    epochs = "50"
    lr = "0.0001"
    
    # 模型参数
    patch_size = "16" # 3D Patch 大小
    
    # AMCOT 超参数
    lambda_1 = "0.01" # L1 稀疏性
    lambda_2 = "0.01" # L2,1 分组特征
    lambda_3 = "0.1"  # 结构化正则
    
    # 任务配置 (必须与CSV列名对应)
    tasks = ["CDRSB", "MMSE", "ADAS13"]
    timepoints = ["m06", "m12", "m24"]

    # ================= 2. 启动流程 =================
    print("\n" + "="*60)
    print("🚀 [Flex-AMCOT] 全流程启动...")
    print(f"📁 数据集路径: {data_path}")
    print(f"⚙️  训练轮数: {epochs} | Batch Size: {batch_size}")
    print("="*60 + "\n")
    
    # 构建命令
    cmd = [
        sys.executable, "train.py",
        "--data_path", data_path,
        "--save_dir", save_dir,
        "--batch_size", batch_size,
        "--train_epochs", epochs,
        "--lr", lr,
        "--patch_size", patch_size,
        "--lambda_1", lambda_1,
        "--lambda_2", lambda_2,
        "--lambda_3", lambda_3,
        "--tasks", *tasks,
        "--timepoints", *timepoints
    ]

    try:
        # 调用 train.py，实时输出日志
        subprocess.run(cmd, check=True)
        print("\n" + "="*60)
        print("✅ 全流程顺利完成！请查看 ./saves/test_results.csv 获取详细报告。")
        print("="*60)
    except subprocess.CalledProcessError:
        print("\n" + "="*60)
        print("❌ 错误：程序执行中断。请检查上方报错信息。")
        print("="*60)

if __name__ == "__main__":
    # 简单的环境检查
    required_files = ["train.py", "models_flex_amcot.py", "data.py"]
    missing = [f for f in required_files if not os.path.exists(f)]
    
    if missing:
        print(f"❌ 缺少核心文件: {missing}，无法启动。")
    else:
        run_full_pipeline()