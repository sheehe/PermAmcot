import os
import subprocess
import glob

# ================= 配置区域 =================
# dcm2niix.exe 的路径 (自动获取当前脚本所在目录下的 exe)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONVERTER_PATH = os.path.join(BASE_DIR, 'dcm2niix.exe')

# 需要处理的文件夹列表 (根据你的截图定制)
TARGET_FOLDERS = [
    r"D:\ADNI_Dataset_Final\PET_AV45",
    r"D:\ADNI_Dataset_Final\PET_Tau"
]
# ===========================================

def convert_and_clean():
    # 0. 检查工具是否存在
    if not os.path.exists(CONVERTER_PATH):
        print(f"❌ 错误: 找不到转换工具！")
        print(f"请将 dcm2niix.exe 放入此文件夹: {BASE_DIR}")
        return

    print("🚀 开始批量转换与清洗任务...")
    
    total_converted = 0
    total_deleted = 0

    # 1. 遍历每个大文件夹 (AV45 和 Tau)
    for root_folder in TARGET_FOLDERS:
        if not os.path.exists(root_folder):
            print(f"⚠️ 跳过: 路径不存在 -> {root_folder}")
            continue
            
        print(f"\n📂 正在扫描主目录: {root_folder}")
        
        # 寻找包含 .dcm 的子文件夹
        dcm_dirs = set()
        for root, dirs, files in os.walk(root_folder):
            for f in files:
                if f.lower().endswith('.dcm'):
                    dcm_dirs.add(root)
                    break # 只要发现一个dcm，就标记这个文件夹
        
        print(f"   > 发现 {len(dcm_dirs)} 个含有 DCM 的子目录，开始转换...")

        # 2. 逐个子文件夹处理
        for i, dcm_dir in enumerate(dcm_dirs):
            print(f"   [{i+1}/{len(dcm_dirs)}] 处理中...", end="\r")
            
            # 调用 dcm2niix 转换
            # -z y: 压缩为 .gz
            # -f: 文件名格式 %p=ProtocolName (关键，用于识别Dynamic)
            # -o: 输出到当前目录
            # -i y: 忽略转换过程中的小错误
            cmd = [CONVERTER_PATH, "-z", "y", "-f", "%p_%t_%s", "-o", dcm_dir, "-i", "y", dcm_dir]
            
            # 静默运行，不打印啰嗦的日志
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            # 3. 转换后立即筛选 (清洗 Dynamic)
            if result.returncode == 0:
                generated_files = glob.glob(os.path.join(dcm_dir, "*.nii.gz"))
                
                for nii_path in generated_files:
                    filename = os.path.basename(nii_path).lower()
                    
                    # === 核心筛选逻辑 ===
                    # 如果文件名里包含 "dynamic"，说明是录像，删掉！
                    if "dynamic" in filename:
                        try:
                            os.remove(nii_path)
                            # 顺便删掉生成的 json
                            json_path = nii_path.replace(".nii.gz", ".json")
                            if os.path.exists(json_path): os.remove(json_path)
                            total_deleted += 1
                        except:
                            pass
                    else:
                        # 否则保留 (Averaged / Static)
                        total_converted += 1
                        
                # (可选) 转换成功后，可以删除原始 DCM 以释放空间
                # dcm_files = glob.glob(os.path.join(dcm_dir, "*.dcm"))
                # for d in dcm_files: os.remove(d)

    print("\n" + "="*30)
    print("🎉 所有任务完成！")
    print(f"✅ 保留有效静态图像 (NIfTI): {total_converted} 个")
    print(f"🗑️ 自动清理动态图像 (Dynamic): {total_deleted} 个")
    print("="*30)
    print("👉 下一步: 请重新运行 step2_images.py (记得使用我之前发的 Smart 版本)")

if __name__ == "__main__":
    convert_and_clean()