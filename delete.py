import os
import shutil

def extract_matching_images(dir_A, dir_B, dir_C):
    # 1. 如果文件夹 C 不存在，则自动创建
    if not os.path.exists(dir_C):
        os.makedirs(dir_C)
        print(f"已创建目标文件夹 C: {dir_C}")

    # 定义你常见的图片后缀白名单
    valid_exts = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')

    # 2. 获取文件夹 B 中所有图片的主文件名（去掉后缀）
    b_basenames = set()
    for f in os.listdir(dir_B):
        if f.endswith(valid_exts):
            name_without_ext = os.path.splitext(f)[0]
            b_basenames.add(name_without_ext)
            
    print(f"文件夹 B 中共有 {len(b_basenames)} 张参考图片。")

    # 3. 遍历文件夹 A，如果主文件名在 B 中出现过，就拷走
    copied_count = 0
    for f in os.listdir(dir_A):
        if f.endswith(valid_exts):
            name_without_ext = os.path.splitext(f)[0]
            
            if name_without_ext in b_basenames:
                src_path = os.path.join(dir_A, f)
                dst_path = os.path.join(dir_C, f)
                
                # 执行复制 (使用 shutil.copy 保留权限等信息)
                shutil.copy2(src_path, dst_path)
                copied_count += 1

    print(f"\n✅ 提取完成！")
    print(f"成功从文件夹 A 中找出了 {copied_count} 张与文件夹 B 同名的图片，已全部存入文件夹 C。")

# ================= 使用示例 =================
if __name__ == '__main__':
    # 替换为你服务器上的真实路径
    DIR_A = '/root/data1/PaddleDetection/dataset/test/images1'  # 原始图库
    DIR_B = '/root/data1/PaddleDetection/dataset/test/负样本'  # 参考图库
    DIR_C = '/root/data1/PaddleDetection/dataset/test/1'  # 存放匹配结果的地方
    
    extract_matching_images(DIR_A, DIR_B, DIR_C)