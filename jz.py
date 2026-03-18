import cv2
import numpy as np
import torch
import torch.nn.functional as F
import os
import time
from typing import Literal

# ==================== 1. GPU 核心算法 (网格生成) ====================
def create_grid_torch(r: int, crop_shape: tuple, target_size: int, device='cuda') -> torch.Tensor:
    """生成矫正网格 (GPU加速版 - 已修复中心奇点模糊问题)"""
    crop_h, crop_w = crop_shape
    S = target_size
    
    range_arr = np.arange(S, dtype=np.float32)
    # theta 对应行变化 (垂直方向角)
    theta = np.pi - (np.pi / S) * range_arr.reshape(S, 1)
    # phi 对应列变化 (水平方向角)
    phi = np.pi - (np.pi / S) * range_arr.reshape(1, S)

    # 【修复核心】: 弃用 np.tan，改用 cos 和 sin，彻底避免 pi/2 处的无限大奇点
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    # 核心化简公式分母: sqrt(1 - cos^2(theta)*cos^2(phi))
    denom_sq = 1.0 - (cos_theta**2 * cos_phi**2)
    # 加上 1e-6 仅是为了防止在画面的四个极点角落 (theta=0, phi=0) 出现 0/0 报警
    denom = np.sqrt(np.maximum(denom_sq, 1e-6))

    # 根据化简后的公式计算投影绝对偏移量
    tempu = r * np.abs(cos_phi * sin_theta) / denom
    tempv = r * np.abs(cos_theta * sin_phi) / denom

    mid = S // 2
    # 生成符号矩阵，分别对应 X 轴(列)和 Y 轴(行)的正负方向
    flag_x = np.array([-1] * mid + [1] * (S - mid), dtype=np.float32).reshape(1, S)
    flag_y = np.array([-1] * mid + [1] * (S - mid), dtype=np.float32).reshape(S, 1)

    # 应用偏移量
    u = (crop_w / 2.0) + tempu * flag_x
    v = (crop_h / 2.0) + tempv * flag_y

    # 归一化到 [-1, 1] 供 grid_sample 使用
    norm_u = 2 * (u / (crop_w - 1)) - 1
    norm_v = 2 * (v / (crop_h - 1)) - 1

    grid = np.stack((norm_u, norm_v), axis=2).astype(np.float32)
    return torch.from_numpy(grid).unsqueeze(0).to(device)

# ==================== 2. CPU 辅助算法 (自动找圆) ====================
def detect_background_type(img: np.ndarray) -> Literal['black', 'white']:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    sample_size = min(20, h, w)
    corners = [gray[0:sample_size, 0:sample_size], gray[0:sample_size, w - sample_size:w]]
    overall_mean = np.mean([np.mean(c) for c in corners])
    return 'white' if overall_mean > 127 else 'black'

def find_circle_by_contour(img: np.ndarray, threshold_val: int, background_type: str):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh_mode = cv2.THRESH_BINARY_INV if background_type == 'white' else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, threshold_val, 255, thresh_mode)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: raise ValueError("未找到轮廓")
    largest_contour = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(largest_contour)
    return (int(x), int(y)), int(radius)

# ==================== 3. 主程序 (视频处理与保存) ====================
def main():
    # ------------------ 配置区域 ------------------
    INPUT_VIDEO_PATH = "/root/data1/PaddleDetection/dataset/test/videos/D01_20250613124248_noaudio.mp4"   # 输入视频路径
    OUTPUT_FOLDER = "dataset/test/jz_videos"        # 输出文件夹
    
    # 裁剪比例 (0.25 表示切掉四周最畸变的区域，只保留中心)
    RECTIFY_CROP_RATIO = 0.25 
    # ---------------------------------------------

    if not os.path.exists(INPUT_VIDEO_PATH):
        print(f"❌ 找不到文件: {INPUT_VIDEO_PATH}")
        return

    # 创建输出目录
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    # 生成输出文件名
    base_name = os.path.basename(INPUT_VIDEO_PATH)
    name, ext = os.path.splitext(base_name)
    output_path = os.path.join(OUTPUT_FOLDER, f"{name}_rectified.mp4")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 设备: {device} | 输入: {INPUT_VIDEO_PATH}")

    cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
    
    # 获取原视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps == 0: fps = 25.0 # 兜底

    writer = None # 视频写入器
    
    # 缓存变量
    cached_grid = None
    cached_radius = 0
    cached_crop_params = None
    
    frame_idx = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1

            # --- A. 第一帧：自动计算参数 ---
            if cached_crop_params is None:
                try:
                    bg = detect_background_type(frame)
                    threshold = 20 if bg == 'black' else 240
                    (cx, cy), r = find_circle_by_contour(frame, threshold, bg)
                    
                    h, w = frame.shape[:2]
                    # 确保不越界
                    y1, y2 = max(0, cy - r), min(h, cy + r)
                    x1, x2 = max(0, cx - r), min(w, cx + r)
                    
                    cached_crop_params = (y1, y2, x1, x2)
                    cached_radius = r
                    print(f"✅ 鱼眼参数: 圆心({cx},{cy}) 半径={r}")
                except Exception as e:
                    # 兜底
                    h, w = frame.shape[:2]
                    r = min(h, w) // 2
                    cached_crop_params = (h//2 - r, h//2 + r, w//2 - r, w//2 + r)
                    cached_radius = r
                    print(f"⚠️ 自动检测失败，使用默认中心裁剪: {e}")

            # --- B. GPU 矫正处理 ---
            y1, y2, x1, x2 = cached_crop_params
            temp_crop = frame[y1:y2, x1:x2]

            # 转 GPU Tensor (BGR -> RGB)
            temp_crop_rgb = cv2.cvtColor(temp_crop, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(temp_crop_rgb).to(device).float() / 255.0
            img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0) # [1, C, H, W]

            # 生成网格 (仅一次)
            if cached_grid is None:
                target_size = int(2 * cached_radius)
                cached_grid = create_grid_torch(cached_radius, temp_crop.shape[:2], target_size, device)

            # 采样
            rectified = F.grid_sample(img_tensor, cached_grid, mode='bilinear', align_corners=True)

            # --- C. 裁剪边缘 ---
            _, _, hr, wr = rectified.shape
            cv_px = int(hr * RECTIFY_CROP_RATIO)
            ch_px = int(wr * RECTIFY_CROP_RATIO)
            
            # 注意：如果裁剪比例太大导致尺寸为0，需要保护
            if hr - 2*cv_px <= 0 or wr - 2*ch_px <= 0:
                print("❌ 错误: 裁剪比例 RECTIFY_CROP_RATIO 太大，画面被切光了。")
                break
                
            cropped_res = rectified[:, :, cv_px:hr - cv_px, ch_px:wr - ch_px]

            # 转回 Numpy (RGB -> BGR)
            res_img = cropped_res.squeeze().permute(1, 2, 0).cpu().numpy() * 255.0
            res_img = np.clip(res_img, 0, 255).astype(np.uint8)
            res_img = cv2.cvtColor(res_img, cv2.COLOR_RGB2BGR)

            # --- D. 初始化写入器 (仅一次) ---
            if writer is None:
                out_h, out_w = res_img.shape[:2]
                # mp4v 兼容性较好
                fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
                writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
                print(f"📁 开始保存视频: {output_path}")
                print(f"   输出尺寸: {out_w}x{out_h}, FPS: {fps}")

            # --- E. 写入视频 ---
            writer.write(res_img)

            # 打印进度
            if frame_idx % 30 == 0:
                percent = (frame_idx / total_frames) * 100 if total_frames > 0 else 0
                print(f"\r进度: {percent:.1f}% | 帧数: {frame_idx}/{total_frames}", end="")

    except Exception as e:
        print(f"\n❌ 处理出错: {e}")
        import traceback
        traceback.print_exc()

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        
        cost_time = time.time() - start_time
        print(f"\n\n✨ 处理完成！")
        print(f"⏱️ 总耗时: {cost_time:.2f}秒")
        print(f"📂 视频已保存至: {output_path}")

if __name__ == "__main__":
    main()