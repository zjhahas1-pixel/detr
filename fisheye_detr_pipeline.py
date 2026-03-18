import cv2
import numpy as np
import torch
import torch.nn.functional as F
import os
import sys
import glob
import time
import json
import shutil
from typing import Literal
from tqdm import tqdm

# 引入 PaddleDetection 路径
parent_path = os.path.abspath(os.path.join(__file__, *(['..'] * 2)))
sys.path.insert(0, parent_path)

import paddle
from ppdet.core.workspace import load_config, merge_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_config
from ppdet.utils.logger import setup_logger

logger = setup_logger('train')

# ==================== 0. 全局配置区域 ====================
# 【输入配置】
INPUT_VIDEO_FOLDER = "/root/data1/PaddleDetection/dataset/test/videos"  
WEIGHTS_PATH = "output_v5/best_model/model.pdparams"                       
CONFIG_PATH = "configs/rtdetr/rtdetr.yml"                               

# 【输出配置】
# 🔥 新增：保存矫正后视频的文件夹
RECTIFIED_VIDEO_FOLDER = "dataset/test/output_rectified_videos"                           
PRED_OUTPUT_FOLDER = "dataset/test/output_pred"                         
# 🔥 新增：用于存放推理原图的临时文件夹（预测完即删，不占空间）
TEMP_FOLDER = "dataset/test/temp_frames"

# 【算法参数】
RECTIFY_CROP_RATIO = 0.25                                               
THRESHOLD = 0.8                                                         

# 【提速核心配置】
BATCH_SIZE = 5000          
FRAME_INTERVAL = 1        
# ========================================================


# ==================== 1. GPU 核心算法 (保持完全不变) ====================
def create_grid_torch(r: int, crop_shape: tuple, target_size: int, device='cuda') -> torch.Tensor:
    crop_h, crop_w = crop_shape
    S = target_size
    range_arr = np.arange(S, dtype=np.float32)
    theta = np.pi - (np.pi / S) * range_arr.reshape(S, 1)
    phi = np.pi - (np.pi / S) * range_arr.reshape(1, S)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    denom_sq = 1.0 - (cos_theta**2 * cos_phi**2)
    denom = np.sqrt(np.maximum(denom_sq, 1e-6))
    tempu = r * np.abs(cos_phi * sin_theta) / denom
    tempv = r * np.abs(cos_theta * sin_phi) / denom
    mid = S // 2
    flag_x = np.array([-1] * mid + [1] * (S - mid), dtype=np.float32).reshape(1, S)
    flag_y = np.array([-1] * mid + [1] * (S - mid), dtype=np.float32).reshape(S, 1)
    u = (crop_w / 2.0) + tempu * flag_x
    v = (crop_h / 2.0) + tempv * flag_y
    norm_u = 2 * (u / (crop_w - 1)) - 1
    norm_v = 2 * (v / (crop_h - 1)) - 1
    grid = np.stack((norm_u, norm_v), axis=2).astype(np.float32)
    return torch.from_numpy(grid).unsqueeze(0).to(device)


# ==================== 2. CPU 辅助算法 (保持完全不变) ====================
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


# ==================== 3. 核心流水线：边录视频边测 (流式批处理) ====================
def process_batch(batch_paths: list, trainer: Trainer, pred_video_dir: str):
    """处理一个批次：生成预测图 -> 仅保留有目标的预测图 -> 阅后即焚删除临时原图"""
    if not batch_paths: return 0

    trainer.predict(
        images=batch_paths,
        draw_threshold=THRESHOLD,
        output_dir=pred_video_dir,
        save_results=True,
        visualize=True
    )

    saved_count = 0
    json_path = os.path.join(pred_video_dir, "bbox.json")
    valid_ids = set()

    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            res = json.load(f)
        valid_ids = set([x['image_id'] for x in res if x['score'] > THRESHOLD])
        os.remove(json_path)

    for idx, temp_img_path in enumerate(batch_paths):
        fname = os.path.basename(temp_img_path)
        pred_img_path = os.path.join(pred_video_dir, fname)
        
        # 1. 处理预测图 (有目标的保留，没目标的删)
        if idx in valid_ids:
            saved_count += 1
        else:
            if os.path.exists(pred_img_path): os.remove(pred_img_path)

        # 2. 🔥 阅后即焚：无论有没有目标，都删掉临时原图，因为它们已经在 mp4 视频里了
        if os.path.exists(temp_img_path): os.remove(temp_img_path)

    return saved_count


def process_video_stream(video_path: str, pred_video_dir: str, video_name: str, trainer: Trainer):
    """流式处理：矫正 -> 写进mp4 -> 存进临时文件夹 -> 预测 -> 删临时图"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cap = cv2.VideoCapture(video_path)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 25.0
    
    cached_grid, cached_crop_params = None, None
    cached_radius = 0
    frame_idx = 0
    
    batch_paths = []
    total_saved = 0
    writer = None # 视频写入器

    print(f"🎬 开始处理: {video_name} (共 {total_frames} 帧)")
    
    try:
        pbar = tqdm(total=total_frames, desc="处理进度")
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_idx += 1
            pbar.update(1)

            # --- 第一帧计算矫正参数 ---
            if cached_crop_params is None:
                try:
                    bg = detect_background_type(frame)
                    threshold = 20 if bg == 'black' else 240
                    (cx, cy), r = find_circle_by_contour(frame, threshold, bg)
                    h, w = frame.shape[:2]
                    y1, y2 = max(0, cy - r), min(h, cy + r)
                    x1, x2 = max(0, cx - r), min(w, cx + r)
                    cached_crop_params = (y1, y2, x1, x2)
                    cached_radius = r
                except Exception:
                    h, w = frame.shape[:2]
                    r = min(h, w) // 2
                    cached_crop_params = (h//2 - r, h//2 + r, w//2 - r, w//2 + r)
                    cached_radius = r

            # --- Torch 畸变矫正 ---
            y1, y2, x1, x2 = cached_crop_params
            temp_crop = frame[y1:y2, x1:x2]

            temp_crop_rgb = cv2.cvtColor(temp_crop, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(temp_crop_rgb).to(device).float() / 255.0
            img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0) 

            if cached_grid is None:
                target_size = int(2 * cached_radius)
                cached_grid = create_grid_torch(cached_radius, temp_crop.shape[:2], target_size, device)

            rectified = F.grid_sample(img_tensor, cached_grid, mode='bilinear', align_corners=True)

            _, _, hr, wr = rectified.shape
            cv_px = int(hr * RECTIFY_CROP_RATIO)
            ch_px = int(wr * RECTIFY_CROP_RATIO)
            
            if hr - 2*cv_px <= 0 or wr - 2*ch_px <= 0: continue
                
            cropped_res = rectified[:, :, cv_px:hr - cv_px, ch_px:wr - ch_px]
            res_img = cropped_res.squeeze().permute(1, 2, 0).cpu().numpy() * 255.0
            res_img = np.clip(res_img, 0, 255).astype(np.uint8)
            res_img = cv2.cvtColor(res_img, cv2.COLOR_RGB2BGR)

            # 🔥 1. 初始化并写入 MP4 视频
            if writer is None:
                out_h, out_w = res_img.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
                video_out_path = os.path.join(RECTIFIED_VIDEO_FOLDER, f"{video_name}_rectified.mp4")
                writer = cv2.VideoWriter(video_out_path, fourcc, fps, (out_w, out_h))
            
            writer.write(res_img)

            # --- 抽帧优化 (用于检测) ---
            if frame_idx % FRAME_INTERVAL != 0:
                continue

            # 🔥 2. 保存当前帧到临时文件夹，用于喂给 DETR
            img_name = f"{video_name}_{frame_idx:06d}.jpg"
            temp_img_path = os.path.join(TEMP_FOLDER, img_name)
            cv2.imwrite(temp_img_path, res_img)
            batch_paths.append(temp_img_path)

            # 🔥 3. 攒够一波就预测并清理
            if len(batch_paths) >= BATCH_SIZE:
                saved = process_batch(batch_paths, trainer, pred_video_dir)
                total_saved += saved
                batch_paths.clear() 

        # 循环结束后，处理剩余的尾巴帧
        if len(batch_paths) > 0:
            saved = process_batch(batch_paths, trainer, pred_video_dir)
            total_saved += saved
            batch_paths.clear()

        pbar.close()

    except Exception as e:
        print(f"\n❌ 流式处理出错: {e}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        print(f"  -> 本视频处理完毕！最终检测到目标并保留了 {total_saved} 张图片。")


# ==================== 4. 主干流水线入口 ====================
def main():
    print("⏳ 正在加载 DETR 模型至 48G 显卡...")
    cfg = load_config(CONFIG_PATH)
    merge_config({})
    if 'use_gpu' not in cfg: cfg.use_gpu = False
    
    if paddle.is_compiled_with_cuda():
        paddle.set_device('gpu')
    else:
        paddle.set_device('cpu')

    check_config(cfg)
    trainer = Trainer(cfg, mode='test')
    trainer.load_weights(WEIGHTS_PATH)
    print("✅ 模型加载完毕！启动【后台监控 + 视频录制】双擎流水线。\n")
    print("-" * 50)

    # 创建所有必须的输出文件夹
    os.makedirs(RECTIFIED_VIDEO_FOLDER, exist_ok=True)
    os.makedirs(PRED_OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(TEMP_FOLDER, exist_ok=True)

    processed_videos = set()
    print(f"🚀 启动处理模式：开始处理文件夹 {INPUT_VIDEO_FOLDER} ... (按 Ctrl+C 停止)")

    try:
        current_video_paths = glob.glob(os.path.join(INPUT_VIDEO_FOLDER, "*.mp4"))
        new_videos = [vp for vp in current_video_paths if vp not in processed_videos]

        if new_videos:
            print(f"\n👀 发现 {len(new_videos)} 个新视频，开始处理...")
            for video_path in new_videos:
                video_name = os.path.splitext(os.path.basename(video_path))[0]
                pred_video_dir = os.path.join(PRED_OUTPUT_FOLDER, video_name)
                os.makedirs(pred_video_dir, exist_ok=True)

                # 调用流式处理引擎
                process_video_stream(video_path, pred_video_dir, video_name, trainer)
                
                processed_videos.add(video_path)
                print("-" * 50)
            
            print(f"✅ 当前所有视频已处理完毕。")
            
    except KeyboardInterrupt:
        print("\n🛑 处理已手动停止。清理临时文件夹...")
    finally:
        # 程序结束时，确保临时文件夹被彻底清空
        if os.path.exists(TEMP_FOLDER):
            shutil.rmtree(TEMP_FOLDER)
            print("🧹 临时文件已清理完毕。")

if __name__ == "__main__":
    main()