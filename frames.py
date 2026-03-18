import argparse
import os
import re

import cv2


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRAME_NAME_PATTERN = re.compile(r"^(?P<prefix>.+)_(?P<index>\d+)$")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"已创建输出文件夹: {path}")


def parse_frame_index(filename):
    stem, ext = os.path.splitext(filename)
    if ext.lower() not in IMAGE_EXTENSIONS:
        return None

    match = FRAME_NAME_PATTERN.match(stem)
    if not match:
        return None

    index_text = match.group("index")
    return int(index_text), len(index_text)


def get_reference_frame_numbers(reference_dir):
    if not os.path.isdir(reference_dir):
        raise FileNotFoundError(f"参考目录不存在: {reference_dir}")

    frame_numbers = []
    padding_width = 6

    for filename in sorted(os.listdir(reference_dir)):
        parsed = parse_frame_index(filename)
        if parsed is None:
            continue
        frame_index, width = parsed
        frame_numbers.append(frame_index)
        padding_width = max(padding_width, width)

    frame_numbers = sorted(set(frame_numbers))
    if not frame_numbers:
        raise ValueError(
            f"参考目录 {reference_dir} 中没有找到符合 'xxx_000001.jpg' 规则的图片文件。"
        )

    return frame_numbers, padding_width


def extract_all_frames(video_path, output_dir, padding_width=6):
    ensure_dir(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return

    frame_count = 0
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    print("开始逐帧提取...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output_filename = os.path.join(
            output_dir, f"{video_name}_{frame_count + 1:0{padding_width}d}.jpg"
        )
        cv2.imwrite(output_filename, frame)
        frame_count += 1

    cap.release()
    print(f"提取完成，共保存 {frame_count} 帧到: {output_dir}")


def extract_frames_by_reference(
    video_path, reference_dir, output_dir, output_ext=".jpg"
):
    ensure_dir(output_dir)

    frame_numbers, padding_width = get_reference_frame_numbers(reference_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    saved_count = 0

    print(
        f"参考目录中共解析到 {len(frame_numbers)} 个目标帧，开始按序号提取..."
    )

    for frame_number in frame_numbers:
        if frame_number <= 0:
            print(f"跳过非法帧号: {frame_number}")
            continue

        if total_frames and frame_number > total_frames:
            print(
                f"跳过第 {frame_number} 帧: 视频总帧数约为 {total_frames}，该帧不存在。"
            )
            continue

        # OpenCV 的帧位置从 0 开始，这里将文件名中的第 1 帧映射到视频第 0 个位置。
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
        ret, frame = cap.read()
        if not ret:
            print(f"读取失败，跳过第 {frame_number} 帧。")
            continue

        output_filename = os.path.join(
            output_dir,
            f"{video_name}_{frame_number:0{padding_width}d}{output_ext}",
        )
        cv2.imwrite(output_filename, frame)
        saved_count += 1

    cap.release()
    print(f"提取完成，成功保存 {saved_count} 帧到: {output_dir}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="按视频顺序全量抽帧，或按参考目录中的帧号规则抽取对应帧。"
    )
    parser.add_argument("video_path", help="输入视频路径")
    parser.add_argument("output_dir", help="输出图片目录")
    parser.add_argument(
        "--reference-dir",
        help="参考图片目录。若提供，则只抽取该目录中文件名对应的帧号。",
    )
    parser.add_argument(
        "--output-ext",
        default=".jpg",
        choices=sorted(IMAGE_EXTENSIONS),
        help="输出图片后缀，默认 .jpg",
    )
    return parser


def main():
    args = build_parser().parse_args()

    if args.reference_dir:
        extract_frames_by_reference(
            video_path=args.video_path,
            reference_dir=args.reference_dir,
            output_dir=args.output_dir,
            output_ext=args.output_ext,
        )
        return

    extract_all_frames(
        video_path=args.video_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
