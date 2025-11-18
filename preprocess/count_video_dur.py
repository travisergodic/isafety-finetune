import os
import cv2

def get_video_duration(path: str) -> float:
    """返回单个视频的时长（秒）"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps <= 0:
        return 0.0
    return frame_count / fps


def get_total_duration(root_dir: str, exts=(".mp4", ".avi", ".mov", ".mkv")) -> float:
    """计算目录下所有视频文件的总时长（秒）"""
    max_dur = 0.0
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.lower().endswith(exts):
                path = os.path.join(dirpath, f)
                d = get_video_duration(path)
                print(f"{path}: {d:.2f} 秒")
                max_dur = max(max_dur, d)
    return max_dur


if __name__ == "__main__":
    video_root = "/home/isafety/data/isafety-bench/normal"
    max_dur = get_total_duration(video_root)
    print(f"\n最长视频时长: {max_dur:.2f} 秒")
