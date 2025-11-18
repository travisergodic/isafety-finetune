import os
import json
import random

from datasets import Dataset
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split


SYSTEM_PROMPT = """
You are a multimodal reasoning model that analyzes videos to detect specific real-world scenes.
""".strip()

USER_PROMPT_TEMPLATE = """
## Task
<video>
Identify which scenes from the catalog actually occur in the video.
{numbered_scene_list}

## Guidelines
- A scene **matches** only if clear visual or audible evidence is present.
- Focus on **accuracy** — avoid assumptions or weak cues.
- Multiple scenes may occur, or none.
- Ignore minor, irrelevant movements or noises.
- Do not include timestamps or explanations.

## Output
Output **only** a list of valid scene IDs (integers from the catalog) enclosed by ```json and ```.
The list must be sorted in ascending order, contain no duplicates, and include only scenes with clear evidence.  
If none of the scenes match, output an empty list ```json\n[]\n```.  
Do not include any extra text, explanations, or code block markers.
""".strip()


def generate_prompt(scene_list):
    numbered_scene_list = "\n".join(f"{i+1}. {scene}" for i, scene in enumerate(scene_list))
    return USER_PROMPT_TEMPLATE.format(numbered_scene_list=numbered_scene_list)


def prepare_train_sample(scene_list, ground_truth, video_path, fps, max_pixels, min_pixels):
    sample = {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": generate_prompt(scene_list)}
        ],
        "videos": [
            {
                "video": video_path, 
                "fps": fps,
                "max_pixels": max_pixels,
                "min_pixels": min_pixels
            }
        ],
        "demonstration": f"```json\n{[idx+1 for idx in ground_truth]}\n```",
    }
    return sample

def prepare_test_sample(scene_list, ground_truth, video_path, fps, max_pixels, min_pixels, data_source):
    sample = {
        "data_source": data_source,  # 用来评估
        "prompt": [
            {"role": "user", "content": generate_prompt(scene_list)}
        ],
        "videos": [
            {
                "video": video_path, 
                "fps": fps,
                "max_pixels": max_pixels,
                "min_pixels": min_pixels
            }
        ],
        "ability": "video_qa",
        "reward_model": {"style": "rule", "ground_truth": f"```json\n{[idx+1 for idx in ground_truth]}\n```"},
    }
    return sample


def process_mm_train(data, video_dir, fps, max_pixels, min_pixels, data_source):
    samples = []
    for record in data:
        samples.append(
            prepare_train_sample(
                scene_list=record["choices"],
                ground_truth=record["answer_indices"],
                video_path=os.path.join(video_dir, record["type"], record["video_name"]),
                fps=fps,
                max_pixels=max_pixels,
                min_pixels=min_pixels,
            )
        )
    return samples


def process_mm_test(data, video_dir, fps, max_pixels, min_pixels, data_source):
    samples = []
    for record in data:
        samples.append(
            prepare_test_sample(
                scene_list=record["choices"],
                ground_truth=record["answer_indices"],
                video_path=os.path.join(video_dir, record["type"], record["video_name"]),
                fps=fps,
                max_pixels=max_pixels,
                min_pixels=min_pixels,
                data_source=data_source
            )
        )
    return samples


def main():
    cfg = OmegaConf.load("preprocess/config.yaml")
    with open(cfg.harzard_anno_file, "r") as f:
        harzard_data = json.load(f)
        for record in harzard_data:
            record["type"] = "hazard"

    with open(cfg.normal_anno_file, "r") as f:
        normal_data = json.load(f)
        for record in normal_data:
            record["type"] = "normal"

    train_harzard_data, test_harzard_data = train_test_split(
        harzard_data, 
        test_size=cfg.test_size, 
        random_state=cfg.seed
    )
    train_normal_data, test_normal_data = train_test_split(
        normal_data, 
        test_size=cfg.test_size, 
        random_state=cfg.seed
    )

    train_data = train_harzard_data + train_normal_data
    test_data = test_harzard_data + test_normal_data

    # sample
    train_data = random.sample(train_data, int(len(train_data) * cfg.sample_ratio))
    test_data = random.sample(test_data, int(len(test_data) * cfg.sample_ratio))

    random.seed(cfg.seed)
    random.shuffle(train_data)
    random.shuffle(test_data)

    print(f"#Train data: {len(train_data)}")
    print(f"#Test data: {len(test_data)}")

    train_samples = process_mm_train(
        train_data, 
        cfg.video_dir, 
        cfg.fps, 
        cfg.max_pixels,
        cfg.min_pixels, 
        cfg.data_source
    )

    test_samples = process_mm_test(
        test_data, 
        cfg.video_dir, 
        cfg.fps, 
        cfg.max_pixels,
        cfg.min_pixels, 
        cfg.data_source
    )
    print(f"train sample: {json.dumps(train_samples[0], indent=4, ensure_ascii=False)}")
    print(f"test sample: {json.dumps(test_samples[0], indent=4, ensure_ascii=False)}")

    train_dataset = Dataset.from_list(train_samples)
    test_dataset = Dataset.from_list(test_samples)

    # 保存为 parquet 文件
    train_parquet_path = os.path.join(
        cfg.dataset_dir, 
        f"train_{cfg.data_prefix}{int(cfg.sample_ratio * 100)}_fps{cfg.fps}_maxpix{cfg.max_pixels}.parquet"
    )

    test_parquet_path = os.path.join(
        cfg.dataset_dir, 
        f"test_{cfg.data_prefix}{int(cfg.sample_ratio * 100)}_fps{cfg.fps}_maxpix{cfg.max_pixels}.parquet"
    )

    train_dataset.to_parquet(train_parquet_path)
    print(f"Save train dataset at {train_parquet_path}")

    test_dataset.to_parquet(test_parquet_path)
    print(f"Save test dataset at {test_parquet_path}")


if __name__ == "__main__":
    main()
