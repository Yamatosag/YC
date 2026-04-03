import os
import json


def ensure_dir(path):
    if path and not os.path.exists(path):
        os.makedirs(path)


def save_json(path, data):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_task_sets(base_path):
    """
    扫描 task1 目录，返回：
    [
        {"id": "set1", "name": "1754876010"},
        ...
    ]
    """
    tasks = []

    if not os.path.exists(base_path):
        return tasks

    for set_name in sorted(os.listdir(base_path)):
        set_path = os.path.join(base_path, set_name)
        if not os.path.isdir(set_path):
            continue

        jpgs = sorted([f for f in os.listdir(set_path) if f.lower().endswith(".jpg")])
        if not jpgs:
            continue

        prefix = jpgs[0].split("_0_")[0]
        tasks.append({
            "id": set_name,
            "name": prefix
        })

    return tasks