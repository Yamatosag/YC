import os
import cv2

from src.detector_fusion import DetectorFusion
from src.assembler import Assembler
from src.utils import ensure_dir, get_task_sets


BASE_DATA_PATH = "./data/task1"
ANNOTATION_PATH = "./output/annotations/annotations.json"
FUSION_DEBUG_DIR = "./output/fusion_debug"
ASSEMBLY_OUTPUT_DIR = "./output/assembly_test"


def get_image_index_from_name(file_name):
    """
    文件名格式: 1754876010_0_1.jpg
    返回最后的 index，例如 1
    """
    stem = os.path.splitext(file_name)[0]
    parts = stem.split("_")
    return int(parts[-1])


def get_camera_id_from_image_index(image_index):
    """
    题目给定：
    Camera1: 0,4,8
    Camera2: 1,5,9
    Camera3: 2,6,10
    Camera4: 3,7,11
    """
    return (image_index % 4) + 1


def collect_set_files(base_path, set_info):
    """
    返回该 set 下全部 jpg 文件，按 image_index 排序
    """
    set_dir = os.path.join(base_path, set_info["id"])
    files = [f for f in os.listdir(set_dir) if f.lower().endswith(".jpg")]
    files = sorted(files, key=lambda x: get_image_index_from_name(x))
    return files


def print_image_result_summary(result):
    print(f"\n[IMAGE] {result['file_name']}")
    print(f"  camera_id   : {result['camera_id']}")
    print(f"  image_index : {result['image_index']}")
    print(f"  roi         : {result['roi']}")
    print(f"  meta        : {result['meta']}")

    for rb in result["row_bands"]:
        q = rb["quality"]
        print(
            f"  [ROW {rb['row_index_in_image']}] "
            f"cells={q['num_detected_cells']}/{q['num_expected_cells']}, "
            f"busbar={q['busbar_detected']}, "
            f"complete={q['is_complete']}"
        )


def print_assembly_debug(debug_info):
    print("\n========== Assembly Debug ==========")
    for item in debug_info:
        print(
            f"[PhysicalRow {item['row_index']}] "
            f"complete={item['is_complete']} "
            f"notes={item['notes']}"
        )


def main():
    ensure_dir(FUSION_DEBUG_DIR)
    ensure_dir(ASSEMBLY_OUTPUT_DIR)

    # 你可以改成别的 set，例如 set2 / set3 / set4
    target_set_id = "set1"

    tasks = get_task_sets(BASE_DATA_PATH)
    set_info = None
    for t in tasks:
        if t["id"] == target_set_id:
            set_info = t
            break

    if set_info is None:
        print(f"[ERROR] 找不到 set: {target_set_id}")
        return

    print(f"[INFO] Testing set: {set_info['id']}")

    # 1. 初始化 fusion 与 assembler
    fusion = DetectorFusion(
        annotation_path=ANNOTATION_PATH,
        debug=True,
        debug_dir=FUSION_DEBUG_DIR
    )

    assembler = Assembler(debug=True)

    # 2. 收集该 set 的 12 张图
    files = collect_set_files(BASE_DATA_PATH, set_info)

    if len(files) != 12:
        print(f"[WARN] {set_info['id']} 下不是 12 张图，而是 {len(files)} 张")

    image_results = []

    # 3. 逐张图做 fusion
    for file_name in files:
        img_path = os.path.join(BASE_DATA_PATH, set_info["id"], file_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"[WARN] 无法读取: {img_path}")
            continue

        image_index = get_image_index_from_name(file_name)
        camera_id = get_camera_id_from_image_index(image_index)

        result = fusion.detect_image(
            img=img,
            set_id=set_info["id"],
            file_name=file_name,
            camera_id=camera_id,
            image_index=image_index
        )

        image_results.append(result)
        print_image_result_summary(result)

    # 4. 进入 assembler
    final_img, debug_info = assembler.assemble_set(image_results)

    # 5. 打印 assembly debug
    print_assembly_debug(debug_info)

    # 6. 保存最终结果
    if final_img is not None:
        save_path = os.path.join(
            ASSEMBLY_OUTPUT_DIR,
            f"ASSEMBLED_{set_info['id']}.jpg"
        )
        cv2.imwrite(save_path, final_img)
        print(f"\n[OK] Final assembled image saved to: {save_path}")
    else:
        print("\n[WARN] Assembler 没有生成最终图像")


if __name__ == "__main__":
    main()