import os
import cv2

from src.utils import ensure_dir, get_task_sets
from src.detector_fusion import DetectorFusion
from src.assembler import Assembler


BASE_DATA_PATH = "./data/task1"
ANNOTATION_PATH = "./output/annotations/annotations.json"
FUSION_DEBUG_DIR = "./output/fusion_debug"
RESULT_DIR = "./output/results"


def get_image_index_from_name(file_name):
    stem = os.path.splitext(file_name)[0]
    parts = stem.split("_")
    return int(parts[-1])


def get_camera_id_from_image_index(image_index):
    return (image_index % 4) + 1


def collect_set_files(base_path, set_info):
    set_dir = os.path.join(base_path, set_info["id"])
    files = [f for f in os.listdir(set_dir) if f.lower().endswith(".jpg")]
    files = sorted(files, key=lambda x: get_image_index_from_name(x))
    return files


def run_single_set(target_set_id="set1", debug=True):
    ensure_dir(FUSION_DEBUG_DIR)
    ensure_dir(RESULT_DIR)

    tasks = get_task_sets(BASE_DATA_PATH)
    set_info = None
    for t in tasks:
        if t["id"] == target_set_id:
            set_info = t
            break

    if set_info is None:
        print(f"[ERROR] 找不到 set: {target_set_id}")
        return

    print(f"[INFO] Running set: {set_info['id']}")

    fusion = DetectorFusion(
        annotation_path=ANNOTATION_PATH,
        debug=debug,
        debug_dir=FUSION_DEBUG_DIR
    )
    assembler = Assembler(debug=debug)

    files = collect_set_files(BASE_DATA_PATH, set_info)
    image_results = []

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

        print(
            f"[IMAGE] {file_name} | cam={camera_id} | idx={image_index} | "
            f"rows={[(rb['quality']['num_detected_cells'], rb['quality']['busbar_detected']) for rb in result['row_bands']]}"
        )

    final_img, debug_info = assembler.assemble_set(image_results)

    print("\n========== Assembly Debug ==========")
    for item in debug_info:
        print(
            f"[PhysicalRow {item['row_index']}] "
            f"complete={item['is_complete']} "
            f"notes={item['notes']}"
        )

    if final_img is not None:
        save_path = os.path.join(RESULT_DIR, f"ASSEMBLED_{set_info['id']}.jpg")
        cv2.imwrite(save_path, final_img)
        print(f"\n[OK] 保存结果: {save_path}")
    else:
        print("\n[WARN] 未生成最终拼接图")


def run_all_sets(debug=True):
    ensure_dir(FUSION_DEBUG_DIR)
    ensure_dir(RESULT_DIR)

    tasks = get_task_sets(BASE_DATA_PATH)
    if not tasks:
        print("[ERROR] 没有找到任何 set")
        return

    for task in tasks:
        print("\n" + "=" * 60)
        print(f"[INFO] Processing {task['id']}")
        run_single_set(task["id"], debug=debug)


def inspect_one_image(set_id, file_name, debug=True):
    ensure_dir(FUSION_DEBUG_DIR)

    img_path = os.path.join(BASE_DATA_PATH, set_id, file_name)
    img = cv2.imread(img_path)
    if img is None:
        print(f"[ERROR] 无法读取: {img_path}")
        return

    image_index = get_image_index_from_name(file_name)
    camera_id = get_camera_id_from_image_index(image_index)

    fusion = DetectorFusion(
        annotation_path=ANNOTATION_PATH,
        debug=debug,
        debug_dir=FUSION_DEBUG_DIR
    )

    result = fusion.detect_image(
        img=img,
        set_id=set_id,
        file_name=file_name,
        camera_id=camera_id,
        image_index=image_index
    )

    print("\n========== Single Image Summary ==========")
    print(f"file_name   : {result['file_name']}")
    print(f"camera_id   : {result['camera_id']}")
    print(f"image_index : {result['image_index']}")
    print(f"roi         : {result['roi']}")
    print(f"meta        : {result['meta']}")
    for rb in result["row_bands"]:
        print(
            f"[ROW {rb['row_index_in_image']}] "
            f"cells={rb['quality']['num_detected_cells']}/{rb['quality']['num_expected_cells']} "
            f"busbar={rb['quality']['busbar_detected']} "
            f"complete={rb['quality']['is_complete']}"
        )


def main():
    #mode = "single_set"
    mode = "all_sets"
    # mode = "inspect_one_image"

    if mode == "single_set":
        run_single_set(target_set_id="set1", debug=True)
        # 改成 set2 / set3 / set4 就能测试其他 set
        # run_single_set(target_set_id="set2", debug=True)

    elif mode == "all_sets":
        run_all_sets(debug=True)

    elif mode == "inspect_one_image":
        inspect_one_image(
            set_id="set1",
            file_name="1754876010_0_10.jpg",
            debug=True
        )

    else:
        print("[ERROR] mode 只能是 single_set / all_sets / inspect_one_image")


if __name__ == "__main__":
    main()