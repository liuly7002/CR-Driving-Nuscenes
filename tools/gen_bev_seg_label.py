"""递归处理各路线的 BEV PNG，生成 18×18 三分类标签。"""
import json
from pathlib import Path

import numpy as np
from PIL import Image


# ==================== 配置参数 ====================
DATA_ROOT = Path("/media/kemove/8T/ll/1/CR-Driving/Data/train_data")
#DATA_ROOT = Path("/media/kemove/8T/ll/1/CR-Driving/Data/val_data")
INPUT_DIR_NAME = "bev_graph_pre"
LABEL_DIR_NAME = "bev_seg_label"
DEBUG = False
DEBUG_DIR_NAME = "bev_seg_debug"

# NumPy 裁剪坐标：[y_start:y_end, x_start:x_end]
Y_START, Y_END = 29, 137
X_START, X_END = 21, 129

GRID_SIZE = 6             # 每个栅格包含 6×6 个像素
PIXEL_THRESHOLD = 5       # 严格大于 5，即至少 6 个像素

# 调试图颜色（RGB），索引对应类别 0、1、2
DEBUG_COLORS = np.array([
    [80, 80, 80],   # 0：背景，灰色
    [255, 0, 0],   # 1：车辆和行人，红色
    [0, 255, 0],   # 2：道路，绿色
], dtype=np.uint8)
# ================================================


def process_image(input_png, output_json, debug_png):
    # Pillow 使用 RGB 顺序，蓝色为 (0, 0, 255)。
    with Image.open(input_png) as image:
        bev = np.array(image.convert("RGB"))

    height, width = bev.shape[:2]
    if not (0 <= Y_START < Y_END <= height and
            0 <= X_START < X_END <= width):
        raise ValueError(f"裁剪范围超出图像尺寸：{width}×{height}")

    # 避免输出文件覆盖输入图像或彼此覆盖。
    paths = [input_png.resolve(), output_json.resolve()]
    if DEBUG:
        paths.append(debug_png.resolve())
    if len(set(paths)) != len(paths):
        raise ValueError("输入、JSON 输出和调试图路径必须不同。")

    # 1. 截取 108×108 的 BEV 区域。
    region = bev[Y_START:Y_END, X_START:X_END]

    # 2. 将裁剪区域划分为 18×18 个栅格，统计每个栅格内的像素数。
    h, w = region.shape[:2]
    if (h, w) != (18 * GRID_SIZE, 18 * GRID_SIZE):
        raise ValueError("裁剪区域必须能够划分为 18×18 个完整栅格。")
    background_mask = np.all(region == (0, 0, 0), axis=-1)
    actor_mask = np.all(region == (0, 0, 255), axis=-1)

    background_count = background_mask.reshape(18, GRID_SIZE, 18, GRID_SIZE).sum(axis=(1, 3))
    actor_count = actor_mask.reshape(18, GRID_SIZE, 18, GRID_SIZE).sum(axis=(1, 3))

    # 2: 默认道路；0: 背景像素超过阈值；1: 车辆/行人像素超过阈值。
    # 两类同时超过阈值时，车辆/行人优先，避免遗漏障碍物。
    label = np.full((18, 18), 2, dtype=np.uint8)
    label[background_count > PIXEL_THRESHOLD] = 0
    label[actor_count > PIXEL_THRESHOLD] = 1

    # 3. 保存二维 JSON 数组：label[row][col]，元素为 0、1 或 2。
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(label.tolist(), f, ensure_ascii=False, separators=(",", ":"))

    # 4. Debug：将标签颜色绘制到原图副本的对应区域。
    # 裁剪区域外的像素保持不变；不会修改原始 PNG。
    if DEBUG:
        debug_image = bev.copy()
        pixel_label = np.repeat(np.repeat(label, GRID_SIZE, axis=0), GRID_SIZE, axis=1)
        debug_image[Y_START:Y_END, X_START:X_END] = DEBUG_COLORS[pixel_label]
        debug_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(debug_image).save(debug_png)



def main():
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"数据根目录不存在：{DATA_ROOT}")

    # 输出目录与输入目录必须相互独立。
    names = [INPUT_DIR_NAME, LABEL_DIR_NAME]
    if DEBUG:
        names.append(DEBUG_DIR_NAME)
    if len(set(names)) != len(names) or any(
        not name or name in (".", "..") or Path(name).name != name
        for name in names
    ):
        raise ValueError("输入和输出目录必须是不同的单级目录名称。")

    # 只查找名称完全匹配的输入目录，不处理 Debug 图或其他 PNG。
    input_dirs = sorted(p for p in DATA_ROOT.rglob(INPUT_DIR_NAME) if p.is_dir())
    if not input_dirs:
        raise FileNotFoundError(f"未找到任何 {INPUT_DIR_NAME} 目录：{DATA_ROOT}")

    print(f"数据根目录：{DATA_ROOT}")
    print(f"找到 {len(input_dirs)} 个 BEV 输入目录。")
    total_success = 0
    total_failed = 0

    for index, input_dir in enumerate(input_dirs, 1):
        # 在当前输入目录的同级目录下分别保存 JSON 和 Debug PNG。
        label_dir = input_dir.parent / LABEL_DIR_NAME
        debug_dir = input_dir.parent / DEBUG_DIR_NAME
        if label_dir.resolve() == input_dir.resolve() or (DEBUG and (
            debug_dir.resolve() == input_dir.resolve() or
            debug_dir.resolve() == label_dir.resolve()
        )):
            raise ValueError(f"输入与输出目录发生路径冲突：{input_dir}")

        png_files = sorted(p for p in input_dir.glob("*.png") if p.is_file())
        print(f"[{index}/{len(input_dirs)}] {input_dir.relative_to(DATA_ROOT)}：{len(png_files)} 张图像", flush=True)
        success = 0
        failed = 0
        for input_png in png_files:
            output_json = label_dir / f"{input_png.stem}.json"
            debug_png = debug_dir / input_png.name
            try:
                process_image(input_png, output_json, debug_png)
                success += 1
            except Exception as exc:
                failed += 1
                print(f"  处理失败：{input_png} | {exc}", flush=True)

        total_success += success
        total_failed += failed
        print(f"  完成：成功 {success}，失败 {failed}", flush=True)

    print(f"\n全部处理结束：成功 {total_success} 张，失败 {total_failed} 张。")
    if total_failed:
        raise SystemExit(1)



if __name__ == "__main__":
    main()
