"""从 18×18 二分类占用 BEV JSON 生成静态距离势场 BEV 标签。"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


# ==================== 配置参数 ====================
DATA_ROOT = Path("/media/kemove/8T/ll/1/CR-Driving/Data")

DATA_SPLITS = ["train_data"]
#DATA_SPLITS = ["val_data"]

INPUT_DIR_NAME = "bev_occ_label"
LABEL_DIR_NAME = "bev_potential_label"
DEBUG = False
DEBUG_DIR_NAME = "bev_potential_debug"

GRID_SHAPE = (18, 18)
SIGMA = 1.0  # 风险扩散系数，单位：栅格（1 个栅格 = 1.2 m）
DEBUG_SCALE = 6  # Debug 图中每个栅格显示为 6×6 像素

# 连续颜色映射：低风险绿色 -> 黄色 -> 高风险红色（RGB）。
DEBUG_COLORS = np.array([
    [0, 255, 0],
    [255, 255, 0],
    [255, 0, 0],
], dtype=np.float64)
# =================================================


def generate_potential(occ):
    """0 表示道路，1 表示占用；输出 [0, 1] 的连续风险势场。"""
    occ = np.asarray(occ)
    if occ.shape != GRID_SHAPE:
        raise ValueError(f"占用标签尺寸错误：{occ.shape}，预期 {GRID_SHAPE}")
    if not np.isin(occ, [0, 1]).all():
        raise ValueError("占用标签只能包含 0 和 1。")
    if not np.isfinite(SIGMA) or SIGMA <= 0:
        raise ValueError("SIGMA 必须为有限正数。")

    # 没有占用栅格时，不人为引入图像边界风险。
    if not np.any(occ == 1):
        return np.zeros(GRID_SHAPE, dtype=np.float64)

    # EDT 计算非零元素到最近零元素的欧氏距离。
    # 因此传入 occ == 0，使占用栅格对应 False（0）。
    # 距离单位为栅格，而非像素或米。
    distance = distance_transform_edt(occ == 0)

    # 高斯距离势场：占用位置 d=0、风险=1；离占用位置越远，风险越低。
    potential = np.exp(-(distance ** 2) / (2.0 * SIGMA ** 2))
    return potential


def save_debug(potential, debug_png):
    """生成独立的风险热力图，不读取或修改原始 BEV PNG。"""
    from PIL import Image

    # 在绿色、黄色、红色三个颜色节点之间进行线性插值。
    colors = np.stack([
        np.interp(potential, [0.0, 0.5, 1.0], DEBUG_COLORS[:, i])
        for i in range(3)
    ], axis=-1)
    colors = np.rint(colors).astype(np.uint8)
    colors = np.repeat(np.repeat(colors, DEBUG_SCALE, axis=0), DEBUG_SCALE, axis=1)
    debug_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colors).save(debug_png)


def process_label(input_json, output_json, debug_png):
    paths = [input_json.resolve(), output_json.resolve()]
    if DEBUG:
        paths.append(debug_png.resolve())
    if len(set(paths)) != len(paths):
        raise ValueError("输入、JSON 输出和 Debug 路径必须不同。")

    with input_json.open("r", encoding="utf-8") as f:
        occ = json.load(f)
    potential = generate_potential(occ)

    # 保留连续浮点数，不进行六分类离散化，也不修改原始 occ JSON。
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(potential.tolist(), f, ensure_ascii=False,
                  separators=(",", ":"), allow_nan=False)

    if DEBUG:
        save_debug(potential, debug_png)


def main():
    if not np.isfinite(SIGMA) or SIGMA <= 0:
        raise ValueError("SIGMA 必须为有限正数。")
    names = [INPUT_DIR_NAME, LABEL_DIR_NAME]
    if DEBUG:
        names.append(DEBUG_DIR_NAME)
    if len(set(names)) != len(names) or any(
        not name or name in (".", "..") or Path(name).name != name
        for name in names
    ):
        raise ValueError("输入和输出目录必须是不同的单级目录名称。")

    # 递归查找训练集和验证集中的 bev_occ_label 目录。
    input_dirs = []
    for split in DATA_SPLITS:
        split_root = DATA_ROOT / split
        if not split_root.is_dir():
            raise FileNotFoundError(f"数据目录不存在：{split_root}")
        dirs = sorted(p for p in split_root.rglob(INPUT_DIR_NAME) if p.is_dir())
        if not dirs:
            raise FileNotFoundError(f"未找到任何 {INPUT_DIR_NAME} 目录：{split_root}")
        input_dirs.extend(dirs)
        print(f"{split}：找到 {len(dirs)} 个占用 BEV 目录。", flush=True)

    total_success = 0
    total_failed = 0
    for index, input_dir in enumerate(input_dirs, 1):
        label_dir = input_dir.parent / LABEL_DIR_NAME
        debug_dir = input_dir.parent / DEBUG_DIR_NAME
        if label_dir.resolve() == input_dir.resolve() or (DEBUG and (
            debug_dir.resolve() == input_dir.resolve() or
            debug_dir.resolve() == label_dir.resolve()
        )):
            raise ValueError(f"输入与输出目录发生路径冲突：{input_dir}")

        json_files = sorted(p for p in input_dir.glob("*.json") if p.is_file())
        print(f"[{index}/{len(input_dirs)}] {input_dir.relative_to(DATA_ROOT)}："
              f"{len(json_files)} 个标签", flush=True)
        success = 0
        failed = 0
        for input_json in json_files:
            output_json = label_dir / input_json.name
            debug_png = debug_dir / f"{input_json.stem}.png"
            try:
                process_label(input_json, output_json, debug_png)
                success += 1
            except Exception as exc:
                failed += 1
                print(f"  处理失败：{input_json} | {exc}", flush=True)

        total_success += success
        total_failed += failed
        print(f"  完成：成功 {success}，失败 {failed}", flush=True)

    print(f"\n全部处理结束：成功 {total_success}，失败 {total_failed}。")
    if total_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
