
"""递归生成去除认知视场约束的 CR-BEV 标签。"""

import json
from pathlib import Path

import numpy as np
from PIL import Image


# ==================== 配置参数 ====================

DATA_ROOT = Path("/media/kemove/8T/ll/1/CR-Driving/Data/train_data")
#DATA_ROOT = Path("/media/kemove/8T/ll/1/CR-Driving/Data/val_data")

INPUT_DIR_NAME = "bev_graph_pre"
ORIGINAL_LABEL_DIR_NAME = "bev_risk_map_18x18_6"
LABEL_DIR_NAME = "bev_no_fov_label"

DEBUG = False
DEBUG_DIR_NAME = "bev_no_fov_debug"

# 裁剪范围
Y_START, Y_END = 29, 137
X_START, X_END = 21, 129

GRID_SIZE = 6
PIXEL_THRESHOLD = 5
GRID_SHAPE = (18, 18)

# 区域划分：从上到下为 Zone C、Zone B、Zone A
ZONE_CLASSES = np.array(
    [3] * 5 + [2] * 5 + [1] * 8,
    dtype=np.uint8
)

# Debug RGB 颜色
DEBUG_COLORS = np.array([
    [169, 36, 36],    # L0：盲区（生成后不存在）
    [241, 139, 110],  # L1：近距离障碍物
    [252, 211, 166],  # L2：中距离障碍物
    [173, 216, 230],  # L3：远距离障碍物
    [52, 131, 184],   # L4：左右转向区域
    [10, 60, 115],    # L5：前向驾驶走廊
], dtype=np.uint8)

# ================================================


def process_image(
    input_png,
    original_json,
    output_json,
    debug_png
):
    # 1. 读取原始 BEV 图像
    with Image.open(input_png) as image:
        bev = np.array(image.convert("RGB"))

    height, width = bev.shape[:2]

    if not (
        0 <= Y_START < Y_END <= height
        and 0 <= X_START < X_END <= width
    ):
        raise ValueError(
            f"裁剪范围超出图像尺寸：{width}×{height}"
        )

    # 防止覆盖原始文件
    paths = [
        input_png.resolve(),
        original_json.resolve(),
        output_json.resolve()
    ]

    if DEBUG:
        paths.append(debug_png.resolve())

    if len(set(paths)) != len(paths):
        raise ValueError("输入与输出文件路径发生冲突。")

    # 2. 读取原始六分类 CR-BEV 标签
    with original_json.open("r", encoding="utf-8") as f:
        original_label = np.asarray(json.load(f))

    if original_label.shape != GRID_SHAPE:
        raise ValueError(
            f"原始标签尺寸错误：{original_label.shape}"
        )

    if not np.issubdtype(original_label.dtype, np.integer):
        raise ValueError("原始标签必须为整数。")

    if not np.isin(original_label, [0, 1, 2, 3, 4, 5]).all():
        raise ValueError("原始标签包含非法类别。")

    original_label = original_label.astype(np.uint8)

    # 3. 裁剪 108×108 BEV 区域
    region = bev[Y_START:Y_END, X_START:X_END]

    h, w = region.shape[:2]

    if (h, w) != (18 * GRID_SIZE, 18 * GRID_SIZE):
        raise ValueError(
            "裁剪区域必须能够划分为18×18个完整栅格。"
        )

    # 4. 统计黑色和蓝色像素
    background_mask = np.all(
        region == (0, 0, 0), axis=-1
    )

    actor_mask = np.all(
        region == (0, 0, 255), axis=-1
    )

    background_count = background_mask.reshape(
        18, GRID_SIZE, 18, GRID_SIZE
    ).sum(axis=(1, 3))

    actor_count = actor_mask.reshape(
        18, GRID_SIZE, 18, GRID_SIZE
    ).sum(axis=(1, 3))

    # 与原有 Occupancy BEV 的判定规则一致
    occupied = (
        (background_count > PIXEL_THRESHOLD)
        | (actor_count > PIXEL_THRESHOLD)
    )

    # 5. 复制原始标签
    label = original_label.copy()

    # 仅处理原始 L0 区域
    blind_mask = original_label == 0

    # 各个栅格对应的障碍物类别
    zone_map = np.broadcast_to(
        ZONE_CLASSES[:, None],
        GRID_SHAPE
    )

    # 原 L0 中未占用的区域默认归类为 L4
    label[blind_mask] = 4

    # 原 L0 中被占用的区域：
    # Zone A -> L1
    # Zone B -> L2
    # Zone C -> L3
    occupied_blind = blind_mask & occupied

    label[occupied_blind] = zone_map[occupied_blind]

    # 6. 保留论文中的前向驾驶走廊规则
    # 第8～11列为前向驾驶走廊（Python索引7:11）。
    # 正常情况下，这部分原始标签中没有L0。
    forward_mask = np.zeros(
        GRID_SHAPE, dtype=bool
    )
    forward_mask[:, 7:11] = True

    forward_free = (
        blind_mask
        & (~occupied)
        & forward_mask
    )

    label[forward_free] = 5

    # 7. 检查生成结果
    if not np.isin(label, [1, 2, 3, 4, 5]).all():
        raise ValueError("新标签存在非法类别或残余L0。")

    # 原本不是L0的位置必须完全保持不变
    if not np.array_equal(
        label[~blind_mask],
        original_label[~blind_mask]
    ):
        raise ValueError("原始非L0栅格被意外修改。")

    changed_count = np.count_nonzero(
        label != original_label
    )

    if changed_count != np.count_nonzero(blind_mask):
        raise ValueError("修改数量与原始L0数量不一致。")

    # 8. 保存新的 JSON 标签
    output_json.parent.mkdir(
        parents=True, exist_ok=True
    )

    with output_json.open("w", encoding="utf-8") as f:
        json.dump(
            label.tolist(),
            f,
            ensure_ascii=False,
            separators=(",", ":")
        )

    # 9. Debug：将标签绘制在原始图像副本上
    if DEBUG:
        debug_image = bev.copy()

        pixel_label = np.repeat(
            np.repeat(
                label,
                GRID_SIZE,
                axis=0
            ),
            GRID_SIZE,
            axis=1
        )

        debug_image[
            Y_START:Y_END,
            X_START:X_END
        ] = DEBUG_COLORS[pixel_label]

        debug_png.parent.mkdir(
            parents=True, exist_ok=True
        )

        Image.fromarray(debug_image).save(debug_png)

    return (
        label,
        int(changed_count),
        int(forward_free.sum())
    )


def main():

    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(
            f"数据根目录不存在：{DATA_ROOT}"
        )

    # 检查输入输出目录名称
    names = [
        INPUT_DIR_NAME,
        ORIGINAL_LABEL_DIR_NAME,
        LABEL_DIR_NAME,
        DEBUG_DIR_NAME
    ]

    if len(set(names)) != len(names) or any(
        not name
        or name in (".", "..")
        or Path(name).name != name
        for name in names
    ):
        raise ValueError(
            "输入和输出目录必须是不同的单级目录名称。"
        )

    # 递归查找各路线中的 bev_graph_pre
    input_dirs = sorted(
        p for p in DATA_ROOT.rglob(INPUT_DIR_NAME)
        if p.is_dir()
    )

    if not input_dirs:
        raise FileNotFoundError(
            f"未找到任何 {INPUT_DIR_NAME} 目录。"
        )

    print(f"数据根目录：{DATA_ROOT}")
    print(f"找到 {len(input_dirs)} 个 BEV 输入目录。")

    total_success = 0
    total_failed = 0
    total_changed = 0
    total_forward = 0

    # 用于统计各类别的栅格数量
    class_counts = np.zeros(6, dtype=np.int64)

    for index, input_dir in enumerate(input_dirs, 1):

        original_dir = (
            input_dir.parent / ORIGINAL_LABEL_DIR_NAME
        )

        label_dir = (
            input_dir.parent / LABEL_DIR_NAME
        )

        debug_dir = (
            input_dir.parent / DEBUG_DIR_NAME
        )

        dirs = [
            input_dir.resolve(),
            original_dir.resolve(),
            label_dir.resolve()
        ]

        if DEBUG:
            dirs.append(debug_dir.resolve())

        if len(set(dirs)) != len(dirs):
            raise ValueError(
                f"输入与输出目录发生冲突：{input_dir}"
            )

        png_files = sorted(
            p for p in input_dir.glob("*.png")
            if p.is_file()
        )

        print(
            f"[{index}/{len(input_dirs)}] "
            f"{input_dir.relative_to(DATA_ROOT)}："
            f"{len(png_files)} 张图像",
            flush=True
        )

        success = 0
        failed = 0

        if not png_files:
            total_failed += 1
            print("  处理失败：未找到PNG图像。")
            continue

        for input_png in png_files:

            original_json = (
                original_dir / f"{input_png.stem}.json"
            )

            output_json = (
                label_dir / f"{input_png.stem}.json"
            )

            debug_png = (
                debug_dir / input_png.name
            )

            try:
                label, changed, forward = process_image(
                    input_png,
                    original_json,
                    output_json,
                    debug_png
                )

                class_counts += np.bincount(
                    label.flatten(),
                    minlength=6
                )

                total_changed += changed
                total_forward += forward

                success += 1

            except Exception as exc:
                failed += 1

                print(
                    f"  处理失败：{input_png} | {exc}",
                    flush=True
                )

        total_success += success
        total_failed += failed

        print(
            f"  完成：成功 {success}，失败 {failed}",
            flush=True
        )

    # 输出最终统计结果
    print("\n========== 处理结果 ==========")

    print(f"成功：{total_success}")
    print(f"失败：{total_failed}")
    print(f"重新分类的L0栅格总数：{total_changed}")
    print(f"中央走廊恢复为L5的数量：{total_forward}")

    total_cells = class_counts.sum()

    print("\n========== 类别分布 ==========")

    for i in range(6):
        ratio = (
            class_counts[i] / total_cells * 100
            if total_cells > 0 else 0
        )

        print(
            f"L{i}: {class_counts[i]} "
            f"({ratio:.4f}%)"
        )

    if total_failed or not total_success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

