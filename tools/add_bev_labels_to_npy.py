
import numpy as np
from pathlib import Path


# ==================== 配置参数 ====================
INPUT_NPY = Path("/media/kemove/8T/ll/1/CR-Driving/Data/train_data/packed_data_normal.npy")
OUTPUT_NPY = Path("/media/kemove/8T/ll/1/CR-Driving/Data/train_data/packed_data_normal_new.npy")

#INPUT_NPY = Path("/media/kemove/8T/ll/1/CR-Driving/Data/val_data/packed_data_normal.npy")
#OUTPUT_NPY = Path("/media/kemove/8T/ll/1/CR-Driving/Data/val_data/packed_data_normal_new.npy")

SOURCE_KEY = "risk_map_18x18_6"
SOURCE_DIR = "bev_risk_map_18x18_6"

NEW_KEYS = {
    "bev_seg_label": "bev_seg_label",
    "bev_occ_label": "bev_occ_label",
}
# =================================================


def replace_path(data, old_dir, new_dir):
    """递归替换路径中的指定目录名称，保留原有数据结构。"""

    if isinstance(data, str):
        return data.replace(
            f"/{old_dir}/",
            f"/{new_dir}/"
        )

    if isinstance(data, list):
        return [
            replace_path(item, old_dir, new_dir)
            for item in data
        ]

    if isinstance(data, tuple):
        return tuple(
            replace_path(item, old_dir, new_dir)
            for item in data
        )

    if isinstance(data, np.ndarray):
        result = [
            replace_path(item, old_dir, new_dir)
            for item in data.flat
        ]

        if data.dtype.kind in ("U", "S"):
            return np.array(result).reshape(data.shape)

        output = np.empty(data.shape, dtype=object)

        for i, item in enumerate(result):
            output.flat[i] = item

        return output

    raise TypeError(f"不支持的数据类型：{type(data)}")


def main():
    # 1. 检查输入和输出路径
    if not INPUT_NPY.is_file():
        raise FileNotFoundError(f"文件不存在：{INPUT_NPY}")

    if INPUT_NPY.resolve() == OUTPUT_NPY.resolve():
        raise ValueError("输入和输出文件不能相同。")

    # 2. 读取原始 NPY 文件
    data = np.load(INPUT_NPY, allow_pickle=True).item()

    if not isinstance(data, dict):
        raise TypeError("NPY 文件中的数据不是字典。")

    if SOURCE_KEY not in data:
        raise KeyError(f"未找到键：{SOURCE_KEY}")

    print("原始数据包含以下键：")

    for key in data:
        print(f"  {key}")

    source_data = data[SOURCE_KEY]

    print(f"\n原始样本数量：{len(source_data)}")

    # 3. 生成新的 BEV 标签路径
    for new_key, new_dir in NEW_KEYS.items():
        data[new_key] = replace_path(
            source_data,
            SOURCE_DIR,
            new_dir
        )

        print(
            f"生成 {new_key}："
            f"{len(data[new_key])} 个样本"
        )

    # 4. 保存新的 NPY 文件
    OUTPUT_NPY.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_NPY, data)

    # 5. 输出第一个样本，检查路径是否正确
    if len(source_data) > 0:
        print("\n第一个样本的路径对比：")

        print(f"\n{SOURCE_KEY}:")
        print(data[SOURCE_KEY][0])

        for new_key in NEW_KEYS:
            print(f"\n{new_key}:")
            print(data[new_key][0])

    print("\n全部处理完成！")
    print(f"最终键数量：{len(data)}")
    print(f"输出文件：{OUTPUT_NPY.resolve()}")


if __name__ == "__main__":
    main()

