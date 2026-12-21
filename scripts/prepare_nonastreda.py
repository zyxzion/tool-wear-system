"""把 Nonastreda 数据集整理成训练脚本要求的目录结构。

数据来源：Hugging Face 镜像 hubtru/nonastreda（CC BY 4.0），对应
Data in Brief 2025 论文与 Mendeley Data 存档 10.17632/m892d2wtzh.1。
原目录下只有 tool/ 显微图与 metadata.csv 时即可运行：

    python scripts/prepare_nonastreda.py

输出的目录形如 data/wear_images/T01/轻微/T1R2B1.jpg，供 model/train.py 直接使用。
标签映射：sharp → 轻微，used → 中等，dulled → 严重。
"""
import os, re, shutil
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "nonastreda_raw")
OUT = os.path.join(ROOT, "data", "wear_images")
LABEL_MAP = {"sharp": "轻微", "used": "中等", "dulled": "严重"}


def main():
    meta = pd.read_csv(os.path.join(RAW, "metadata.csv"))
    meta = meta.dropna(subset=["sample_id", "image_label", "tool_file_name"])
    meta = meta[meta["image_label"].isin(LABEL_MAP)]

    miss, copied = [], 0
    for _, r in meta.iterrows():
        m = re.match(r"T(\d+)R(\d+)B(\d+)", str(r["sample_id"]))
        if not m:
            miss.append(str(r["sample_id"]))
            continue
        tool = f"T{int(m.group(1)):02d}"
        src = os.path.join(RAW, r["tool_file_name"].replace("/", os.sep))
        if not os.path.exists(src):
            miss.append(str(r["sample_id"]))
            continue
        dst_dir = os.path.join(OUT, tool, LABEL_MAP[r["image_label"]])
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
        copied += 1

    print(f"整理完成：{copied} 张，缺失 {len(miss)} 张")
    if miss:
        print("缺失样本前 5 个：", miss[:5])
    stat = pd.crosstab(meta["sample_id"].str.extract(r"(T\d+)")[0], meta["image_label"])
    print(stat.to_string())


if __name__ == "__main__":
    main()
