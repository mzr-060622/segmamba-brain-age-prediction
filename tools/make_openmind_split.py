# -*- coding: utf-8 -*-
"""生成 v16 的 OpenMind 划分文件（openmind_split.json）。

用法：
    python tools/make_openmind_split.py /path/to/OpenMind_merged_4ds/participants.tsv
    python tools/make_openmind_split.py /path/to/participants.tsv --out openmind_split.json

划分口径（与论文/实验记录一致，固定种子，结果确定）：
  * 有效样本：participants.tsv 中年龄 5–88 岁、npy 非空的样本，共 1843 人；
  * 参照 OpenBHB 的 train / internal_test / external_test = 3227 / 362 / 395，
    OpenMind 整体取 1493 / 167 / 183；
  * 按 4 个 OpenMind 子数据集分层；每个子集内按年龄（再按 pid、npy）排序后，
    用固定随机种子打乱 train/val/test 标签，使各折年龄分布相近；
  * 以 npy 相对路径作为唯一样本键（不同子数据集存在重复的 participant_id）。

输出文件只保存每一折的 npy 相对路径（不含 participant_id / 年龄），
训练时年龄从参与者自己的 participants.tsv 读取。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SEED = 20261226
TARGET = {"train": 1493, "val": 167, "test": 183}
REFERENCE = {"train": 3227, "internal_test": 362, "external_test": 395}
EXPECTED_TOTAL = 1843
EXPECTED_BY_DATASET = {
    "AOMIC-ID1000": 927, "AgeRisk": 187, "DallasLifespan": 429, "NeurocognitiveAging": 300,
}


def read_rows(participants: Path):
    rows = []
    with open(participants, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                age = float(r.get("age", ""))
            except (TypeError, ValueError):
                continue
            if age < 5 or age >= 89:
                continue
            rel = (r.get("npy") or "").strip()
            if not rel:
                continue
            rows.append(dict(dataset=r["dataset"], pid=r["participant_id"].strip(),
                             age=age, npy=rel))
    return rows


def main():
    p = argparse.ArgumentParser("Generate the v16 OpenMind split manifest")
    p.add_argument("participants", type=Path, help="OpenMind_merged_4ds/participants.tsv")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "openmind_split.json",
                   help="输出路径（默认：仓库根目录的 openmind_split.json）")
    args = p.parse_args()

    rows = read_rows(args.participants)
    if len(rows) != EXPECTED_TOTAL:
        raise SystemExit(
            f"有效样本数为 {len(rows)}，与 v16 定义的 {EXPECTED_TOTAL} 不一致；"
            f"请确认使用的是 OpenMind 四数据集合并后的 participants.tsv（过滤年龄 5–88 岁）。")

    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    got = {k: len(v) for k, v in by_ds.items()}
    if got != EXPECTED_BY_DATASET:
        raise SystemExit(f"各子数据集样本数 {got} 与 v16 定义 {EXPECTED_BY_DATASET} 不一致")

    # 每个子集的三折人数：按 OpenBHB 比例取整，再用最大余数法分配剩余名额，
    # 最后把 DallasLifespan 的 1 个 test 名额调到 train，使合计严格为 1493/167/183。
    total_ref = sum(REFERENCE.values())
    alloc = {}
    for ds, group in by_ds.items():
        n = len(group)
        exact = {
            s: n * REFERENCE[{"train": "train", "val": "internal_test",
                             "test": "external_test"}[s]] / total_ref
            for s in TARGET
        }
        base = {s: math.floor(exact[s]) for s in TARGET}
        left = n - sum(base.values())
        for s in sorted(TARGET, key=lambda s: exact[s] - base[s], reverse=True)[:left]:
            base[s] += 1
        alloc[ds] = base
    if sum(a["train"] for a in alloc.values()) != 1492:
        raise SystemExit("内部错误：分层名额合计与预期不符")
    if alloc["DallasLifespan"] != {"train": 347, "val": 39, "test": 43}:
        raise SystemExit(f"内部错误：DallasLifespan 名额异常 {alloc['DallasLifespan']}")
    alloc["DallasLifespan"] = {"train": 348, "val": 39, "test": 42}
    if {s: sum(a[s] for a in alloc.values()) for s in TARGET} != TARGET:
        raise SystemExit("内部错误：三折合计与目标不符")

    split = {s: [] for s in TARGET}
    for ds in sorted(by_ds):
        group = sorted(by_ds[ds], key=lambda r: (r["age"], r["pid"], r["npy"]))
        labels = (["train"] * alloc[ds]["train"] + ["val"] * alloc[ds]["val"]
                  + ["test"] * alloc[ds]["test"])
        rng = random.Random("v16-openmind-%d-%s" % (SEED, ds))
        rng.shuffle(labels)
        for r, s in zip(group, labels):
            split[s].append(r["npy"])
    for s in TARGET:
        if len(split[s]) != TARGET[s]:
            raise SystemExit(f"内部错误：{s} 折人数 {len(split[s])} != {TARGET[s]}")

    manifest = {
        "version": "v16",
        "seed": SEED,
        "source": "OpenMind_merged_4ds/participants.tsv",
        "note": ("counts follow OpenBHB train/internal_test/external_test = 3227/362/395; "
                 "per-dataset stratification; age-sorted label assignment; "
                 "entries are npy relative paths only"),
        "target_counts": TARGET,
        "reference_counts": REFERENCE,
        "by_dataset": {ds: {"total": len(by_ds[ds]), **alloc[ds]} for ds in sorted(by_ds)},
        "splits": {s: [{"npy": npy} for npy in split[s]] for s in TARGET},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    for s in ("train", "val", "test"):
        print(f"  {s}: {len(split[s])}")


if __name__ == "__main__":
    main()
