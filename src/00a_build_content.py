# -*- coding: utf-8 -*-
"""
模块 0-A：从 DiffusionDB 真实数据中抽取 prompt，建成 content_prompts.csv
================================================================
输入：data/real/diffusiondb_metadata.parquet   200 万条真实用户生成记录
输出：data/raw/content_prompts.csv              10 万条抽样，全部为真实 prompt

字段说明（全部来自 DiffusionDB 原始元数据，未做任何编造）：
  prompt       用户真实输入的提示词原文
  prompt_len   字符数（真实计算，不是随机数）
  style        按关键词规则从 prompt 原文映射的风格分类（规则由本项目定义）
  step         生成步数（真实值）
  cfg          提示词引导强度（真实值）
  width/height 图片尺寸（真实值）
  user_name    原始用户名（哈希，可做用户维度统计）
  timestamp    原始生成时间（真实值）
  prompt_nsfw  内容安全评分（0-1，越低越安全）

运行：python src/00a_build_content.py
================================================================
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "real" / "diffusiondb_metadata.parquet"
OUT = ROOT / "data" / "raw" / "content_prompts.csv"

SAMPLE_N = 100_000
SEED = 20261214

# ---------------- 风格映射规则 ----------------
# 按顺序匹配，先命中先归类。规则是"从 prompt 原文里找关键词"，属于本项目定义。
STYLE_RULES = [
    ("国风", r"chinese|ink\s*(wash|painting)?|guofeng|hanfu|porcelain|dunhuang|mandarin|oriental|watercolor lotus"),
    ("动漫", r"anime|manga|waifu|ghibli|cartoon|pixar|comic|chibi|cel[\s-]?shad"),
    ("3D",   r"\b3d\b|octane|unreal|blender|c4d|cinema\s*4d|isometric|zbrush|substance|ray\s*trac"),
    ("写实", r"photo|realistic|dslr|35mm|hyperreal|portrait|cinematic|film grain|analog|raw photo"),
]


def map_style(prompt: str) -> str:
    low = prompt.lower()
    for name, pattern in STYLE_RULES:
        if re.search(pattern, low):
            return name
    return "其他"


# ---------------- 读取真实元数据 ----------------
print("=" * 66)
print("读取 DiffusionDB 元数据 ...")
cols = ["prompt", "step", "cfg", "width", "height", "user_name", "timestamp", "prompt_nsfw"]
table = pq.read_table(SRC, columns=cols)
df = table.to_pandas()
print(f"  原始记录: {len(df):,} 条")

# ---------------- 清洗 ----------------
before = len(df)
df = df.dropna(subset=["prompt"])
df = df[df["prompt"].str.strip().str.len().between(5, 500)]     # 去掉空、超长

# 真实数据里的脏值：cfg 有 -2147483648 / inf，step 有 0
df = df[df["cfg"].between(1, 30)]                                # guidance 合理区间 1-30
df = df[df["step"].between(10, 150)]                             # 步数合理区间 10-150

df = df[df["prompt_nsfw"] < 0.15]                                # 去掉不安全内容（收紧）
NSFW_WORDS = r"\b(nsfw|nude|naked|hentai|erotic|porn|lingerie)\b"
df = df[~df["prompt"].str.lower().str.contains(NSFW_WORDS, regex=True, na=False)]

df = df.drop_duplicates(subset=["prompt"])                       # 同一条 prompt 只留一次
print(f"  清洗后  : {len(df):,} 条（去空/去超长/去异常参数/去不安全/去重，减少 {before - len(df):,}）")

# ---------------- 风格分类 ----------------
df["style"] = df["prompt"].map(map_style)
df["prompt_len"] = df["prompt"].str.len()

print("\n风格分布（按真实 prompt 关键词映射）：")
vc = df["style"].value_counts()
for k, v in vc.items():
    print(f"  {k:4s} {v:>8,}  {v/len(df)*100:5.2f}%")

# ---------------- prompt 长度分布 ----------------
print("\nprompt 长度（字符）分位数：")
for q in [0.05, 0.25, 0.50, 0.75, 0.95]:
    print(f"  P{int(q*100):02d} = {df['prompt_len'].quantile(q):.0f}")
print(f"  均值 = {df['prompt_len'].mean():.1f}   最大 = {df['prompt_len'].max():.0f}")

# ---------------- 生成参数分布 ----------------
print("\n生成参数（真实值）：")
for c in ["step", "cfg", "width", "height"]:
    print(f"  {c:8s} 均值={df[c].mean():8.2f}  中位数={df[c].median():8.1f}  取值={sorted(df[c].unique())[:8]}")

# ---------------- 真实用户维度 ----------------
print("\n真实用户（原始 user_name）：")
per_user = df.groupby("user_name").size()
print(f"  去重后用户数 = {len(per_user):,}")
print(f"  人均生成图数 = {per_user.mean():.1f}   最多 = {per_user.max()}   只有 1 张的占比 = {(per_user == 1).mean()*100:.1f}%")

# ---------------- 抽样 10 万条 ----------------
print("\n" + "=" * 66)
rng = np.random.default_rng(SEED)
n = min(SAMPLE_N, len(df))
idx = rng.choice(len(df), size=n, replace=False)
sample = df.iloc[idx].copy()
sample = sample.rename(columns={"prompt": "prompt_text", "cfg": "guidance"})
sample["prompt_id"] = [f"P{i:06d}" for i in range(1, len(sample) + 1)]
sample = sample[["prompt_id", "prompt_text", "prompt_len", "style",
                 "step", "guidance", "width", "height",
                 "user_name", "timestamp", "prompt_nsfw"]]
sample = sample.reset_index(drop=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
sample.to_csv(OUT, index=False, encoding="utf-8")
print(f"已保存 {len(sample):,} 条真实 prompt -> {OUT.relative_to(ROOT)}")
print(f"文件大小: {OUT.stat().st_size/1024/1024:.2f} MB")

print("\n抽样后的风格分布（应与总体一致）：")
for k, v in sample["style"].value_counts().items():
    print(f"  {k:4s} {v:>7,}  {v/len(sample)*100:5.2f}%")

print("\n前 3 条样例：")
for i in range(3):
    r = sample.iloc[i]
    print(f"  [{r['style']}] len={r['prompt_len']:3.0f} step={r['step']} cfg={r['guidance']}")
    print(f"    {r['prompt_text'][:100]}")
print("=" * 66)
