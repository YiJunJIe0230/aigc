# -*- coding: utf-8 -*-
"""
模块 7：内容维度分析（真实 prompt）
prompt 的风格、长度（复杂度）、模型，是否影响生成成功率

"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_T = ROOT / "output" / "tables"
OUT_F = ROOT / "output" / "figures"
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


#  1 ｜读 CSV → 筛行
events = pd.read_csv(PROC / "clean_events.csv")
gen = events[events["event_type"] == "generate"]
g = gen.dropna()

print("模块 7：内容维度分析（真实 prompt）")
print("generate 行数：", len(gen), "｜剔除字段缺失：", len(gen) - len(g), "｜有效：", len(g))
print(f"整体成功率：{g['is_success'].mean() * 100:.2f}% ｜失败：{int((g['is_success'] == 0).sum())} 条")



# 2 ｜自定义函数summary()
def summary(df, key, label):
    """按 key 列分组，返回：名称、生成次数、占比%、平均prompt长度、成功率、平均耗时ms"""
    t = df.groupby(key).agg(
        生成次数=("is_success", "size"),
        平均prompt长度=("prompt_len", "mean"),
        成功率=("is_success", "mean"),
        平均耗时ms=("duration_ms", "mean"),
    ).reset_index()
    t = t.rename(columns={key: label})
    t["占比%"] = (t["生成次数"] / len(df) * 100).round(1)
    t["成功率"] = (t["成功率"] * 100).round(1)
    t["平均prompt长度"] = t["平均prompt长度"].round(1)
    t["平均耗时ms"] = t["平均耗时ms"].round(0).astype(int)
    return t[[label, "生成次数", "占比%", "平均prompt长度", "成功率", "平均耗时ms"]]



#3｜按风格分组
style_t = summary(g, "style", "风格")
style_t = style_t.sort_values("生成次数", ascending=False).reset_index(drop=True)
style_t.to_csv(OUT_T / "07_风格对比.csv", index=False, encoding="utf-8")
print("\n[1] 风格对比")
print(style_t.to_string(index=False))



# 4｜按长度分 5 箱
g["长度分箱"] = pd.cut(
    g["prompt_len"],
    bins=[-1, 50, 100, 200, 400, np.inf],
    labels=["≤50", "51-100", "101-200", "201-400", ">400"],
)
rows = []
for name in ["≤50", "51-100", "101-200", "201-400", ">400"]:
    sub = g[g["长度分箱"] == name]
    rows.append({
        "长度分箱": name,
        "生成次数": len(sub),
        "占比%": round(len(sub) / len(g) * 100, 1),
        "平均prompt长度": round(sub["prompt_len"].mean(), 1),
        "成功率": round(sub["is_success"].mean() * 100, 1),
        "平均耗时ms": int(round(sub["duration_ms"].mean(), 0)),
    })
len_t = pd.DataFrame(rows)
len_t.to_csv(OUT_T / "07_长度分箱.csv", index=False, encoding="utf-8")
print("\n[2] 长度分箱")
print(len_t.to_string(index=False))



# 5｜按模型分组
model_t = summary(g, "model", "模型")
model_t = model_t.sort_values("生成次数", ascending=False).reset_index(drop=True)
model_t.to_csv(OUT_T / "07_模型对比.csv", index=False, encoding="utf-8")
print("\n[3] 模型对比")
print(model_t.to_string(index=False))


# 6 ｜控制长度后再比风格
sub = g[(g["prompt_len"] > 100) & (g["prompt_len"] <= 200)]
ctrl = sub.groupby("style").agg(
    样本数=("is_success", "size"),
    成功率=("is_success", "mean"),
).reset_index()
ctrl = ctrl.rename(columns={"style": "风格"})
ctrl["成功率"] = (ctrl["成功率"] * 100).round(1)
ctrl = ctrl.sort_values("样本数", ascending=False).reset_index(drop=True)
ctrl.to_csv(OUT_T / "07_同长度_风格对照.csv", index=False, encoding="utf-8")
print("\n[4] 控制长度 101-200 字符后的风格对照")
print(ctrl.to_string(index=False))



# 7 ｜取数工具 + 结论

def pick(df, key_col, key, val_col):
    return df[df[key_col] == key][val_col].iloc[0]

print("\n[结论]")
print(f"1) 3D {pick(style_t, '风格', '3D', '成功率')}% / 国风 {pick(style_t, '风格', '国风', '成功率')}% 成功率偏低，"
      f"平均长度 {pick(style_t, '风格', '3D', '平均prompt长度')} / {pick(style_t, '风格', '国风', '平均prompt长度')} 字符，"
      f"其他风格仅 {pick(style_t, '风格', '其他', '平均prompt长度')} 字符")
print(f"2) 长度越长成功率越低：≤50 {pick(len_t, '长度分箱', '≤50', '成功率')}% → "
      f"201-400 {pick(len_t, '长度分箱', '201-400', '成功率')}% → >400 {pick(len_t, '长度分箱', '>400', '成功率')}%")
print(f"3) 同样 101-200 字符：各风格 {ctrl['成功率'].min()}%–{ctrl['成功率'].max()}%；"
      f"三个模型 {model_t['成功率'].min()}%–{model_t['成功率'].max()}%")
print("4) 结论：失败主要由 prompt 长度/复杂度驱动，不是风格或模型偏见")


# ============================================================
# 8 ｜图 1：各风格成功率（横向条形图）

show = style_t.sort_values("成功率")
names = show["风格"] + "（n=" + show["生成次数"].astype(str) + "）"
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.barh(names, show["成功率"], color="#4C78A8")
for b in bars:
    w = b.get_width()
    ax.text(w + 0.15, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9)
ax.axvline(g["is_success"].mean() * 100, color="gray", ls="--", lw=1)
ax.set_xlim(85, 100)
ax.set_xlabel("生成成功率（%）")
ax.set_title(f"各风格 prompt 生成成功率（虚线=整体 {g['is_success'].mean() * 100:.1f}%）")
fig.tight_layout()
fig.savefig(OUT_F / "07_风格_成功率.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# ============================================================
# 9 ｜图 2：长度分箱成功率（竖向条形图）
xlabels = len_t["长度分箱"] + "\n(n=" + len_t["生成次数"].astype(str) + ")"
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(xlabels, len_t["成功率"], color="#4C78A8")
for b in bars:
    h = b.get_height()
    ax.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", fontsize=9)
ax.axhline(g["is_success"].mean() * 100, color="gray", ls="--", lw=1)
ax.set_ylim(80, 100)
ax.set_xlabel("prompt 长度分箱（字符）")
ax.set_ylabel("生成成功率（%）")
ax.set_title("prompt 越长，生成成功率越低")
fig.tight_layout()
fig.savefig(OUT_F / "07_长度_成功率.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\n已保存：4 张表 + 2 张图")
