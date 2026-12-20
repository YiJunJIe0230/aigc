# -*- coding: utf-8 -*-
"""
模块 4：留存分析（cohort）

"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_T = ROOT / "output" / "tables"
OUT_F = ROOT / "output" / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

users = pd.read_csv(PROC / "clean_users.csv")
events = pd.read_csv(PROC / "clean_events.csv")

print("=" * 60)
print("模块 4：留存分析（cohort）")
print("=" * 60)

DAYS = [1, 3, 7, 14, 30]
ret = []          # 每行一个 cohort

# 1. 日期转类型 + cohort 月 
print("\n[1] 日期与 cohort")
users["register_date"]=pd.to_datetime(users["register_date"])
users["pay_date"]=pd.to_datetime(users["pay_date"])
users["cohort"]=users["register_date"].dt.to_period("M").astype("str")
print(users["cohort"].value_counts())


# 2. 每条事件是注册后第几天
print("\n[2] 事件 → day_n")
events["event_date"]=pd.to_datetime(events["event_date"])
m=events.merge(users[["user_id","register_date","cohort"]],on="user_id",how="left")
m["day_n"]=(m["event_date"]-m["register_date"]).dt.days



# 3. 每人每天只算一次
print("\n[3] 每人每天的活跃对")
m=m.drop_duplicates(subset=["user_id","cohort","day_n"])
print("去重后 用户×天 组合数:", len(m))



#4. cohort × 天 → 留存率 
print("\n[4] cohort 留存矩阵")
cut=events["event_date"].max()
print("数据截止:", cut.date())
for i in sorted(m["cohort"].drop_duplicates()):
    sub=users[users["cohort"]==i]
    sub1=m[m["cohort"]==i]
    users1=sub.drop_duplicates("user_id")
    row = {"cohort": i, "用户数": len(users1)}
    for o in DAYS:
         mu=(users1["register_date"]+pd.Timedelta(days=o)<=cut).sum()
         zi=(sub1["day_n"]==o).sum()
         if mu==0:
             r=None
         else:
             r=round(zi/mu*100,2)
         row[f"D{o}"]=r
    ret.append(row)
ret = pd.DataFrame(ret)
print(ret)
ret.to_csv(OUT_T / "04_cohort.csv", index=False, encoding="utf-8")

#5. 热力图 
print("\n[5] 画热力图")
mat = ret[["D1", "D3", "D7", "D14", "D30"]].to_numpy(dtype=float)

fig, ax = plt.subplots(figsize=(9, 5))
im = ax.imshow(mat, cmap="Blues", aspect="auto")
ax.set_xticks(range(5), ["D1", "D3", "D7", "D14", "D30"])
ax.set_yticks(range(len(ret)), ret["cohort"])
ax.set_title("AIGC 产品月度 cohort 留存率（%）", fontsize=14)

for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        if not pd.isna(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    color="white" if v > 40 else "black", fontsize=9)

fig.colorbar(im, ax=ax, label="留存率 %")
fig.savefig(OUT_F / "04_cohort_热力图.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("已保存：04_cohort.csv / 04_cohort_热力图.png")
