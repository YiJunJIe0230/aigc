# -*- coding: utf-8 -*-
"""
模块 2：指标体系
12 个核心指标 + 4 个维度拆分
"""
from pathlib import Path
import pandas as pd

# ---------- 0. 路径 ----------
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_T = ROOT / "output" / "tables"


users  = pd.read_csv(PROC / "clean_users.csv")
events = pd.read_csv(PROC / "clean_events.csv")
orders = pd.read_csv(PROC / "clean_orders.csv")

print("=" * 60)
print("模块 2：指标体系")
print("=" * 60)

metrics = []      # 核心指标
dims = []         # 维度拆分

# [1] 用户规模
print("\n[1] 用户规模")
a=users["user_id"].drop_duplicates().count()
b=users[users["is_paid"]==1]["user_id"].drop_duplicates().count()
print("总用户数:",int(a))
print("付费用户数：",int(b))
print("付费率：",f"{(b/a):.2%}")
metrics.append({"指标":"总用户数","值":a,"说明":"全部去重用户"})
metrics.append({"指标":"付费用户数","值":b,"说明":"去重付费用户"})
metrics.append({"指标":"付费率","值":round(b/a*100, 2),"说明":"付费用户/总用户"})

#[2] 活跃 
print("\n[2] 活跃")
events["event_date"]=pd.to_datetime(events["event_date"],format="mixed",errors="coerce")
a1=events["user_id"].isin(users["user_id"]) #筛选不到记录，因为清洗的时候已经去掉孤儿记录了
print("活跃用户数",events[a1]["user_id"].nunique())
b1=events["event_date"].nunique()
print("数据覆盖天数:",int(b1))
dau=events.groupby("event_date")["user_id"].nunique()
dau_day=dau.mean()
print("日均DAU：",dau_day.round(2))
metrics.append({"指标":"活跃用户数","值":events[a1]["user_id"].nunique(),"说明":"有事件的用户数"})
metrics.append({"指标":"数据覆盖天数","值":int(b1),"说明":"有数据的天数"})
metrics.append({"指标":"日均DAU","值":dau_day.round(2),"说明":"平均每日活跃用户的数量"})


# [3] 人均生成次数
print("\n[3] 人均生成次数")
a2=events["event_type"] == "generate"
b2=events[a2]
c2=len(b2)
d2=events["user_id"].nunique()
print("人均生成次数：",(c2/a).round(2))
metrics.append({"指标":"人均生成次数","值":(c2/a).round(2),"说明":"generate事件总数/总用户数"})
#  [4] 收入 
print("\n[4] 收入")
# 客单价 = 总收入 ÷ 订单数
# ARPU   = 总收入 ÷ 总用户数
# ARPPU  = 总收入 ÷ 付费用户数
a3=orders["amount"].sum()
b3=len(orders)
print("总收入：",round(a3,2))
print("订单数：",b3)
print("客单价：",(a3/b3).round(2))
print("ARPU:",(a3/a).round(2))
print("ARPPU:",(a3/b).round(2))
metrics.append({"指标":"总收入","值":round(a3,2),"说明":"总订单收入"})
metrics.append({"指标":"订单数","值":b3,"说明":"所有订单数量"})
metrics.append({"指标":"客单价","值":(a3/b3).round(2),"说明":" 总收入 ÷ 订单数"})
metrics.append({"指标":"ARPU","值":(a3/a).round(2),"说明":"总收入 ÷ 总用户数"})
metrics.append({"指标":"ARPPU","值":(a3/b).round(2),"说明":"总收入 ÷ 付费用户数"})
# [5] 维度：渠道
print("\n[5] 分渠道")
e=users.groupby("channel").agg(
    用户数=("user_id","nunique"),
    付费人数=("is_paid","sum")                   
).reset_index()
e["付费率"]=round(e["付费人数"]/e["用户数"]*100,2)
print(e)
for i in range(len(e)):
    r=e.iloc[i]
    dims.append({"维度": "渠道", "取值": r["channel"], "指标": "用户数", "值": int(r["用户数"])})
    dims.append({"维度": "渠道", "取值": r["channel"], "指标": "付费人数", "值": int(r["付费人数"])})
    dims.append({"维度": "渠道", "取值": r["channel"], "指标": "付费率", "值": float(r["付费率"])})


#[6] 维度：设备
print("\n[6] 分设备")
w=users.groupby("device").agg(
    用户数=("user_id","nunique"),
    付费人数=("is_paid","sum")                   
).reset_index()
w["付费率"]=round(w["付费人数"]/w["用户数"]*100,2)
print(w[["device","用户数","付费率"]])
for i in range(len(w)):
    r=w.iloc[i]
    dims.append({"维度": "设备", "取值": r["device"], "指标": "用户数", "值": int(r["用户数"])})
    dims.append({"维度": "设备", "取值": r["device"], "指标": "付费率", "值": float(r["付费率"])})



# [7] 维度：风格
print("\n[7] 分风格（只看 generate 事件）")
bb2=b2.groupby("style").agg(
    生成次数=("user_id","count"),
    成功率=("is_success","mean")
).reset_index()
print(bb2)
for i in range(len(bb2)):
    r=bb2.iloc[i]
    dims.append({"维度": "风格", "取值": r["style"], "指标": "生成次数", "值": int(r["生成次数"])})
    dims.append({"维度": "风格", "取值": r["style"], "指标": "成功率", "值": round(r["成功率"]*100,2)})

#[8] 维度：实验组
print("\n[8] 实验组")
g=users.groupby("exp_group").agg(
  用户数=("user_id","count"),
  付费人数=("is_paid","sum"),
  付费率=("is_paid","mean")
).reset_index()
print(g)
for i in range(len(g)):
    r=g.iloc[i]
    dims.append({"维度": "实验组", "取值": r["exp_group"], "指标": "用户数", "值": int(r["用户数"])})
    dims.append({"维度": "实验组", "取值": r["exp_group"], "指标": "付费人数", "值": int(r["付费人数"])})
    dims.append({"维度": "实验组", "取值": r["exp_group"], "指标": "付费率", "值": round(r["付费率"]*100,2)})
# [9] 三处对账
print("\n[9] 三处对账")
#a) events 里 pay_success 的事件条数
#b) users 里 is_paid == 1 的人数
#c) orders 的订单数
aa1=(events["event_type"]=="pay_success").sum()
aa2=(users["is_paid"]==1).sum()
aa3=len(orders)
print("events 里 pay_success 的事件条数：",aa1)
print("users 里 is_paid == 1 的人数：",aa2)
print("orders 的订单数：",aa3)
print("三条数据中，orders不一样，因为数据清理时删掉了orders表格中金额<=0的数据")


print("\n" + "=" * 60)
print("存文件")
print("=" * 60)

defs = [
    {"指标": "总用户数", "公式": "COUNT(DISTINCT user_id)", "口径说明": "users 表清洗后全部注册用户（6000）"},
    {"指标": "付费用户数", "公式": "is_paid == 1 的用户数", "口径说明": "至少成功付费一次的用户（282）"},
    {"指标": "付费率", "公式": "付费用户数 ÷ 总用户数", "口径说明": "分母是全量注册用户，不是活跃用户；282/6000 = 4.70%"},
    {"指标": "活跃用户数", "公式": "有任意事件的用户数", "口径说明": "events 里出现过的 user_id（5779）"},
    {"指标": "数据覆盖天数", "公式": "event_date 去重计数", "口径说明": "有事件的天数（182），不是日历跨度"},
    {"指标": "日均DAU", "公式": "每日去重活跃用户数的均值", "口径说明": "当天有任意事件即算活跃（非仅 app_open）"},
    {"指标": "人均生成次数", "公式": "generate 事件数 ÷ 总用户数", "口径说明": "北极星指标；事件条数不去重，分母为总用户 6000"},
    {"指标": "总收入", "公式": "SUM(orders.amount)", "口径说明": "清洗后订单，已剔除 3 条金额 <= 0"},
    {"指标": "订单数", "公式": "orders 行数", "口径说明": "279（282 条付费记录 - 3 条金额异常）"},
    {"指标": "客单价", "公式": "总收入 ÷ 订单数", "口径说明": "每笔订单平均金额"},
    {"指标": "ARPU", "公式": "总收入 ÷ 总用户数", "口径说明": "全量用户人均贡献"},
    {"指标": "ARPPU", "公式": "总收入 ÷ 付费用户数", "口径说明": "付费用户人均贡献"},
    {"指标": "维度付费率", "公式": "该维度付费人数 ÷ 该维度用户数", "口径说明": "渠道/设备/实验组统一口径；分母是该组自己的用户数"},
]
pd.DataFrame(defs).to_csv(OUT_T / "02_指标定义.csv", index=False, encoding="utf-8")
pd.DataFrame(metrics).to_csv(OUT_T/"02_核心指标.csv",index=False,encoding="utf-8")
pd.DataFrame(dims).to_csv(OUT_T/"02_维度拆分.csv",index=False,encoding="utf-8")