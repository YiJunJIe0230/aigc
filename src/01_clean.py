# -*- coding: utf-8 -*-
"""
模块 1：数据清洗

"""
from pathlib import Path
import pandas as pd

# ---------- 0. 路径 ----------
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_T = ROOT / "output" / "tables"
OUT_D = ROOT / "data" / "processed"

users = pd.read_csv(RAW / "users.csv")
events = pd.read_csv(RAW / "events.csv")
orders = pd.read_csv(RAW / "orders.csv")

print("=" * 60)
print("模块 1：数据质量检查")
print("=" * 60)

before_events = len(events)      
before_orders = len(orders)

checks = []

# ---------- 2. 八项检查 ----------
# [1] 三张表各多少行
print("\n[1] 行数")
print("users",users.shape)
print("events",events.shape)
print("orders",orders.shape)
for a,b in {"users":users,"events":events,"orders":orders}.items():
    checks.append({"检查项":"行数","对象":a,"结果":len(b)})

# [2] 有多少重复行
print("\n[2] 重复行")
print("users:",users.duplicated().sum())
print("events:",events.duplicated().sum())
print("orders:",orders.duplicated().sum())
for a,b in {"users":users,"events":events,"orders":orders}.items():
    checks.append({"检查项":"重复行","对象":a,"结果":b.duplicated().sum()})

# [3] 每列有多少缺失
print("\n[3] 缺失值")
for a,b in {"users": users, "events": events, "orders": orders}.items():
    s=b.isna().sum()
    if len(s[s>0])==0:
        print(f"{a}: 无缺失")
    else:
        print(f"    {a}:")
        for col, v in s[s>0].items():
             print(f"      {col:12s} {v}")
             checks.append({"检查项": "缺失值", "对象": f"{a}.{col}", "结果": int(v)})


# [4] 每列是什么类型
print("\n[4] 列类型")
print(users.dtypes)
print(events.dtypes)
print(orders.dtypes)
print(events["event_time"].dtype)
# [5] 事件时间范围（最早 / 最晚）
print("\n[5] 时间范围")
e=pd.to_datetime(events["event_time"],format="mixed",errors="coerce")
print(f"最早{e.min()}")
print(f"最晚{e.max()}")
print(f"    解析失败 {int(e.isna().sum())}")
checks.append({"检查项": "时间下限", "对象": "events.event_time", "结果": str(e.min())})
checks.append({"检查项": "时间上限", "对象": "events.event_time", "结果": str(e.max())})


# [6] 事件类型有几种
print("\n[6] 事件类型")
d1=events["event_type"].value_counts()
print(d1.to_string())
lis=["app_open" , "generate" , "save" ,"share" ,"paywall_view", "pay_click" , "pay_success"]
bad=d1[~d1.index.isin(lis)]
print(f"    合法类型 {len(lis)} 种；异常值 {len(bad)} 种：{list(bad.index)}")
print(f"    异常记录共 {int(bad.sum())} 条")
checks.append({"检查项": "事件类型异常", "对象": "events.event_type", "结果": int(bad.sum())})


# [7] 孤儿记录
print("\n[7] 孤儿记录")
ev_orphan = events[~events["user_id"].isin(users["user_id"])]
or_orphan =orders[~orders["user_id"].isin(users["user_id"])]
print(f"    events 里查不到用户的: {int(len(ev_orphan))} 条")
print(f"    orders 里查不到用户的: {int(len(or_orphan))} 条")
print("    例：", list(ev_orphan["user_id"].drop_duplicates())[:3])
checks.append({"检查项": "孤儿事件", "对象": "events", "结果": int(len(ev_orphan))})
checks.append({"检查项": "孤儿订单", "对象": "orders", "结果": int(len(or_orphan))})
# [8] 订单金额 <= 0 的条数
print("\n[8] 金额异常")
print(f"    金额 <= 0 的订单: {(orders["amount"]<=0).sum()}条")
print(orders[orders["amount"]<=0].to_string(index=False))
checks.append({"检查项": "金额异常", "对象": "orders", "结果":(orders["amount"]<=0).sum()})
# ---------- 3. 处理 ----------
print("\n" + "=" * 60)
print("处理")
print("=" * 60)

# 3.1 事件类型修正
z = {
    "genrate": "generate",
    "Generate": "generate",
    "APP_OPEN": "app_open",
    "paywall view": "paywall_view",
}
events["event_type"] = events["event_type"].replace(z)
events["event_type"] = events["event_type"].str.strip()      # 处理 "save "
print(f"事件类型修正后种类数：{events['event_type'].drop_duplicates().count()}")


events["event_time"] = pd.to_datetime(events["event_time"], format="mixed",errors="coerce")


events = events.drop_duplicates()

# 3.3 时间异常：超出数据时间窗口的删掉
time_bad = (events["event_time"] < "2026-06-01") | (events["event_time"] > "2026-11-30 23:59:59")|(events["event_time"].isna())
print(f"时间异常（早于 6-01 或晚于 11-30）：{int(time_bad.sum())} 条 → 删除")
events = events[~time_bad]

q=~events["user_id"].isin(users["user_id"])
n = int(q.sum())
events = events[~q]
print(f"删除孤儿事件：{n} 条")


# 3.6 用户表：缺失填「未知」，渠道名去空格
users["city"] = users["city"].fillna("未知")
users["device"] = users["device"].fillna("未知")
users["channel"] = users["channel"].str.strip()
print("用户表：分类缺失填「未知」，channel 去空格")

# 3.7 订单表：金额异常删掉
orders = orders[orders["amount"] > 0]


#变化：
print(f"events {before_events:,} -> {len(events):,}")
print(f"orders {before_orders:,} -> {len(orders):,}")



events.to_csv(OUT_D / "clean_events.csv", index=False, encoding="utf-8")
users.to_csv(OUT_D / "clean_users.csv", index=False, encoding="utf-8")
orders.to_csv(OUT_D / "clean_orders.csv", index=False, encoding="utf-8")


pd.DataFrame(checks).to_csv(OUT_T/"01_质量检查.csv",index=False,encoding="utf-8")
print("\n清洗完成")
