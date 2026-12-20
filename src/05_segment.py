# -*- coding: utf-8 -*-
"""
模块 5：用户分层

"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_T = ROOT / "output" / "tables"

users = pd.read_csv(PROC / "clean_users.csv")
events = pd.read_csv(PROC / "clean_events.csv")

print("=" * 60)
print("模块 5：用户分层")
print("=" * 60)

#1. 每个用户的累计生成次数 + 活跃天数 
print("\n[1] 用户级汇总")
total_gen=events[events["event_type"]=="generate"]["user_id"].value_counts().reset_index(name="total_gen")
active_days=events.groupby("user_id")["event_date"].nunique().reset_index(name="active_days")
a1=users[["user_id","is_paid"]].merge(total_gen,on="user_id",how="left")
a1=a1.merge(active_days,on="user_id",how="left")
a1=a1.fillna(0)
print(a1.head())

#2. 按累计生成次数分 4 档 
print("\n[2] 分箱 cut")

fenduan=[0,1,10,25,np.inf]
biaoqian=["0次","1-9次","10到24次","25次及以上"]
a1["seg"]=pd.cut(a1["total_gen"],bins=fenduan,right=False,labels=biaoqian)
print("分档：\n",a1["seg"].value_counts().to_string())


# 3. 每档画像
print("\n[3] 每档画像")

c=a1.groupby("seg",observed=False).agg(
    用户数=("user_id","nunique"),
    付费人数=("is_paid","sum"),
    人均生成次数=("total_gen","mean"),
    平均活跃天数=("active_days","mean")
)
c["付费率"]=round(c["付费人数"]/c["用户数"]*100,1)
print(c)

# 4. 存文件
print("\n" + "=" * 60)
print("存文件")
print("=" * 60)

c=c.reset_index()
c["人均生成次数"] = c["人均生成次数"].round(1)
c["平均活跃天数"] = c["平均活跃天数"].round(1)
c.to_csv(OUT_T/"05_分层.csv",index=False,encoding="utf-8")
print("已保存：05_分层.csv")
