# -*- coding: utf-8 -*-
"""
模块 3：漏斗分析
六层漏斗

"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_T = ROOT / "output" / "tables"

events = pd.read_csv(PROC / "clean_events.csv")

print("=" * 60)
print("模块 3：漏斗分析")
print("=" * 60)

#  1. 每条事件标「层号」
print("\n[1] 给事件标层号")
# 六层定义：
#   1 打开 App   ← app_open
#   2 发起生成   ← generate
#   3 生成成功   ← generate 且 is_success == 1
#   4 保存/分享  ← save 或 share
#   5 看付费墙   ← paywall_view
#   6 付费成功   ← pay_success
s=pd.Series(0,index=events.index)
s[events["event_type"]=="app_open"]=1
s[events["event_type"]=="generate"]=2
s[(events["event_type"]=="generate")&(events["is_success"]==1)]=3
s[events["event_type"].isin(["save","share"])]=4
s[events["event_type"]=="paywall_view"]=5
s[events["event_type"]=="pay_success"]=6
print(s)


#2. 每个用户「最远到过第几层」
print("\n[2] 每人的最远层")

s1=s.groupby(events["user_id"]).max()
print(s1)
#3. 每层人数 = 最远层 >= 这一层
print("\n[3] 每层人数")


for i in range(1,7):
     print(f"第{i}层的用户数：",(s1>=i).sum())
    

# 4. 漏斗表
print("\n[4] 漏斗表")

funnel=[
{"层级":1,"步骤":"打开APP", "用户数":(s1>=1).sum(),  "环节转化率%":"NaN" , "累计转化率%":100,  "流失人数":0},
{"层级":2,"步骤":"发起生成", "用户数": (s1>=2).sum(),  "环节转化率%":round(((s1>=2).sum()/(s1>=1).sum())*100,1), "累计转化率%":round(((s1>=2).sum()/(s1>=1).sum())*100,1),  "流失人数":(s1>=1).sum()-(s1>=2).sum()},
{"层级":3,"步骤":"生成成功", "用户数": (s1>=3).sum(),"环节转化率%":round(((s1>=3).sum()/(s1>=2).sum())*100,1), "累计转化率%":round(((s1>=3).sum()/(s1>=1).sum())*100,1),  "流失人数":(s1>=2).sum()-(s1>=3).sum()},
{"层级":4,"步骤":"保存/分享", "用户数": (s1>=4).sum(),"环节转化率%":round(((s1>=4).sum()/(s1>=3).sum())*100,1), "累计转化率%":round(((s1>=4).sum()/(s1>=1).sum())*100,1),  "流失人数":(s1>=3).sum()-(s1>=4).sum()},
{"层级":5,"步骤":"看付费墙", "用户数": (s1>=5).sum(),"环节转化率%":round(((s1>=5).sum()/(s1>=4).sum())*100,1), "累计转化率%":round(((s1>=5).sum()/(s1>=1).sum())*100,1),  "流失人数":(s1>=4).sum()-(s1>=5).sum()},
{"层级":6,"步骤":"付费成功", "用户数": (s1>=6).sum(),"环节转化率%":round(((s1>=6).sum()/(s1>=5).sum())*100,1), "累计转化率%":round(((s1>=6).sum()/(s1>=1).sum())*100,1),  "流失人数":(s1>=5).sum()-(s1>=6).sum()}  
]
funnel=pd.DataFrame(funnel)
print(funnel)
# 5. 最大卡点 
print("\n[5] 最大卡点")
#   a) 环节转化率最低的一步
#   b) 流失人数最多的一步

fu=funnel.iloc[1:]
a=fu[fu["环节转化率%"]==fu["环节转化率%"].min()]["层级"]
b=fu[fu["流失人数"]==fu["流失人数"].max()]["层级"]
print("环节转化率最低:",f"层级{a.to_string(index=False)}")
print("流失人数最多:",f"层级{b.to_string(index=False)}")

print("\n" + "=" * 60)
print("存文件")
print("=" * 60)

funnel.to_csv(OUT_T/"03_漏斗.csv",index=False,encoding="utf-8")