# -*- coding: utf-8 -*-
"""
项目 A 数据生成器 v2（接入真实数据）
================================================================
v1：全部字段随机生成
v2：把"内容侧"换成 DiffusionDB 真实数据，其余业务逻辑不变

真实部分（来自 data/raw/content_prompts.csv，源：DiffusionDB 公开数据集）
  - prompt_text   用户真实输入的提示词原文
  - prompt_len    真实字符数
  - style         按真实 prompt 关键词映射（规则见 00a_build_content.py）
  - step/cfg      真实生成参数
  - 生成失败率     由真实 prompt 复杂度驱动（越长、cfg 越高越易失败）
  - 生成耗时       由真实 step 与分辨率驱动（步数越多、尺寸越大越慢）

模拟部分（无法获得真实数据，按真实业务形态设计）
  - 用户属性、注册时间、活跃日、付费漏斗、订单

运行：python src/00_build_events.py
输出：data/raw/users.csv  data/raw/events.csv  data/raw/orders.csv
================================================================
"""
import os
import numpy as np
import pandas as pd
from datetime import date, timedelta, datetime, time as dtime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"

SEED = 20261214
rng = np.random.default_rng(SEED)

END = date(2026, 11, 30)
START = date(2026, 6, 1)
N = 6000

# ---------------- 用户基础属性（模拟） ----------------
nd = (END - START).days + 1
w = np.linspace(0.5, 1.7, nd)
w = w / w.sum()
reg_off = np.sort(rng.choice(nd, size=N, p=w))
reg_dates = [START + timedelta(days=int(o)) for o in reg_off]
uids = [f"U{i:05d}" for i in range(1, N + 1)]

CH = ["应用商店", "搜索", "社交媒体", "广告投放", "朋友推荐"]
CHP = [0.33, 0.20, 0.20, 0.15, 0.12]
CT = ["长沙", "株洲", "湘潭", "武汉", "深圳", "广州", "北京", "上海"]
CTP = [0.30, 0.10, 0.08, 0.12, 0.12, 0.10, 0.09, 0.09]

channel = rng.choice(CH, N, p=CHP)
city = rng.choice(CT, N, p=CTP)
device = rng.choice(["iOS", "Android"], N, p=[0.45, 0.55])
age = np.clip(np.round(rng.normal(27, 7, N)), 18, 45).astype(int)
gender = rng.choice(["男", "女"], N, p=[0.56, 0.44])
exp_group = rng.choice(["control", "treatment"], N, p=[0.5, 0.5])

act = rng.beta(2, 8, N)

CH_ACT = {"应用商店": 1.00, "搜索": 0.85, "社交媒体": 1.10,
          "广告投放": 0.62, "朋友推荐": 1.45}
ch_act = np.array([CH_ACT[c] for c in channel])
dev_act = np.where(device == "iOS", 1.10, 1.00)
cohort_gain = np.where(np.array(reg_dates) >= date(2026, 9, 1), 1.18, 1.00)
act_f = np.clip((0.55 + act * 1.6) * ch_act * dev_act * cohort_gain, 0.20, 2.60)

D_P = {1: 0.50, 2: 0.30, 3: 0.24, 4: 0.20, 5: 0.17, 6: 0.15, 7: 0.13}


def daily_prob(d):
    if d <= 7:
        return D_P[d]
    return 0.085 + 0.060 * np.exp(-(d - 7) / 12.0)


# ---------------- 模拟每个用户的活跃日与生成次数（模拟） ----------------
days_by_user = []
gen_by_user = []

for i in range(N):
    rd = reg_dates[i]
    window = min((END - rd).days, 60)
    days, gens = [], []
    for d in range(1, window + 1):
        cur = rd + timedelta(days=d)
        if cur > END:
            break
        p = min(daily_prob(d) * act_f[i], 0.92)
        if rng.random() < p:
            days.append(cur)
            lam = 1.2 + act[i] * 5.0
            n = int(rng.poisson(lam))
            n = max(1, min(n + (1 if rng.random() < 0.5 else 0), 10))
            gens.append(n)
    days_by_user.append(days)
    gen_by_user.append(gens)

# ---------------- 付费漏斗判定（模拟） ----------------
threshold = np.where(exp_group == "control", 10, 25)
hit_idx = np.full(N, -1, dtype=int)
clicked = np.zeros(N, dtype=int)
is_paid = np.zeros(N, dtype=int)

CH_PAY = {"应用商店": 1.00, "搜索": 0.90, "社交媒体": 1.05,
          "广告投放": 0.80, "朋友推荐": 1.25}

for i in range(N):
    if not days_by_user[i]:
        continue
    cum = 0
    hit = -1
    for k, n in enumerate(gen_by_user[i]):
        cum += n
        if cum >= threshold[i]:
            hit = k
            break
    if hit < 0:
        continue

    hit_idx[i] = hit
    cp = 0.16 if exp_group[i] == "control" else 0.43
    cp *= 0.70 + act[i] * 0.80
    if rng.random() < cp:
        clicked[i] = 1
        pp = 0.34 if exp_group[i] == "control" else 0.62
        pp *= 1.30 if device[i] == "iOS" else 1.00
        pp *= CH_PAY[channel[i]]
        pp = min(pp, 0.85)
        if rng.random() < pp:
            is_paid[i] = 1

# ================================================================
# 接入真实 prompt（DiffusionDB）
# ================================================================
print("=" * 66)
print("读取真实 prompt 池 ...")
content = pd.read_csv(ROOT / "data" / "raw" / "content_prompts.csv")
print(f"  可用真实 prompt: {len(content):,} 条")
print("  风格分布:", dict(content["style"].value_counts()))

total_gen = int(sum(sum(g) for g in gen_by_user))
print(f"  需要生成的 generate 事件: {total_gen:,} 条")

# 直接随机抽取 —— 抽出来的分布天然等于真实分布，不需要人为设定比例
pick = content.iloc[rng.choice(len(content), size=total_gen, replace=True)].reset_index(drop=True)

# 用真实特征驱动失败率：prompt 越长、cfg 越高、step 越低，越容易失败
len_z = ((pick["prompt_len"] - 130) / 100).clip(0, 3)
cfg_z = ((pick["guidance"] - 7) / 5).clip(0, 3)
step_z = ((50 - pick["step"]) / 40).clip(0, 2)
fail_prob = (0.030 + 0.035 * len_z + 0.025 * cfg_z + 0.030 * step_z).clip(0.005, 0.45)
is_ok = (rng.random(total_gen) >= fail_prob.to_numpy()).astype(int)

# 耗时由真实 step 与分辨率驱动：步数越多、像素越多越慢
pixels = (pick["width"] * pick["height"]).to_numpy(dtype=float)
base_ms = 600.0 + pick["step"].to_numpy(dtype=float) * 42.0 * (pixels / (512.0 * 512.0))
dur_ms = base_ms * rng.lognormal(0, 0.22, total_gen)
dur_ms = np.where(is_ok == 1, dur_ms, dur_ms * 0.45).astype(int)

# 转成 Python 列表，循环里按下标取，避免逐行 iloc
p_text = pick["prompt_text"].tolist()
p_len = pick["prompt_len"].to_numpy()
p_style = pick["style"].tolist()
p_step = pick["step"].to_numpy()
p_cfg = pick["guidance"].to_numpy()

print(f"  预期整体生成成功率: {is_ok.mean()*100:.2f}%")
print(f"  预期平均耗时: {dur_ms.mean()/1000:.1f} 秒")

# ---------------- 生成事件流 ----------------
rows = []
eid = 1
cur_gen = 0
MODELS = ["seedream", "flux", "sd3"]
MODEL_P = [0.50, 0.30, 0.20]


def add(uid, t, d, etype, model="", style="", ok="", dur="", plen="",
        ptext="", step="", cfg=""):
    global eid
    rows.append([f"E{eid:07d}", uid, t.strftime("%Y-%m-%d %H:%M:%S"),
                 d.strftime("%Y-%m-%d"), etype, model, style, ok, dur, plen,
                 ptext, step, cfg])
    eid += 1


for i in range(N):
    uid = uids[i]
    for k, (d, n) in enumerate(zip(days_by_user[i], gen_by_user[i])):
        t = datetime.combine(d, dtime(8, 0)) + timedelta(minutes=int(rng.integers(0, 840)))
        add(uid, t, d, "app_open")

        for _ in range(n):
            t = t + timedelta(seconds=int(rng.integers(20, 600)))
            g = cur_gen
            cur_gen += 1
            ok = int(is_ok[g])
            add(uid, t, d, "generate",
                model=rng.choice(MODELS, p=MODEL_P),
                style=p_style[g], ok=ok, dur=int(dur_ms[g]),
                plen=int(p_len[g]), ptext=p_text[g],
                step=int(p_step[g]), cfg=round(float(p_cfg[g]), 1))
            if ok:
                if rng.random() < 0.58:
                    t = t + timedelta(seconds=int(rng.integers(5, 120)))
                    add(uid, t, d, "save")
                if rng.random() < 0.16:
                    t = t + timedelta(seconds=int(rng.integers(5, 90)))
                    add(uid, t, d, "share")

        if k == hit_idx[i]:
            t = t + timedelta(seconds=45)
            add(uid, t, d, "paywall_view")
            if clicked[i]:
                t = t + timedelta(seconds=int(rng.integers(15, 300)))
                add(uid, t, d, "pay_click")
                if is_paid[i]:
                    t = t + timedelta(seconds=int(rng.integers(20, 180)))
                    add(uid, t, d, "pay_success")

events = pd.DataFrame(rows, columns=[
    "event_id", "user_id", "event_time", "event_date", "event_type",
    "model", "style", "is_success", "duration_ms", "prompt_len",
    "prompt_text", "step", "guidance"])

# ---------------- 订单表（模拟） ----------------
orows = []
oid = 1
PLANS = ["连续包月", "月付", "年付"]
PLAN_P = [0.50, 0.35, 0.15]
PRICE = {"连续包月": 19.9, "月付": 29.9, "年付": 199.0}

for i in range(N):
    if not is_paid[i]:
        continue
    d = days_by_user[i][hit_idx[i]]
    plan = rng.choice(PLANS, p=PLAN_P)
    t = datetime.combine(d, dtime(9, 0)) + timedelta(minutes=int(rng.integers(0, 800)))
    orows.append([f"O{oid:06d}", uids[i], t.strftime("%Y-%m-%d %H:%M:%S"),
                  PRICE[plan], plan])
    oid += 1

orders = pd.DataFrame(orows, columns=["order_id", "user_id", "order_time", "amount", "plan"])

# ---------------- 用户表（模拟） ----------------
pay_date = []
for i in range(N):
    if is_paid[i]:
        pay_date.append(days_by_user[i][hit_idx[i]].strftime("%Y-%m-%d"))
    else:
        pay_date.append("")

users = pd.DataFrame({
    "user_id": uids,
    "register_date": [d.strftime("%Y-%m-%d") for d in reg_dates],
    "channel": channel,
    "city": city,
    "device": device,
    "age": age,
    "gender": gender,
    "exp_group": exp_group,
    "is_paid": is_paid,
    "pay_date": pay_date,
})

# ================================================================
# 注入真实日志里最常见的脏数据
# ----------------------------------------------------------------
# 说明：以下问题在真实产品日志里天天发生，不是为了刁难而乱加。
# 数据"不自洽"是故意的 —— 清洗环节就是用来发现和处理它们的。
# ================================================================
print("\n注入真实日志常见脏数据 ...")

# 1) 日志重发导致整行重复
dup = events.sample(n=40, random_state=42)
events = pd.concat([events, dup], ignore_index=True)

# 2) 埋点未采集 + 用户拒授权导致属性缺失
users.loc[rng.choice(len(users), 60, replace=False), "city"] = ""
users.loc[rng.choice(len(users), 50, replace=False), "device"] = ""

# 3) 不同端上报格式不一致（带 T 的 ISO 格式混进来）
fmt_idx = rng.choice(len(events), 30, replace=False)
events.loc[fmt_idx, "event_time"] = events.loc[fmt_idx, "event_time"].map(
    lambda s: str(s).replace(" ", "T")
)

# 4) 客户端时钟错误：未来时间 / 1970 年
events.loc[rng.choice(len(events), 8, replace=False), "event_time"] = "2027-01-15 10:00:00"
events.loc[rng.choice(len(events), 6, replace=False), "event_time"] = "1970-01-01 08:00:00"

# 5) 用户已注销但事件仍保留 → 孤儿记录
orphan_idx = rng.choice(len(events), 25, replace=False)
events.loc[orphan_idx, "user_id"] = [f"U99{i:03d}" for i in range(25)]

# 6) 事件类型录入不一致（拼写错误 / 大小写混乱）
bad_type_idx = rng.choice(len(events), 6, replace=False)
events.loc[bad_type_idx, "event_type"] = ["genrate", "Generate", "APP_OPEN",
                                          "save ", "paywall view", "share"]

# 7) 渠道名带尾随空格（不同来源命名不统一）
space_idx = rng.choice(len(users), 40, replace=False)
users.loc[space_idx, "channel"] = users.loc[space_idx, "channel"] + " "

# 8) 订单金额异常（测试单 / 退款未冲正）
orders.loc[rng.choice(len(orders), 3, replace=False), "amount"] = [0.0, -19.9, 0.0]

print("  注入完成（行数、缺失、格式、时间、孤儿、类型、金额 共 8 类问题）")

OUT.mkdir(parents=True, exist_ok=True)
users.to_csv(OUT / "users.csv", index=False, encoding="utf-8")
events.to_csv(OUT / "events.csv", index=False, encoding="utf-8")
orders.to_csv(OUT / "orders.csv", index=False, encoding="utf-8")

# ---------------- 打印普查口径 ----------------
print("=" * 62)
print("用户数：", len(users))
print("事件数：", len(events))
print("订单数：", len(orders))
print("注册范围：", users["register_date"].min(), "~", users["register_date"].max())
print("事件范围：", events["event_date"].min(), "~", events["event_date"].max())
print("付费用户：", int(users["is_paid"].sum()),
      "  付费率：", round(users["is_paid"].mean() * 100, 2), "%")
print()
ev = events["event_type"].value_counts()
print("事件类型分布：")
print(ev.to_string())
print()
print("各渠道 用户数 / 付费率(%)：")
ch = users.groupby("channel").agg(用户数=("user_id", "count"), 付费率=("is_paid", "mean"))
ch["付费率"] = (ch["付费率"] * 100).round(2)
print(ch.to_string())
print()
print("实验分组（人数 / 付费数 / 付费率%）：")
g = users.groupby("exp_group")["is_paid"].agg(["count", "sum", "mean"])
g["mean"] = (g["mean"] * 100).round(2)
print(g.to_string())
print()
print("风格维度生成成功率(%) —— 由真实 prompt 复杂度驱动：")
g3 = events[events["event_type"] == "generate"].groupby("style")["is_success"].agg(["count", "mean"])
g3["mean"] = (g3["mean"] * 100).round(2)
print(g3.to_string())
print()
print("模型维度生成成功率(%)：")
g4 = events[events["event_type"] == "generate"].groupby("model")["is_success"].agg(["count", "mean"])
g4["mean"] = (g4["mean"] * 100).round(2)
print(g4.to_string())
print()
tot = events.groupby("event_date")["event_id"].count()
print("有事件的天数：", len(tot), "  日均事件数：", round(tot.mean(), 1))
print("=" * 62)
