# -*- coding: utf-8 -*-
"""
模块 8：结果表汇总成 项目根目录/一页结论.md

"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "output" / "tables"



# 1 ｜读 10 张结果表                  

core = pd.read_csv(T / "02_核心指标.csv")
funnel = pd.read_csv(T / "03_漏斗.csv")
cohort = pd.read_csv(T / "04_cohort.csv")
seg = pd.read_csv(T / "05_分层.csv")
abg = pd.read_csv(T / "06_AB分组.csv")
ab = pd.read_csv(T / "06_AB检验.csv")
style = pd.read_csv(T / "07_风格对比.csv")
lenb = pd.read_csv(T / "07_长度分箱.csv")
ctrl = pd.read_csv(T / "07_同长度_风格对照.csv")
model = pd.read_csv(T / "07_模型对比.csv")


# 2 ｜自定义函数pick() 

def pick(df, key_col, key, val_col):
    """从表里找 key_col == key 的第一行，返回 val_col 的值"""
    return df[df[key_col] == key][val_col].iloc[0]

# —— 02 核心指标 ——
n_users = int(pick(core, "指标", "总用户数", "值"))
n_paid = int(pick(core, "指标", "付费用户数", "值"))
pay_rate = pick(core, "指标", "付费率", "值")
revenue = pick(core, "指标", "总收入", "值")
order_avg = pick(core, "指标", "客单价", "值")
arppu = pick(core, "指标", "ARPPU", "值")

# —— 03 漏斗——
f5_users = int(pick(funnel, "层级", 5, "用户数"))
f6_users = int(pick(funnel, "层级", 6, "用户数"))
f5_rate = pick(funnel, "层级", 5, "环节转化率%")
f6_rate = pick(funnel, "层级", 6, "环节转化率%")
f5_lost = int(pick(funnel, "层级", 5, "流失人数"))
funnel_total = pick(funnel, "层级", 6, "累计转化率%")

# —— 04 留存——
first_d1 = pick(cohort, "cohort", "2026-06", "D1")
last_d1 = pick(cohort, "cohort", "2026-11", "D1")
d30_min = cohort["D30"].min()
d30_max = cohort["D30"].max()

# —— 05 分层 ——
seg25_users = int(pick(seg, "seg", "25次及以上", "用户数"))
seg25_paid = int(pick(seg, "seg", "25次及以上", "付费人数"))
seg25_rate = pick(seg, "seg", "25次及以上", "付费率")
seg10_rate = pick(seg, "seg", "10到24次", "付费率")   # 表里类别名就是“10到24次”

# —— 06 A/B实验——
p_ctrl = pick(abg, "exp_group", "control", "付费率") * 100
p_trt = pick(abg, "exp_group", "treatment", "付费率") * 100
diff_pp = pick(ab, "指标", "绝对差pp", "值")
z_val = pick(ab, "指标", "z值", "值")
p_val = pick(ab, "指标", "p值", "值")
ci_low = pick(ab, "指标", "CI下限", "值")
ci_high = pick(ab, "指标", "CI上限", "值")

# —— 07 内容 ——
len_low = pick(lenb, "长度分箱", "≤50", "成功率")
len_mid = pick(lenb, "长度分箱", "201-400", "成功率")
len_high = pick(lenb, "长度分箱", ">400", "成功率")
st_3d = pick(style, "风格", "3D", "成功率")
st_3d_len = pick(style, "风格", "3D", "平均prompt长度")
st_gf = pick(style, "风格", "国风", "成功率")
st_gf_len = pick(style, "风格", "国风", "平均prompt长度")
ctrl_min = ctrl["成功率"].min()
ctrl_max = ctrl["成功率"].max()
model_min = model["成功率"].min()
model_max = model["成功率"].max()




text = f"""# 一页结论：AIGC 产品用户行为与付费转化分析

> 数据说明：用户、行为链路与订单为模拟数据（按行业形态设计）；generate 事件的 prompt 文本/风格/长度/step/guidance 来自公开真实数据集 DiffusionDB（抽 10 万条）。绝对数值不代表真实产品，方法与结构可迁移。

## 一、六个关键数字

| 指标 | 结果 |
|---|---:|
| 注册用户 / 付费用户 / 付费率 | {n_users:,} / {n_paid:,} / {pay_rate:.2f}% |
| 总收入 / 客单价 / ARPPU | ￥{revenue:,.1f} / ￥{order_avg:.2f} / ￥{arppu:.2f} |
| 打开 → 付费成功 累计转化率 | {funnel_total:.1f}% |
| 最大流失层 | 保存/分享 → 看付费墙：流失 {f5_lost:,} 人（环节转化率 {f5_rate:.1f}%） |
| D1 留存（6 月 → 11 月 cohort） | {first_d1:.1f}% → {last_d1:.1f}%（D30：{d30_min:.1f}%–{d30_max:.1f}%） |
| A/B 检验（付费墙门槛 10 → 25 次） | {p_ctrl:.2f}% → {p_trt:.2f}%（+{diff_pp:.2f}pp，z={z_val:.2f}，p={p_val:.4f}；95%CI [{ci_low:.2f}, {ci_high:.2f}]pp） |

## 二、三条建议（发现 → 建议）

1. **付费墙门槛可以放大，但要带护栏**：A/B 实验显示 25 次门槛组付费率 {p_trt:.2f}% 显著高于 10 次组的 {p_ctrl:.2f}%（+{diff_pp:.2f}pp，p={p_val:.4f}，置信区间不含 0）→ 建议全量上线 25 次门槛；同时，付费墙触达后只有 {f6_rate:.1f}% 走到付费成功（{f5_users:,} → {f6_users:,}），对付费墙未付费用户做首单优惠/次日召回的下一步实验，并监控留存、客诉作为护栏指标。
2. **把资源压到高活跃用户**：25 次及以上用户 {seg25_users:,} 人（占 {seg25_users / n_users * 100:.1f}%）贡献了 {seg25_paid:,}/{n_paid} = {seg25_paid / n_paid * 100:.1f}% 的付费用户，付费率 {seg25_rate:.1f}%，远高于 10–24 次档的 {seg10_rate:.1f}%；同时 9 月后 D1 留存抬升至约 {last_d1:.0f}% → 建议以“25 次生成”为运营分水岭：对 10–24 次用户做生成引导/模板推荐/限时权益，对 25+ 用户推年付与专属权益，减少泛投补贴。
3. **优化超长 prompt，而不是限制风格**：prompt 越长成功率越低（≤50 字符 {len_low:.1f}% → 201–400 {len_mid:.1f}% → >400 {len_high:.1f}%）；3D / 国风成功率 {st_3d:.1f}% / {st_gf:.1f}% 偏低，但其平均长度 {st_3d_len:.1f} / {st_gf_len:.1f} 字符，控制到 101–200 字符后各风格成功率都在 {ctrl_min:.1f}%–{ctrl_max:.1f}%，三个模型成功率 {model_min:.1f}%–{model_max:.1f}% → 建议对 >200 字符的 prompt 提供“精简提示词/自动压缩”，给 3D、国风提供风格模板与推荐参数；不要按风格限制生成。

## 三、结论边界

- 用户行为、付费与订单是模拟链路：漏斗/留存/付费的绝对数值不代表真实产品；只用于验证分析口径与方法。
- 真实数据只覆盖内容侧（DiffusionDB 抽样 10 万条 prompt，经关键词规则打 style）；受英文 prompt 为主影响，风格占比不等于国内产品真实分布；未做图像层面的质量/审美评估。
- A/B 检验基于一次观察性分组数据，不是严格线上随机实验的替代品；上线前需看护栏指标（留存、客诉、退款）。
- 本报告只做描述性分析与显著性检验，不做因果归因或收益预测。
"""



out = ROOT / "一页结论.md"
out.write_text(text, encoding="utf-8")
print("已生成：", out)
print(text)
