# -*- coding: utf-8 -*-
"""
模块 6：A/B 实验显著性检验
付费墙门槛 10 次（control） vs 25 次（treatment），

"""
from pathlib import Path
from math import sqrt
from statistics import NormalDist
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_T = ROOT / "output" / "tables"

users = pd.read_csv(PROC / "clean_users.csv")

print("=" * 60)
print("模块 6：A/B 实验显著性检验")
print("=" * 60)

#1. 两组的基本数字
print("\n[1] 分组统计")
a=users.groupby("exp_group").agg(
用户数=("user_id","count"),
付费人数=("is_paid","sum")
)
a["付费率"]=round(a["付费人数"]/a["用户数"],4)
a=a.reset_index()
print(a)


#  2. 双比例 z 检验 
print("\n[2] z 检验")
#   p1, p2     = 两组的付费率（小数）
#   p_pool     = (paid1 + paid2) / (n1 + n2)         合并比例
#   se_pool    = sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
#   z          = (p2 - p1) / se_pool
#   p_value    = 2 * (1 - NormalDist().cdf(abs(z)))   双尾检验
p1=a[a["exp_group"]=="control"]["付费率"].iloc[0]
p2=a[a["exp_group"]=="treatment"]["付费率"].iloc[0]
paid1=a[a["exp_group"]=="control"]["付费人数"].iloc[0]
paid2=a[a["exp_group"]=="treatment"]["付费人数"].iloc[0]
n1=a[a["exp_group"]=="control"]["用户数"].iloc[0]
n2=a[a["exp_group"]=="treatment"]["用户数"].iloc[0]

p_pool= (paid1 + paid2) / (n1 + n2)#合并比例   
se_pool= sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
z=(p2 - p1) / se_pool
p_value= 2 * (1 - NormalDist().cdf(abs(z)))  #双尾检验
z=round(z,4)
p_value=round(p_value,4)

print("z:",z,"\n","p:",p_value)


#3. 差距的 95% 置信区间
print("\n[3] 95% 置信区间")
#   diff       = p2 - p1                              绝对差（小数）
#   se_diff    = sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)   也是两个独立比例的标准误
#   CI         = diff ± 1.96 * se_diff               1.96 也可用 NormalDist().inv_cdf(0.975)

diff = p2 - p1                              #绝对差（小数）
se_diff = sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)    # 两个独立比例的标准误
lower = diff - NormalDist().inv_cdf(0.975)* se_diff            
upper= diff + NormalDist().inv_cdf(0.975)* se_diff  
diff=round(diff*100,2)
lower=round(lower*100,2)
upper=round(upper*100,2)
print("绝对差：",diff,"\n下限:",lower,"\n上限：",upper)


#4. 下结论 
print("\n[4] 结论")

if p_value<0.05:
    print("p<0.05,拒绝原假设：两组付费率差异统计显著")
else:
    print("p>0.05,不能拒绝原假设：没有足够证据说明有差别")
if lower>0:
    print(f"置信区间大于0，我们有95%的信心，上线新策略之后带来的付费率提升大概在{lower}到{upper}个百分点之间")#重复同样实验，约 95% 的区间会覆盖真实差值
else:
    print("置信区间包含0，本次实验没有显著统计性，上线新策略后不能保证付费率提升。因此不该全量上线")

print("\n" + "=" * 60)
print("存文件")
print("=" * 60)

a.to_csv(OUT_T/"06_AB分组.csv",index=False,encoding="utf-8")
b={"指标":["绝对差pp","z值","p值","CI下限","CI上限"],"值":[diff,z,p_value,lower,upper]}
b=pd.DataFrame(b)
b.to_csv(OUT_T/"06_AB检验.csv",index=False,encoding="utf-8")
print("已保存：06_AB分组.csv / 06_AB检验.csv")
