"""Human-readable E6 measurement contract and numerical-precision audit."""
from fe_common import *
def write_note():
    metadata=js(mn/'fe_summary.json')
    validate_hashes(metadata['outputs'])
    full=rows(tb/'efficiency.csv');compact=rows(tb/'fe_alarm.csv');diag=rows(tb/'fe_online_check.csv')
    unit_name=metadata['hardware']['fe_hai_STAGE_cpu']
    def format_row(z):
        vals=[z['dataset'],z['method'],z['device'],z['trainable_params'],z['ridge_coefficients'],z['reference_bytes'],z['inference_bytes'],z['state_bytes']]
        vals.extend(format(float(z[k]),'.3f') for k in ['mean_ms','median_ms','p95_ms'])
        vals.extend('NA' if z[k]=='NA' else format(float(z[k])/2**20,'.2f') for k in ['peak_rss_bytes','rss_increment_bytes','gpu_allocated_bytes','gpu_reserved_bytes'])
        return '| '+' | '.join(vals)+' |'
    def table(q):
        return '\n'.join(['|数据|方法|设备|神经参数|岭系数含截距|经验参考 B|推理包 B|滚动状态 B|均值 ms|中位 ms|p95 ms|峰值 RSS MiB|RSS 增量 MiB|GPU allocated MiB|GPU reserved MiB|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']+[format_row(v) for v in q])
    lines=[]
    for d in DS:
        m=next(x for x in full if x['dataset']==d and x['device']=='cpu' and x['method']=='STAGE')
        n=next(x for x in compact if x['dataset']==d and x['device']=='cpu')
        lines.append(f"- {d} 推理包从 {int(m['inference_bytes']):,} B 缩至 {int(n['inference_bytes']):,} B，减少 {1-int(n['inference_bytes'])/int(m['inference_bytes']):.2%}。")
    lines0='\n'.join(lines)
    discrepancy='、'.join(f"{x['dataset']} {x['method']} {x['device']} {x['B_alarm_diff_count']}/1000" for x in diag if int(x['B_alarm_diff_count']))
    if not discrepancy:discrepancy='26 组均为 0/1000'
    note=f"""# E6　单端点实际运行开销

RETROSPECTIVE_FIXED_PROTOCOL。运行编号 {ID}。仅用正常 B 段，模型种子 1，DUAL 确定性。

## 范围与测量

- CPU 为 {unit_name['cpu']}，系统 {unit_name['OS']}。GPU 为 {metadata['gpu']}。Python {unit_name['python']}，NumPy {unit_name['numpy']}，Torch {unit_name['torch']}。单进程的 BLAS、OpenMP、Torch 算子与交互线程上限均设为 1。DUAL 仅含 CPU 数组计算，其余方法同时报告 CPU 及 CPU 前后处理加 GPU 神经推理两条路径。
- 每个数据集、方法和设备在独立进程内测量。每一轮重新初始化在线状态，从同一首个 B 段的局部第 0 行回放。先处理 0 至 66 的自然历史，再预热 67 至 166，连续计时 167 至 1166。HAI train1 对应原始行 194567 至 195566，SWaT Normal v1 对应 445667 至 446666。原始行均从 0 起，两端包括在内。每条路径 5 轮，合计 5,000 个样本，合并样本计算均值、中位和线性 p95。5 轮重放的分数和报警逐点一致。未按速度选择某一轮。
- 单端点从读取内存中的原始向量开始，包含训练期 scaler 变换、窗口维护、所需网络/岭回归、工段背景及第 16 点块后更新、证据与报警，GPU 计时前同步，终点计入同步。计时器使用 perf_counter_ns。STAGE 每轮计时区间含 {compact[0]['timed_block_updates']} 个完整块的更新。模型加载、磁盘访问、日志和图表均不进入单点计时。
- 神经网络使用 float32，Ridge 系数、经验尾及工段校正使用 float64。SWaT 的 DUAL 标准化按原 float32 后转 float64。网络沿用已验证基线的 scaler 与输入精度。GDN 在第 64 个零基下标生成首个误差，以同一分段的四点累计和之差恢复尾均值。STAGE 从下标 63 开始在线更新，经验参考预先校验有序，按左插入计算相同最大上尾证据。测量没有读取预先计算的误差或预测。
- CPU 峰值是 Windows GetProcessMemoryInfo 的 PeakWorkingSetSize，覆盖包括加载阶段在内的独立进程。RSS 增量为该峰值减去导入依赖并载入 B 期原始切片后、装载模型及统计前的 WorkingSetSize。含解释器和运行库，DUAL 进程无需导入 Torch。GPU 峰值来自 CUDA 重置统计后、加载模型至完成五轮的 max_memory_allocated 和 max_memory_reserved，不含驱动外部显存。
- 推理包是实存的未压缩 NPZ，包含模型状态、训练尺度、索引、方法参数和判定统计，不含优化器、原始数据及源代码。岭系数按有效斜率与截距计数，矩阵补齐项只占存储。滚动状态是观察间保留的数值缓冲有效载荷峰值和 8 字节时钟，包含网络窗口、滞后窗口、累计和或保护状态，不计解释器对象头、固定参数及单步工作区。固定映射、参考数组与非训练统计另列。1 MiB 等于 1,048,576 字节。

## 连续评分路径

{table(full)}

## 仅报警路径

{table(compact)}

{lines0}

完整和紧凑实现已由主评估器在同一 A、B、T 自然端点逐点核对报警等价。本次每种设备的 5,000 次在线报警也完全一致。紧凑结果不能用于连续排序或与完整版的 AP 组合。

## 数值复核

batch=1 在线与离线批量 B 相同 1,000 个键上的连续分数最大绝对差为 {metadata['max_batch_delta']:.9g}。逐组布尔分歧为{discrepancy}。这些是设备、批量与浮点实现的同键诊断，不回写阈值、分数或排名。不同设备间时延不能当作纯算法差异。

详细字段见 efficiency.csv、fe_alarm.csv、fe_repetitions.csv 与 fe_online_check.csv。每轮原始纳秒和在线输出仅存本地 cache/fe_runtime，执行参数、资产清单和哈希见 manifests/fe_*.json。
"""
    text(R/'E6.md',note)
if __name__=='__main__':write_note()
