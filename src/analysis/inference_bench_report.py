from inference_bench_common import *
import ast,zipfile,shutil
def summary(x):
 a=np.array(x,float);return dict(n=len(a),median=float(np.median(a)),mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.,IQR=np.quantile(a,[.25,.75]).tolist(),minimum=float(a.min()),maximum=float(a.max()),CV_percent=float(a.std(ddof=1)/a.mean()*100) if len(a)>1 else 0.)
def main():
 q=read(O/'quality_results.json');t=read(O/'timing_results.json');work=read(O/'workload.json');environment=read(O/'timing_environment.json');p=read(O/'protocol.json');n=work['impressions'];out={}
 if (O/'warm_reliability_extension.json').exists():t['full_warm']+=read(O/'warm_reliability_extension.json')['rows']
 for kind in ['A','B']:
  raw=[x for x in t['cached'] if x['kind']==kind];stage=[x for x in t['stage_profiles'] if x['kind']==kind];cold=[x for x in t['full_cold_common_prefix'] if x['kind']==kind];warm=[x for x in t['full_warm'] if x['kind']==kind];prep=[x for x in t['cold_head_cache'] if x['kind']==kind]
  out[kind]=dict(cached_group_seconds=summary([x['wall_seconds'] for x in raw]),cached_microseconds_per_impression=summary([x['wall_seconds']/x['processed_impressions']*1e6 for x in raw]),cached_impressions_per_second=summary([x['impressions_per_second'] for x in raw]),history_GPU_seconds_per2048=summary([x['history_GPU_seconds'] for x in stage]),matching_GPU_seconds_per2048=summary([x['matching_GPU_seconds'] for x in stage]),cpu_sort_seconds_per2048=summary([x['cpu_sort_seconds'] for x in stage]),peak_cached_allocated_MiB=max(x['peak_allocated_MiB'] for x in raw),peak_cached_reserved_MiB=max(x['peak_reserved_MiB'] for x in raw),temporary_peak_MiB=max(x['temporary_peak_MiB'] for x in raw),cache_payload_MiB=raw[0]['cache_payload_MiB'],head_cache_build_seconds=summary([x['cache_build_seconds'] for x in prep]),cold_head_rank_total_seconds=summary([x['total_seconds'] for x in prep]),cold_pipeline_seconds=summary([x['total_seconds'] for x in cold]),cold_pipeline_impressions_per_second=summary([x['impressions_per_second'] for x in cold]),encoding_share=summary([x['encoding_seconds']/x['total_seconds'] for x in cold]),full_peak_allocated_MiB=max(x['full_peak_allocated_MiB'] for x in cold),full_reserved_upper_MiB=max(x['full_peak_reserved_MiB_upper_estimate'] for x in cold),warm_pipeline_seconds=summary([x['wall_seconds'] for x in warm]),warm_pipeline_impressions_per_second=summary([x['impressions_per_second'] for x in warm]))
 ratios={}
 for name,group,key in [('cached','cached','wall_seconds'),('cold_pipeline','full_cold_common_prefix','total_seconds'),('warm_pipeline','full_warm','wall_seconds')]:
  rr=t[group];pairs=sorted({x['pair'] for x in rr});ratios[name]=summary([next(x[key] for x in rr if x['pair']==j and x['kind']=='A')/next(x[key] for x in rr if x['pair']==j and x['kind']=='B') for j in pairs])
 samples=[x['resources_after'] for x in t['cached']+t['full_cold_common_prefix']]
 aggregate=dict(by_kind=out,paired_speedup_A_over_B=ratios,encoding_seconds=summary([x['encoding_seconds'] for x in t['shared_encoding']]),min_sampled_available_RAM_MiB=min(x['RAM_available_MiB'] for x in samples),max_sampled_process_RSS_MiB=max(x['process_RSS_MiB'] for x in samples),cached_allocator_peak_reduction_percent=(1-out['B']['peak_cached_allocated_MiB']/out['A']['peak_cached_allocated_MiB'])*100,temporary_peak_reduction_factor=out['A']['temporary_peak_MiB']/out['B']['temporary_peak_MiB'],full_allocator_peak_reduction_percent=(1-out['B']['full_peak_allocated_MiB']/out['A']['full_peak_allocated_MiB'])*100)
 save('benchmark_summary.json',aggregate)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib import font_manager
 font_path=Path(os.environ.get('MINER_PLOT_FONT',str(Path(os.environ.get('WINDIR','/nonexistent'))/'Fonts/msyh.ttc')))
 if font_path.exists():font_manager.fontManager.addfont(str(font_path))
 plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'pdf.fonttype':42,'font.size':10})
 fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True);colors=['#285b83','#398777'];xx=np.arange(2)
 values=[out[k]['cached_microseconds_per_impression']['median']/1000 for k in ['A','B']];low=[(out[k]['cached_microseconds_per_impression']['median']-out[k]['cached_microseconds_per_impression']['IQR'][0])/1000 for k in ['A','B']];high=[(out[k]['cached_microseconds_per_impression']['IQR'][1]-out[k]['cached_microseconds_per_impression']['median'])/1000 for k in ['A','B']]
 axes[0,0].bar(xx,values,color=colors,yerr=[low,high],capsize=4);axes[0,0].set_title('A. 已缓存：排名墙钟中位数与IQR');axes[0,0].set_ylabel('毫秒/曝光（批处理均摊）')
 for i,v in enumerate(values):axes[0,0].text(i,v*1.04,f'{v:.3f}',ha='center')
 axes[0,0].set_ylim(0,max(values)*1.25)
 components=[]
 for field in ['encoding_seconds','cache_build_seconds','ranking_seconds']:
  components.append([np.mean([x[field] for x in t['full_cold_common_prefix'] if x['kind']==k]) for k in ['A','B']])
 bottom=np.zeros(2)
 for vals,label,c in zip(components,['共享BERT编码','额外新闻投影缓存','排名'],['#aebccb','#cfac6b','#398777']):axes[0,1].bar(xx,vals,bottom=bottom,label=label,color=c);bottom+=np.array(vals)
 axes[0,1].set_title('B. 冷特征缓存：配对共享前缀总耗时均值');axes[0,1].set_ylabel('秒/2048曝光');axes[0,1].legend(frameon=False,fontsize=8)
 axes[1,0].bar(xx,[out[k]['peak_cached_allocated_MiB'] for k in ['A','B']],color=colors,label='allocated总峰值');axes[1,0].bar(xx,[out[k]['temporary_peak_MiB'] for k in ['A','B']],color='#d29a49',alpha=.8,label='其中临时增量');axes[1,0].set_title('C. 缓存场景GPU张量内存');axes[1,0].set_ylabel('MiB');axes[1,0].legend(frameon=False,fontsize=8)
 keys=['cached','cold_pipeline','warm_pipeline'];vs=[ratios[k]['median'] for k in keys];axes[1,1].bar(range(3),vs,color=['#398777','#aebccb','#285b83']);axes[1,1].axhline(1,color='gray',ls='--');axes[1,1].set_xticks(range(3),['缓存评分','包含编码','热特征缓存\nBERT仍驻留']);axes[1,1].set_title('D. 成对总耗时比：A/B');axes[1,1].set_ylabel('倍')
 for i,v in enumerate(vs):axes[1,1].text(i,v+.03,f'{v:.2f}×',ha='center')
 axes[1,1].set_ylim(0,max(vs)*1.22)
 for ax in [axes[0,0],axes[0,1],axes[1,0]]:ax.set_xticks(xx,['原MINER','类别推理'])
 for ax in axes.flat:ax.grid(axis='y',alpha=.18)
 fig.suptitle('相同原MINER新闻表征：评分更轻，但编码主导时全流程加速有限',fontsize=13)
 for ext in ['png','pdf']:fig.savefig(O/f'inference_efficiency_summary.{ext}',dpi=170)
 plt.close(fig)
 def measure(s):return f"{s['median']:.4f}；{s['mean']:.4f}±{s['std']:.4f}；[{s['IQR'][0]:.4f},{s['IQR'][1]:.4f}]"
 quality='\n'.join(f"|{name}|{q['checks']['A']['actual_metrics'][i]:.6f}|{q['checks']['B']['actual_metrics'][i]:.6f}|{q['B_minus_A'][i]:+.6f}|{q['relative_percent'][i]:+.3f}%|[{q['CI95_B_minus_A'][i][0]:+.6f},{q['CI95_B_minus_A'][i][1]:+.6f}]|" for i,name in enumerate(q['metrics_order']))
 cached='\n'.join(f"|{label}|{measure(out[k]['cached_microseconds_per_impression'])}|{out[k]['cached_impressions_per_second']['median']:.0f}|{out[k]['history_GPU_seconds_per2048']['median']*1000/n:.4f}|{out[k]['matching_GPU_seconds_per2048']['median']*1000/n:.4f}|" for k,label in [('A','原MINER'),('B','类别推理')])
 memories='\n'.join(f"|{label}|{out[k]['cache_payload_MiB']:.2f}|{out[k]['peak_cached_allocated_MiB']:.2f}|{out[k]['temporary_peak_MiB']:.2f}|{out[k]['peak_cached_reserved_MiB']:.2f}|{out[k]['full_peak_allocated_MiB']:.2f}|" for k,label in [('A','原MINER'),('B','类别推理')])
 pipelines='\n'.join(f"|{label}|{measure(out[k]['cold_pipeline_seconds'])}|{out[k]['cold_pipeline_impressions_per_second']['median']:.1f}|{out[k]['encoding_share']['median']:.2%}|{measure(out[k]['warm_pipeline_seconds'])}|" for k,label in [('A','原MINER'),('B','类别推理')])
 cpu=read(O/'cpu_hardware.json');amend=read(O/'encoder_batch_policy_amendment.json');A,B=out['A'],out['B']
 report=f'''# 原MINER类别化推理的质量与效率基准

2026年10月26日。**在已缓存新闻表征的固定批量工作负载上，类别化推理具有实际工程价值：排名吞吐中位数约提升{ratios['cached']['median']:.2f}倍，代价是nDCG@10小幅下降0.000972（相对0.240%）。包含BERT编码后，总耗时比仅约{ratios['cold_pipeline']['median']:.2f}倍。** 可将它保留为待业务取舍的轻量推理选项，不能把评分模块的收益当成整个系统同比加速。本次未部署、训练或修改原模型。

## 正确性和质量

使用已接受原MINER第5轮最佳检查点、原λ={q['original_lambda']:.9f}和原类别余弦矩阵。两条路径共享同一BERT向量。A保留K=32 Poly Attention、类别偏置和Weighted Predictor；B直接按类别softmax池化并点积，没有Wh、context codes、We或K路门控。B模块只有λ一个已学习参数，代码和模块清单核对表明这些运算真正跳过；A不计算推理不需要的disagreement损失。

全30,270场、20,179位用户、完整候选、标签与历史掩码一致，空历史均零分。相对已接受缓存，两种新实现最大分数误差分别为1.53e−5、9.54e−5；最大宏指标误差2.01e−7、1.42e−6，nDCG@5/10均复现。微小AUC/MRR差来自FP32归约舍入，没有改变公式或λ。

|指标|A 原MINER|B 类别推理|B−A|相对A变化|95%配对区间|
|---|---:|---:|---:|---:|---|
{quality}

区间按用户整簇配对bootstrap 1,500次、seed=7402026，指标按曝光宏平均。损失小但区间不跨0，**不是数学等价或统计等效结论**；没有另外设定“可接受损失”阈值或综合优化目标。

## 环境和测量口径

CPU为{cpu['Name'].strip()}，{cpu['NumberOfCores']}核/{cpu['NumberOfLogicalProcessors']}线程，Torch CPU线程固定为1；GPU为{environment['gpu']}，6 GiB显存，Torch {environment['torch']} / CUDA {environment['cuda']}。编码BF16、缓存和评分FP32，TF32关闭。开始时GPU空闲，未发现其他Python计算任务；每轮记录GPU占用/温度/功耗和系统RAM。采样最低可用RAM为{aggregate['min_sampled_available_RAM_MiB']:.0f} MiB，最大进程RSS采样为{aggregate['max_sampled_process_RSS_MiB']:.0f} MiB，并非严格RAM瞬时峰值。

计时样本在新评分前固定：seed=20261026随机选2,048场，83,046次候选出现、12,440篇唯一新闻；H的五数概括为{work['H_quantiles']}，C为{work['C_quantiles']}，其中54场空历史。两条路径均按候选数排序、batch=16、候选分块32，并复用原验证实现的19类别池化。已解析、补PAD的CPU ID批次在计时前准备；墙钟包含HtoD、历史处理、候选打分、DtoH和全候选CPU argsort，不含文件解析、网络、模型加载或质量指标计算。

两条路径都预热两遍。缓存主计时9组成对交替次序，每组处理同一2,048场三遍（6,144次曝光）；CUDA阶段另做5轮插桩测量，投影缓存构建另做3轮。下表报告中位数；均值±样本标准差；IQR，不能把批吞吐均摊耗时当在线单请求P99。

## 场景1 新闻表征已在GPU

为公平对待原实现，A沿用已接受推理的逐新闻缓存Z=tanh(WhV)、Q=GELU(WeV)，不在每个请求重复算投影；B不需要它们。下表是投影缓存也已热的稳态。

|路径|墙钟微秒/曝光：中位；均值±SD；IQR|中位曝光/秒|历史CUDA区间 ms/曝光|匹配CUDA区间 ms/曝光|
|---|---|---:|---:|---:|
{cached}

成对墙钟加速比A/B中位数为**{ratios['cached']['median']:.3f}×**，均值{ratios['cached']['mean']:.3f}、SD {ratios['cached']['std']:.3f}、IQR[{ratios['cached']['IQR'][0]:.3f},{ratios['cached']['IQR'][1]:.3f}]。各路径墙钟变异系数为A {A['cached_microseconds_per_impression']['CV_percent']:.2f}%、B {B['cached_microseconds_per_impression']['CV_percent']:.2f}%。CUDA阶段来自独立插桩轮次，包含区间内的设备执行/等待，不可与无插桩墙钟直接相加或解读为纯内核耗时。

新闻向量已热、但原头部投影缓存冷时，A额外构建中位耗时{A['head_cache_build_seconds']['median']*1000:.3f} ms，B无需该缓存（测到约{B['head_cache_build_seconds']['median']*1000:.3f} ms框架开销）。构建加单遍排名总耗时中位为A {A['cold_head_rank_total_seconds']['median']:.4f}秒、B {B['cold_head_rank_total_seconds']['median']:.4f}秒/2,048场。

|路径|新闻/投影缓存载荷 MiB|缓存排名allocated总峰值 MiB|临时增量峰值 MiB|reserved峰值 MiB|冷全流程allocated峰值 MiB|
|---|---:|---:|---:|---:|---:|
{memories}

临时增量是rank开始后的峰值减去常驻向量/投影/参数/工作区基线。缓存排名allocated峰值下降{aggregate['cached_allocator_peak_reduction_percent']:.1f}%，临时张量峰值约减少{aggregate['temporary_peak_reduction_factor']:.1f}倍。这里仅常驻所选工作负载的12,440篇新闻，不是整个65,238篇目录；allocated不包括驱动CUDA上下文，reserved不等同于实际在用张量。

## 场景2 含BERT编码

“冷”指新闻特征缓存为空，BERT权重已在GPU并完成两批预热；没有冲刷OS文件缓存，也不含冷加载模型。为了避免不必要地重复编码，两条路径在每组共享一次真实编码，然后分别构建缓存与排名。**下列总耗时是共享实测编码前缀与各分支实测时间之和，不是六次独立服务调用。** 最终3组各编码同一12,440篇真实新闻。

|路径|冷总秒/2048场：中位；均值±SD；IQR|冷吞吐 曝光/秒|编码占总时间中位|特征热时秒/2048场：中位；均值±SD；IQR|
|---|---|---:|---:|---|
{pipelines}

共同编码本身中位耗时{aggregate['encoding_seconds']['median']:.4f}秒。冷总耗时成对加速比中位**{ratios['cold_pipeline']['median']:.3f}×**，均值{ratios['cold_pipeline']['mean']:.3f}、SD {ratios['cold_pipeline']['std']:.3f}、IQR[{ratios['cold_pipeline']['IQR'][0]:.3f},{ratios['cold_pipeline']['IQR'][1]:.3f}]。加速比先逐对计算再汇总，不等于分别取A/B耗时中位数后相除。特征热时BERT不执行、但权重仍驻GPU，加速比约{ratios['warm_pipeline']['median']:.3f}×；它与场景1内存常驻内容不同。

最初3组热特征缓存测量的B墙钟CV为38.55%，因此在记录补测计划后增加9对相同工作负载的热重排；没有再次编码BERT，12组原始观测全部保留。热缓存表格使用这12组；A/B墙钟CV为{A['warm_pipeline_seconds']['CV_percent']:.2f}%/{B['warm_pipeline_seconds']['CV_percent']:.2f}%，其波动不应解读为服务尾延迟分布。

冷全流程内存按“共享编码实测峰值＋相应头的常驻参数/缓冲，和该分支实测峰值取最大”组合估算；A/B allocated峰值约{A['full_peak_allocated_MiB']:.2f}/{B['full_peak_allocated_MiB']:.2f} MiB，差{aggregate['full_allocator_peak_reduction_percent']:.1f}%。它不是两套独立进程的峰值或物理显存容量保证。

最初一次冷编码尝试因BF16批尺寸差异触发保守门槛：指标无变化，但最大原始分数差0.007164，超过0.001，已中止且不计入最终3组。小批复核定位为原目录最后86篇新闻的编码批尺寸。之后A/B共同保留原参考批尺寸，额外{amend['added_dummy_rows']}个PAD行不生成新闻向量或参与评分。该策略在重新计时前记录，未放宽门槛；最终3组向量与原新闻缓存逐值一致，分数与本次对应的A/B缓存推理逐值一致。除这次中止外，只做了3次正式编码及少量批尺寸诊断/预热，未重复缓存主基准。

![推理效率比较]({O.as_posix()}/inference_efficiency_summary.png)

## 参数 复杂度 与使用判断

|项目|A 原MINER|B 类别推理|
|---|---|---|
|评分所需已学习参数（推理均冻结）|749,825|1（原检查点λ）|
|整个BERT＋评分参数|109,641,473|108,891,649|
|每新闻额外投影缓存|r+d个数|无|
|每用户各类别池化向量|G×K×d|G×d|
|注意力临时量|G×K×H|G×H|
|热缓存历史主运算|O(KHr + GKHd)|O(GHd)|
|候选主匹配运算|O(CKd)，另有K门控|O(Cd)|

其中d=768、K=32、r=200，本实现G=19；若只处理出现类别可将G视为相应类别数，但本次没有对一条路径单独做此优化。A的缓存冷构建还包含O(Ndr+Nd²)投影；未缓存时它们会分别进入历史/候选处理。评分头参数减少近100%，总参数仅减少0.684%；用户表示少K倍，实际墙钟只快约{ratios['cached']['median']:.2f}倍，因为共同的索引、传输、启动和排序开销仍存在。

**工程判断：值得作为已训练原MINER表征上的可选轻量评分路径。** 在新闻可离线编码或高特征缓存命中的场景，吞吐和临时内存收益明确，且保留原模型学到的BERT表示。若大部分工作仍是冷编码，BERT占主导，收益约{ratios['cold_pipeline']['median']:.2f}倍。是否接受nDCG@10约0.240%的相对损失，应由实际质量预算和吞吐约束决定；本次没有凭空定义最优权衡，也没有自动替换正式模型。

限制对应具体缺失证据：没有在线服务的检索/网络/排队或单请求尾延迟；没有新日期、设备或更大常驻目录的测量；质量区间固定当前检查点和内部验证，不覆盖重新训练或时间漂移。研究结论是这一工作负载上存在可测的质量—效率交换，不是所有部署场景的统一加速倍数。

复核材料：protocol.json及SHA、environment.json、workload.json、quality_results.json、cached_benchmark_raw.json、timing_results.json、benchmark_summary.json、批尺寸诊断与修订记录、analysis_code/。所有原检查点、代码和共享方案保持不变。完成后停止，等待审阅。
'''
 (O/'MINER推理简化_质量与效率基准报告.md').write_text(report,encoding='utf-8')
 code=O/'analysis_code';code.mkdir(exist_ok=True)
 names=['inference_bench_common.py','inference_bench_quality.py','inference_bench_timing.py','inference_bench_batch_probe.py','inference_bench_warm_extension.py','inference_bench_report.py']
 for name in names:shutil.copy2(Path(__file__).parent/name,code/name)
 readme=r'''# 基准复核说明

主报告：MINER推理简化_质量与效率基准报告.md；PNG/PDF为一幅四面板图。
quality_scores/quality_metrics保存全30270场评分和指标。paired用户bootstrap固定1500次、seed7402026。
cached_benchmark_raw.json保存9对主计时（每次同2048曝光×3）、5对CUDA阶段计时及3对投影缓存冷构建。
timing_results.json保存3对共享编码前缀的最终冷/热测量。warm_reliability_extension.json另保存9对热重排，全部合并为12对热特征缓存观测，不再编码BERT。完整流程总时间是共享编码时间＋分支准备与排名时间，内存也按报告方法组合；不要误报成6次独立编码实测。
encoder_batch_probe.json和encoder_batch_policy_amendment.json说明BF16批尺寸门槛失败及修订。失败日志保留；最终3组向量复现原新闻缓存，分数复现本次对应A/B缓存推理。原协议未重写。

复算请选择全新的F盘目录，并关闭游戏及其他GPU计算：

```powershell
$env:MINER_INFERENCE_BENCH_OUT = 'F:/MINER_Inference_Recheck'
$py = 'E:/Miniforge3/envs/main/python.exe'
$code = 'F:/MINER_Inference_Benchmark_20261026/analysis_code'
& $py "$code/inference_bench_quality.py"
Copy-Item "$code/../cpu_hardware.json" "$env:MINER_INFERENCE_BENCH_OUT/cpu_hardware.json"
& $py "$code/inference_bench_timing.py"
& $py "$code/inference_bench_warm_extension.py"
& $py "$code/inference_bench_report.py"
```

最终timing脚本已采用参考批尺寸规则，不需要重现第一次失败或再次运行batch_probe。报告需cpu_hardware.json；若换输出目录，可从本交付复制该文件（仅同一台机器适用），或重新查询CPU硬件信息。依赖现有E/F模型与缓存；轻量证据包不包含模型或大新闻向量。
所有脚本均无训练或微调。不包含后台服务、部署或模型替换。
'''
 (O/'README_复核说明.md').write_text(readme,encoding='utf-8')
 assert all(sha(path)==h for path,h in read(O/'protected_inputs.json').items())
 assert sha(O/'protocol.json')==read(O/'protocol.sha.json')['sha256']
 for name in names:
  tree=ast.parse((code/name).read_text(encoding='utf-8'));assert not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr in ['backward','step'] for x in ast.walk(tree))
 for ch in t['pipeline_correctness']:assert ch['max_vector_error']==0 and ch['max_score_error']==0
 save('delivery_verification.json',dict(protected_original_SHA_unchanged=True,protocol_SHA_unchanged=True,no_backward_or_optimizer_step=True,final_pipeline_numerically_matches_cache=True,trained_updates=0,official_dev_labels_used=False))
 files=[x for x in O.iterdir() if x.is_file() and x.name not in ['报告与基准证据.zip','delivery_manifest.json','report_build.log']]+list(code.glob('*.py'))
 save('delivery_manifest.json',{str(x.relative_to(O)):sha(x) for x in files})
 with zipfile.ZipFile(O/'报告与基准证据.zip','w',zipfile.ZIP_DEFLATED) as z:
  for x in files+[O/'delivery_manifest.json']:z.write(x,x.relative_to(O))
 with zipfile.ZipFile(O/'报告与基准证据.zip') as z:assert z.testzip() is None
 print('BENCHMARK_REPORT_READY',ratios,flush=True)
if __name__=='__main__':main()
