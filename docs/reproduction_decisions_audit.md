# MINER复现决策与社区复现审计
2026年11月9日

## 1. 执行摘要

**本次没有找到可作为Level 1参照的独立、同协议MINER数值复现。找到的社区证据足以说明“配置名相同”不等于同一实现，却不足以解释本地与论文的全部差距。**

我们确实自行补齐了论文未说明的决策，最重要的是内部时间切分/选模、20 token是否含特殊符号、候选条件正则的归约、初始化、类别词处理、空历史与同分约定，以及低显存训练的数值实现。K32、context200、同曝光4负例、Adam最高2e−5、batch128和5轮等是文中明确设置，不能也列成“我们猜出来的”。下表48项逐项区分明确、部分、未规定与证据不足；理由区分当时记录、技术推断及没有找到依据，避免倒写研究历史。

社区方面，最有用的新证据是：
- **duynguyen仓库维护者明确承认是非官方个人实现，当时没有在MIND上验证。** 因此该仓库的存在不是成功复现论文成绩的证据。[C1]
- **NewsRecLib有实际五次运行结果，但MINER仅为0.512±0.004 AUC、0.282±0.005 nDCG@10。** 其配置、核心实现及评价口径均有重要改变；不应因为发表了结果就把它当作正确标准。[C3]
- **SPAR论文重训MINER，三种子中位结果为0.7020/0.3810/0.3635/0.4263；它不是从原论文抄来的同一行。** 但其dev/test另划、用AUC选模，并引用C1代码；不能当作另一份完全独立、忠实且同协议的MINER。[C4]
- ONCE也确有MINER实验行，但“Original”、BERT及LLM替换行的身份不同，公开当前框架亦已演进，不能择取最好一行作为原版Full-BERT复现。[C5]

**没有建立“多个独立高分复现共同采用某决策，因而解释我们的低分”的链条。** 最值得先核查的是评价与分集契约；不是将编码器换成社区配置、自动开始另一次五轮训练。主技术交流DOCX保持原样，定点增补稿另附。

## 2. 我们的复现决策表

表内的“明确/部分/未规定”描述论文披露程度；“本地已核实”描述本地证据。二者独立。“技术推断”不是当时有记录的决策理由。“未规定”指已检查正文未见相关细节，不代表作者从未在任何地方解释。表格另存为[可维护CSV](MINER_复现决策对照表.csv)和[JSON](decision_rows.json)。

### 数据与预处理

|Component|Original Paper Specification|Our Decision|Reason for Decision|Potential Impact|Evidence Status|
|---|---|---|---|---|---|
|D01 数据集身份|明确：MIND-small/large；§4.1|主线固定MIND-small；不混用large、榜单集成或轻量原型|记录：项目规格和已封存数据|比较对象；不是可以靠调参消除的差异|明确规定；本地已核实 [P,L1,L2]|
|D02 日级切分|未给出可复建的完整切分/选模流程|官方train的11/9–13训练126,695场，11/14验证30,270场；11/15官方dev保留|记录：早期正式方案保留终评，防止开发使用dev标签|训练量、日期难度、选模分布；高优先级|未规定；本地已核实，作者对应流程未知 [L1,L4]|
|D03 曝光过滤|未写完整过滤条件|保留空历史；验证不筛候选难度；非法字段/重复ID触发断言。无负例训练曝光才无法建组，既有统计为0|源码：显式失败，避免静默改变评价分母|样本构成；缺陷与合理边界需分开|未规定；历史数据审计支持 [L1,L4,L6]|
|D04 新闻ID与词表范围|未给映射规则|train+dev新闻文本并集65,238条，新闻ID排序后从1映射；0留PAD|推断：映射稳定、允许未见新闻文本；不是使用dev点击标签|一致双射本身不改模型；元数据可用性属于离线假设|未规定；源码已核实；理由为技术推断 [L1]|
|D05 用户ID|未要求MINER使用用户嵌入|保留用户ID用于分组诊断，不输入MINER评分|公式：用户表示来自历史；无需新增身份参数|避免把未知用户映射视为本地打分瓶颈|未规定；本地已核实 [P,L1,L3]|
|D06 类别与子类别|类别及冻结GloVe明确；具体词典未写|类别名排序从1编号，0为PAD；不使用subcategory|记录/公式：只接入候选类别偏置，避免加新特征|类别语义与偏置；不是所有字段都应输入|部分规定；已核实 [L1,L3]|
|D07 类别GloVe版本/OOV|300维冻结明确；语料和连写词未写|GloVe6B300；foodanddrink/middleeast/northamerica拆词平均；所需词均找到；未另设随机UNK向量|源码：覆盖检查；拆词理由为语义补全的技术推断，未证最优|类别余弦矩阵；需要保留实际矩阵而非仅写GloVe300|部分规定；具体选择已核实 [L1]|
|D08 PAD新闻|未给边界实现|PAD不送BERT，表示/类别向量严格为0；标题PAD token数组与mask也清零|代码注释与验证：PAD不应产生伪新闻信号|注意力归一化、候选有效长度；明确正确性要求|未规定；源码及历史测试支持 [L2,L3,L4]|
|D09 空历史|未给策略|安全零槽避免全−∞ softmax；最终兴趣与所有候选分数为0；不删除772场内部空历史|记录：保持曝光分母、不引入新用户模型；合理边界而非有质量的推荐|2.55%曝光无法个性化；不能直接当论文同分策略|未规定；历史预测实证 [L3,L6]|
|D10 历史顺序与截断|最近50明确；原始列顺序细节依赖数据|原始历史列取[-50:]，保留原顺序；不把当前点击追加进去|记录：避免标签泄漏；按数据列解释最近|取哪50条重要；同一集合的纯排列在无位置PolyAttention中不改结果|部分规定；源码已核实；逐点击时间不可另行验证 [L1,L3]|
|D11 历史padding|未给左右与批内形状|批内最大长度，右侧零填充，至少1槽；有效mask控制历史softmax|源码：节省计算并处理空历史；不是额外训练样本|正确mask下左右位置不构成建模差异|未规定；源码/历史等价测试 [L3,L4]|
|D12 训练与评价候选|同曝光非点击负例明确；评价细节不完整|训练逐正例1+4；验证保留每场全部原始候选和全部点击，剔除批内PAD后评价|记录：训练采样与完整曝光评价分工；防多正例误当负例|候选难度、指标分母；不能用训练5候选成绩冒充完整排名|部分规定；负采样和候选结构已审计 [L1,L2,L5,L6]|

### 文本编码

|Component|Original Paper Specification|Our Decision|Reason for Decision|Potential Impact|Evidence Status|
|---|---|---|---|---|---|
|T01 BERT身份与revision|bert-base-uncased明确；revision未写|google-bert/bert-base-uncased，固定86b5e0934494bd15c9632b12f734a8a67f723594，from_pretrained|记录：锁定真实预训练起点，离线可恢复|初始化与语义表示；不是from_config随机初始化|部分规定；固定文件/指纹已核实 [L2,L3,L6]|
|T02 tokenizer|tokenized text明确；实现版本未写|配套AutoTokenizer，本地同revision文件；Transformers4.44.2；默认特殊token|推断：使词表与预训练权重一致；没有单独比较fast/slow|切分结果、特殊符号；应比较实际token数组|部分规定；本地配置可追溯 [L2]|
|T03 标题20的含义|上限20明确；是否计特殊token未写|max_length=20含CLS/SEP；通常最多18个正文subword|记录：沿用已审计预处理；没有证据说明作者也如此计数|正文信息量与截断；值得小成本敏感性核对|部分规定；本地已核实、作者边界未知 [L2]|
|T04 截断/文本padding|未细述|默认右截断，padding=max_length；BERT attention_mask屏蔽文本PAD；不是历史mask|推断：标准tokenizer契约；固定20便于低显存执行|真实文本范围；不能与max_words=20直接视为同输入|未规定；源码支持 [L2]|
|T05 新闻表示|CLS明确；具体API及归一化未写|末层last_hidden_state[:,0]原始768维；无pooler、无L2归一化|公式导向解释；避免另加变换。末层原始CLS是可辩护解释，并非唯一API字义|点积尺度和表示几何；pooler不等同原始CLS|部分规定；本地已核实 [P,L3]|
|T06 BERT微调范围|预训练初始化/联合目标明确；未逐层说明冻结范围|全部嵌入和12层训练；未用pooler省略；201个可训练张量更新|记录：纠正早期冻结近似，恢复端到端学习；不能证明作者逐层配置相同|表示适应性；与Frozen-BERT不是同一实验|部分规定；实际参数更新有历史证据 [L2,L3,L6]|
|T07 文本缺失与重复出现|未写重复编码/缺标题边界|非PAD即照实际标题编码；空文本走特殊token，不等同零PAD；重复新闻每次出现独立dropout，不做训练向量缓存|代码注释：去重会改变dropout随机路径；空文本处理为默认行为|训练随机性、吞吐；不能将缓存冻结表示混入Full-BERT|未规定；实现可核实，最优性未验证 [L2,L3,L4]|

### MINER架构

|Component|Original Paper Specification|Our Decision|Reason for Decision|Potential Impact|Evidence Status|
|---|---|---|---|---|---|
|A01 K与context维|K32/context200明确|固定K32/R200；正式基线不使用动态K|记录：按主表对应模型设置|容量与兴趣分工；不是自行补的超参|明确规定；已核实 [P,L3]|
|A02 context初始化|未写分布/尺度|独立N(0,0.1²)；Wh/We沿用PyTorch Linear默认初始化|未找到当时选择0.1的额外实验依据；默认初始化是实施选择，不代表最佳|早期注意力分化和优化轨迹；需训练才能隔离最终效果|未规定；行为明确，历史最优依据缺失 [L3]|
|A03 λ初始化|可学习λ明确；初值未写|标量λ=1，可训练；类别相似矩阵固定|初值无专项历史依据；1是可解释起点但未证最优|初始类别偏置相对内容logit强度|部分规定；实现明确、初值依据不足 [L3]|
|A04 PolyAttention|式1–2明确|cᵀtanh(Whh)，沿有效历史softmax，加权历史；投影无bias|记录：逐公式核对；无bias对应式中无该项|核心兴趣提取；错误mask不是合理的任意实现|明确规定（bias边界部分）；已核实 [P,L3]|
|A05 候选类别条件|式5明确候选自己的类别|每个候选自己的λcos；同类候选可复用兴趣；不平均候选集合类别|公式：保持分数不依赖无关候选集合|候选特异兴趣及一致性；类别均值版本不是等价替换|明确规定；本地/历史置换测试支持 [P,L3,L5]|
|A06 Weighted Predictor|候选侧GELU及K维softmax明确|softmax_k(e_kᵀGELU(We c))，再加权e_kᵀc；无新增bias|记录：避免把非线性错误移到兴趣侧|最终兴趣匹配；一般不与GELU(We e)·c等价|明确规定（bias细节部分）；已核实 [P,L3]|
|A07 disagreement配对|式3：K²项明确，包括对角|所有有序对含对角，均值余弦；β0.8；不继承旧pair主定义|记录：回归论文显式公式|正则梯度/常数尺度；K32去对角不应被混称原式|明确规定；本地已核实 [P,L3]|
|A08 正则候选/批归约|候选感知E与式3组合后的跨候选归约未写|每个1+4组对5个候选的LD取平均，再对正例组平均；CE组均值|技术解释：候选感知E各有正则，归约不随批量/候选数任意放大；不是作者已验证策略|正例/负例类别分布会改变正则；高价值未决项|未规定；源码明确；当时未有对照 [L3,L4]|
|A09 余弦数值边界|标准余弦明确；零范数epsilon未写|F.normalize eps=1e−8；零兴趣LD=0；保留非零兴趣原式|代码/测试：防NaN，不人为惩罚无历史向量|空历史与极小范数；不是实际发现的数值爆炸根因|部分规定；已核实 [L3,L6]|
|A10 额外dropout/层|未给新增head dropout设定|BERT默认dropout0.1；head无额外dropout、归一化层或降维；保留768维|推断：尽量不添论文未给的模块；未做dropout选择实验|拟合与几何；社区256维版本不应视为相同架构|未规定；代码明确，最优性未证 [L2,L3]|

### 训练与选模

|Component|Original Paper Specification|Our Decision|Reason for Decision|Potential Impact|Evidence Status|
|---|---|---|---|---|---|
|R01 正负组单位|每次点击配4个同场非点击明确|每个点击各一组；其他点击不进入负例池|记录：防止多正例误采为负例|目标语义；与多正例同一softmax组不同|明确规定；五轮采样组已核验 [P,L1,L6]|
|R02 不足4负例|未写|少于4时有放回抽样；0负例则不能构组，既有0场；18,688训练曝光使用有放回|技术解释：保留难度不同的曝光而不用PAD冒充负例|重复负例权重、训练分布；不可静默改为过滤|未规定；计数及源码明确 [L1,L7]|
|R03 负采样频率/种子|随机抽样明确；频率/种子未写|复用5份每epoch不同的封存组；采样rng=20261023+epoch；与模型种子区分|记录：各模型共享采样以控制比较并可恢复|随机性与比较公平；预存组不等于整程只采一次|部分规定；封存组和fingerprint支持 [L1,L7]|
|R04 损失归约|NCE+βLD明确；批缩放细节未写|组内softmax CE，正例位0；CE与LD按实际组数归一化|记录/代码：尾批和微批保持同一有效batch目标|正则相对强度；paper数据集求和式不能不经解释直接变成批实现|部分规定；本地已核实 [P,L4]|
|R05 Adam细节|Adam、LR2e−5明确；betas/eps/WD未写|Adam .9/.999、eps1e−8、weight_decay=0、foreach=False|推断：常规Adam默认和确定性工程选择；不是作者参数证据|优化与正则；AdamW不等同Adam|部分规定；配置明确 [L2,L4]|
|R06 调度步边界|10%warmup、线性衰减明确；整数边界未写|7,405更新，warmup=int(740.5)=740；首步LR=base/740；最后一步仍有极小正值|代码：逐optimizer更新调度；历史逐步核对|偏差集中于边界，不能无证据解释整体差距|部分规定；逐步日志通过 [L4,L6]|
|R07 有效batch/尾批|batch128明确；尾批未写|32×4累积；尾批按实际n；每epoch1481更新而非丢尾批|记录：6GiB显存约束，保持128组目标|训练量与随机路径；不是batch32正式训练|部分规定；实测更新记录 [L4,L6]|
|R08 精度与内存优化|未写|BERT BF16/SDPA/非重入梯度检查点；head、参数、Adam与loss FP32；TF32关|记录：显存可行性与稳定性；本地短程等价已测|算术与随机数路径；不能推出与作者训练数值等同|未规定；历史实测，不是本轮新实验 [L3,L4,L6]|
|R09 梯度裁剪|未写|不裁剪；非有限loss/梯度在optimizer前中止；逐参数记录|推断：保持既定Adam流程；安全检查不是新正则|大梯度行为；历史未见NaN/OOM不证明裁剪无作用|未规定；实际engine源码已核实 [L4,L6]|
|R10 epochs与早停|训练5轮明确；选模/早停细节未写|恰好5轮，无早停；内部最高nDCG10严格保存best，epoch5胜出|记录：对齐轮数并只用内部集选模|选模偏差与epoch结果；best=final权重而非两套成绩|部分规定；状态/预测/审计一致 [L2,L6]|
|R11 模型seed与重复数|未写具体seed及分数方差|模型/排列seed20261024；Full-BERT仅1次完整正式运行；恢复保存Python/NumPy/CPU/CUDA RNG|记录：可追溯与恢复；日期seed无性能选择依据|训练随机性未知；旧冻结3种子不能补充本模型方差|未规定；运行身份核实 [L4,L6]|
|R12 工程快照/检查点|未写恢复/检查点频率|只在optimizer安全边界保存完整状态、指纹、随机态；正式optimized只将token数组常驻GPU|记录：独立本地运行和可恢复；16步本地等价测试支持|可复查性与成本；不能将工程测试当论文分数复现|未规定；历史恢复与等价证据 [L4,L6]|

### 评价

|Component|Original Paper Specification|Our Decision|Reason for Decision|Potential Impact|Evidence Status|
|---|---|---|---|---|---|
|E01 指标身份|AUC/MRR/nDCG5/10明确；完整脚本未附|采用MIND参考公式，逐曝光算四指标再宏平均|记录：统一完整曝光排名；避免将同名指标当同定义|核心可比性；是协议核对第一优先级|部分规定；本地源码对照官方实现 [P,M,L3,L5]|
|E02 AUC|名称明确；聚合细节依赖参考评价|逐曝光roc_auc_score（同分半权）后均值；不跨曝光micro AUC|记录：曝光是候选竞争单元|micro会跨场比较分数尺度，可能明显改变AUC|部分规定；已核实 [M,L3,L6]|
|E03 多点击MRR|名称明确；多点击约定未细述|所有点击项倒数排名平均，不是首个点击倒数排名|记录：已修复更早MiniLM旧错误；Full-BERT一直采用此规则|多正例曝光影响；社区RetrievalMRR不可直接替代|部分规定；官方源码与旧审计 [M,L3,L6]|
|E04 nDCG与多正例|指标/k明确；gain/IDCG细节依赖参考|二元2^y−1 gain、log2(rank+1)、按全部正例理想DCG归一化|记录：跟随MIND参考定义|不可用单正例IDCG或只计算首点击|部分规定；公式/历史独立重算支持 [M,L3,L6]|
|E05 同分顺序|未写|NumPy argsort逆序；排序前恢复原候选顺序；空历史确定性同分，不用旧冻结随机同分期望|记录：对齐参考排序实现；作者提交排名如何打平仍未知|MRR/nDCG的边界；AUC同分仍半权|未规定；本地明确，作者全链未核实 [M,L3,L5]|
|E06 无正/无负与不完整曝光|未写完整异常约定|AUC无定义即显式失败不默默丢场；既有内部无非法标签曝光；offsets保留真实候选数|代码：暴露分母问题；不伪造0或平均补值|分母与评价可用性；事实是本数据未触发而非所有数据都安全|未规定；历史数据/预测审计支持 [L3,L5,L6]|
|E07 评价编码/复用|未写批处理与cache精度|eval模式、BF16 BERT编码、FP32评分；按类别复用兴趣、切块后恢复逐场分数；评价前后保存RNG|记录：完整评价可在显存内执行且不扰动训练随机路径|工程等价与近同分数值；缓存仅用于eval，不冻结训练|未规定；源码及历史推理核验 [L5,L6]|

**应重点保留的三个数学区别。**
1. 一致的新闻ID双射、正确mask下左右padding、同一保留历史集合的纯排列，不应改变此处无位置PolyAttention的数学输出；“取最近还是最早50条”会改变输入集合，性质不同。有限精度归约顺序可能有小数值差异，不能混成模型改进。
2. 本地候选条件兴趣为E(c)。LD在五候选上平均，与只正例LD、或把候选类别先平均再抽一次E，目标不同。论文给了式3和5，但没有完整解决该组合后的跨候选归约。对非零兴趣，原式LD=||mean_k normalize(e_k)||²；去对角项的版本还改变常数/尺度，不能只看“cosine regularizer”名称。
3. MIND多点击MRR为每场所有点击倒数排名的平均；首个点击RR是另一个量。逐曝光AUC再均值也不等于拼接所有候选计算AUC。分数的逐曝光平移不影响前者，却可能改变后者。[M]

## 3. 社区复现与代码比较

等级按本任务定义：Level 1需分集、指标及训练协议充分一致；Level 2为同数据版本/模型家族但存在关键改变；Level 3为只可参考、身份或配置证据不足。代码存在但没有可核验成绩时，不强行给一个“结果等级”。**下面均为来源报告值，不是本次复跑。**

|项目/结果身份|AUC|MRR|nDCG@5|nDCG@10|分集、统计与可比性|
|---|---:|---:|---:|---:|---|
|原MINER Table 2，MIND-small weighted|0.6961|0.3397|0.3762|0.4390|原始参照；完整日级选模流程未恢复 [P]|
|本地Full-BERT，seed20261024|0.677487|0.317101|0.345460|0.404907|11/14内部验证；训练11/9–13；单种子；非同测试集复现误差 [L6]|
|C1 duynguyen-0203/miner|未报告可核MIND值|—|—|—|维护者明确未测试MIND；没有可分级的MIND成绩|
|C2 koengommers/news-recommendation|未找到可核完整MINER值|—|—|—|存在MINER配置；notebook的多兴趣混合模型不是完整MINER成绩；不据此补数|
|C3 NewsRecLib论文Table 1，MINER|0.512±0.004|0.242±0.005|0.220±0.006|0.282±0.005|5次均值±SD；MIND-small官方dev作为test；Level 2：模型和指标有改变|
|C4 SPAR v2 Table 1的MINER|0.7020|0.3810|0.3635|0.4263|3次运行的中位表现；官方dev再拆10%/90%；Level 2，仅部分可比|
|C4 SPAR v2 Table 6–7的MINER|0.7023±0.0043|0.3824±0.0031|0.3655±0.0040|0.4282±0.0036|同3次的均值±SD，不能与上一行当两次独立复现；Level 2|
|C5 ONCE v3 Table 2，MINER “Original”|0.6388|0.3219|0.3304|0.3945|基线身份与当年完整配置不足；Level 3|
|C5 ONCE v3 Table 3，MINER BERT 11冻/1调|0.6582|0.3277|0.3402|0.4019|仅末层适应的BERT变体，不是全BERT五轮原版；Level 3|

C4中AUC/MRR高于原论文、nDCG却仍较低，不能只选AUC称“成功接近”。SD已经由百分数单位除以100；不是置信区间或我们重算的种子方差。C5不把LLaMA替换后的高分列为MINER原版成绩。原论文/本地数字只用于标明身份，不把跨协议差计算成受控降幅。

### C1 个人实现：代码可读，但没有其维护者的MIND复现成绩

固定提交f8945219001c60346c389abc615d9498bd9ad1ce。README称个人实现；issue #1维护者进一步明确非官方、私有测试数据、未测试MIND；issue #10仍有人请求MIND-small指标且未见回复。这是来源身份的直接证据，不再只是根据用户名推测。[C1]

|核对项|公开代码事实|
|---|---|
|数据/分集|默认CafeF私有数据；不是即插即用MIND-small；公开MIND切分、预处理ID文件与结果链缺失|
|编码器/文本|默认vinai/phobert-base，NewsEncoder为RoBERTa家族；标题32、摘要64、history50；可降维256|
|类别/兴趣/门控|K32/R200；类别可训练，类别bias开关默认未启用；启用分支对候选类别bias求均值；GELU施于兴趣侧，与论文候选侧不同；mask填1e−30后softmax不等于屏蔽|
|采样/训练|1+4，不足负例用PAD补；5轮、micro8×16、LR2e−5、warmup10%、AdamW/WD0.01、裁剪1；类别/正则细节有偏离|
|评价/随机性|默认auc是拼接micro，group_auc才逐曝光宏；MRR/nDCG另有组内入口；配置seed36；没有公开MIND多seed成绩|
|精度/硬件/可复跑|README依赖可见，具体GPU和算术运行证据不足；可以改造为MIND实验，但没有可供验证的官方MIND目标日志/检查点|

### C2 硕士论文模块库：不能把“BERT表现差”当可靠复现结论

固定提交ec8fbbec1b629040043b5490479c5e899565db6c。README说明是阿姆斯特丹大学硕士项目；已检查README、MINER配置、训练/评价源码和结果notebook。项目其他模型明确引用yusanshi实现；不能仅凭fork=false证明MINER完全独立编写。

|核对项|公开代码事实|
|---|---|
|数据与切分|默认mind_200k（README称MIND-large抽样）；可显式覆盖mind_small；不能把默认实验当MIND-small|
|BERT/tokenizer|配置bert-base-uncased；但默认构造调用AutoModel.from_config而非from_pretrained；pooler_output；MINER覆盖为全层可训练|
|输入/架构|标题20、history50，取最后50并左PAD；K32/R200；候选侧GELU但含bias；未接候选类别项；正则去对角平均、权重0.8|
|训练/负例|batch64、5轮、MINER覆盖LR2e−5、线性warmup、AMP；少于4负例过滤，构造时固定采样|
|评价/结果|完整候选逐曝光评价；默认seed704，另有385/519/127/477四份备选配置；配置存在不等于已完成五次MINER。运行硬件须看具体实验。未找到绑定完整MINER配置的可核四指标/多seed方差；不把NRMS+multi-interest结果移名|
|可复跑判断|源码揭示默认初始化缺陷，足以解释为何不能拿该默认配置作忠实基准；不能据此反推所有论文/历史实验都用了随机BERT，因为可另行加载检查点|

### C3 NewsRecLib：有五次基准，但实现并非原式的逐项保真替代

固定提交f29aea8c35c3e7db849f3ebcb1ceaed178f1050e。源码PolyAttention与TargetAwareAttention注释均明确“Adapted from”C1，因此不是第二份完全独立核心实现。论文成绩和当前提交的精确运行对应关系未随checkpoint/config产物公开，本次只做静态核查，没有复跑五个种子。[C3]

|核对项|论文/当前配置及代码证据|
|---|---|
|数据|MIND-small；train按11/14分训练/验证，官方dev为test；当前预处理删除空历史，history取[:50]而非最近[-50:]|
|文本|RoBERTa-base；冻结encoder0–7，嵌入未被该冻结循环冻结；CLS再降维256并dropout0.2；PLM实际tokenizer上限96，不能误读非PLM的max_title_len30|
|类别/PolyAttention|GloVe840B300初始化后类别可训练；候选bias求均值、缺论文λ；历史mask填1e−30；类别归组处还把当前用户候选位置置0，静态上存在跨batch候选依赖风险，未在本轮运行验证|
|weighted/正则|GELU在兴趣侧；去对角K²均值，系数1；不是本地候选条件E(c)上的β0.8原式|
|训练|当前配置batch8、Adam1e−4、scheduler=null、最多10轮；FP16配置；val/loss最小选模和patience3，而非内部nDCG选模|
|负采样/损失|每曝光保留所有正例，采4×正例数的负例，送多热soft-target CE；与每点击1+4的分组目标不同；可按需研究但不能称等价|
|指标|拼接AUROC为二分类micro；RetrievalMRR是首个正例RR；nDCG按query。传indexes不会把普通AUROC自动变成宏AUC|
|运行证据|论文5次均值±SD；当前示例seed42只是一份配置，不能证明论文所有运行配置；运行GPU型号与五份日志/权重未恢复，不能承诺原数值一命令重现|

维护者在issue #4提出“分集可能不同”作为解释，但没有给出消融来定量归因；提问者也质疑是否足以解释巨大差别。我们保留这段讨论，不把维护者的推测升格为已证原因。issue #11还确认过空历史兼容问题，当前过滤逻辑与本地保留空历史的口径不同。[C3i]

### C4 SPAR：最接近原表的一条新增证据仍有协议和溯源边界

v2正文/附录明确重新训练基线，MIND-small官方validation再分10%开发、90%测试；按开发AUC选模。它报告三种子中位数，以及另表均值/SD，并引用C1为MINER脚本。这是独立运行证据，但不是独立核心实现；文中将该脚本称为author-released，与维护者明确非官方的声明不一致。[C4]

该文全局设置还涉及较长历史/文本和8×A100，但**缺少绑定MINER那一行的公开最终配置、修改补丁、checkpoint和完整指标调用链**；不能把SPAR自身的RoBERTa、context、LR分组等设置全部强行填成MINER配置。仅写TorchMetrics也不足以确认逐曝光AUC/多点击MRR。以上缺口使其不能升Level 1，也无法归因“为什么比我们高”。未找到可直接按相同提交复跑该行的完整公开产物链。

### C5 ONCE/Legommenders：新增真实实验来源，但需区分原型与变体

ONCE v3原论文确有MINER的Original和BERT替换行，不能只引用issue转述。作者仓库Jyonn/ONCE固定8183088381185de5d1859a03348c5d86cb727674，把推荐训练指向Legommenders；当前框架固定79f49aeaf282a498ba3dec004afead9b96522c9e。[C5]

|核对项|已恢复信息与不能补齐之处|
|---|---|
|数据与文本|公开2025版oncemind处理把官方dev按曝光清单5:5拆分；当前配置标题GloVe30+category、history50并筛空历史；不是本地11/14内部集|
|模型身份|当前miner.yaml为3层Transformer item encoder，bert-miner.yaml是另一配置；PolyAttention可见，weighted的GELU在兴趣侧，mask为1e−30；不能把“Original”自动理解成原论文全BERT|
|训练/评价|框架同时提供AUC和GAUC、MRR和MRR0；需给定完整命令确定指标。2023年发表行对应的完整超参、种子统计、硬件、checkpoint链本轮未恢复|
|独立性与可复跑|另一个研究团队的模块化实现；源码形似不等于确认独立重写。当前2025预处理/框架快照不能倒推2023实验设置。公布训练入口与数据不等于本次已验证复跑成功|

没有下载其数据集或执行训练，未访问该仓库中无关的凭据/服务文件。因为原始训练和指标链未闭合，该数值只列Level 3。

### 搜索排除与遗漏边界

另查NewsTorch当前目录与模型清单，没有找到MINER模块，因此排除，不能因为支持MIND就计入MINER实现。检索到Co-NAML-LSTUR等文章直接转载Li et al.的MINER行，不能算新复现；没有将它们列入成绩表。MIND官方榜单MINER集成和原文MIND-large也不充当第三方MIND-small复现。

本轮包括精确论文题名、MINER+MIND、复现/实现关键词、GitHub仓库搜索、论文代码脚注及issue追溯；来源不是只限两个旧仓库。GitHub两次仓库元信息搜索均仅返回C1，不代表全GitHub只有一个实现。已扩展到框架内部模块与论文运行。搜索与下载快照见sources及source_manifest.json；公开搜索不穷尽私有实验、未索引课程项目或所有历史commit。没有找到Level 1不能写成“世上没有成功复现”。

## 4. 共性、差异及可检验解释

|反复出现的选择|独立性/效度判断|可检验的问题|
|---|---|---|
|C1→NewsRecLib复用PolyAttention/TargetAware；SPAR再用C1脚本|明确存在代码谱系，不能按仓库/论文数投票|同一候选只改变批内其他用户/候选，分数是否变化？用于验证集合/批依赖，不评价新模型|
|多个模块使用Xavier context codes，而本地N(0,0.1²)|重复出现不等于独立最优证据；没有两份同协议高分证据|不同初始化是否改变初始注意力分散和早期梯度？短程可观察，最终质量因果仍需训练|
|多处GELU在兴趣侧、mask填极小正数|属于重复出现的公式偏离，不能因常见就采纳|GELU(W e)·c通常不等于e·GELU(W c)；mask≈0进入softmax仍占概率；先做不变量/公式测试|
|community使用不同分集/删空历史/首50，训练批与选模各异|比较协议共性不够；方向和分数变化大小未被隔离|把现有分数按同一曝光集合和指标重算，再谈差距|
|高分SPAR与低分NewsRecLib都可追溯C1|结果不支持“共享这份代码自然更接近论文”|需要各自最终配置、split ID、原始预测；不能从共同仓库推出根因|

没有可靠的“高分共同策略”可推荐直接移植。SPAR是新的实际分数证据，NewsRecLib是新的实施差异证据；它们改变的是证据图谱，不是证明本地哪个决策错了。

## 5. 对当前Full-BERT基线的重新判断

|解释|目前证据等级|能否不重训核查|
|---|---|---|
|本地指标沿用原始完整五轮、best/final未替换|已确认；历史审计仍成立|已有NPZ/status/哈希证据，不必重复加载模型|
|分集、选模与部分社区指标不同|已确认，但未量化对本地/论文差距的贡献|现有预测重算指标；锁定checkpoint后做一次审计性外部评价|
|token预算/CLS提取/类别词矩阵/候选正则解释|真实独立决策；可能影响质量，尚未找到与作者完全同一设定的证据|token/矩阵和公式先静态核对；修改输入的推理敏感性不能证明训练收益|
|context/λ初始化、单种子、BF16训练算术|可能影响优化，贡献未知|已有权重无法重建未发生的训练轨迹；需要另行授权受控训练才能归因|
|新闻ID编号、右PAD本身、同一保留历史的排列|正确映射/mask下无实质建模影响；优先级低|可用不变量检查，不能当提升方向|
|空历史同分、微小调度端点|边界已明确；没有证据单独解释整体差距|能从既有分数拆分；不据此自动改模型|
|我们用了随机BERT、继承首点击MRR、只训练8步、清理掉已记录best|已被本地源码/历史审计排除|社区缺陷不能转嫁为本地缺陷|

**总体判断不升级也不撤销：核心架构和训练管线有验证，内部基线可靠；论文数值等价尚未建立。** 新证据反而说明不能盲目替换社区实现。后续同checkpoint、同内部集的冗余与推理效率结论仍保留原条件；不能扩张为MINER必然冗余或原论文水平已复现。

## 6. 最小下一步（仅建议，本轮未执行）

1. **先做指标契约对照。** 复用现有内部逐候选分数与标签，在相同曝光上并列宏/微AUC、多点击/首点击MRR、同分规则与空历史分母；主指标定义保持不变。解决“同名不同量”能贡献多少表观差异，不加载BERT、不调参。应保留逐场输出和一个多正例手算用例。即使社区指标数值更高，也不代表模型变好。
2. **再做协议身份核对，必要时一次性外部分集评价。** 固定best与评价脚本，先列本地、C4、C3的训练/选模/测试曝光ID契约；若需要跨日参照，只做事先声明、不能选模的官方dev审计。它不等于整个项目从未见过的盲测，也不消除训练量或作者未知设置。不要为模仿C4重新拆dev后反复选择好看的分数。
3. **只对仍有机制疑问的实现做小成本检查。** 优先token20是否含特殊符号、候选条件正则张量归约、mask和无关候选不变量；可以静态/手算完成主要部分。以后若获准做20与22token推理敏感性，它只回答现有checkpoint是否敏感，不能证明用22token训练更好。社区代码可作反例/对照入口，不能作真实性裁判。

**现在不建议重训。** 若后续必须检验初始化或候选正则归约：它解决“同一数据/其余训练条件下单一决策是否改变学习轨迹”的问题；现有checkpoint没有该反事实，社区分数也不能代替。只有配对种子、共享采样、等预算下的稳定差异才会改变归因。可先冻结现有新闻表示做很短的head诊断以筛除明显无效实现，但冻结结果不能替代完整微调结论；是否延伸到全BERT需要单独论证价值和授权。没有预订新八小时运行。

## 7. 主DOCX只提交增补建议

另附[主文档定点增补建议](主文档定点增补建议.md)，给出1.5小节英文稿、4行小表、完整审计引用，以及可选一段社区结论。**本轮未写入、未重排、未另存主DOCX**，保留1.4指定原文、全部研究阶段及既有实验文件。待审阅后再决定是否增补。

## 来源、版本与执行边界

### 本地一手证据
- **L1** [formal_prepare.py]([historical user]/Documents/Codex/2026-10-23/referenced-chatgpt-conversation-this-is-an-2/outputs/formal_prepare.py)：数据映射、时间切分、类别GloVe；[formal_train.py]([historical user]/Documents/Codex/2026-10-23/referenced-chatgpt-conversation-this-is-an-2/outputs/formal_train.py)：build_groups，仅用于核查封存采样来源，未执行。
- **L2** [Full-BERT配置](F:/MINER_FullBERT_20261024/configuration.json)、[prepare源码](F:/MINER_FullBERT_20261024/code/run.py)：tokenization/真实full模型配置；早期预算字段不覆盖后来正式运行。
- **L3** [正式本地模型](F:/MINER_Local_20261024/code/miner.py)：MINERHead、FullMINER、official_metrics。
- **L4** [正式优化engine](F:/MINER_Local_20261024/code/engine.py)、[恢复/调度](F:/MINER_Local_20261024/code/recovery.py)、worker.py：实际训练路径而非只看旧可行性脚本。
- **L5** [正式评价入口](F:/MINER_Local_20261024/code/validation.py)：完整内部候选、类别复用、候选顺序/offset与RNG保护。
- **L6** [原训练验收](F:/MINER_Audit_20261025/MINER_FullBERT_验收与错误诊断报告.md)及同目录data_audit.json、prediction_audit.json、training_audit.json、checkpoint_audit.json；[历史重建报告](F:/MINER_Historical_Audit_20261109/MINER_历史复现审计报告.md)。
- **L7** [封存采样统计](F:/AdaptiveK_Formal/groups_epoch0.json)及epochs1–4；[旧实现审计](F:/MINER_Reproduction_Audit_20261024/MINER_实现与复现审计报告.md)。18,688是曝光数，不是重复负例个数。
### 公开一手来源
- **P** [MINER原论文](https://aclanthology.org/2022.findings-acl.29.pdf)，§3.2–3.5、§4.1、Table2–3。本报告不把文中未附完整实现解释为所有细节均未规定。
- **M** [MIND参考评价源码](https://github.com/msnews/MIND/blob/master/evaluate.py)；[TorchMetrics RetrievalMRR](https://lightning.ai/docs/torchmetrics/stable/retrieval/mrr)用于确认概念区别；另核对了[官方v1.0.1函数源码](https://github.com/Lightning-AI/torchmetrics/blob/v1.0.1/src/torchmetrics/functional/retrieval/reciprocal_rank.py)，明确返回position[0]对应的首个正例RR；不据此声称已恢复论文完整运行环境。
- **C1** [仓库固定提交](https://github.com/duynguyen-0203/miner/tree/f8945219001c60346c389abc615d9498bd9ad1ce)；[非官方/未测MIND的维护者声明](https://github.com/duynguyen-0203/miner/issues/1#issuecomment-1266336094)。相关源路径：config/train.txt、src/model/model.py、src/model/news_encoder.py、src/evaluation.py、src/reader.py、src/loss.py。
- **C2** [硕士项目固定提交](https://github.com/koengommers/news-recommendation/tree/ec8fbbec1b629040043b5490479c5e899565db6c)：conf/model/miner.yaml、src/models/news_encoders/plm.py、src/models/user_encoders/multi_interest.py、src/models/click_predictors/multi_interest.py、src/datasets/recommender_training.py及notebook。
- **C3** [NewsRecLib原论文](https://aclanthology.org/2023.emnlp-demo.26.pdf)，§2.5、4.1、Table1；[固定提交](https://github.com/andreeaiana/newsreclib/tree/f29aea8c35c3e7db849f3ebcb1ceaed178f1050e)：miner_module.py、attention.py、text.py、mind_dataframe.py、rec_dataset.py及miner_mindsmall配置。
- **C3i** [成绩差异讨论](https://github.com/andreeaiana/newsreclib/issues/4)、[空历史讨论](https://github.com/andreeaiana/newsreclib/issues/11)。讨论是解释线索，不是新的受控实验。
- **C4** [SPAR v2原论文](https://arxiv.org/html/2402.10555v2)：Table1、6–7、AppendixA/B/D。未把其“author-released”措辞当成C1官方身份的证据。
- **C5** [ONCE v3原论文](https://arxiv.org/html/2305.06566v3)、[ONCE固定提交](https://github.com/Jyonn/ONCE/tree/8183088381185de5d1859a03348c5d86cb727674)、[Legommenders固定提交](https://github.com/Jyonn/Legommenders/tree/79f49aeaf282a498ba3dec004afead9b96522c9e)。v3数值不冒充其他版本；当前代码不冒充当年完整实验快照。

公开源码快照、仓库树、issue原始回复、版本与SHA256记录在本目录sources、source_manifest.json及evidence_inventory.csv。部分下载仅做候选筛选，不表示每个文件都逐行审计；以上明确列出的调用链已检查。最初notebook URL空格错误已补取；可选不存在的plm.yaml为404，实际bert.yaml已补齐；不会把这些下载问题掩盖成已验证复跑。

本轮仅调查源码、记录和文献，未训练、未推理、未重新评分、未安装依赖；没有修改任何原始实验或主文档。新增文件位于F盘独立目录，执行结束等待审阅。

