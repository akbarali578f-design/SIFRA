SIFRA 拒稿修改实验包：首轮诊断版
日期标签：20261124。不自动提交任务，不修改服务器原工程。

一、这轮做什么
1. 独立输入归因：3个账号，各训练种子7、42、123，共9个模型。
2. 真实响应处理后重训练：两位小数舍入、top-3、温度2，各3个种子，共9个模型。
   先编码服务响应，再处理响应，再用处理后的软标签从头训练；不是事后只改模型输出。
3. 独立负例：未编码提取模型、候选池外账号提取模型、正常硬标签分类模型。
   每类3个校准模型、3个最终测试模型，共18个模型，初始化种子全部不同。
合计36个训练端点，Slurm数组最多4个同时运行。

二、固定配置与解释边界
- 一个固定CIFAR-10 VGG16-BN原模型，使用现有50000条转移集的原始输入。
- 不信任存档里的标签：prepare用冻结原模型重新计算原始概率。
- 独立SIFRA，无HoneyTunnel上游；固定强度0.20，40比特，每类4位。
- 保留原编码器和原接受规则：alpha=0.001，至少30个槽位，gap=0.03，1000个候选。
- 替代模型从随机初始化开始，不进行部分参数加载，不下载ImageNet预训练参数。
  这是新的受控诊断协议，不是旧ImageNet初始化结果的精确复现。
- 50000条输入，30轮，batch=32，SGD lr=0.1、momentum=0.5，StepLR每10轮乘0.5。
- 同种子下，账号和响应处理对照共用相同初始权重及批次顺序。
- 保存最终轮模型后才做归因；不根据归因结果选检查点，也不自动调阈值。
- 拒绝、错误归因、低分类精度都是合法实验结果，不会被过滤或当作程序错误。
- 本轮校准是对原统计规则的检验，不是已证明槽位独立，也不建立严格FAR保证。
  只有9个校准负例和9个最终负例，不能据此证明FAR低于0.1%。
  如果需要正式低误接受率结论，还须单独设计有效统计论证或扩大独立模型测试。
- 两组最终输入共享同一批模型，不可把它们当成双倍独立模型。

三、独立验证输入如何准备
从TinyImageNet200中冻结1000条校准输入、2000条未用训练集输入、2000条验证集输入。
排除本轮50000条提取输入、CIFAR-10全部训练/测试图像，以及三个验证池之间的重复。
精确RGB哈希、模型输入张量哈希、64位dHash汉明距离<=4均按固定规则筛查。
若找到旧group_J/holdout/manifest.json，也排除其中记录的精确像素/张量哈希。
保存样本索引、筛查哈希、类别覆盖、源码/原模型/配置/密钥文件指纹。
这不等于排除所有语义相似性、所有裁剪变换或所有历史实验输入。
固定参考来自原模型，不能用疑似替代模型的最高类别决定载体。

四、明天先确认的东西
服务器工程绝对路径、Conda环境、原模型文件夹、一个恰好含50000条原始输入的转移集。
原模型目录必须有params.json和checkpoint.pth.tar。
转移集必须包含uint8原始图像或可读取的图像路径，不接受无法审计的归一化浮点图像。
服务器需有defenses数据集/模型包和CIFAR-10、TinyImageNet200本地数据。
若服务器的sifra_fingerprint_v2.py与本包来源不同，预检会停止，先核对差异而非覆盖原代码。
本包使用现有PyTorch、NumPy、Pillow，无需另装训练框架。
已加入Python 3.9的位计数兼容实现；实际Python 3.9/CUDA组合仍需服务器冒烟验证。

五、命令顺序（路径明天确认后再填写，当前不要照抄占位符）
进入解压后的实验包目录并激活服务器原环境。
先创建仅自己可读的密钥文件；密钥不写进脚本、压缩包、配置或日志。

python run_sifra_revision.py init --root /ABS/SIFRA --victim /ABS/VICTIM_DIR --transferset /ABS/transferset.pickle --secret-file /ABS/private_key.txt --output /ABS/NEW_RESULTS --config revision_config.json
export SIFRA_REV_CONFIG="$(pwd)/revision_config.json"
export SIFRA_PYTHON="$(command -v python)"
python run_sifra_revision.py preflight --config "$SIFRA_REV_CONFIG"

预检无误后，单独申请GPU做冻结准备：
sbatch submit_stage.sbt prepare

看到[PREPARED]后，单独申请GPU做冒烟测试：
sbatch submit_stage.sbt smoke

看到[SMOKE_OK]后，先只提交一个正式端点，观察服务器兼容性和实际耗时：
sbatch --array=0 submit_train.sbt

一个端点完成且日志无错误后，再决定是否提交剩余35个：
sbatch --array=1-35%4 submit_train.sbt

所有端点完成后汇总（无GPU推理）：
python run_sifra_revision.py summary --config "$SIFRA_REV_CONFIG"

查看任务：squeue -u "$USER"
资源类型默认为gpu:4090:1；如集群要求partition或account，明天确认后填写。
不要在上一阶段未完成时提前提交下一阶段，不要在登录节点运行prepare/smoke/run。
如果账号还有其他运行/排队任务，需进一步降低并行数，确保总数不超过账号限制。

六、结果与失败处理
NEW_RESULTS/frozen/manifest.json：固定配置、样本与哈希、36个端点清单。
NEW_RESULTS/smoke.json：只做训练集上的两个更新步骤，不评估最终测试归因。
NEW_RESULTS/runs/每个端点/：初始权重、最终权重、独立输入响应、报告和完成标记。
NEW_RESULTS/summary.json：按负例/正例、校准/测试、输入来源分开汇总，保留逐账号逐种子结果。
报告还包含每类载体的方向/间隔达标情况和原编码器的可行区间诊断。
注意：未变化的载体对也可能已经满足编码要求，不能把未变化率直接叫跳过率。
时间/显存仅统计训练循环，不是电能，也不是完整流程开销。
完整且指纹一致的端点可安全识别后跳过；不自动续训、不覆盖失败的半成品目录。
prepare中途失败会保留不完整目录；不要手动删改固定数据后冒充同一协议继续。
保留失败日志，先检查原因，再使用新的输出目录重新冻结。

七、本地验证范围
已安排CPU单元测试与小模型完整训练链测试。服务器数据、模型依赖和CUDA训练仍需明天预检。
python -m unittest discover -s . -p test_protocol.py -v
