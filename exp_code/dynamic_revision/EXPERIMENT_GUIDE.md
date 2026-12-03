# 第三方向：外部状态更新与生成中的纠正

2026-12-03。目标：上下文改变后，模型能否修订正在形成或已收敛的答案，并保留仍然
有效的内容？旧SC提供帮助，还是形成惯性？本方向不依赖第二方向先出结果。

已有prefix完整重算、active/reopen分支、语义字段评分、规则触发及SC组合钩子的开发脚本。
**尚未运行DiffusionGemma checkpoint验证或产生第三方向结果。**
CPU协议测试不等于模型验证；suffix与位置移动适配仍待实现/验证。

## 自建动态情境

configs/dynamic_revision.json含库存报价、行程调整、计费调整三题，各有3个snapshot。
模型只看到当前snapshot，不看到oracle答案或未来更新；不联网，不使用真实客户数据。
输出暂用短JSON，便于确定哪些字段该改。这是机制开发任务，不是复杂推理benchmark。
包含最终数值恢复、但中间计算必须改变的情况。后续可增加订单方案、路线选择、代码契约。

## 两种更新时机

- **Active：** 完成step t后暂停，完整prefill新prefix，绑定新KV、位置和attention mask；
  保留canvas、RNG、步数、原48步schedule和done。首次受影响为t+1。
  初始固定t=2/4；若此前自然停止，记录未触发，不偷偷重开。
- **Reopen：** 要求旧canvas自然停止，再明确开始新的step0 episode。
  保留旧canvas，使用新context的初始化RNG，比较旧SC复用与清零。
  这是本项目选择的重启策略；高初始温度可能破坏旧答案，不预设一定能高效修订。
  达到cap却未自然停止不能冒充已收敛。

context.fork_context创建独立engine绑定新prefix KV，不覆盖来源engine。
旧CanvasDebugger普通snapshot不包含KV，不能跨context直接restore就声称恢复完整上下文。
active reset只清零focus的SC，其余batch成员状态保留。

## 首轮对照

1. 新context下fresh生成：模型本来能否解新任务。
2. 旧context下继续/重开：测量自然恢复及重启本身的影响。
3. 新context＋旧canvas＋旧SC。
4. 新context＋旧canvas＋SC清零。

每个context先通过实际native canvas一致性与完整断点重放检查，失败即禁止后续分支。
来源旧答案必须自然停止且字段正确；未通过的来源保留记录，不暗中换题。
reuse/reset共享同一旧状态、新KV和RNG。active与reopen的schedule不同，步数统计分开。
prefix变长会改变canvas位置；记录偏移，必要时补等长无关更新对照。

当前runner比较相邻snapshot的配对单次更新：每次从前一snapshot的fresh答案出发。
这不是把reuse/reset分支递归携带过多次更新的chain；后者另设协议。

## 与前两个方向组合：规则先于观察

rules.wait_for_trigger按实际生成且accepted的token触发，含固定最早/最晚step。
若事件与native stop同轮出现，标记event_at_stop，不擅自清除done。
调用者每条分支只执行一次规则；未触发也必须保留。

rules.apply_sc_recipe提供区域清零、候选交换、分布混合；失败恢复state和edit log。
每个recipe只含一种操作，不改canvas、步数和RNG。位置移动需接队友经验证的adapter，
当前钩子不冒充已支持。一次脉冲与持续干预分开，持续干预须预先固定区域和轮数。

组合对照建议：无纠正/有纠正 × 无额外SC修改/有额外SC修改，再单独比较SC reuse/reset。
先一次改变一个因素，不同时随意改变prefix、suffix、位置、强度和停止策略。

### MBPP277命名契约

configs/dynamic_correction_recipe.json登记此前三处v反馈注入、五处k/v实际accepted触发、
prefix新增命名契约和最晚step。这是组合recipe及钩子示例，尚未接成自动执行任务。
原batch4/focus2/seed100008的触发位置从旧轨迹核对；换prompt/设备/轨迹必须重定位。

原要求没有命名限制，key/value→k/v是等价代码，不是语义错误。
之后新增必须使用key/value是在更新输出契约。若要测纠正已有违规，应最初就规定契约，
重新建立baseline和触发位置，不能复用旧轨迹声称原先违规。
SC造成n>=n或错误比较符号是实际逻辑错误；若已停止，只能明确做reopen。
自然会恢复的错误必须比较无纠正分支，不能把自然恢复归功于提示。

## 固定suffix信息区：设计阶段

来源：[Discrete Diffusion Language Models for Interactive Radiology Report Drafting](https://arxiv.org/abs/2607.01436)，
利用固定片段和双向去噪做any-order infill。该研究使用医学适配模型；
不能直接推断当前原始checkpoint已具备相同表现。

拟在256位置末尾预留固定容量信息区，前部生成答案；更新时替换信息区。
必须每次forward前固定该区，并记录模型原始提议、强制输入/输出和forced mask。
强制写入不能算模型accepted或renoise；停止器是否排除信息区必须固定。
若信息区在EOS之后，要核实实际可见，评分也不能把外部注入内容算模型答案。
只写一次、随后可被采样覆盖，不算固定信息区。

该backend尚未实现。先验证prefix路径，再做等价prefix/suffix消息对照，
避免同时引入两个未验证采样机制。

## 运行与交付

无JAX/权重的检查：

```bash
python -m exp_code.dynamic_revision.run --validate-only
python -m unittest discover -s tests -p test_dynamic_revision_protocol.py -v
```

已取得GPU、已配置allm环境时，默认只做一个inventory案例：

```bash
python -m exp_code.dynamic_revision.run --checkpoint /path/to/diffusiongemma-26B-A4B-it --case inventory --output outputs/revision-inventory-01
```

脚本不申请GPU或重提作业，权重只加载一次。普通case错误记录failure.json并返回常驻命令行，
使用status、run inventory、run itinerary逐个研究。quit/EOF退出，Slurm时限仍会释放GPU。
--batch才会在计划结束后主动退出。重试创建新attempt，不覆盖旧结果。

输出包括配置/源码SHA、prompt、KV摘要、checkpoint声明、每context gate、逐步token、
接受/renoise/entropy、最终状态及semantic_steps.csv。SC复用是更新边界的一次初始化选择，
后续仍由模型生成新SC，不是持续强制旧SC。

checkpoint当前仅检查manifest自洽，未重算全部payload hash，不宣称完整权重审计。
有插桩的计时含编译影响，不能用于宣称吞吐加速。导出不含完整词表logits历史。
字段正确率不等于完整推理正确性；自由文本必要修改率需要语义/序列对齐，
不能直接用旧metrics.py的等长token指标比较不同措辞。样本数与配置数分开。

旧runner.py沿用独立sample_step固定循环，仅保留历史参考；新路径为run.py/context.py，
使用CanvasDebugger的native while-loop。第三方向模型gate及实际结果仍待运行。
