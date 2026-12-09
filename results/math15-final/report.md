# MATH 最终评测（800 题）：base vs GRPO+长度奖励

模型：Qwen2.5-Math-1.5B（全参微调），GRPO 150 步，长度奖励 0.2/3000。

| 指标 | base | GRPO | 变化 |
|---|---|---|---|
| accuracy | 0.405 | 0.475 | +7.0pt |
| avg_chars | 1064.5 | 1063.4 | -0.1% |

- 配对（n=800）：both=281，base 独有=43，GRPO 独有=99，净 +56
- McNemar 精确检验：p=0.0000 → 准确率提升 **显著**
- 长度：中位变化 +0 字符，仅 283/800 题变长
- 是否达到 R1 的 1.5× 长度目标：否（1.00×）

## 结论
- 准确率提升显著；长度未同步增长。

> 详细逐题结果见 results/math15base-base800/samples.jsonl 与 results/math15-len-grpo800/samples.jsonl
