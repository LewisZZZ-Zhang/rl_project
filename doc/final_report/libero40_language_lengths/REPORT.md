# LIBERO 40条任务指令的实际token长度

统计日期：2026-11-26。仅包含LIBERO-Spatial、Object、Goal、LIBERO-10各10个任务；不包含LIBERO-90。共40条不同的官方Task.language指令。

使用当前视觉模型配套的google/siglip-base-patch16-224 tokenizer，固定revision 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed。正式Conda环境中的transformers 4.51.3 / SiglipTokenizer，sentencepiece 0.2.1，protobuf 4.25.8。不加载神经网络、不使用GPU、不做训练。该版本AutoTokenizer未提供可用的SigLIP fast路径，最终实际使用官方SentencePiece实现，并将类名、版本和资产哈希记录到summary.json。

## 结论

最长21个token＝20个正文token＋1个EOS。最短5，平均13.05，中位数12.5。统计未padding、未truncation、没有额外prompt前缀；保留官方英文指令及分词器默认预处理。该数值只对应指定tokenizer和40条任务，不外推到其他分词器、改写指令或LIBERO-90。

| 任务集 | 指令数 | 最短（含EOS） | 最长（含EOS） | 平均 |
|---|---:|---:|---:|---:|
| libero_spatial | 10 | 15 | 21 | 17.3 |
| libero_object | 10 | 11 | 15 | 12 |
| libero_goal | 10 | 5 | 10 | 8.2 |
| libero_10 | 10 | 10 | 20 | 14.7 |

## 最长指令

> pick up the black bowl between the plate and the ramekin and place it on the plate

来自LIBERO-Spatial。原句词数与token数不同，例如ramekin被分成多个subword；精确token pieces和IDs见summary.json。40条指令均没有unknown token。

## 对融合长度的含义（尚不冻结结构）

若保留整段语言token，M31每个相机196视觉token，两相机392，加最多21个语言token和1个状态token，共最多414个有效token，投影后的张量为414×256。原M31是393×256。仅按Self-Attention两两关系数量估算，414²/393²约1.11；不是端到端耗时实测，也不包含新增文本编码器开销。

必须区分文本编码器输入与下游融合序列：SigLIP官方预处理使用padding=max_length，其模型长度为64，因此文本编码器可能仍处理64个位置。本次21是未补齐的实际长度。可以候选保持官方64位置编码后，取实际文本及EOS对应的hidden states进入下游融合，再对变长序列加mask；是否这样截取、还是保留64位置/采用句向量，待用户决定，不据长度统计自行定版。SigLIP中EOS与PAD的ID同为1，不能用token_id!=pad_token_id来区分有效EOS；应保存原始长度和正确的attention mask。

所有40条在32或64容量下都不需要截断。若fusion固定补齐到32个文本位置，则序列为425×256；若直接保留64个文本位置，则457×256。padding不增加真实指令长度，但会影响实现中的计算形状。

## 可复现记录

- [逐条指令及长度CSV](instructions.csv)
- [完整token IDs、pieces、版本和哈希](summary.json)
- 统计脚本：scripts/audit_libero_language_lengths.py。
- LIBERO版本：8f1084e3132a39270c3a13ebe37270a43ece2a01；使用官方任务映射及grab_language_from_filename函数，不导入模拟器。
- tokenizer资产独立保存，不修改既有视觉模型资产清单。为正式rl-ppo-shhpc Conda环境新增sentencepiece==0.2.1和protobuf==4.25.8；未创建临时Python环境。
- [固定版本tokenizer文件来源](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed)。
