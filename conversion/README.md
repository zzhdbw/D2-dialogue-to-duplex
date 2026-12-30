# 从 LLaMA-Omni2-1.5B-Bilingual 半双工权重开始训练 D2

这是基于 [D2 论文](https://arxiv.org/html/2610.17124v1) §4、附录 C 和 D 以及[上游提交](https://github.com/penguinfish1688/D2-dialogue-to-duplex/tree/13ac442f013665a2b9cfd882c5966ccdeda3594a) 的独立实现。目标为 200 ms 交互间隔。初始输入是 ICTNLP 的原生双语模型，无需任何已训练的 D2 权重。此处“从零”指从原生模型开始转换，保留原预训练能力。上游 7B 加载入口保持独立。

## 训练路径

1. [base.py](base.py) 按原始 safetensors 索引加载 Whisper、拼接 5 帧的投影层、共享输入输出权重的 1536 维 Qwen2 和 896 维语音生成器。控制 ID 为 151936、151937、151938，依次为 RESPONSE、INTERRUPT、PAD。
2. [inventory.py](inventory.py) 按 split 和行顺序取 1–20 秒 LibriSpeech，按训练标注和视频名匹配 AVQA。各 35,245 条。第一阶段仅使用干净音频。
3. [train.py](train.py) 冻结原生双向教师，用块因果学生蒸馏投影后的特征。有效帧按全局帧数归一化，损失为 L1 加负 log-sigmoid 余弦项。卷积和注意力全参训练，MLP 与投影层使用 rank 32 LoRA。四批 LibriSpeech 接一批 AVQA，共 30,000 次更新。
4. [prepare.py](prepare.py) 用 Kokoro 为两方合成语音。助手固定 af_heart。训练清单记录每轮原文、音频路径、助手词元和从同一次合成提取的 CosyVoice2 单元。AVQA 将原音频接在口述问题和四个选项之前，答案包含字母和选项全文。
5. [timeline.py](timeline.py) 依据连续两个 10 ms 窗超过 −60 dBFS 的边界生成控制目标。每帧 100 ms，控制偏移 4 帧，回听延迟 2+4 帧。按 50%、30%、20% 生成打断、直连、静音。打断由上游 Episode 在 Read-3/Write-10 计划中终止语音。保持对话内部顺序，拼接完整对话至至少 720 秒。只对一半非 AVQA 的用户轨道增强。
6. 第二阶段复用上游 DynamicD2Model、训练参数组与联合损失。保留蒸馏的 MLP 和投影适配器，添加音频注意力 rank 32、Thinker 注意力和原生 TTS 注意力与 MLP rank 128。冻结 TTS 桥接层。全局批量 4，每个 90 秒分段更新一次，保留分离梯度的 90 秒历史。每个样本有独立状态。数据组按 2 组 InstructS2S、1 组 SODA、16 组 AVQA 循环。共 10,000 次更新，预热 200 步，余弦衰减终点按论文 LLaMA 配方设为 10,000。
7. 导出完整流式编码器和联合适配器。使用 conversion.base.load_duplex(base, output) 恢复模型，保留原始基模文件。[check.py](check.py) 验证三组 LoRA 有更新，再对 AVQA 运行教师强制前向。该检查无法衡量自由对话表现。

## 运行

在 Linux、Python 3.12、CUDA 上从仓库根目录运行。用 uv 创建环境，安装匹配显卡的 PyTorch、仓库的 llama 依赖、pyarrow、onnxruntime、kokoro==0.9.4 和 attrs。系统需有 espeak、flock。也可在已有 torch 环境使用 transformers 4.48.3 和 openai-whisper。本目录从源码运行，需把仓库根目录加入 PYTHONPATH。先准备本地文件，脚本不会自动拉取模型。

```bash
export PYTHONPATH="$PWD"
test -e d2_llama || ln -s llama-omni2-D2 d2_llama
export BASE=/data/LLaMA-Omni2-1.5B-Bilingual
export LIBRI=/data/librispeech_asr/all
export AVQA=/data/AVQA
export INSTRUCT=/data/InstructS2S-200K/instruct_en_200k_data_cosy2.json
export SODA=/data/soda/train.parquet
export ONNX=/data/speech_tokenizer_v2.onnx
export KOKORO=/data/Kokoro-82M
export WORK=/data/d2-200ms
python -P -m conversion.test_conversion
CUDA_VISIBLE_DEVICES=0 GPUS=1 SMOKE=1 bash conversion/run.sh
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 bash conversion/run.sh
```

- BASE 包含完整双分片权重、索引、config.json、Qwen 词表和 tokenizer 配置。KOKORO 包含 config.json、kokoro-v1_0.pth、voices 目录的 28 个英美语音包。LIBRI 下有 train.clean.100 和 train.clean.360 子目录的 parquet。AVQA 下为 train_qa.json 与 audio/视频名.wav，使用 16 kHz 单声道。
- 支持 1、2、4 卡。可单独调用 run.sh distill、prepare-dialogue、joint。一个工作目录只运行一个入口。重新执行时复用已完成清单与权重，两阶段按约 500 次更新在完整数据组边界保存可恢复状态。修改基模、数据、代码或配方后使用新目录。清单中相对路径以启动目录为准。
- SMOKE=1 写入 mini 和 run/smoke。正式数据与产物在 data 和 run/full。正式清单要求 149,998 条 InstructS2S、41,776 条 SODA、35,245 条 AVQA。数据不足会报错。正式训练不接收轻量合成测试样本。保留至少 64 GiB 供后续训练，空间不足时合成暂停并保留部分清单。
- 输出为 encoder.safetensors、d2.safetensors、distill.json、joint.json。不能直接交给上游固定 7B 的 release 加载器。尚未集成 1.5B 的实时渲染与 WebUI。

## 复现边界

论文未发布逐条训练清单、904 个声音配方或精确增强参数。这里跳过 InstructS2S 前 100 行作为留出，取源文件中顺序合格的完整对话，SODA 使用偶数轮交替角色。用户声音由英美音色按固定种子混合，英文转音素用 eSpeak，声学生成用 Kokoro。对助手音频先按 25 Hz 边界截取，再提取离散单元。随机抽样、噪声滤波和片段尾部处理是工程选择。少于四卡时同一更新内逐样本反向，跨卡按全局有效权重归一化，不跨分段累积梯度。没有复用旧实验的 7B 流式权重、离线隐藏向量或控制 logits 修正。

已做单卡小样本测试，包含 5 次蒸馏更新、三类数据的联合训练、跨段缓存和权重回读。完整训练、多卡收敛、实际打断恢复率、中文语义和语音质量仍待验证。英文数据无法保证保留中文对话能力。
