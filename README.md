<div align="center">
<img src="assets/hunyuan.png" alt="Tencent-Hunyuan" width="150"/>
</div>

# CL-bench family: A series of benchmarks for Context Learning

[![Website](https://img.shields.io/badge/Website-www.clbench.com-black.svg?style=flat-square)](https://www.clbench.com)

## 🔥 News

- **2026.04**: 🎉 [CL-bench Life](#cl-bench-life) released — 405 real-life context learning tasks (group chats, personal notes, game logs, etc.) with 5,348 rubrics. [[Paper]](https://arxiv.org/abs/2604.27043) [[Data]](https://huggingface.co/datasets/tencent/CL-bench-Life)[[Blog]](https://hy.tencent.com/research/100039?langVersion=en)
- **2026.02**: 🎉 [CL-bench](#cl-bench-1) released — 1,899 professional & domain-specific context learning tasks. [[Paper]](https://arxiv.org/abs/2602.03587) [[Data]](https://huggingface.co/datasets/tencent/CL-bench) [[Blog]](https://hy.tencent.com/research/100025?langVersion=en)

## 📋 Contents

- [CL-bench](#cl-bench-1) — Professional & domain-specific context learning
- [CL-bench Life](#cl-bench-life) — Real-life context learning
- [Quick Start](#-quick-start)
- [Submit Results](#-submit-results)
- [Citation](#-citation)
- [Contact](#-contact)


## 📄 CL-bench

[![Paper](https://img.shields.io/badge/Paper-arXiv:2602.03587-blue.svg?style=flat-square)](https://arxiv.org/abs/2602.03587)
[![Data](https://img.shields.io/badge/Data-HuggingFace-yellow.svg?style=flat-square)](https://huggingface.co/datasets/tencent/CL-bench)
[![Blog](https://img.shields.io/badge/Blog-Tencent-green.svg?style=flat-square)](https://hy.tencent.com/research/100025?langVersion=en)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-www.clbench.com-red.svg?style=flat-square)](https://www.clbench.com)

CL-bench evaluates whether language models can learn new knowledge from context at inference time. Tasks require models to learn from domain-specific knowledge, rule systems, complex procedures, and empirical laws.

<p align="center">
  <img src="assets/four-concepts.png" alt="Four key concepts" width="70%">
</p>

*Mismatch between how language models are commonly optimized in practice and the capabilities required by real-world tasks.*

<p align="center">
  <img src="assets/task.png" alt="CL-bench Overview" width="80%">
</p>

*Each instance in CL-bench comprises a system prompt, a task, the context containing new knowledge necessary for solving the task, and rubrics to assess the solution. All instances are annotated by experienced domain experts.*

**Stats**: 1,899 tasks · 4 categories · 18 sub-categories · avg. 63.2 rubrics per context · avg. 20 hours expert effort per context

**Context Categories**:
- **Domain Knowledge Reasoning** — specialized domain knowledge requiring understanding and application
- **Rule System Application** — formal rule systems that must be learned and correctly applied
- **Procedural Task Execution** — complex multi-step procedures to follow
- **Empirical Discovery & Simulation** — patterns and laws derived from empirical data


## 📄 CL-bench Life

[![Paper](https://img.shields.io/badge/Paper-arXiv:2604.27043-blue.svg?style=flat-square)](https://arxiv.org/abs/2604.27043)
[![Data](https://img.shields.io/badge/Data-HuggingFace-yellow.svg?style=flat-square)](https://huggingface.co/datasets/tencent/CL-bench-Life)
[![Blog](https://img.shields.io/badge/Blog-Tencent-green.svg?style=flat-square)](https://hy.tencent.com/research/100039?langVersion=en)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-www.clbench.com-red.svg?style=flat-square)](https://www.clbench.com)

CL-bench Life extends context learning evaluation to real-life scenarios. Contexts are messy, fragmented, and grounded in everyday experience — the kind of data people actually deal with daily.



<p align="center">
  <img src="assets/life-task.png" alt="CL-bench Life Overview" width="80%">
</p>


**Stats**: 405 context-task pairs · 5,348 rubrics (avg. 10.7 per task) · 3 categories · 9 sub-categories

**Context Categories**:
- **Communication & Social Interactions** — group chats, meeting transcripts, private conversations, community threads...
- **Fragmented Information & Revisions** — personal notes, news feeds, document edit histories, version logs...
- **Behavioral Records & Activity Trails** — game logs, browsing histories, transactions, fitness/health tracking...


## 🚀 Quick Start

Both benchmarks share the same evaluation pipeline — just point to different input files.

```bash
pip install openai tqdm
```

Download datasets from HuggingFace:
- [tencent/CL-bench](https://huggingface.co/datasets/tencent/CL-bench) → `CL-bench.jsonl`
- [tencent/CL-bench-Life](https://huggingface.co/datasets/tencent/CL-bench-Life) → `CL-bench-Life.jsonl`

### Inference

```bash
export OPENAI_API_KEY="your_api_key"

# CL-bench
python infer.py --model <model_name> --input CL-bench.jsonl --workers 20

# CL-bench Life
python infer.py --model <model_name> --input CL-bench-Life.jsonl --workers 20

# For non-OpenAI models, specify base URL and API key
python infer.py --model <model_name> \
    --base-url <api_base_url> \
    --api-key <api_key> \
    --input CL-bench.jsonl
```

### Evaluation

CL-bench uses GPT-5.1 (low reasoning effort) as the default judge; CL-bench Life uses GPT-5.1 (high reasoning effort).

```bash
# CL-bench (low reasoning effort)
python eval.py --input outputs/<model_output>.jsonl --judge-model gpt-5.1 --reasoning-effort low

# CL-bench Life (high reasoning effort)
python eval.py --input outputs/<model_output>.jsonl --judge-model gpt-5.1 --reasoning-effort high
```

Evaluation is binary: a task is solved only if the model's response passes **all** associated rubrics. For reasoning models, only the final solution is evaluated; thinking traces are excluded.

### Compare two judges offline

To inspect judge sensitivity, grade the same saved model outputs twice and run the comparison locally.

```bash
python compare_judges.py outputs/first_graded.jsonl outputs/second_graded.jsonl
```

The JSON report lists rates in file order. It pairs tasks by `metadata.task_id`
(falling back to `idx`) and requires identical IDs, messages, answers and ordered
rubrics. Use the full graded files. A task missing from both files cannot be
detected.

- `solving_rate` uses the recorded binary scores across all paired tasks.
  `flips` lists the IDs that changed in each direction.
- `macro_rubric_pass_rate` averages the fraction of yes answers within each
  task, giving each task equal weight. Both judges must have one yes/no answer
  per nonblank criterion. Check `rubric_pairs` and the excluded IDs when
  comparing coverage. With no eligible pairs, both rates are null.
- `score_status_conflicts` lists cases where the recorded score differs from
  the all-yes rule. The report preserves the recorded score in those cases.

### Data Structure

Both datasets use the same JSONL format:

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "rubrics": ["Rubric 1", "Rubric 2", "..."],
  "metadata": {
    "task_id": "unique-task-identifier",
    "context_category": "..."
  }
}
```


## 📮 Submit Results

Want to add your model to the leaderboard? Run inference and evaluation using the scripts above, then submit a PR to this repo with your graded result file (`*_graded.jsonl`). We will verify the results and update the leaderboard.


## 📝 Citation

```bibtex
@misc{dou2026clbenchbenchmarkcontextlearning,
      title={CL-bench: A Benchmark for Context Learning}, 
      author={Shihan Dou and Ming Zhang and Zhangyue Yin and Chenhao Huang and Yujiong Shen and Junzhe Wang and Jiayi Chen and Yuchen Ni and Junjie Ye and Cheng Zhang and Huaibing Xie and Jianglu Hu and Shaolei Wang and Weichao Wang and Yanling Xiao and Yiting Liu and Zenan Xu and Zhen Guo and Pluto Zhou and Tao Gui and Zuxuan Wu and Xipeng Qiu and Qi Zhang and Xuanjing Huang and Yu-Gang Jiang and Di Wang and Shunyu Yao},
      year={2026},
      eprint={2602.03587},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2602.03587}, 
}

@misc{dou2026clbenchlifelanguagemodels,
      title={CL-bench Life: Can Language Models Learn from Real-Life Context?}, 
      author={Shihan Dou and Yujiong Shen and Chenhao Huang and Junjie Ye and Jiayi Chen and Junzhe Wang and Qianyu He and Shichun Liu and Changze Lv and Jiahang Lin and Jiazheng Zhang and Ming Zhang and Shaofan Liu and Tao Ji and Zhangyue Yin and Cheng Zhang and Huaibing Xie and Jianglu Hu and Jingcheng Deng and Lincheng Li and Minda Hu and Shaolei Wang and Syrus Zhao and Weichao Wang and Yan Lei and Yang Liu and Yanling Xiao and Yiting Liu and Zenan Xu and Zhen Guo and Ziliang Zhao and Pluto Zhou and Tao Gui and Qi Zhang and Xuanjing Huang and Yu-Gang Jiang and Di Wang and Shunyu Yao},
      year={2026},
      eprint={2604.27043},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2604.27043}, 
}

```


<div align="center">
<sub>Copyright © 2025-2026 Tencent Hunyuan Team & Fudan NLP Group. All rights reserved.</sub>
</div>
