# Claude GPU Implementation Prompt
## energy-bench: LLM Energy Benchmarking Framework

---

## CONTEXT — READ THIS FIRST

You are Claude, running on a high-powered GPU machine. Your task is to implement the **energy-bench** framework — an open-source, rigorous, reproducible system for measuring the energy consumption of large language models (LLMs) at inference time.

This is PhD research work. The framework will be the basis of the first of four journal papers in a PhD programme at the University of Galway. The primary investigator is Daniel Cregg, supervised by Prof. Jim Duggan and Dr. Enda Howley.

The code you produce will go into the GitHub repository: **energy-bench**

---

## YOUR PRIMARY OBJECTIVE

Build a Python-based framework that:

1. Measures **real GPU power draw** during LLM inference using the Nvidia Management Library (NVML)
2. Runs **standardised inference workloads** against any Hugging Face open-weight model
3. Computes the primary metric: **Joules per Token (J/tok)**
4. Produces **structured benchmark reports** in JSON format, ready to feed into the certification pipeline (Paper 2)

---

## SYSTEM ASSUMPTIONS

- Hardware: Nvidia GPU (check exact model with `nvidia-smi`)
- OS: Linux
- Python: 3.10+
- PyTorch with CUDA available
- Hugging Face Transformers library available
- NVML accessible via `pynvml` or `nvidia-ml-py`

Before writing any code, verify the environment:

```bash
nvidia-smi
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python3 -c "import pynvml; pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0); print(pynvml.nvmlDeviceGetName(h))"
```

Install any missing dependencies before proceeding.

---

## FRAMEWORK ARCHITECTURE

Build the framework as four Python modules, one per layer:

### Module 1: `hardware.py` — Hardware Instrumentation

**Purpose:** Sample GPU power draw at high frequency and compute energy from samples.

**Requirements:**
- Use `pynvml` to sample GPU power draw
- Sampling interval: 100ms (0.1 seconds)
- Run sampling in a background thread so it doesn't block inference
- Measure **idle baseline** power before inference begins (30-second measurement, take mean)
- During inference: collect timestamped power samples
- After inference: compute total energy = sum of (power_sample * time_interval) for each sample, in Joules
- Subtract baseline * inference_duration to get **net inference energy**
- Return: total_energy_joules, baseline_watts, mean_inference_watts, peak_watts, sample_count

**Key functions:**
```python
measure_idle_baseline(duration_seconds=30) -> float  # returns mean idle watts
PowerSampler  # context manager: starts background sampling on __enter__, stops on __exit__
              # .get_results() returns EnergyMeasurement dataclass
```

### Module 2: `inference.py` — Inference Execution Engine

**Purpose:** Load a model and run standardised inference workloads.

**Requirements:**
- Load any Hugging Face model by name using `AutoModelForCausalLM` and `AutoTokenizer`
- Support precision: `fp16`, `int8` (using bitsandbytes), `int4` (using bitsandbytes)
- Warm-up: run 3 warm-up passes before measurement (discard results)
- Use the **standard benchmark prompt set** (defined below)
- Count tokens precisely using the model's tokeniser: track `input_tokens` and `output_tokens` separately
- Support batch sizes: 1, 4, 8, 16
- Return per-run results including token counts and timing

**Standard Benchmark Prompt Set (use exactly these):**
```python
BENCHMARK_PROMPTS = [
    # Summarisation
    {"id": "sum_short", "task": "summarisation",
     "prompt": "Summarise the following in 3 sentences: The water cycle, also known as the hydrological cycle, describes the continuous movement of water on, above, and below the surface of the Earth. Water evaporates from oceans and other water bodies, rises into the atmosphere, condenses to form clouds, and falls back to Earth as precipitation. This process is driven by solar energy and gravity and is essential for distributing fresh water around the planet."},
    # Question answering
    {"id": "qa_factual", "task": "qa",
     "prompt": "What is the capital of Ireland and what is its approximate population?"},
    # Code generation
    {"id": "code_simple", "task": "code",
     "prompt": "Write a Python function that takes a list of integers and returns the second largest unique value. Include error handling for edge cases."},
    # Long-form generation
    {"id": "longform", "task": "longform",
     "prompt": "Explain how transformers work in machine learning, covering attention mechanisms, positional encoding, and why they have replaced RNNs for most NLP tasks."},
    # Reasoning
    {"id": "reasoning", "task": "reasoning",
     "prompt": "A train leaves Dublin at 9am travelling at 80km/h towards Cork, 260km away. Another train leaves Cork at 9:30am travelling towards Dublin at 100km/h. At what time do they meet, and how far from Dublin?"},
]
```

**Key functions:**
```python
load_model(model_name: str, precision: str = "fp16") -> tuple[model, tokenizer]
run_inference(model, tokenizer, prompt: str, max_new_tokens: int = 200, batch_size: int = 1) -> InferenceResult
# InferenceResult: prompt_tokens, output_tokens, generation_time_seconds, output_text
```

### Module 3: `metrics.py` — Metric Computation

**Purpose:** Combine hardware measurements and inference results to produce all benchmark metrics.

**Requirements:**
- Primary metric: `joules_per_token` = net_energy_joules / output_tokens
- Throughput: `tokens_per_second` = output_tokens / generation_time_seconds
- Power: `mean_watts_during_inference`
- Carbon (optional, requires grid_carbon_intensity_gco2_per_kwh input):
  `gco2eq_per_token` = (joules_per_token / 3_600_000) * grid_carbon_intensity

**Key functions:**
```python
compute_metrics(energy: EnergyMeasurement, inference: InferenceResult, grid_carbon_intensity: float = None) -> BenchmarkMetrics
aggregate_runs(runs: list[BenchmarkMetrics]) -> AggregatedMetrics
# AggregatedMetrics includes: mean, std, 95% CI for each metric, outlier detection
```

### Module 4: `benchmark.py` — Main Orchestrator and Reporting

**Purpose:** Orchestrate a full benchmark run and produce structured output.

**Requirements:**
- Accept: model_name, precision, batch_sizes, n_runs_per_config, output_dir
- For each (prompt, batch_size, precision) configuration: run n_runs (default 10), collect results
- Compute aggregate metrics across runs
- Save results as structured JSON (schema below)
- Print a human-readable summary table to stdout
- Optionally save a CSV for easy analysis

---

## OUTPUT SCHEMA

Each benchmark report must be a JSON file with this structure:

```json
{
  "report_id": "uuid4",
  "generated_at": "ISO8601 timestamp",
  "framework_version": "0.1.0",
  "model": {
    "name": "meta-llama/Llama-3.2-1B-Instruct",
    "precision": "fp16",
    "parameter_count_billions": 1.0
  },
  "hardware": {
    "gpu_name": "NVIDIA ...",
    "gpu_memory_gb": 24,
    "cuda_version": "12.x",
    "driver_version": "...",
    "cpu_model": "...",
    "ram_gb": 64
  },
  "software": {
    "python_version": "3.11",
    "torch_version": "2.x",
    "transformers_version": "4.x",
    "pynvml_version": "...",
    "os": "Ubuntu 22.04"
  },
  "benchmark_config": {
    "n_runs_per_config": 10,
    "warmup_runs": 3,
    "max_new_tokens": 200,
    "batch_sizes_tested": [1, 4, 8],
    "sampling_interval_ms": 100,
    "idle_baseline_duration_seconds": 30
  },
  "results": [
    {
      "prompt_id": "code_simple",
      "task_type": "code",
      "batch_size": 1,
      "runs": 10,
      "metrics": {
        "joules_per_token": { "mean": 0.042, "std": 0.003, "ci_95_lower": 0.039, "ci_95_upper": 0.045 },
        "tokens_per_second": { "mean": 45.2, "std": 2.1, "ci_95_lower": 43.1, "ci_95_upper": 47.3 },
        "mean_watts": { "mean": 180.4, "std": 12.3, "ci_95_lower": 174.0, "ci_95_upper": 186.8 },
        "output_tokens": { "mean": 142, "std": 8 },
        "input_tokens": { "mean": 48, "std": 0 }
      }
    }
  ],
  "summary": {
    "overall_mean_joules_per_token": 0.044,
    "overall_mean_tokens_per_second": 43.7,
    "best_energy_efficiency_config": "batch_size=4",
    "idle_baseline_watts": 45.2
  }
}
```

---

## FIRST MODEL TO BENCHMARK

Once the framework is built and validated, run the first benchmark against:

**`meta-llama/Llama-3.2-1B-Instruct`** (or the smallest Llama model available on this machine)

Run configuration:
- Precision: fp16
- Batch sizes: 1 and 4
- n_runs: 10
- All 5 standard prompts

This serves as the validation run to confirm the framework is producing sensible results.

---

## VALIDATION CHECKS

After running the first benchmark, verify:

1. **Sanity check J/tok**: For a 1B model on a high-end GPU, J/tok should typically be in the range 0.01–0.2 J/tok. Values outside this range suggest a measurement bug.
2. **Baseline subtraction**: Idle baseline watts should be stable (std < 10% of mean). If not, re-run the baseline measurement.
3. **Statistical consistency**: Across 10 runs of the same config, std/mean (coefficient of variation) for J/tok should be < 15%. Higher variance indicates a system issue.
4. **Token counting**: Manually verify one run — count output tokens in the generated text and compare to the reported count.

---

## CODE QUALITY REQUIREMENTS

- Type hints on all functions
- Docstrings on all classes and public functions
- Logging using Python `logging` module (not print statements, except for the summary table)
- Graceful error handling: GPU not available, model not found, NVML not accessible
- All results saved to disk before printing summary (so results are preserved even if display fails)
- `requirements.txt` listing all dependencies

---

## DELIVERABLES

1. `hardware.py` — GPU power sampling module
2. `inference.py` — Model loading and inference execution
3. `metrics.py` — Metric computation and aggregation
4. `benchmark.py` — Main orchestrator
5. `requirements.txt` — Dependencies
6. `README.md` — How to install and run a benchmark
7. One completed benchmark JSON report for the validation model

---

## IMPORTANT NOTES

- This is for **inference only** — do not benchmark training
- Do **not** use codecarbon or any estimation-based library for the primary measurement — NVML only
- The framework must work on a single GPU; multi-GPU support is out of scope for now
- Keep the code clean and well-documented — it will be published as open-source and cited in a journal paper
- If you encounter any ambiguity, make a reasonable decision and document your design choice in a comment

Begin by checking the environment, then implement module by module, starting with `hardware.py`.
