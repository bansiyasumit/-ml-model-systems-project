# LLM Systems Engineering Assessment: Model Architecture & Composition

This repository contains a modular system for parsing, fine-tuning, and merging Large Language Models. It is optimized for hybrid local/cloud workflows and demonstrates deep architectural inspection.

## 1. Design Decisions
### Parser Architecture
For the model parser, I implemented a **Recursive Visitor-style traversal**. 
- **The "Why"**: Instead of hard-coding layer names (which vary wildly between models like GPT-2 and Llama), the parser recursively walks the PyTorch `nn.Module` object tree.
*   **Trade-offs**:
    *   **Readability**: High. The use of a recursive function naturally maps to the hierarchical structure of a neural network.
    *   **Reusability**: Excellent. It uses keyword heuristics (`attn`, `mlp`, `norm`) to categorize layers across different libraries without needing a hardcoded registry for every new model.
    *   **Performance**: Since models are typically only a few hundred modules deep, recursive traversal is extremely fast (milliseconds).

## 2. Working Conditions & Performance
*   **Hardware**: 
    - **Local**: Windows CPU environment for development and TDD.
    - **Cloud**: Google Colab T4 GPU (16GB VRAM) for Task 2 Fine-Tuning.
*   **Execution Times**:
    - **Parsing**: ~0.5 seconds per model.
    - **Fine-Tuning (LoRA)**: ~45 seconds for 5 epochs (on 50 samples).
    - **Merging**: ~5 seconds.
*   **Bottlenecks**: The primary bottleneck was the **System Bridge** between local disk and the Colab runtime. I bypassed this by implementing a **Source-Link Automation** cell in the notebook that reconstructs the modular `src/` directory in the cloud environment at runtime.

## 3. Extensibility & Scalability
*   **Handling 50 Models**: 
    - I would extend this by moving from keyword-heuristics to a **Schema-Driven Registry**. This would involve a JSON/YAML configuration for each model architecture family to handle edge cases in layer naming.
*   **What breaks first?**: 
    - **VRAM and Disk IO**. At 50 models, downloading and loading weights would exceed standard cloud/laptop storage. A sharded storage system (using `git-lfs` or specialized bucket storage) and **Model Sharding** (using `accelerate`) would be required.
*   **Different Architectures (Llama vs Qwen)**: 
    - I would implement an **Abstract Base Class (ABC)** for the parser. Each major architecture family (GPT, Llama, MoE) would have a specialized "Adapter" that tells the parser how to identify its unique components (like RoPE embeddings vs Positional embeddings).

## 4. Creativity & Future Vision (Novel Approaches)
If I were to evolve this into an automated improvement loop, my top 3 approaches would be:
1.  **Elastic Merge (Rank-Selective Merging)**: Instead of merging the whole LoRA adapter, the system should analyze gradients to identify "Dead Weights" in the adapter and only merge high-impact neurons, significantly reducing inference latency.
2.  **Architecture-Aware Pruning**: Using the parser structure to identify "Redundant Layers" (layers with similar weight distributions). After fine-tuning, the system could automatically merge two adjacent layers together using **SLERP (Spherical Linear Interpolation)** to compress the model without losing fine-tuned knowledge.
3.  **Cross-Model Knowledge Distillation**: If Model A (GPT-2) excels at Task X and Model B (TinyLlama) at Task Y, my system would parse both, find the shared architectural bottlenecks, and perform a **Layer-wise Weight-Averaging** to create a hybrid model that inherits strengths from both.

### The "Unique Twist"
One feature most people overlook is **Dynamic Layer Gating**. I would add a system that uses the parser to inject a small "Router" module. At runtime, the model would skip certain transformer blocks if the input prompt is "simple" (determined by a low entropy score in the initial layers), saving up to 40% of compute per token.

## 5. Honest Reflection
*   **Straightforward**: The LoRA fine-tuning logic was smooth due to the excellent `PEFT` library ecosystem.
*   **Challenging**: Managing the **Cross-Environment Sync** (ensuring the Python modules were reloaded correctly in the Colab kernel memory without restarting) required careful systems engineering.
*   **Ownership**: I made this my own by adding a **Document Tree Visualization** and **Perplexity Metrics**—features not explicitly required but essential for any professional ML pipeline. External documentation for HuggingFace and PEFT was utilized for API specifics.

---

## How to Run
1.  Open `notebooks/model_systems.ipynb`.
2.  Connect to a Google Colab GPU runtime.
3.  Run all cells. The automation will handle the rest.
