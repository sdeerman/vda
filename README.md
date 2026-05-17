# Emotion-Coherent Reasoning for Multimodal LLMs via Emotional Rationale Verifier

Our ERV project handles interpretable and consistent explanation about Multimodal Emotion Recognition.

🎉 Accepted to **AAAI 2026**! 
[[paper]](https://arxiv.org/pdf/2510.23506)

---
![image](figures/Figure1.png)


## 🚀 Environment Setup

Follow these steps to set up the environment required to run this project.

1.  **Base Repository Installation**
    First, follow the installation guide from the main [R1-V repository](https://github.com/StarsfieldAI/R1-V).

2.  **Install Flash Attention**
    ```bash
    pip install flash_attn==2.7.4.post1
    ```

3.  **Install Additional Python Libraries**
    ```bash
    pip install imageio decord moviepy==1.0.3 ipdb==0.13.13 h5py
    ```

4.  **Download Required Checkpoints**
    Store the ERV and Emotion Verifier checkpoints in your own local model directory and pass those paths explicitly to scripts at runtime.

---

## 📂 Model Checkpoints

| Model Name | Download Link (Hugging Face) |
| :--- | :--- |
| **Emotion_Verifier** | [https://huggingface.co/Rhatanii/Emo_Classifier](https://huggingface.co/Rhatanii/Emo_Classifier) |
| **ERV-0.5B** | [https://huggingface.co/Rhatanii/ERV-0.5B](https://huggingface.co/Rhatanii/ERV-0.5B) |
| **ERV-7B** | [https://huggingface.co/Rhatanii/ERV-7B](https://huggingface.co/Rhatanii/ERV-7B) |

---

## 💡 Training & Evaluation

This repository now contains two layers of code:

- the original ERV training/evaluation code
- the noise-aware evaluation extension documented in [docs/noise_aware_eval_README.md](docs/noise_aware_eval_README.md)

The `src/r1-v` subtree is preserved for training provenance and historical reproducibility. It is optional for the noise-aware evaluation workflow.

### 🛠️ Training Code

The model training consists of two main stages.

1.  **SFT (Supervised Fine-Tuning) for Cold Start**
    * **Description:** The initial supervised learning phase to establish baseline model performance with formatted output.
    ```bash
    bash scripts/finetune_omni_add_reasoning.sh
    ```

2.  **GRPO Training with ERV**
    * **Description:** The RL phase using GRPO to optimize for emotion-coherent reasoning.
    ```bash
    bash src/r1-v/run_grpo_ERV.sh
    ```

### 📊 Evaluation Code

Scripts for evaluating reasoning coherence and core performance metrics.

1.  **Emotion Recognition Performance**
    * **Objective:** Measure the accuracy of the Emotion Recognition task.
    * **Execution:**
        ```bash
        python eval_score.py
        ```

2.  **Novel Metrics about Reasoning**
    * **Objective:** Measure the consistency and quality of the generated emotional rationales.

    * **A. Emotional Judgment via GPT API**
        * **Description:** Uses the GPT API to assess the emotional coherence of the generated reasoning.
        * **Execution:**
            ```bash
            bash tools/response_gpt_check.sh
            ```
        * **Note:** Requires GPT API credentials to be provided through environment variables consumed by `tools/utils.py`.

    * **B. EEA / FCR / EPC Metric Check**
        * **Description:** Calculates key reasoning metrics: **E**xplanation **E**motion **A**ccuracy (EEA), **F**aithful **C**onsistency **R**ate (FCR), and **E**xplanation-**P**rediction **C**onsistency (EPC).
        * **Execution:**
            ```bash
            cd tools/compare
            python compare_reason_recognition.py
            ```

---

## ⚡ Inference

Run inference to generate interpretable and consistent emotional reasoning.

```bash
bash eval_shard.sh
```

## 🔎 Noise-Aware Evaluation

For the native-noise-first evaluation workflow, prompt injection strategy, visual noise probe, and reporting pipeline, see:

```text
docs/noise_aware_eval_README.md
```

## Acknowledgement
This repository is built upon [R1-Omni](https://github.com/HumanMLLM/R1-Omni), [R1-V](https://github.com/StarsfieldAI/R1-V), and [HumanOmni](https://github.com/HumanMLLM/HumanOmni). 

We appreciate the open-source of the projects.
