# Agentic VLA Pipeline: Language-Conditioned Robotic Manipulation

This repository contains a full Vision-Language-Action (VLA) pipeline for a simulated robotic pick-and-place task. It demonstrates an agentic, hierarchical approach to robotic control, bridging high-level natural language instructions to low-level continuous motor commands entirely on consumer hardware.


<div align="center">
  <h3>System Demonstration Video</h3>
  <video src="source/VLAPicking_2.mp4VLAPicking_2.mp4" width="512" controls muted autoplay loop>
    Your browser does not support the video tag.
  </video>
</div>

## 🧠 System Architecture

Instead of relying on a monolithic, end-to-end policy, this pipeline splits reasoning and execution:
1. **The Planner (Agentic Core):** A local Large Language Model (Llama 3 via Ollama) acts as an orchestrator, breaking down free-form user instructions into primitive, sequential sub-tasks.
2. **The Executor (VLA):** `openvla-7b-finetuned-libero-object` processes these primitive sub-tasks alongside camera observations to output 7-DoF continuous actions (dx, dy, dz, roll, pitch, yaw, gripper).
3. **The Environment:** A tabletop scene rendered in the LIBERO simulation suite (powered by RoboSuite/MuJoCo).

By leveraging **4-bit NF4 quantization** for the VLA and **local LLM inference**, the entire pipeline runs offline and efficiently without requiring expensive cloud APIs.

---

## ⚙️ Prerequisites

* **Hardware:** An NVIDIA GPU with at least 8GB-12GB VRAM (required for 4-bit OpenVLA inference).
* **Python:** 3.8 - 3.10

---

## 🛠️ Installation

### 1. Setup Virtual Environment
```bash
conda create -n vla_env python=3.10 -y
conda activate vla_env
```


### 2. Install Python Dependencies
Install PyTorch (ensure your CUDA version matches, below is for CUDA 12.1), along with the required libraries for quantization, vision, and the VLA model.


```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia -y  

pip install packaging ninja

pip install "flash-attn==2.5.5" --no-build-isolation
```

### 3. Install the LIBERO Simulation Suite
The environment requires LIBERO and its underlying MuJoCo dependencies.

```bash
git clone [https://github.com/Lifelong-Robot-Learning/LIBERO.git](https://github.com/Lifelong-Robot-Learning/LIBERO.git)
cd LIBERO
pip install -e .
cd ..
```


### 4. Install the Local LLM Orchestrator (Ollama)
The high-level planner uses Ollama to run the reasoning engine completely locally, avoiding API rate limits and costs.

Install Ollama from ollama.com (or run curl -fsSL https://ollama.com/install.sh | sh on Linux).

Start the Ollama service in a separate terminal:

```bash
ollama serve
Pull the required Llama 3 model:

ollama run llama3
```

### 🚀 Running the Pipeline
Once your environment is set up and the Ollama server is running, you can execute the main script.

```bash
python main.py
```

Expected Behavior:
Planning: The console will output the generated JSON plan from the local Llama 3 model (e.g., ["move the gripper to the salad dressing", "close the gripper", ...]).

### 📁 Repository Structure


```
VLAPicking
    ├── main.py              # Launch the pipeline
    ├── openvla.py           #  OpenVLA model initialization 
    ├── sim_env.py           # LIBERO simulation setup
    ├── control_and_plan.py  # Handles actions and the OpenClaw
    └── README.md            # Project documentation
```

#### 💡 Customization
You can change the target task by modifying the cfg dictionary in main.py:
prompt: Change the free-form text instruction.

Model swap: If you are running on lower-end hardware, you can change the self.model in control_and_plan.py from "llama3" to "qwen2.5:1.5b".