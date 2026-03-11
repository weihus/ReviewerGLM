# ReviewerGLM (Thinking like a Reviewer: Chain-of-Thought Reasoning for Anomaly Detection in Citation Networks)

## Project structure
```text
├── configs/ # Configuration Management
├── data/ # Data loading and preprocessing
├── models/ # Model training, detection, case analysis
├── prompts/ # Prompt template and configuration
├── utils/ # Utility function
├── evaluation/ # Evaluation metrics
├── scripts/ # Executed script
├── outputs/ # Output result
└── requirements.txt 
```
## 🚀 Quick start

### 1. Environmental setup

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preparation
Download the datasets [here](https://drive.google.com/drive/folders/1Suws6A-v0jBQpKeMphD0CEgxBjK-72AC?usp=sharing), unzip and move it to ./data

```text
data/
├── cora/
│   └── cora.pt
├── citeseer/
│   ├── citeseer.mat
│   └── citeseer.csv
└── ...
```

### 3. Training and Evaluation
**Run with default settings**
```python
python scripts/run_train_eval.py
```
**or modify configs/default_config.py and then run it.**

### 4. Case Study
**Analyze a single node**
```python
python scripts/run_case_study.py --dataset cora --node-id 56
```
**Analyze multiple nodes (in batches)**
```python
python scripts/run_case_study.py --dataset cora --node-ids 56 123 789
```
**Specifying the adapter path**
```python
python scripts/run_case_study.py --dataset cora --node-id 56 \
    --adapter-path ./cora_64_40_gad_lora_output
```
**Save to the specified directory**
```python
python scripts/run_case_study.py --dataset cora --node-id 56 \
    --output-dir ./outputs/my_case_studies
```
**Show only without saving**
```python
python scripts/run_case_study.py --dataset cora --node-id 56 --no-save
```

### 5. View Help
```python
python scripts/run_case_study.py --help
```
