# Setup Instructions

This guide will help you set up the environment and dependencies for the Original Transformers project.

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git (for cloning the repository)

## Installation Steps

### 1. Clone the Repository

```bash
git clone <repository-url>
cd original_transformers_for_fun
```

### 2. Create a Virtual Environment (Recommended)

Using `venv`:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Using `conda`:
```bash
conda create -n transformers_env python=3.11
conda activate transformers_env
```

### 3. Install Dependencies

Install all required packages:
```bash
pip install -r requirements.txt
```

### 4. Download SpaCy Language Models

For English tokenization, download the English model:
```bash
python -m spacy download en_core_web_sm
```

For other languages, download the corresponding models as needed.

### 5. Download Pre-trained Tokenizers (Optional)

If you plan to use prebuilt tokenizers, they will be automatically downloaded when you first run the notebooks:
- BERT tokenizers (bert-base-cased, bert-base-chinese)
- Marian tokenizers (Helsinki-NLP/opus-mt-en-zh)

These will be cached in your Hugging Face cache directory.

## Project Structure

After setup, your project should have the following structure:

```
original_transformers_for_fun/
├── custom_transformers.py      # Main Transformer model
├── transformer_layers.py        # Encoder/Decoder layers
├── transformer_sublayers.py     # Attention, FFN, LayerNorm
├── transformer_utils.py         # Utility functions
├── requirements.txt            # Dependencies
├── notebook/                     # Training notebooks
│   ├── train_with_custom_BPE.ipynb
│   ├── train_with_prebuilt_tokenizers.ipynb
│   ├── test_sublayers.ipynb
│   └── testing_evals.ipynb
└── data/                         # Datasets (not in git)
    ├── bible/
    ├── php_docs/
    └── wmt/
```

## Verifying Installation

To verify that everything is set up correctly, run:

```python
import torch
import numpy as np
import transformers
from custom_transformers import Transformer

print(f"PyTorch version: {torch.__version__}")
print(f"Transformers version: {transformers.__version__}")

# Test model initialization
model = Transformer(
    source_vocab_size=10000,
    target_vocab_size=10000,
    embedding_dim=512,
    num_of_heads=8,
    dropout_prob=0.1,
    n=2,
    global_max_seq_len=512,
    src_padding_idx=0,
    tgt_padding_idx=0
)
print("Model initialized successfully!")
```

## Running Jupyter Notebooks

1. Start Jupyter:
```bash
jupyter notebook
```

2. Navigate to the `notebook/` directory and open one of the training notebooks.

3. Make sure to run the first cell that adds the parent directory to the Python path:
```python
import sys
import os
sys.path.append(os.path.abspath('..'))
```

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure you've added the parent directory to your Python path in the notebook.

2. **SpaCy model not found**: Run `python -m spacy download en_core_web_sm`

3. **CUDA/GPU issues**: If you have CUDA installed, PyTorch should automatically detect it. Check with:
   ```python
   import torch
   print(torch.cuda.is_available())
   ```

4. **Memory errors**: Reduce batch size in the training notebooks if you encounter out-of-memory errors.

5. **Tokenizer download issues**: Ensure you have internet connectivity for the first run when tokenizers are downloaded.

## Next Steps

- Read the [README.md](README.md) for an overview of the project
- Start with `notebook/train_with_prebuilt_tokenizers.ipynb` for a simpler start
- Explore `notebook/train_with_custom_BPE.ipynb` for custom tokenization

## Notes

- Model checkpoints are saved in `notebook/model_weights_with_custom_BPE/` and `notebook/model_weights_with_prebuilt_tokenizer/`
- Dataset files in the `data/` directory are not tracked in git (see `.gitignore`)
- The project uses Python 3.11, but should work with Python 3.8+
