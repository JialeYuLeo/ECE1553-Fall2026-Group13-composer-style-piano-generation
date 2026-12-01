# Composer-Style Piano Music Generation

**ECE1553 Applied Deep Learning · Fall 2026 · Group 13**

This project studies piano music generation conditioned on composer
style, comparing LSTM and transformer-based models.

See [Proposal.md](./Proposal.md) for the research questions, planned
models, dataset, and evaluation plan.


## Setup

The current local setup has been tried with Python 3.10 on Windows.
A separate virtual environment is optional.

Install the project dependencies from the repository root:

**Windows**

```powershell
py -3.10 -m pip install -r requirements.txt
```

**macOS**

```bash
python3 -m pip install -r requirements.txt
```

On Windows, the requirements specify PyTorch 2.8.0. If you plan to use
an NVIDIA GPU, install the appropriate PyTorch CUDA build for your
machine and verify that CUDA is available.

## Download the dataset

1. Open `notebooks/01_data_preparation.ipynb` in VS Code or Jupyter.
2. Select the Python environment where you installed the dependencies.
3. Run the notebook cells in order.

The notebook downloads and extracts the MAESTRO v3 MIDI-only dataset
into `data/` and checks that the MIDI files listed in the metadata exist.
The dataset is not committed to Git.

The notebook includes a Google Colab setup path, which will be tested
after the current project files are pushed to the repository. Local
macOS setup also remains to be tested.