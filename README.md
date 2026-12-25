# Physical AI Winter

A self-directed winter break plan to build the skills needed for robot learning: PyTorch, CNNs, transformers, reinforcement learning, imitation learning in simulation, and deployment. Each day has one goal and a measurable result.

## Progress

| Day | Date | Topic | Result |
|---|---|---|---|
| 1 | Dec 21 | micrograd: backprop from scratch | MLP trained to a loss of 0.0004 |
| 2 | Dec 22 | PyTorch basics and a hand-written backward pass | Hand-written gradients match autograd (4/4 `allclose`) |
| 3 | Dec 23 | MLP on MNIST | 97.51% test accuracy; reloaded checkpoint gives the same |
| 4 | Dec 24 | CNN on CIFAR-10 | 76.91% test accuracy |

## Day 1: micrograd

Built Andrej Karpathy's micrograd, then rebuilt it from memory. Implemented a scalar autograd engine (`Value` with `+`, `-`, `*`, `**`, `tanh`), reverse-mode backprop with a topological sort, and an MLP (3 → 4 → 4 → 1) trained with gradient descent.

Notebook: [`notebooks/day1_micrograd.ipynb`](notebooks/day1_micrograd.ipynb)

What I learned: how the chain rule turns one output gradient into a gradient for every parameter, why gradients accumulate with `+=`, and why nodes must be processed in reverse topological order.

## Day 2: PyTorch fundamentals

Notebook: [`notebooks/day2_pytorch_basics.ipynb`](notebooks/day2_pytorch_basics.ipynb)

PyTorch works like micrograd at the level of tensors, with an optimized engine and many more features. Worked through the PyTorch basics (tensors, `Dataset`, `DataLoader`, `nn.Module`, autograd, optimizers), then trained the same small network three ways:

1. with `nn` layers and an optimizer
2. with raw tensors and a manual update step
3. with the backward pass written by hand using matrix calculus (a 5 → 8 → 1 tanh network), checked against autograd with `torch.allclose`: all 4 parameter gradients match

What I learned: the shape rule for matrix gradients (for `y = x @ W`, `dW = x.T @ dy` and `dx = dy @ W.T`), why biases sum over the batch, and why weight updates go inside `torch.no_grad()`.

## Day 3: MNIST

Built a full training pipeline on MNIST from a blank file: dataset loading, a model class, training and evaluation loops, and checkpoint saving and loading.

Notebook: [`notebooks/day3_mnist_mlp.ipynb`](notebooks/day3_mnist_mlp.ipynb)

- Model: MLP (784 → 100 → 100 → 10, ReLU)
- Training: SGD, lr 0.08, batch size 100, 10 epochs
- Result: **97.51% test accuracy**, and a fresh model loaded from the saved checkpoint scores the same 97.51%

## Day 4: CIFAR-10

Built a CNN for CIFAR-10 and improved it one change at a time, comparing each run on the same fixed validation split (45k train / 5k val, seeded).

- Model: two conv blocks (Conv → ReLU → MaxPool, 3→32→64 channels), then Linear(4096 → 128 → 10)
- Optimizer: Adam, lr 1e-3, batch size 50, validation split seed 42

Notebook: [`notebooks/day4_cifar10_cnn.ipynb`](notebooks/day4_cifar10_cnn.ipynb). It contains the final configuration (Run 3); Runs 1–2b were earlier versions of the same notebook with augmentation and the schedule removed.

| Run | Change | Epochs | Best val acc | Final val acc | Test acc |
|---|---|---|---|---|---|
| 1 | Baseline | 12 | 70.7% (epoch 7) | 68.4% | 69.5% |
| 2 | + data augmentation (random crop, horizontal flip) | 12 | 72.5% | 72.5% | 72.5% |
| 2b | + data augmentation, trained longer | 22 | 74.7% | 74.7% | 75.1% |
| **3** | **+ augmentation + cosine learning-rate schedule** | 22 | **76.0%** | **76.0%** | **76.9%** |

![Validation accuracy by run](images/cifar_val_accuracy.png)

![Training loss by run](images/cifar_train_loss.png)

Findings:

- **The baseline overfits.** Validation accuracy peaks at epoch 7 and then falls while training loss keeps dropping.
- **Augmentation fixes the overfitting.** Validation accuracy keeps rising through epoch 22, and training loss stays higher because the model can no longer memorize exact images.
- **A cosine learning-rate schedule adds about 1.3 points** over the same 22 epochs (76.0% vs 74.7% validation) and gives a smoother finish: over the last 5 epochs validation accuracy varies by 0.5 points instead of 2.4.

What I learned: how convolutions, padding and pooling work, why CNNs beat MLPs on natural images, how to read train and validation curves, and how to test one change at a time against a control.
