# 🔮 Quantum Kernel SVM - Daily Benchmark

> Automated daily comparison of Quantum Kernel SVM vs Classical RBF SVM

![Daily Training](https://github.com/username/quantum-kernel-svm/actions/workflows/daily-qksvm.yml/badge.svg)
![Rust](https://img.shields.io/badge/rust-1.70+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## 📊 Latest Results

```
┌─────────────────────────────────────────────────┐
│  Date: 2026-01-03                              │
│  Circuit Depth: 5 layers                        │
├─────────────────────────────────────────────────┤
│  🔮 Quantum Best:    75.0%                       │
│  📐 Classical Best:  100.0%                       │
│  🏆 Quantum Wins:    0/3                          │
└─────────────────────────────────────────────────┘
```

## 🧠 What is Quantum Kernel SVM?

This project implements a **Quantum Kernel** approach to Support Vector Machines:

```
Classical Data → Quantum Feature Map → Quantum State → Kernel → SVM
    [x₁...xₙ]       U(x)              |φ(x)⟩         K(xᵢ,xⱼ)    y
```

### Key Concepts

1. **ZZFeatureMap**: Encodes classical data into quantum states using:
   - Hadamard gates for superposition
   - Rz rotations parameterized by data
   - RZZ entangling gates for feature interactions

2. **Quantum Kernel**: `K(x,y) = |⟨φ(x)|φ(y)⟩|²`
   - Measures overlap between quantum-encoded states
   - Captures non-linear feature relationships

3. **Daily Variation**:
   - Circuit depth: `(day_of_year % 8) + 3` layers
   - Data split seed varies daily
   - 3 entanglement strategies tested per day

## 📈 Visualizations

### ROC Curve Comparison
![ROC Curve](plots/roc_curve.svg)

### Quantum Kernel Matrix
![Kernel Heatmap](plots/kernel_heatmap.svg)

### Accuracy by Sweep
![Accuracy](plots/accuracy_comparison.svg)

## 🔬 Circuit Architecture

```
ZZFeatureMap (depth=d, 2 qubits):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

     ┌───┐┌────────┐     ┌───┐┌────────┐
q₀: ─┤ H ├┤ Rz(x₀) ├──●──┤ H ├┤ Rz(x₀) ├──●── ...
     └───┘└────────┘  │  └───┘└────────┘  │
                    ┌─┴─┐              ┌─┴─┐
q₁: ─┤ H ├┤ Rz(x₁) ├┤RZZ├─┤ H ├┤ Rz(x₁) ├┤RZZ├ ...
     └───┘└────────┘└───┘ └───┘└────────┘└───┘

RZZ angle: θ = 2(π - xᵢ)(π - xⱼ)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/username/quantum-kernel-svm
cd quantum-kernel-svm

# Build
cargo build --release

# Train (with custom depth)
cargo run --release --bin qksvm_train -- --depth 5

# Generate plots
cargo run --release --bin plot_gen
```

## ⚙️ CLI Options

```
qksvm_train
  -d, --depth <DEPTH>     Circuit depth (3-10) [default: auto]
  -s, --seed <SEED>       Random seed [default: date-based]
  -n, --n-sweeps <N>      Parameter sweeps [default: 3]
  -o, --output <DIR>      Output directory [default: results]
  -v, --verbose           Verbose output
```

## 📁 Project Structure

```
quantum-kernel-svm/
├── src/
│   ├── lib.rs           # Core quantum kernel library
│   └── bin/
│       ├── qksvm_train.rs    # Training pipeline
│       ├── plot_gen.rs       # SVG plot generation
│       └── readme_gen.rs     # README generation
├── results/             # JSON training results
├── plots/               # SVG visualizations
└── .github/workflows/   # CI/CD automation
```

## 📚 Theory

### Quantum Feature Map

The ZZFeatureMap encodes classical data `x` into a quantum state:

```
|φ(x)⟩ = U(x)|0⟩^⊗n

where U(x) = [H^⊗n · Rz(x) · RZZ(x)]^d
```

### Kernel Computation

The quantum kernel measures state overlap:

```
K(x, y) = |⟨φ(x)|φ(y)⟩|²

Properties:
  • K(x, x) = 1 (self-similarity)
  • K(x, y) ∈ [0, 1] (bounded)
  • K(x, y) = K(y, x) (symmetric)
```

## 🤖 Automation

This repo runs **daily at 02:00 UTC** via GitHub Actions:

1. Compute circuit depth from day of year
2. Train Quantum Kernel SVM (3 configurations)
3. Train Classical RBF SVM (3 γ values)
4. Generate comparison plots
5. Auto-commit results to repo

## 📖 References

- [Quantum Machine Learning in Feature Hilbert Spaces](https://arxiv.org/abs/1803.07128)
- [Supervised Learning with Quantum Enhanced Feature Spaces](https://arxiv.org/abs/1804.11326)
- [Machine Learning in Quantum Sciences (Cambridge, 2025)](https://www.cambridge.org/core/books/machine-learning-in-quantum-sciences/B8CD17DBEC814E98C522532BECF60BE7)

---

*Auto-generated on 2026-01-03 01:06 UTC*

**License:** MIT
