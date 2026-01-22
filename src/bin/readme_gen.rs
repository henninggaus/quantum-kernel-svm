//! # README Generator
//!
//! Generates README.md with latest results and embedded plots.

use anyhow::Result;
use chrono::Local;
use serde_json::Value;
use std::fs;

fn main() -> Result<()> {
    println!("📝 Generating README.md...\n");
    
    // Load latest results
    let latest: Option<Value> = fs::read_to_string("results/latest.json")
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    
    let mut readme = String::new();
    
    // Header
    readme.push_str("# 🔮 Quantum Kernel SVM - Daily Benchmark\n\n");
    readme.push_str("> Automated daily comparison of Quantum Kernel SVM vs Classical RBF SVM\n\n");
    
    // Badges
    readme.push_str("![Daily Training](https://github.com/username/quantum-kernel-svm/actions/workflows/daily-qksvm.yml/badge.svg)\n");
    readme.push_str("![Rust](https://img.shields.io/badge/rust-1.70+-orange.svg)\n");
    readme.push_str("![License](https://img.shields.io/badge/license-MIT-blue.svg)\n\n");
    
    // Latest Results Box
    if let Some(ref results) = latest {
        let date = results["date"].as_str().unwrap_or("Unknown");
        let depth = results["depth"].as_u64().unwrap_or(0);
        let q_acc = results["best_quantum_accuracy"].as_f64().unwrap_or(0.0) * 100.0;
        let c_acc = results["best_classic_accuracy"].as_f64().unwrap_or(0.0) * 100.0;
        let q_wins = results["quantum_wins"].as_u64().unwrap_or(0);
        let total = results["runs"].as_array().map(|a| a.len()).unwrap_or(0);
        
        readme.push_str("## 📊 Latest Results\n\n");
        readme.push_str("```\n");
        readme.push_str(&format!("┌─────────────────────────────────────────────────┐\n"));
        readme.push_str(&format!("│  Date: {}                              │\n", date));
        readme.push_str(&format!("│  Circuit Depth: {} layers                        │\n", depth));
        readme.push_str(&format!("├─────────────────────────────────────────────────┤\n"));
        readme.push_str(&format!("│  🔮 Quantum Best:    {:.1}%                       │\n", q_acc));
        readme.push_str(&format!("│  📐 Classical Best:  {:.1}%                       │\n", c_acc));
        readme.push_str(&format!("│  🏆 Quantum Wins:    {}/{}                          │\n", q_wins, total));
        readme.push_str(&format!("└─────────────────────────────────────────────────┘\n"));
        readme.push_str("```\n\n");
    }
    
    // What is this?
    readme.push_str("## 🧠 What is Quantum Kernel SVM?\n\n");
    readme.push_str("This project implements a **Quantum Kernel** approach to Support Vector Machines:\n\n");
    readme.push_str("```\n");
    readme.push_str("Classical Data → Quantum Feature Map → Quantum State → Kernel → SVM\n");
    readme.push_str("    [x₁...xₙ]       U(x)              |φ(x)⟩         K(xᵢ,xⱼ)    y\n");
    readme.push_str("```\n\n");
    readme.push_str("### Key Concepts\n\n");
    readme.push_str("1. **ZZFeatureMap**: Encodes classical data into quantum states using:\n");
    readme.push_str("   - Hadamard gates for superposition\n");
    readme.push_str("   - Rz rotations parameterized by data\n");
    readme.push_str("   - RZZ entangling gates for feature interactions\n\n");
    readme.push_str("2. **Quantum Kernel**: `K(x,y) = |⟨φ(x)|φ(y)⟩|²`\n");
    readme.push_str("   - Measures overlap between quantum-encoded states\n");
    readme.push_str("   - Captures non-linear feature relationships\n\n");
    readme.push_str("3. **Daily Variation**:\n");
    readme.push_str("   - Circuit depth: `(day_of_year % 8) + 3` layers\n");
    readme.push_str("   - Data split seed varies daily\n");
    readme.push_str("   - 3 entanglement strategies tested per day\n\n");
    
    // Plots
    readme.push_str("## 📈 Visualizations\n\n");
    readme.push_str("### ROC Curve Comparison\n");
    readme.push_str("![ROC Curve](plots/roc_curve.svg)\n\n");
    readme.push_str("### Quantum Kernel Matrix\n");
    readme.push_str("![Kernel Heatmap](plots/kernel_heatmap.svg)\n\n");
    readme.push_str("### Accuracy by Sweep\n");
    readme.push_str("![Accuracy](plots/accuracy_comparison.svg)\n\n");
    
    // Circuit Diagram
    readme.push_str("## 🔬 Circuit Architecture\n\n");
    readme.push_str("```\n");
    readme.push_str("ZZFeatureMap (depth=d, 2 qubits):\n");
    readme.push_str("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    readme.push_str("\n");
    readme.push_str("     ┌───┐┌────────┐     ┌───┐┌────────┐\n");
    readme.push_str("q₀: ─┤ H ├┤ Rz(x₀) ├──●──┤ H ├┤ Rz(x₀) ├──●── ...\n");
    readme.push_str("     └───┘└────────┘  │  └───┘└────────┘  │\n");
    readme.push_str("                    ┌─┴─┐              ┌─┴─┐\n");
    readme.push_str("q₁: ─┤ H ├┤ Rz(x₁) ├┤RZZ├─┤ H ├┤ Rz(x₁) ├┤RZZ├ ...\n");
    readme.push_str("     └───┘└────────┘└───┘ └───┘└────────┘└───┘\n");
    readme.push_str("\n");
    readme.push_str("RZZ angle: θ = 2(π - xᵢ)(π - xⱼ)\n");
    readme.push_str("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    readme.push_str("```\n\n");
    
    // Installation
    readme.push_str("## 🚀 Quick Start\n\n");
    readme.push_str("```bash\n");
    readme.push_str("# Clone\n");
    readme.push_str("git clone https://github.com/username/quantum-kernel-svm\n");
    readme.push_str("cd quantum-kernel-svm\n\n");
    readme.push_str("# Build\n");
    readme.push_str("cargo build --release\n\n");
    readme.push_str("# Train (with custom depth)\n");
    readme.push_str("cargo run --release --bin qksvm_train -- --depth 5\n\n");
    readme.push_str("# Generate plots\n");
    readme.push_str("cargo run --release --bin plot_gen\n");
    readme.push_str("```\n\n");
    
    // CLI Options
    readme.push_str("## ⚙️ CLI Options\n\n");
    readme.push_str("```\n");
    readme.push_str("qksvm_train\n");
    readme.push_str("  -d, --depth <DEPTH>     Circuit depth (3-10) [default: auto]\n");
    readme.push_str("  -s, --seed <SEED>       Random seed [default: date-based]\n");
    readme.push_str("  -n, --n-sweeps <N>      Parameter sweeps [default: 3]\n");
    readme.push_str("  -o, --output <DIR>      Output directory [default: results]\n");
    readme.push_str("  -v, --verbose           Verbose output\n");
    readme.push_str("```\n\n");
    
    // Project Structure
    readme.push_str("## 📁 Project Structure\n\n");
    readme.push_str("```\n");
    readme.push_str("quantum-kernel-svm/\n");
    readme.push_str("├── src/\n");
    readme.push_str("│   ├── lib.rs           # Core quantum kernel library\n");
    readme.push_str("│   └── bin/\n");
    readme.push_str("│       ├── qksvm_train.rs    # Training pipeline\n");
    readme.push_str("│       ├── plot_gen.rs       # SVG plot generation\n");
    readme.push_str("│       └── readme_gen.rs     # README generation\n");
    readme.push_str("├── results/             # JSON training results\n");
    readme.push_str("├── plots/               # SVG visualizations\n");
    readme.push_str("└── .github/workflows/   # CI/CD automation\n");
    readme.push_str("```\n\n");
    
    // Theory
    readme.push_str("## 📚 Theory\n\n");
    readme.push_str("### Quantum Feature Map\n\n");
    readme.push_str("The ZZFeatureMap encodes classical data `x` into a quantum state:\n\n");
    readme.push_str("```\n");
    readme.push_str("|φ(x)⟩ = U(x)|0⟩^⊗n\n");
    readme.push_str("\n");
    readme.push_str("where U(x) = [H^⊗n · Rz(x) · RZZ(x)]^d\n");
    readme.push_str("```\n\n");
    readme.push_str("### Kernel Computation\n\n");
    readme.push_str("The quantum kernel measures state overlap:\n\n");
    readme.push_str("```\n");
    readme.push_str("K(x, y) = |⟨φ(x)|φ(y)⟩|²\n");
    readme.push_str("\n");
    readme.push_str("Properties:\n");
    readme.push_str("  • K(x, x) = 1 (self-similarity)\n");
    readme.push_str("  • K(x, y) ∈ [0, 1] (bounded)\n");
    readme.push_str("  • K(x, y) = K(y, x) (symmetric)\n");
    readme.push_str("```\n\n");
    
    // GitHub Actions info
    readme.push_str("## 🤖 Automation\n\n");
    readme.push_str("This repo runs **daily at 02:00 UTC** via GitHub Actions:\n\n");
    readme.push_str("1. Compute circuit depth from day of year\n");
    readme.push_str("2. Train Quantum Kernel SVM (3 configurations)\n");
    readme.push_str("3. Train Classical RBF SVM (3 γ values)\n");
    readme.push_str("4. Generate comparison plots\n");
    readme.push_str("5. Auto-commit results to repo\n\n");
    
    // References
    readme.push_str("## 📖 References\n\n");
    readme.push_str("- [Quantum Machine Learning in Feature Hilbert Spaces](https://arxiv.org/abs/1803.07128)\n");
    readme.push_str("- [Supervised Learning with Quantum Enhanced Feature Spaces](https://arxiv.org/abs/1804.11326)\n");
    readme.push_str("- [Machine Learning in Quantum Sciences (Cambridge, 2025)](https://www.cambridge.org/core/books/machine-learning-in-quantum-sciences/B8CD17DBEC814E98C522532BECF60BE7)\n\n");
    
    // Footer
    let now = Local::now();
    readme.push_str("---\n\n");
    readme.push_str(&format!("*Auto-generated on {}*\n", now.format("%Y-%m-%d %H:%M UTC")));
    readme.push_str("\n**License:** MIT\n");
    
    // Write README
    fs::write("README.md", &readme)?;
    
    println!("✅ README.md generated successfully!");
    
    Ok(())
}
