//! # QKSVM Training Binary
//!
//! Trains Quantum Kernel SVM vs Classical RBF SVM and compares results.
//!
//! ## Usage
//! ```bash
//! cargo run --bin qksvm_train -- --depth 5 --seed 12345
//! ```

use anyhow::Result;
use chrono::{Local, Datelike};
use clap::Parser;
use quantum_kernel_svm::*;
use std::fs;
use std::path::Path;

#[derive(Parser, Debug)]
#[command(name = "qksvm_train")]
#[command(about = "Train Quantum Kernel SVM vs Classical SVM")]
struct Args {
    /// Circuit depth (3-10 layers)
    #[arg(short, long, default_value_t = 5)]
    depth: usize,
    
    /// Random seed (default: based on date)
    #[arg(short, long)]
    seed: Option<u64>,
    
    /// Number of parameter sweeps per run
    #[arg(short, long, default_value_t = 3)]
    n_sweeps: usize,
    
    /// Output directory
    #[arg(short, long, default_value = "results")]
    output: String,
    
    /// Verbose output
    #[arg(short, long, default_value_t = false)]
    verbose: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    
    let today = Local::now();
    let date_str = today.format("%Y-%m-%d").to_string();
    
    // Depth variation based on day of year
    let depth = if args.depth > 0 {
        args.depth
    } else {
        let day_of_year = today.ordinal() as usize;
        (day_of_year % 8) + 3
    };
    
    // Seed based on date if not specified
    let base_seed = args.seed.unwrap_or_else(|| {
        let year = today.year() as u64;
        let month = today.month() as u64;
        let day = today.day() as u64;
        year * 10000 + month * 100 + day
    });
    
    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║         QUANTUM KERNEL SVM - Daily Training Pipeline            ║");
    println!("╠══════════════════════════════════════════════════════════════════╣");
    println!("║  Date:       {}                                         ║", date_str);
    println!("║  Depth:      {} layers                                           ║", depth);
    println!("║  Base Seed:  {}                                           ║", base_seed);
    println!("║  Sweeps:     {}                                                   ║", args.n_sweeps);
    println!("╚══════════════════════════════════════════════════════════════════╝");
    println!();
    
    // Create output directory
    fs::create_dir_all(&args.output)?;
    
    let mut all_results = Vec::new();
    let mut quantum_wins = 0;
    let mut best_quantum = 0.0_f64;
    let mut best_classic = 0.0_f64;
    
    // Parameter sweep configurations
    let entanglement_strategies = [
        EntanglementStrategy::Linear,
        EntanglementStrategy::Full,
        EntanglementStrategy::Circular,
    ];
    
    let gamma_values = [0.1, 0.5, 1.0];
    
    for sweep in 0..args.n_sweeps {
        let seed = base_seed + sweep as u64 * 1000;
        let entanglement = entanglement_strategies[sweep % entanglement_strategies.len()];
        let gamma = gamma_values[sweep % gamma_values.len()];
        
        println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
        println!("  Sweep {}/{}: {:?} entanglement, γ={:.1}", 
                 sweep + 1, args.n_sweeps, entanglement, gamma);
        println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
        
        // Load and prepare data
        let (features, labels) = load_iris_binary(seed);
        let normalized = normalize_to_pi(&features);
        
        // Train/test split (80/20)
        let n_train = (normalized.len() as f64 * 0.8) as usize;
        let train_data: Vec<Vec<f64>> = normalized[..n_train].to_vec();
        let test_data: Vec<Vec<f64>> = normalized[n_train..].to_vec();
        let train_labels: Vec<f64> = labels[..n_train].to_vec();
        let test_labels: Vec<f64> = labels[n_train..].to_vec();
        
        let train_raw: Vec<Vec<f64>> = features[..n_train].to_vec();
        let test_raw: Vec<Vec<f64>> = features[n_train..].to_vec();
        
        println!("  📊 Data: {} train, {} test samples", n_train, test_data.len());
        
        // ═══════════════════════════════════════════════════════════════════
        // QUANTUM KERNEL SVM
        // ═══════════════════════════════════════════════════════════════════
        
        println!("\n  🔮 Training Quantum Kernel SVM...");
        
        let n_qubits = 2; // 2 qubits for 4 features (pairs)
        let feature_map = ZZFeatureMap::new(n_qubits, depth)
            .with_entanglement(entanglement);
        let quantum_kernel = QuantumKernel::with_feature_map(feature_map);
        
        // Compute kernel matrices
        print!("     Computing kernel matrix... ");
        let k_train = quantum_kernel.kernel_matrix(&train_data);
        println!("✓");
        
        print!("     Computing test kernel... ");
        let k_test = quantum_kernel.kernel_matrix_test(&train_data, &test_data);
        println!("✓");
        
        // Train quantum SVM
        print!("     Training SVM... ");
        let mut qsvm = KernelSVM::new(1.0);
        qsvm.fit(&k_train, &train_labels, 1000);
        println!("✓ ({} support vectors)", qsvm.support_vectors.len());
        
        // Evaluate quantum SVM
        let q_predictions = qsvm.predict(&k_test);
        let q_scores = qsvm.predict_scores(&k_test);
        let q_accuracy = accuracy(&q_predictions, &test_labels);
        let q_roc = roc_curve(&q_scores, &test_labels);
        let q_auc = auc(&q_roc);
        let kernel_fidelity = mean_kernel_fidelity(&k_train);
        
        println!("     📈 Accuracy: {:.1}%", q_accuracy * 100.0);
        println!("     📈 AUC: {:.3}", q_auc);
        println!("     📈 Kernel Fidelity: {:.3}", kernel_fidelity);
        
        // ═══════════════════════════════════════════════════════════════════
        // CLASSICAL RBF SVM
        // ═══════════════════════════════════════════════════════════════════
        
        println!("\n  📐 Training Classical RBF SVM (γ={:.1})...", gamma);
        
        // Compute RBF kernel matrices
        print!("     Computing kernel matrix... ");
        let rbf_train = rbf_kernel_matrix(&train_raw, gamma);
        println!("✓");
        
        print!("     Computing test kernel... ");
        let rbf_test = rbf_kernel_matrix_test(&train_raw, &test_raw, gamma);
        println!("✓");
        
        // Train classical SVM
        print!("     Training SVM... ");
        let mut csvm = KernelSVM::new(1.0);
        csvm.fit(&rbf_train, &train_labels, 1000);
        println!("✓ ({} support vectors)", csvm.support_vectors.len());
        
        // Evaluate classical SVM
        let c_predictions = csvm.predict(&rbf_test);
        let c_scores = csvm.predict_scores(&rbf_test);
        let c_accuracy = accuracy(&c_predictions, &test_labels);
        let c_roc = roc_curve(&c_scores, &test_labels);
        let c_auc = auc(&c_roc);
        
        println!("     📈 Accuracy: {:.1}%", c_accuracy * 100.0);
        println!("     📈 AUC: {:.3}", c_auc);
        
        // ═══════════════════════════════════════════════════════════════════
        // COMPARISON
        // ═══════════════════════════════════════════════════════════════════
        
        let winner = if q_accuracy > c_accuracy {
            quantum_wins += 1;
            "🔮 QUANTUM"
        } else if c_accuracy > q_accuracy {
            "📐 CLASSICAL"
        } else {
            "🤝 TIE"
        };
        
        println!("\n  🏆 Winner: {} (Δ = {:.1}%)", 
                 winner, 
                 (q_accuracy - c_accuracy).abs() * 100.0);
        
        best_quantum = best_quantum.max(q_accuracy);
        best_classic = best_classic.max(c_accuracy);
        
        // Store result
        let result = TrainingResult {
            date: date_str.clone(),
            depth,
            n_qubits,
            n_train,
            n_test: test_data.len(),
            accuracy_quantum: q_accuracy,
            accuracy_classic: c_accuracy,
            auc_quantum: q_auc,
            auc_classic: c_auc,
            kernel_fidelity,
            n_support_vectors_quantum: qsvm.support_vectors.len(),
            n_support_vectors_classic: csvm.support_vectors.len(),
            training_seed: seed,
            entanglement: format!("{:?}", entanglement),
        };
        
        all_results.push(result);
        
        // Save ROC data for plotting
        let roc_path = format!("{}/roc_sweep_{}.json", args.output, sweep);
        let roc_data = serde_json::json!({
            "quantum": q_roc,
            "classic": c_roc,
            "sweep": sweep,
            "date": date_str,
        });
        fs::write(&roc_path, serde_json::to_string_pretty(&roc_data)?)?;
        
        // Save kernel matrix for heatmap
        let kernel_path = format!("{}/kernel_sweep_{}.json", args.output, sweep);
        let kernel_data: Vec<Vec<f64>> = (0..k_train.nrows())
            .map(|i| (0..k_train.ncols()).map(|j| k_train[(i, j)]).collect())
            .collect();
        let kernel_json = serde_json::json!({
            "matrix": kernel_data,
            "sweep": sweep,
            "depth": depth,
            "entanglement": format!("{:?}", entanglement),
        });
        fs::write(&kernel_path, serde_json::to_string_pretty(&kernel_json)?)?;
    }
    
    // ═══════════════════════════════════════════════════════════════════════
    // SAVE DAILY RESULTS
    // ═══════════════════════════════════════════════════════════════════════
    
    let daily_results = DailyResults {
        date: date_str.clone(),
        depth,
        runs: all_results,
        best_quantum_accuracy: best_quantum,
        best_classic_accuracy: best_classic,
        quantum_wins,
    };
    
    let result_path = format!("{}/daily_{}.json", args.output, date_str);
    fs::write(&result_path, serde_json::to_string_pretty(&daily_results)?)?;
    
    // Also save as latest.json for easy access
    let latest_path = format!("{}/latest.json", args.output);
    fs::write(&latest_path, serde_json::to_string_pretty(&daily_results)?)?;
    
    println!();
    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║                        DAILY SUMMARY                             ║");
    println!("╠══════════════════════════════════════════════════════════════════╣");
    println!("║  Best Quantum Accuracy:  {:.1}%                                  ║", best_quantum * 100.0);
    println!("║  Best Classic Accuracy:  {:.1}%                                  ║", best_classic * 100.0);
    println!("║  Quantum Wins:           {}/{}                                       ║", 
             quantum_wins, args.n_sweeps);
    println!("║                                                                  ║");
    println!("║  Results saved to: {}                               ║", result_path);
    println!("╚══════════════════════════════════════════════════════════════════╝");
    
    Ok(())
}
