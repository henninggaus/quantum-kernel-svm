//! # Quantum Kernel SVM Library
//!
//! Implementation of Quantum Feature Maps and Kernel Methods for SVM classification.
//! Uses ZZFeatureMap encoding with parameterized quantum circuits.
//!
//! ## Architecture
//! ```text
//! Classical Data → Feature Map → Quantum State → Kernel Matrix → SVM
//!     [x₁...xₙ]      U(x)          |φ(x)⟩         K(xᵢ,xⱼ)      y
//! ```

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Complex number type alias
pub type C64 = Complex64;

/// Quantum state vector (2^n_qubits amplitudes)
pub type StateVector = DVector<C64>;

// ============================================================================
// QUANTUM GATES
// ============================================================================

/// Single-qubit rotation around X axis: Rx(θ)
pub fn rx(theta: f64) -> DMatrix<C64> {
    let c = (theta / 2.0).cos();
    let s = (theta / 2.0).sin();
    DMatrix::from_row_slice(2, 2, &[
        C64::new(c, 0.0),      C64::new(0.0, -s),
        C64::new(0.0, -s),     C64::new(c, 0.0),
    ])
}

/// Single-qubit rotation around Y axis: Ry(θ)
pub fn ry(theta: f64) -> DMatrix<C64> {
    let c = (theta / 2.0).cos();
    let s = (theta / 2.0).sin();
    DMatrix::from_row_slice(2, 2, &[
        C64::new(c, 0.0),      C64::new(-s, 0.0),
        C64::new(s, 0.0),      C64::new(c, 0.0),
    ])
}

/// Single-qubit rotation around Z axis: Rz(θ)
pub fn rz(theta: f64) -> DMatrix<C64> {
    let half = theta / 2.0;
    DMatrix::from_row_slice(2, 2, &[
        C64::new(half.cos(), -half.sin()),  C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),                 C64::new(half.cos(), half.sin()),
    ])
}

/// Hadamard gate
pub fn hadamard() -> DMatrix<C64> {
    let h = 1.0 / 2.0_f64.sqrt();
    DMatrix::from_row_slice(2, 2, &[
        C64::new(h, 0.0),   C64::new(h, 0.0),
        C64::new(h, 0.0),   C64::new(-h, 0.0),
    ])
}

/// CNOT gate (2-qubit)
pub fn cnot() -> DMatrix<C64> {
    DMatrix::from_row_slice(4, 4, &[
        C64::new(1.0, 0.0), C64::new(0.0, 0.0), C64::new(0.0, 0.0), C64::new(0.0, 0.0),
        C64::new(0.0, 0.0), C64::new(1.0, 0.0), C64::new(0.0, 0.0), C64::new(0.0, 0.0),
        C64::new(0.0, 0.0), C64::new(0.0, 0.0), C64::new(0.0, 0.0), C64::new(1.0, 0.0),
        C64::new(0.0, 0.0), C64::new(0.0, 0.0), C64::new(1.0, 0.0), C64::new(0.0, 0.0),
    ])
}

/// CZ gate (2-qubit) - Controlled-Z
pub fn cz() -> DMatrix<C64> {
    DMatrix::from_row_slice(4, 4, &[
        C64::new(1.0, 0.0),  C64::new(0.0, 0.0),  C64::new(0.0, 0.0),  C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),  C64::new(1.0, 0.0),  C64::new(0.0, 0.0),  C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),  C64::new(0.0, 0.0),  C64::new(1.0, 0.0),  C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),  C64::new(0.0, 0.0),  C64::new(0.0, 0.0),  C64::new(-1.0, 0.0),
    ])
}

/// RZZ gate: exp(-i θ/2 ZZ)
pub fn rzz(theta: f64) -> DMatrix<C64> {
    let half = theta / 2.0;
    let pos = C64::new(half.cos(), half.sin());
    let neg = C64::new(half.cos(), -half.sin());
    DMatrix::from_row_slice(4, 4, &[
        neg,                 C64::new(0.0, 0.0), C64::new(0.0, 0.0), C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),  pos,                C64::new(0.0, 0.0), C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),  C64::new(0.0, 0.0), pos,                C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),  C64::new(0.0, 0.0), C64::new(0.0, 0.0), neg,
    ])
}

// ============================================================================
// QUANTUM CIRCUIT OPERATIONS
// ============================================================================

/// Tensor product (Kronecker product) of two matrices
pub fn tensor_product(a: &DMatrix<C64>, b: &DMatrix<C64>) -> DMatrix<C64> {
    let (m, n) = (a.nrows(), a.ncols());
    let (p, q) = (b.nrows(), b.ncols());
    let mut result = DMatrix::zeros(m * p, n * q);
    
    for i in 0..m {
        for j in 0..n {
            let block = b * a[(i, j)];
            for bi in 0..p {
                for bj in 0..q {
                    result[(i * p + bi, j * q + bj)] = block[(bi, bj)];
                }
            }
        }
    }
    result
}

/// Identity matrix of size 2^n
pub fn identity(n_qubits: usize) -> DMatrix<C64> {
    let dim = 1 << n_qubits;
    DMatrix::identity(dim, dim)
}

/// Apply single-qubit gate to specific qubit in n-qubit system
pub fn apply_single_gate(gate: &DMatrix<C64>, qubit: usize, n_qubits: usize) -> DMatrix<C64> {
    let mut result = if qubit == 0 {
        gate.clone()
    } else {
        identity(1)
    };
    
    for q in 1..n_qubits {
        let next = if q == qubit { gate.clone() } else { identity(1) };
        result = tensor_product(&result, &next);
    }
    result
}

/// Apply two-qubit gate to adjacent qubits
pub fn apply_two_qubit_gate(gate: &DMatrix<C64>, qubit1: usize, qubit2: usize, n_qubits: usize) -> DMatrix<C64> {
    assert!(qubit1 < qubit2);
    assert!(qubit2 < n_qubits);
    
    // For simplicity, handle adjacent qubits
    if qubit2 == qubit1 + 1 {
        let mut result = if qubit1 == 0 {
            gate.clone()
        } else {
            identity(1)
        };
        
        let mut current_qubit = if qubit1 == 0 { 2 } else { 1 };
        
        while current_qubit < n_qubits {
            let next = if current_qubit == qubit1 {
                current_qubit += 2;
                gate.clone()
            } else {
                current_qubit += 1;
                identity(1)
            };
            result = tensor_product(&result, &next);
        }
        result
    } else {
        // Non-adjacent: use SWAP decomposition (simplified)
        // For now, just handle adjacent case
        panic!("Non-adjacent qubits not yet implemented");
    }
}

// ============================================================================
// ZZ FEATURE MAP
// ============================================================================

/// ZZFeatureMap: Encodes classical data into quantum state
/// 
/// Circuit structure per layer:
/// ```text
/// |0⟩ ─[H]─[Rz(x₀)]─[Rz(x₁)]─●───────
///                            │
/// |0⟩ ─[H]─[Rz(x₂)]─[Rz(x₃)]─●─[RZZ]─
/// ```
pub struct ZZFeatureMap {
    pub n_qubits: usize,
    pub depth: usize,
    pub entanglement: EntanglementStrategy,
}

#[derive(Clone, Copy, Debug)]
pub enum EntanglementStrategy {
    Linear,
    Full,
    Circular,
}

impl ZZFeatureMap {
    pub fn new(n_qubits: usize, depth: usize) -> Self {
        Self {
            n_qubits,
            depth,
            entanglement: EntanglementStrategy::Linear,
        }
    }
    
    pub fn with_entanglement(mut self, strategy: EntanglementStrategy) -> Self {
        self.entanglement = strategy;
        self
    }
    
    /// Encode classical data vector into quantum state
    pub fn encode(&self, data: &[f64]) -> StateVector {
        let dim = 1 << self.n_qubits;
        
        // Start with |0...0⟩
        let mut state = StateVector::zeros(dim);
        state[0] = C64::new(1.0, 0.0);
        
        for _layer in 0..self.depth {
            // Hadamard layer
            for q in 0..self.n_qubits {
                let h_full = apply_single_gate(&hadamard(), q, self.n_qubits);
                state = &h_full * &state;
            }
            
            // Single-qubit rotation layer: Rz(2 * x_i)
            for q in 0..self.n_qubits {
                let angle = if q < data.len() { 2.0 * data[q] } else { 0.0 };
                let rz_gate = rz(angle);
                let rz_full = apply_single_gate(&rz_gate, q, self.n_qubits);
                state = &rz_full * &state;
            }
            
            // Entangling layer: RZZ gates
            match self.entanglement {
                EntanglementStrategy::Linear => {
                    for q in 0..(self.n_qubits - 1) {
                        let angle = self.compute_zz_angle(data, q, q + 1);
                        state = self.apply_rzz_gate(&state, q, q + 1, angle);
                    }
                }
                EntanglementStrategy::Circular => {
                    for q in 0..self.n_qubits {
                        let q2 = (q + 1) % self.n_qubits;
                        if q < q2 {
                            let angle = self.compute_zz_angle(data, q, q2);
                            state = self.apply_rzz_gate(&state, q, q2, angle);
                        }
                    }
                }
                EntanglementStrategy::Full => {
                    for q1 in 0..self.n_qubits {
                        for q2 in (q1 + 1)..self.n_qubits {
                            if q2 == q1 + 1 {
                                let angle = self.compute_zz_angle(data, q1, q2);
                                state = self.apply_rzz_gate(&state, q1, q2, angle);
                            }
                        }
                    }
                }
            }
        }
        
        state
    }
    
    /// Compute ZZ interaction angle: (π - x_i)(π - x_j)
    fn compute_zz_angle(&self, data: &[f64], i: usize, j: usize) -> f64 {
        let x_i = if i < data.len() { data[i] } else { 0.0 };
        let x_j = if j < data.len() { data[j] } else { 0.0 };
        2.0 * (PI - x_i) * (PI - x_j)
    }
    
    /// Apply RZZ gate between two adjacent qubits
    fn apply_rzz_gate(&self, state: &StateVector, q1: usize, q2: usize, theta: f64) -> StateVector {
        if q2 != q1 + 1 {
            return state.clone(); // Skip non-adjacent for now
        }
        
        let dim = state.len();
        let mut new_state = state.clone();
        
        // RZZ acts on computational basis as exp(-i θ/2 Z⊗Z)
        // |00⟩ → e^{-iθ/2} |00⟩
        // |01⟩ → e^{+iθ/2} |01⟩
        // |10⟩ → e^{+iθ/2} |10⟩
        // |11⟩ → e^{-iθ/2} |11⟩
        
        let phase_same = C64::new((theta / 2.0).cos(), -(theta / 2.0).sin());
        let phase_diff = C64::new((theta / 2.0).cos(), (theta / 2.0).sin());
        
        for idx in 0..dim {
            let bit_q1 = (idx >> (self.n_qubits - 1 - q1)) & 1;
            let bit_q2 = (idx >> (self.n_qubits - 1 - q2)) & 1;
            
            let phase = if bit_q1 == bit_q2 { phase_same } else { phase_diff };
            new_state[idx] *= phase;
        }
        
        new_state
    }
}

// ============================================================================
// QUANTUM KERNEL
// ============================================================================

/// Quantum Kernel: K(x, y) = |⟨φ(x)|φ(y)⟩|²
pub struct QuantumKernel {
    pub feature_map: ZZFeatureMap,
}

impl QuantumKernel {
    pub fn new(n_qubits: usize, depth: usize) -> Self {
        Self {
            feature_map: ZZFeatureMap::new(n_qubits, depth),
        }
    }
    
    pub fn with_feature_map(feature_map: ZZFeatureMap) -> Self {
        Self { feature_map }
    }
    
    /// Compute fidelity between two quantum states: |⟨ψ|φ⟩|²
    pub fn fidelity(state1: &StateVector, state2: &StateVector) -> f64 {
        let inner: C64 = state1.iter()
            .zip(state2.iter())
            .map(|(a, b)| a.conj() * b)
            .sum();
        inner.norm_sqr()
    }
    
    /// Compute kernel value K(x, y) = |⟨φ(x)|φ(y)⟩|²
    pub fn kernel(&self, x: &[f64], y: &[f64]) -> f64 {
        let state_x = self.feature_map.encode(x);
        let state_y = self.feature_map.encode(y);
        Self::fidelity(&state_x, &state_y)
    }
    
    /// Compute full kernel matrix for dataset
    pub fn kernel_matrix(&self, data: &[Vec<f64>]) -> DMatrix<f64> {
        let n = data.len();
        let mut matrix = DMatrix::zeros(n, n);
        
        // Pre-compute all encoded states
        let states: Vec<StateVector> = data.iter()
            .map(|x| self.feature_map.encode(x))
            .collect();
        
        // Compute kernel matrix (symmetric)
        for i in 0..n {
            matrix[(i, i)] = 1.0; // K(x, x) = 1
            for j in (i + 1)..n {
                let k_ij = Self::fidelity(&states[i], &states[j]);
                matrix[(i, j)] = k_ij;
                matrix[(j, i)] = k_ij;
            }
        }
        
        matrix
    }
    
    /// Compute kernel matrix between train and test data
    pub fn kernel_matrix_test(&self, train: &[Vec<f64>], test: &[Vec<f64>]) -> DMatrix<f64> {
        let n_train = train.len();
        let n_test = test.len();
        let mut matrix = DMatrix::zeros(n_test, n_train);
        
        let train_states: Vec<StateVector> = train.iter()
            .map(|x| self.feature_map.encode(x))
            .collect();
        let test_states: Vec<StateVector> = test.iter()
            .map(|x| self.feature_map.encode(x))
            .collect();
        
        for i in 0..n_test {
            for j in 0..n_train {
                matrix[(i, j)] = Self::fidelity(&test_states[i], &train_states[j]);
            }
        }
        
        matrix
    }
}

// ============================================================================
// SVM WITH PRECOMPUTED KERNEL
// ============================================================================

/// Simple SVM with precomputed kernel using SMO-like optimization
pub struct KernelSVM {
    pub alphas: Vec<f64>,
    pub support_vectors: Vec<usize>,
    pub bias: f64,
    pub c: f64,
    pub labels: Vec<f64>,
}

impl KernelSVM {
    pub fn new(c: f64) -> Self {
        Self {
            alphas: Vec::new(),
            support_vectors: Vec::new(),
            bias: 0.0,
            c,
            labels: Vec::new(),
        }
    }
    
    /// Train SVM with precomputed kernel matrix
    /// Uses simplified SMO algorithm
    pub fn fit(&mut self, kernel_matrix: &DMatrix<f64>, labels: &[f64], max_iter: usize) {
        let n = labels.len();
        self.labels = labels.to_vec();
        self.alphas = vec![0.0; n];
        self.bias = 0.0;
        
        let tol = 1e-3;
        
        for _iter in 0..max_iter {
            let mut num_changed = 0;
            
            for i in 0..n {
                let e_i = self.decision_value(kernel_matrix, i) - labels[i];
                
                if (labels[i] * e_i < -tol && self.alphas[i] < self.c)
                    || (labels[i] * e_i > tol && self.alphas[i] > 0.0)
                {
                    // Select j randomly (simplified)
                    let j = (i + 1) % n;
                    let e_j = self.decision_value(kernel_matrix, j) - labels[j];
                    
                    let alpha_i_old = self.alphas[i];
                    let alpha_j_old = self.alphas[j];
                    
                    // Compute bounds
                    let (l, h) = if labels[i] != labels[j] {
                        (
                            (self.alphas[j] - self.alphas[i]).max(0.0),
                            (self.c + self.alphas[j] - self.alphas[i]).min(self.c),
                        )
                    } else {
                        (
                            (self.alphas[i] + self.alphas[j] - self.c).max(0.0),
                            (self.alphas[i] + self.alphas[j]).min(self.c),
                        )
                    };
                    
                    if (l - h).abs() < 1e-10 {
                        continue;
                    }
                    
                    // Compute eta
                    let eta = 2.0 * kernel_matrix[(i, j)] 
                            - kernel_matrix[(i, i)] 
                            - kernel_matrix[(j, j)];
                    
                    if eta >= 0.0 {
                        continue;
                    }
                    
                    // Update alpha_j
                    self.alphas[j] -= labels[j] * (e_i - e_j) / eta;
                    self.alphas[j] = self.alphas[j].max(l).min(h);
                    
                    if (self.alphas[j] - alpha_j_old).abs() < 1e-5 {
                        continue;
                    }
                    
                    // Update alpha_i
                    self.alphas[i] += labels[i] * labels[j] * (alpha_j_old - self.alphas[j]);
                    
                    // Update bias
                    let b1 = self.bias - e_i
                           - labels[i] * (self.alphas[i] - alpha_i_old) * kernel_matrix[(i, i)]
                           - labels[j] * (self.alphas[j] - alpha_j_old) * kernel_matrix[(i, j)];
                    let b2 = self.bias - e_j
                           - labels[i] * (self.alphas[i] - alpha_i_old) * kernel_matrix[(i, j)]
                           - labels[j] * (self.alphas[j] - alpha_j_old) * kernel_matrix[(j, j)];
                    
                    self.bias = if self.alphas[i] > 0.0 && self.alphas[i] < self.c {
                        b1
                    } else if self.alphas[j] > 0.0 && self.alphas[j] < self.c {
                        b2
                    } else {
                        (b1 + b2) / 2.0
                    };
                    
                    num_changed += 1;
                }
            }
            
            if num_changed == 0 {
                break;
            }
        }
        
        // Store support vectors
        self.support_vectors = self.alphas.iter()
            .enumerate()
            .filter(|(_, &a)| a > 1e-5)
            .map(|(i, _)| i)
            .collect();
    }
    
    fn decision_value(&self, kernel_matrix: &DMatrix<f64>, i: usize) -> f64 {
        let mut sum = 0.0;
        for j in 0..self.alphas.len() {
            sum += self.alphas[j] * self.labels[j] * kernel_matrix[(j, i)];
        }
        sum + self.bias
    }
    
    /// Predict using test kernel matrix (K_test: n_test x n_train)
    pub fn predict(&self, test_kernel: &DMatrix<f64>) -> Vec<f64> {
        let n_test = test_kernel.nrows();
        let mut predictions = Vec::with_capacity(n_test);
        
        for i in 0..n_test {
            let mut sum = 0.0;
            for j in 0..self.alphas.len() {
                sum += self.alphas[j] * self.labels[j] * test_kernel[(i, j)];
            }
            predictions.push(if sum + self.bias >= 0.0 { 1.0 } else { -1.0 });
        }
        
        predictions
    }
    
    /// Predict decision values (for ROC curve)
    pub fn predict_scores(&self, test_kernel: &DMatrix<f64>) -> Vec<f64> {
        let n_test = test_kernel.nrows();
        let mut scores = Vec::with_capacity(n_test);
        
        for i in 0..n_test {
            let mut sum = 0.0;
            for j in 0..self.alphas.len() {
                sum += self.alphas[j] * self.labels[j] * test_kernel[(i, j)];
            }
            scores.push(sum + self.bias);
        }
        
        scores
    }
}

// ============================================================================
// CLASSICAL RBF KERNEL SVM (for comparison)
// ============================================================================

/// RBF (Gaussian) Kernel: K(x, y) = exp(-γ ||x - y||²)
pub fn rbf_kernel_matrix(data: &[Vec<f64>], gamma: f64) -> DMatrix<f64> {
    let n = data.len();
    let mut matrix = DMatrix::zeros(n, n);
    
    for i in 0..n {
        matrix[(i, i)] = 1.0;
        for j in (i + 1)..n {
            let diff_sq: f64 = data[i].iter()
                .zip(data[j].iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            let k = (-gamma * diff_sq).exp();
            matrix[(i, j)] = k;
            matrix[(j, i)] = k;
        }
    }
    
    matrix
}

pub fn rbf_kernel_matrix_test(train: &[Vec<f64>], test: &[Vec<f64>], gamma: f64) -> DMatrix<f64> {
    let n_train = train.len();
    let n_test = test.len();
    let mut matrix = DMatrix::zeros(n_test, n_train);
    
    for i in 0..n_test {
        for j in 0..n_train {
            let diff_sq: f64 = test[i].iter()
                .zip(train[j].iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            matrix[(i, j)] = (-gamma * diff_sq).exp();
        }
    }
    
    matrix
}

// ============================================================================
// DATASETS
// ============================================================================

/// Iris dataset (simplified: Setosa vs Versicolor, 4 features)
pub fn load_iris_binary(seed: u64) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    
    // Iris data: sepal_length, sepal_width, petal_length, petal_width
    // Setosa (label -1)
    let setosa = vec![
        vec![5.1, 3.5, 1.4, 0.2], vec![4.9, 3.0, 1.4, 0.2], vec![4.7, 3.2, 1.3, 0.2],
        vec![4.6, 3.1, 1.5, 0.2], vec![5.0, 3.6, 1.4, 0.2], vec![5.4, 3.9, 1.7, 0.4],
        vec![4.6, 3.4, 1.4, 0.3], vec![5.0, 3.4, 1.5, 0.2], vec![4.4, 2.9, 1.4, 0.2],
        vec![4.9, 3.1, 1.5, 0.1], vec![5.4, 3.7, 1.5, 0.2], vec![4.8, 3.4, 1.6, 0.2],
        vec![4.8, 3.0, 1.4, 0.1], vec![4.3, 3.0, 1.1, 0.1], vec![5.8, 4.0, 1.2, 0.2],
        vec![5.7, 4.4, 1.5, 0.4], vec![5.4, 3.9, 1.3, 0.4], vec![5.1, 3.5, 1.4, 0.3],
        vec![5.7, 3.8, 1.7, 0.3], vec![5.1, 3.8, 1.5, 0.3],
    ];
    
    // Versicolor (label +1)
    let versicolor = vec![
        vec![7.0, 3.2, 4.7, 1.4], vec![6.4, 3.2, 4.5, 1.5], vec![6.9, 3.1, 4.9, 1.5],
        vec![5.5, 2.3, 4.0, 1.3], vec![6.5, 2.8, 4.6, 1.5], vec![5.7, 2.8, 4.5, 1.3],
        vec![6.3, 3.3, 4.7, 1.6], vec![4.9, 2.4, 3.3, 1.0], vec![6.6, 2.9, 4.6, 1.3],
        vec![5.2, 2.7, 3.9, 1.4], vec![5.0, 2.0, 3.5, 1.0], vec![5.9, 3.0, 4.2, 1.5],
        vec![6.0, 2.2, 4.0, 1.0], vec![6.1, 2.9, 4.7, 1.4], vec![5.6, 2.9, 3.6, 1.3],
        vec![6.7, 3.1, 4.4, 1.4], vec![5.6, 3.0, 4.5, 1.5], vec![5.8, 2.7, 4.1, 1.0],
        vec![6.2, 2.2, 4.5, 1.5], vec![5.6, 2.5, 3.9, 1.1],
    ];
    
    let mut data: Vec<(Vec<f64>, f64)> = setosa.into_iter()
        .map(|x| (x, -1.0))
        .chain(versicolor.into_iter().map(|x| (x, 1.0)))
        .collect();
    
    data.shuffle(&mut rng);
    
    let features: Vec<Vec<f64>> = data.iter().map(|(x, _)| x.clone()).collect();
    let labels: Vec<f64> = data.iter().map(|(_, y)| *y).collect();
    
    (features, labels)
}

/// Normalize data to [0, π] range (for quantum encoding)
pub fn normalize_to_pi(data: &[Vec<f64>]) -> Vec<Vec<f64>> {
    if data.is_empty() {
        return Vec::new();
    }
    
    let n_features = data[0].len();
    let mut mins = vec![f64::INFINITY; n_features];
    let mut maxs = vec![f64::NEG_INFINITY; n_features];
    
    for sample in data {
        for (i, &val) in sample.iter().enumerate() {
            mins[i] = mins[i].min(val);
            maxs[i] = maxs[i].max(val);
        }
    }
    
    data.iter()
        .map(|sample| {
            sample.iter()
                .enumerate()
                .map(|(i, &val)| {
                    let range = maxs[i] - mins[i];
                    if range.abs() < 1e-10 {
                        PI / 2.0
                    } else {
                        ((val - mins[i]) / range) * PI
                    }
                })
                .collect()
        })
        .collect()
}

// ============================================================================
// METRICS
// ============================================================================

/// Calculate accuracy
pub fn accuracy(predictions: &[f64], labels: &[f64]) -> f64 {
    let correct: usize = predictions.iter()
        .zip(labels.iter())
        .filter(|(p, l)| (p.signum() - l.signum()).abs() < 0.5)
        .count();
    correct as f64 / labels.len() as f64
}

/// Calculate mean kernel fidelity (diagonal = 1, we want off-diagonal mean)
pub fn mean_kernel_fidelity(kernel: &DMatrix<f64>) -> f64 {
    let n = kernel.nrows();
    if n < 2 {
        return 1.0;
    }
    
    let mut sum = 0.0;
    let mut count = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            sum += kernel[(i, j)];
            count += 1;
        }
    }
    sum / count as f64
}

/// ROC curve data points
pub fn roc_curve(scores: &[f64], labels: &[f64]) -> Vec<(f64, f64)> {
    let mut data: Vec<(f64, f64)> = scores.iter()
        .cloned()
        .zip(labels.iter().cloned())
        .collect();
    data.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    
    let n_pos = labels.iter().filter(|&&l| l > 0.0).count() as f64;
    let n_neg = labels.iter().filter(|&&l| l < 0.0).count() as f64;
    
    let mut points = vec![(0.0, 0.0)];
    let mut tp = 0.0;
    let mut fp = 0.0;
    
    for (_, label) in &data {
        if *label > 0.0 {
            tp += 1.0;
        } else {
            fp += 1.0;
        }
        let tpr = if n_pos > 0.0 { tp / n_pos } else { 0.0 };
        let fpr = if n_neg > 0.0 { fp / n_neg } else { 0.0 };
        points.push((fpr, tpr));
    }
    
    points
}

/// Calculate AUC from ROC points
pub fn auc(roc_points: &[(f64, f64)]) -> f64 {
    let mut area = 0.0;
    for i in 1..roc_points.len() {
        let (x0, y0) = roc_points[i - 1];
        let (x1, y1) = roc_points[i];
        area += (x1 - x0) * (y0 + y1) / 2.0;
    }
    area
}

// ============================================================================
// RESULTS
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingResult {
    pub date: String,
    pub depth: usize,
    pub n_qubits: usize,
    pub n_train: usize,
    pub n_test: usize,
    pub accuracy_quantum: f64,
    pub accuracy_classic: f64,
    pub auc_quantum: f64,
    pub auc_classic: f64,
    pub kernel_fidelity: f64,
    pub n_support_vectors_quantum: usize,
    pub n_support_vectors_classic: usize,
    pub training_seed: u64,
    pub entanglement: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DailyResults {
    pub date: String,
    pub depth: usize,
    pub runs: Vec<TrainingResult>,
    pub best_quantum_accuracy: f64,
    pub best_classic_accuracy: f64,
    pub quantum_wins: usize,
}

// ============================================================================
// TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    
    #[test]
    fn test_hadamard_creates_superposition() {
        let h = hadamard();
        let zero = DVector::from_vec(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
        let result = &h * &zero;
        
        let expected = 1.0 / 2.0_f64.sqrt();
        assert_relative_eq!(result[0].re, expected, epsilon = 1e-10);
        assert_relative_eq!(result[1].re, expected, epsilon = 1e-10);
    }
    
    #[test]
    fn test_quantum_kernel_self_fidelity() {
        let kernel = QuantumKernel::new(2, 2);
        let x = vec![0.5, 0.3, 0.8, 0.2];
        
        let k_xx = kernel.kernel(&x, &x);
        assert_relative_eq!(k_xx, 1.0, epsilon = 1e-6);
    }
    
    #[test]
    fn test_kernel_matrix_symmetric() {
        let kernel = QuantumKernel::new(2, 1);
        let data = vec![
            vec![0.1, 0.2],
            vec![0.5, 0.6],
            vec![0.9, 0.1],
        ];
        
        let matrix = kernel.kernel_matrix(&data);
        
        for i in 0..3 {
            for j in 0..3 {
                assert_relative_eq!(matrix[(i, j)], matrix[(j, i)], epsilon = 1e-10);
            }
        }
    }
    
    #[test]
    fn test_rbf_kernel() {
        let data = vec![
            vec![0.0, 0.0],
            vec![1.0, 1.0],
        ];
        
        let gamma = 0.5;
        let matrix = rbf_kernel_matrix(&data, gamma);
        
        assert_relative_eq!(matrix[(0, 0)], 1.0, epsilon = 1e-10);
        assert_relative_eq!(matrix[(1, 1)], 1.0, epsilon = 1e-10);
        
        // K(x, y) = exp(-0.5 * 2) = exp(-1)
        let expected = (-1.0_f64).exp();
        assert_relative_eq!(matrix[(0, 1)], expected, epsilon = 1e-10);
    }
    
    #[test]
    fn test_accuracy_calculation() {
        let predictions = vec![1.0, -1.0, 1.0, 1.0];
        let labels = vec![1.0, -1.0, -1.0, 1.0];
        
        let acc = accuracy(&predictions, &labels);
        assert_relative_eq!(acc, 0.75, epsilon = 1e-10);
    }
}
