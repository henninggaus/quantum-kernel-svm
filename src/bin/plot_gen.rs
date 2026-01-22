//! # Plot Generator
//!
//! Generates SVG plots for ROC curves and kernel heatmaps.
//!
//! ## Output
//! - `plots/roc_curve.svg` - ROC comparison
//! - `plots/kernel_heatmap.svg` - Quantum kernel matrix
//! - `plots/accuracy_comparison.svg` - Accuracy bar chart

use anyhow::Result;
use plotters::prelude::*;
use plotters_svg::SVGBackend;
use serde_json::Value;
use std::fs;
use std::path::Path;

fn main() -> Result<()> {
    println!("📊 Generating plots...\n");
    
    // Create plots directory
    fs::create_dir_all("plots")?;
    
    // Load latest results
    let results_dir = "results";
    
    // Generate ROC curve
    if let Ok(_) = generate_roc_curve(results_dir) {
        println!("  ✓ ROC curve: plots/roc_curve.svg");
    } else {
        println!("  ⚠ ROC curve: skipped (no data)");
    }
    
    // Generate kernel heatmap
    if let Ok(_) = generate_kernel_heatmap(results_dir) {
        println!("  ✓ Kernel heatmap: plots/kernel_heatmap.svg");
    } else {
        println!("  ⚠ Kernel heatmap: skipped (no data)");
    }
    
    // Generate accuracy comparison
    if let Ok(_) = generate_accuracy_comparison(results_dir) {
        println!("  ✓ Accuracy comparison: plots/accuracy_comparison.svg");
    } else {
        println!("  ⚠ Accuracy comparison: skipped (no data)");
    }
    
    // Generate daily trend (if history exists)
    if let Ok(_) = generate_daily_trend(results_dir) {
        println!("  ✓ Daily trend: plots/daily_trend.svg");
    }
    
    println!("\n✅ Plot generation complete!");
    
    Ok(())
}

fn generate_roc_curve(results_dir: &str) -> Result<()> {
    // Try to load ROC data from first sweep
    let roc_path = format!("{}/roc_sweep_0.json", results_dir);
    let roc_data: Value = serde_json::from_str(&fs::read_to_string(&roc_path)?)?;
    
    let quantum_roc: Vec<(f64, f64)> = roc_data["quantum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect();
    
    let classic_roc: Vec<(f64, f64)> = roc_data["classic"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect();
    
    let root = SVGBackend::new("plots/roc_curve.svg", (800, 600)).into_drawing_area();
    root.fill(&WHITE)?;
    
    let mut chart = ChartBuilder::on(&root)
        .caption("ROC Curve: Quantum vs Classical SVM", ("sans-serif", 28).into_font())
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(50)
        .build_cartesian_2d(0.0..1.0, 0.0..1.0)?;
    
    chart.configure_mesh()
        .x_desc("False Positive Rate")
        .y_desc("True Positive Rate")
        .axis_desc_style(("sans-serif", 18))
        .label_style(("sans-serif", 14))
        .draw()?;
    
    // Random baseline
    chart.draw_series(LineSeries::new(
        vec![(0.0, 0.0), (1.0, 1.0)],
        ShapeStyle::from(&RGBColor(200, 200, 200)).stroke_width(2),
    ))?
    .label("Random (AUC=0.5)")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RGBColor(200, 200, 200)));
    
    // Quantum ROC
    chart.draw_series(LineSeries::new(
        quantum_roc,
        ShapeStyle::from(&RGBColor(75, 0, 130)).stroke_width(3),
    ))?
    .label("Quantum Kernel SVM")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RGBColor(75, 0, 130)));
    
    // Classical ROC
    chart.draw_series(LineSeries::new(
        classic_roc,
        ShapeStyle::from(&RGBColor(0, 100, 0)).stroke_width(3),
    ))?
    .label("Classical RBF SVM")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RGBColor(0, 100, 0)));
    
    chart.configure_series_labels()
        .background_style(&WHITE.mix(0.8))
        .border_style(&BLACK)
        .position(SeriesLabelPosition::LowerRight)
        .label_font(("sans-serif", 16))
        .draw()?;
    
    root.present()?;
    Ok(())
}

fn generate_kernel_heatmap(results_dir: &str) -> Result<()> {
    let kernel_path = format!("{}/kernel_sweep_0.json", results_dir);
    let kernel_data: Value = serde_json::from_str(&fs::read_to_string(&kernel_path)?)?;
    
    let matrix: Vec<Vec<f64>> = kernel_data["matrix"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect();
    
    let depth = kernel_data["depth"].as_u64().unwrap_or(5);
    let entanglement = kernel_data["entanglement"].as_str().unwrap_or("Unknown");
    
    let n = matrix.len();
    
    let root = SVGBackend::new("plots/kernel_heatmap.svg", (800, 700)).into_drawing_area();
    root.fill(&WHITE)?;
    
    let title = format!("Quantum Kernel Matrix (Depth={}, {})", depth, entanglement);
    
    let mut chart = ChartBuilder::on(&root)
        .caption(&title, ("sans-serif", 24).into_font())
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(50)
        .build_cartesian_2d(0..n, 0..n)?;
    
    chart.configure_mesh()
        .x_desc("Sample i")
        .y_desc("Sample j")
        .axis_desc_style(("sans-serif", 16))
        .label_style(("sans-serif", 12))
        .disable_mesh()
        .draw()?;
    
    // Draw heatmap cells
    for i in 0..n {
        for j in 0..n {
            let value = matrix[i][j];
            // Color scale: purple (0) -> white (0.5) -> gold (1)
            let color = if value < 0.5 {
                let t = value * 2.0;
                RGBColor(
                    (75.0 + (255.0 - 75.0) * t) as u8,
                    (0.0 + 255.0 * t) as u8,
                    (130.0 + (255.0 - 130.0) * t) as u8,
                )
            } else {
                let t = (value - 0.5) * 2.0;
                RGBColor(
                    255,
                    (255.0 - (255.0 - 215.0) * t) as u8,
                    (255.0 - 255.0 * t) as u8,
                )
            };
            
            chart.draw_series(std::iter::once(Rectangle::new(
                [(i, n - 1 - j), (i + 1, n - j)],
                color.filled(),
            )))?;
        }
    }
    
    // Draw colorbar legend (manual)
    let legend_area = root.margin(10, 10, 10, 10);
    let (_, legend_right) = legend_area.split_horizontally(720);
    
    for i in 0..100 {
        let value = i as f64 / 100.0;
        let y_start = 100 + (500 - i * 5);
        let y_end = y_start + 5;
        
        let color = if value < 0.5 {
            let t = value * 2.0;
            RGBColor(
                (75.0 + (255.0 - 75.0) * t) as u8,
                (0.0 + 255.0 * t) as u8,
                (130.0 + (255.0 - 130.0) * t) as u8,
            )
        } else {
            let t = (value - 0.5) * 2.0;
            RGBColor(
                255,
                (255.0 - (255.0 - 215.0) * t) as u8,
                (255.0 - 255.0 * t) as u8,
            )
        };
        
        legend_right.draw(&Rectangle::new(
            [(10, y_end as i32), (30, y_start as i32)],
            color.filled(),
        ))?;
    }
    
    // Colorbar labels
    legend_right.draw(&Text::new("1.0", (35, 100), ("sans-serif", 12)))?;
    legend_right.draw(&Text::new("0.5", (35, 350), ("sans-serif", 12)))?;
    legend_right.draw(&Text::new("0.0", (35, 600), ("sans-serif", 12)))?;
    
    root.present()?;
    Ok(())
}

fn generate_accuracy_comparison(results_dir: &str) -> Result<()> {
    let latest_path = format!("{}/latest.json", results_dir);
    let results: Value = serde_json::from_str(&fs::read_to_string(&latest_path)?)?;
    
    let runs = results["runs"].as_array().unwrap();
    
    let root = SVGBackend::new("plots/accuracy_comparison.svg", (800, 500)).into_drawing_area();
    root.fill(&WHITE)?;
    
    let date = results["date"].as_str().unwrap_or("Unknown");
    let depth = results["depth"].as_u64().unwrap_or(5);
    
    let mut chart = ChartBuilder::on(&root)
        .caption(
            &format!("Accuracy Comparison ({}, Depth={})", date, depth),
            ("sans-serif", 24).into_font(),
        )
        .margin(20)
        .x_label_area_size(60)
        .y_label_area_size(60)
        .build_cartesian_2d(
            (0..runs.len()).into_segmented(),
            0.0..1.0,
        )?;
    
    chart.configure_mesh()
        .x_desc("Sweep")
        .y_desc("Accuracy")
        .axis_desc_style(("sans-serif", 16))
        .label_style(("sans-serif", 12))
        .y_label_formatter(&|y| format!("{:.0}%", y * 100.0))
        .draw()?;
    
    // Quantum bars
    chart.draw_series(runs.iter().enumerate().map(|(i, run)| {
        let acc = run["accuracy_quantum"].as_f64().unwrap();
        let x0 = SegmentValue::Exact(i);
        let x1 = SegmentValue::Exact(i);
        Rectangle::new(
            [(x0, 0.0), (x1, acc)],
            RGBColor(75, 0, 130).mix(0.8).filled(),
        )
    }))?
    .label("Quantum")
    .legend(|(x, y)| Rectangle::new([(x, y - 5), (x + 20, y + 5)], RGBColor(75, 0, 130).filled()));
    
    // Classical bars (offset)
    chart.draw_series(runs.iter().enumerate().map(|(i, run)| {
        let acc = run["accuracy_classic"].as_f64().unwrap();
        let x0 = SegmentValue::CenterOf(i);
        let x1 = SegmentValue::CenterOf(i);
        Rectangle::new(
            [(x0, 0.0), (x1, acc)],
            RGBColor(0, 100, 0).mix(0.8).filled(),
        )
    }))?
    .label("Classical")
    .legend(|(x, y)| Rectangle::new([(x, y - 5), (x + 20, y + 5)], RGBColor(0, 100, 0).filled()));
    
    chart.configure_series_labels()
        .background_style(&WHITE.mix(0.8))
        .border_style(&BLACK)
        .position(SeriesLabelPosition::UpperRight)
        .label_font(("sans-serif", 14))
        .draw()?;
    
    root.present()?;
    Ok(())
}

fn generate_daily_trend(results_dir: &str) -> Result<()> {
    // Collect all daily results
    let mut daily_data: Vec<(String, f64, f64)> = Vec::new();
    
    for entry in fs::read_dir(results_dir)? {
        let entry = entry?;
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("daily_") && name.ends_with(".json") {
                if let Ok(content) = fs::read_to_string(&path) {
                    if let Ok(data) = serde_json::from_str::<Value>(&content) {
                        let date = data["date"].as_str().unwrap_or("").to_string();
                        let q_acc = data["best_quantum_accuracy"].as_f64().unwrap_or(0.0);
                        let c_acc = data["best_classic_accuracy"].as_f64().unwrap_or(0.0);
                        daily_data.push((date, q_acc, c_acc));
                    }
                }
            }
        }
    }
    
    if daily_data.len() < 2 {
        return Err(anyhow::anyhow!("Not enough data for trend"));
    }
    
    daily_data.sort_by(|a, b| a.0.cmp(&b.0));
    
    // Keep last 30 days
    let data: Vec<_> = daily_data.into_iter().rev().take(30).rev().collect();
    let n = data.len();
    
    let root = SVGBackend::new("plots/daily_trend.svg", (1000, 500)).into_drawing_area();
    root.fill(&WHITE)?;
    
    let mut chart = ChartBuilder::on(&root)
        .caption("Daily Accuracy Trend (Last 30 Days)", ("sans-serif", 24).into_font())
        .margin(20)
        .x_label_area_size(60)
        .y_label_area_size(60)
        .build_cartesian_2d(0..n, 0.5..1.0)?;
    
    chart.configure_mesh()
        .x_desc("Day")
        .y_desc("Best Accuracy")
        .axis_desc_style(("sans-serif", 16))
        .label_style(("sans-serif", 12))
        .y_label_formatter(&|y| format!("{:.0}%", y * 100.0))
        .draw()?;
    
    // Quantum line
    chart.draw_series(LineSeries::new(
        data.iter().enumerate().map(|(i, (_, q, _))| (i, *q)),
        ShapeStyle::from(&RGBColor(75, 0, 130)).stroke_width(2),
    ))?
    .label("Quantum")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RGBColor(75, 0, 130)));
    
    // Classical line
    chart.draw_series(LineSeries::new(
        data.iter().enumerate().map(|(i, (_, _, c))| (i, *c)),
        ShapeStyle::from(&RGBColor(0, 100, 0)).stroke_width(2),
    ))?
    .label("Classical")
    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], &RGBColor(0, 100, 0)));
    
    // Points
    chart.draw_series(data.iter().enumerate().map(|(i, (_, q, _))| {
        Circle::new((i, *q), 4, RGBColor(75, 0, 130).filled())
    }))?;
    
    chart.draw_series(data.iter().enumerate().map(|(i, (_, _, c))| {
        Circle::new((i, *c), 4, RGBColor(0, 100, 0).filled())
    }))?;
    
    chart.configure_series_labels()
        .background_style(&WHITE.mix(0.8))
        .border_style(&BLACK)
        .position(SeriesLabelPosition::UpperRight)
        .label_font(("sans-serif", 14))
        .draw()?;
    
    root.present()?;
    Ok(())
}
