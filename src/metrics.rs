use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Metrics {
    pub samples: usize,
    pub loss: f64,
    pub accuracy: f64,
    pub balanced_accuracy: f64,
    pub macro_f1: f64,
    pub per_class_f1: Vec<f64>,
    pub confusion_matrix: Vec<Vec<usize>>,
}

pub fn probabilities(logits: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        !logits.is_empty() && logits.iter().all(|v| v.is_finite()),
        "Invalid model logits"
    );
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<_> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    Ok(exp.into_iter().map(|v| v / sum).collect())
}

pub fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 {
                (i, v)
            } else {
                best
            }
        })
        .0
}

pub fn from_logits(labels: &[usize], logits: &[Vec<f32>], classes: usize) -> Result<Metrics> {
    ensure!(
        !labels.is_empty() && labels.len() == logits.len(),
        "Empty or mismatched evaluation data"
    );
    let mut matrix = vec![vec![0; classes]; classes];
    let mut loss = 0.;
    for (&label, row) in labels.iter().zip(logits) {
        ensure!(
            label < classes && row.len() == classes,
            "Invalid label or logits shape"
        );
        probabilities(row)?;
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let logsum = row
            .iter()
            .map(|v| (*v as f64 - max).exp())
            .sum::<f64>()
            .ln()
            + max;
        loss += logsum - row[label] as f64;
        matrix[label][argmax(row)] += 1;
    }
    let mut f1 = Vec::new();
    let mut recall = 0.;
    for c in 0..classes {
        let tp = matrix[c][c] as f64;
        let actual = matrix[c].iter().sum::<usize>() as f64;
        let predicted = matrix.iter().map(|r| r[c]).sum::<usize>() as f64;
        ensure!(actual > 0., "Evaluation split is missing class {c}");
        recall += tp / actual;
        f1.push(if actual + predicted > 0. {
            2. * tp / (actual + predicted)
        } else {
            0.
        });
    }
    Ok(Metrics {
        samples: labels.len(),
        loss: loss / labels.len() as f64,
        accuracy: (0..classes).map(|c| matrix[c][c]).sum::<usize>() as f64 / labels.len() as f64,
        balanced_accuracy: recall / classes as f64,
        macro_f1: f1.iter().sum::<f64>() / classes as f64,
        per_class_f1: f1,
        confusion_matrix: matrix,
    })
}
