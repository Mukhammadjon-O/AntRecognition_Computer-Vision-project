use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Taxon {
    pub scientific_name: String,
    pub english_name: Option<String>,
    pub genus: String,
    pub family: String,
    pub source: String,
}

pub fn read_catalog(path: &Path) -> Result<BTreeMap<String, Taxon>> {
    let mut catalog = BTreeMap::new();
    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_path(path)
        .with_context(|| format!("Cannot open taxonomy catalog {}", path.display()))?;
    for record in reader.deserialize() {
        let taxon: Taxon =
            record.with_context(|| format!("Invalid taxonomy in {}", path.display()))?;
        let name = taxon.scientific_name.clone();
        let mut words = name.split_whitespace();
        ensure!(
            !taxon.genus.is_empty()
                && words.next() == Some(taxon.genus.as_str())
                && words.next().is_some()
                && words.next().is_none()
                && !taxon.family.is_empty()
                && !taxon.source.is_empty(),
            "Expected a binomial with matching genus, family and source: {name}"
        );
        ensure!(
            catalog.insert(name.clone(), taxon).is_none(),
            "Repeated taxon: {name}"
        );
    }
    ensure!(!catalog.is_empty(), "Taxonomy catalog is empty");
    Ok(catalog)
}
