use crate::{data, taxonomy};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

const API: &str = "https://api.inaturalist.org/v1/observations";
const IMAGE_HOST: &str = "https://inaturalist-open-data.s3.amazonaws.com/photos/";
const PAGE_SIZE: usize = 30;
const MAX_PAGES: usize = 34;

#[derive(Deserialize)]
struct Page {
    results: Vec<Observation>,
}

#[derive(Deserialize)]
struct Observation {
    id: u64,
    quality_grade: String,
    taxon: Option<ObservationTaxon>,
    user: Option<Observer>,
    photos: Vec<Photo>,
}

#[derive(Deserialize)]
struct ObservationTaxon {
    name: String,
    rank: String,
}

#[derive(Deserialize)]
struct Observer {
    id: u64,
}

#[derive(Deserialize)]
struct Photo {
    id: u64,
    license_code: Option<String>,
    attribution: Option<String>,
    url: Option<String>,
}

#[derive(Serialize)]
struct Attribution<'a> {
    path: &'a Path,
    observation: &'a str,
    photo: String,
    downloaded_url: &'a str,
    license: &'a str,
    attribution: &'a str,
    sha256: &'a str,
}

fn curl() -> Command {
    let mut command = Command::new("curl");
    command.args([
        "--disable",
        "--fail",
        "--silent",
        "--show-error",
        "--globoff",
        "--proto",
        "=https",
        "--connect-timeout",
        "10",
        "--max-time",
        "40",
        "--retry",
        "2",
        "--retry-delay",
        "2",
        "--user-agent",
        concat!("AntRecognition/", env!("CARGO_PKG_VERSION")),
    ]);
    command
}

fn request_page(species: &str, page: usize) -> Result<Page> {
    let output = curl()
        .args(["--max-filesize", "33554432", "--compressed", "--get"])
        .arg(API)
        .args([
            "--data-urlencode",
            &format!("taxon_name={species}"),
            "--data-urlencode",
            "quality_grade=research",
            "--data-urlencode",
            "photo_license=cc0,cc-by",
            "--data-urlencode",
            "order_by=id",
            "--data-urlencode",
            "order=desc",
            "--data-urlencode",
            &format!("per_page={PAGE_SIZE}"),
            "--data-urlencode",
            &format!("page={page}"),
        ])
        .output()
        .context("Install curl and make sure it is on PATH")?;
    ensure!(
        output.status.success(),
        "iNaturalist request failed for {species}, page {page}: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    serde_json::from_slice(&output.stdout).context("Unexpected iNaturalist response")
}

fn photo_source(photo: &Photo) -> Option<(String, &'static str, &'static str, &str)> {
    let license = match photo.license_code.as_deref()? {
        "cc-by" => "CC-BY",
        "cc0" => "CC0",
        _ => return None,
    };
    let attribution = photo.attribution.as_deref()?.trim();
    let url = photo.url.as_deref()?;
    let base = format!("{IMAGE_HOST}{}/", photo.id);
    let (size, extension) = url.strip_prefix(&base)?.split_once('.')?;
    if attribution.is_empty()
        || !matches!(
            size,
            "square" | "thumb" | "small" | "medium" | "large" | "original"
        )
    {
        return None;
    }
    let extension = match extension {
        "jpeg" => "jpeg",
        "jpg" => "jpg",
        "png" => "png",
        "webp" => "webp",
        _ => return None,
    };
    Some((
        format!("{base}medium.{extension}"),
        extension,
        license,
        attribution,
    ))
}

fn download_photo(url: &str, path: &Path) -> Result<bool> {
    let output = curl()
        .args([
            "--max-filesize",
            "4194304",
            "--write-out",
            "%{http_code}",
            "--output",
        ])
        .arg(path)
        .arg(url)
        .output()
        .context("Could not start curl")?;
    if matches!(output.stdout.as_slice(), b"403" | b"404" | b"410") {
        return Ok(false);
    }
    ensure!(
        output.status.success(),
        "Photo download failed for {url}: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(true)
}

pub fn download(
    catalog: &Path,
    output: &Path,
    per_species: usize,
    min_per_species: usize,
) -> Result<()> {
    ensure!(
        (3..=100).contains(&per_species),
        "Use between 3 and 100 observations per species"
    );
    ensure!(
        (3..=per_species).contains(&min_per_species),
        "The minimum must be between 3 and the target per species"
    );
    let catalog = taxonomy::read_catalog(catalog)?;
    ensure!(
        (2..=20).contains(&catalog.len()),
        "Use between 2 and 20 species"
    );
    data::new_directory(output)?;
    fs::create_dir(output.join("images"))?;
    let mut attributions = csv::Writer::from_path(output.join("attribution.csv"))?;
    let mut samples = Vec::new();
    let mut pixel_hashes = HashSet::new();
    let mut observation_ids = HashSet::new();
    let mut last_request: Option<Instant> = None;
    let mut undersampled = Vec::new();
    for species in catalog.keys() {
        let mut observers = HashSet::new();
        for page_index in 1..=MAX_PAGES {
            if let Some(request) = last_request {
                thread::sleep(Duration::from_secs(1).saturating_sub(request.elapsed()));
            }
            last_request = Some(Instant::now());
            let page = request_page(species, page_index)?;
            let final_page = page.results.len() < PAGE_SIZE;
            for observation in page.results {
                let Some(observer) = observation.user else {
                    continue;
                };
                if observation.quality_grade != "research"
                    || !observation
                        .taxon
                        .is_some_and(|taxon| taxon.rank == "species" && taxon.name == *species)
                    || observers.contains(&observer.id)
                    || observation_ids.contains(&observation.id)
                {
                    continue;
                }
                for photo in &observation.photos {
                    let Some((url, extension, license, credit)) = photo_source(photo) else {
                        continue;
                    };
                    let file = PathBuf::from("images")
                        .join(format!("{}-{}.{extension}", observation.id, photo.id));
                    let path = output.join(&file);
                    if !download_photo(&url, &path)? {
                        continue;
                    }
                    let pixel_hash = data::pixel_digest(&path)
                        .with_context(|| format!("Invalid downloaded image: {url}"))?;
                    if !pixel_hashes.insert(pixel_hash) {
                        fs::remove_file(&path)?;
                        continue;
                    }
                    let sha256 = data::digest(&path)?;
                    let source = format!(
                        "https://www.inaturalist.org/observations/{}",
                        observation.id
                    );
                    attributions.serialize(Attribution {
                        path: &file,
                        observation: &source,
                        photo: format!("https://www.inaturalist.org/photos/{}", photo.id),
                        downloaded_url: &url,
                        license,
                        attribution: credit,
                        sha256: &sha256,
                    })?;
                    samples.push(data::Sample {
                        path: file,
                        species: species.clone(),
                        specimen_id: format!("inat:{}", observation.id),
                        split: String::new(),
                        sha256,
                        source,
                        license: license.into(),
                    });
                    observers.insert(observer.id);
                    observation_ids.insert(observation.id);
                    break;
                }
                if observers.len() == per_species {
                    break;
                }
            }
            if observers.len() == per_species || final_page {
                break;
            }
        }
        let count = observers.len();
        if count < min_per_species {
            undersampled.push(format!("{species} ({count})"));
        }
        eprintln!("{species}: downloaded {count} of {per_species} target photos");
    }
    ensure!(
        undersampled.is_empty(),
        "Fewer than {min_per_species} eligible photos: {}",
        undersampled.join(", ")
    );
    attributions.flush()?;
    let mut manifest = csv::Writer::from_path(output.join("raw.csv.tmp"))?;
    for sample in samples {
        manifest.serialize(sample)?;
    }
    manifest.flush()?;
    drop(manifest);
    fs::rename(output.join("raw.csv.tmp"), output.join("raw.csv"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photo_source_requires_credit_open_license_and_matching_photo_id() {
        let mut photo = Photo {
            id: 42,
            license_code: Some("cc-by".into()),
            attribution: Some("Photographer, CC BY".into()),
            url: Some(format!("{IMAGE_HOST}42/square.jpg")),
        };
        let (url, extension, license, attribution) = photo_source(&photo).unwrap();
        assert_eq!(url, format!("{IMAGE_HOST}42/medium.jpg"));
        assert_eq!(
            (extension, license, attribution),
            ("jpg", "CC-BY", "Photographer, CC BY")
        );
        photo.license_code = Some("cc-by-nc".into());
        assert!(photo_source(&photo).is_none());
        photo.license_code = Some("cc0".into());
        photo.url = Some(format!("{IMAGE_HOST}43/square.jpg"));
        assert!(photo_source(&photo).is_none());
        photo.url = Some("https://example.org/photos/42/square.jpg".into());
        assert!(photo_source(&photo).is_none());
        photo.url = Some(format!("{IMAGE_HOST}42/square.jpg"));
        photo.attribution = None;
        assert!(photo_source(&photo).is_none());
    }
}
