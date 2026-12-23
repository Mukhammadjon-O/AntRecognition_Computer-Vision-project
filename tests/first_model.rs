use ant_cv::{data, learning};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

#[test]
fn release_contains_a_matching_head_and_disjoint_test_set() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let model_dir = root.join("models/first");
    let metadata = learning::load_metadata(&model_dir).unwrap();
    assert_eq!(metadata.image_size, 512);
    assert_eq!(metadata.classes.len(), 10);

    let mut reader = csv::Reader::from_path(root.join("data/first.csv")).unwrap();
    let mut specimens = HashSet::new();
    let mut hashes = HashSet::new();
    let mut expected = BTreeMap::new();
    let mut counts = BTreeMap::new();
    for record in reader.deserialize() {
        let sample: data::Sample = record.unwrap();
        assert!(specimens.insert(sample.specimen_id.clone()));
        assert!(hashes.insert(sample.sha256));
        assert!(metadata.classes.contains(&sample.species));
        *counts
            .entry((sample.species.clone(), sample.split.clone()))
            .or_insert(0) += 1;
        if sample.split == "test" {
            expected.insert(
                sample.specimen_id,
                (sample.species, sample.source, sample.credit),
            );
        }
    }
    assert_eq!(specimens.len(), 300);
    for name in &metadata.classes {
        for (split, count) in [("train", 20), ("val", 5), ("test", 5)] {
            assert_eq!(counts[&(name.clone(), split.to_string())], count);
        }
    }
    let mut exported = data::read_manifest(&root.join("test-images/labels.csv")).unwrap();
    assert_eq!(data::audit(&mut exported, false).unwrap(), metadata.classes);
    for row in exported {
        assert_eq!(row.split, "test");
        assert_eq!(image::image_dimensions(row.path).unwrap(), (512, 512));
        assert!(!row.credit.is_empty());
        assert_eq!(
            expected.remove(&row.specimen_id),
            Some((row.species, row.source, row.credit))
        );
    }
    assert!(expected.is_empty());
}
