//! English common names, looked up by Latin name. Not part of any model.

const TABLE: &str = include_str!("../data/english_names.csv");

/// The established English name of a species, if the table has one.
pub fn english(species: &str) -> Option<String> {
    let mut reader = csv::Reader::from_reader(TABLE.as_bytes());
    reader
        .records()
        .filter_map(Result::ok)
        .find(|row| row.get(0) == Some(species))
        .and_then(|row| row.get(1).map(str::to_owned))
}

#[cfg(test)]
mod tests {
    use super::english;

    #[test]
    fn known_and_unknown_species() {
        assert_eq!(
            english("Tapinoma melanocephalum").as_deref(),
            Some("Ghost ant")
        );
        assert_eq!(english("Diacamma rugosum"), None);
        assert_eq!(english("Lasius niger"), None);
    }
}
