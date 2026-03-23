use polars::io::SerWriter;
use polars::prelude::{DataFrame, JsonWriter};

use rpdp_api::AnalysisError;

/// Serialize a `DataFrame` to a `serde_json::Value` using Polars 0.52's built-in `JsonWriter`.
///
/// Produces a JSON array of row objects, one object per row, keyed by column name:
/// ```json
/// [
///   { "col_a": 1, "col_b": "foo" },
///   { "col_a": 2, "col_b": "bar" }
/// ]
/// ```
///
/// `null` / `None` Polars values are emitted as JSON `null` by the engine.
pub(crate) fn dataframe_to_json(df: &DataFrame) -> Result<serde_json::Value, AnalysisError> {
    let mut buf = Vec::new();
    JsonWriter::new(&mut buf)
        .with_json_format(polars::prelude::JsonFormat::Json)
        .finish(&mut df.clone())
        .map_err(AnalysisError::Polars)?;
    serde_json::from_slice(&buf).map_err(|e| AnalysisError::Serialization(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::*;

    // §5.4.1 — JSON structure
    #[test]
    fn json_structure_is_array_of_objects() {
        let df = df! {
            "a" => [1, 2],
            "b" => ["x", "y"],
        }
        .unwrap();
        let result = dataframe_to_json(&df).unwrap();
        let arr = result.as_array().expect("should be an array");
        for item in arr {
            assert!(item.is_object(), "each element should be an object");
            assert!(item.as_object().unwrap().contains_key("a"));
            assert!(item.as_object().unwrap().contains_key("b"));
        }
    }

    // §5.4.2 — Integer columns
    #[test]
    fn integer_columns_round_trip() {
        let df = df! {
            "i32" => &[1_i32, 2, 3],
            "i64" => &[10_i64, 20, 30],
        }
        .unwrap();
        let result = dataframe_to_json(&df).unwrap();
        let arr = result.as_array().unwrap();
        assert_eq!(arr[0]["i32"], 1);
        assert_eq!(arr[0]["i64"], 10);
        assert_eq!(arr[2]["i32"], 3);
        assert_eq!(arr[2]["i64"], 30);
    }

    // §5.4.3 — Float columns
    #[test]
    fn float_columns_round_trip() {
        let df = df! {
            "f32" => &[1.5_f32, 2.5],
            "f64" => &[10.5_f64, 20.5],
        }
        .unwrap();
        let result = dataframe_to_json(&df).unwrap();
        let arr = result.as_array().unwrap();
        assert!((arr[0]["f32"].as_f64().unwrap() - 1.5).abs() < 1e-6);
        assert!((arr[0]["f64"].as_f64().unwrap() - 10.5).abs() < 1e-6);
    }

    // §5.4.4 — String columns
    #[test]
    fn string_columns_round_trip() {
        let df = df! {
            "s" => ["hello", "world"],
        }
        .unwrap();
        let result = dataframe_to_json(&df).unwrap();
        let arr = result.as_array().unwrap();
        assert_eq!(arr[0]["s"], "hello");
        assert_eq!(arr[1]["s"], "world");
    }

    // §5.4.5 — Boolean columns
    #[test]
    fn boolean_columns_round_trip() {
        let df = df! {
            "b" => [true, false],
        }
        .unwrap();
        let result = dataframe_to_json(&df).unwrap();
        let arr = result.as_array().unwrap();
        assert_eq!(arr[0]["b"], true);
        assert_eq!(arr[1]["b"], false);
    }

    // §5.4.6 — Null values
    #[test]
    fn null_values_serialize_as_json_null() {
        let s = Series::new("n".into(), &[Some(1_i32), None, Some(3)]);
        let df = DataFrame::new(vec![s.into()]).unwrap();
        let result = dataframe_to_json(&df).unwrap();
        let arr = result.as_array().unwrap();
        assert_eq!(arr[0]["n"], 1);
        assert!(arr[1]["n"].is_null());
        assert_eq!(arr[2]["n"], 3);
    }

    // §5.4.7 — Multiple columns
    #[test]
    fn multiple_columns_all_present() {
        let df = df! {
            "x" => [1],
            "y" => ["a"],
            "z" => [true],
        }
        .unwrap();
        let result = dataframe_to_json(&df).unwrap();
        let obj = result.as_array().unwrap()[0].as_object().unwrap();
        assert!(obj.contains_key("x"));
        assert!(obj.contains_key("y"));
        assert!(obj.contains_key("z"));
    }

    // §5.4.8 — Single-row DataFrame
    #[test]
    fn single_row_produces_single_element_array() {
        let df = df! {
            "col" => [42],
        }
        .unwrap();
        let result = dataframe_to_json(&df).unwrap();
        let arr = result.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["col"], 42);
    }
}
