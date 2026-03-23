use polars::prelude::DataFrame;

use rpdp_api::{AnalysisError, AnalysisProvider, DatasetInput};

use super::utils::dataframe_to_json;

/// The `first-10` analysis provider.
///
/// Returns the first 10 rows of the provided dataset as a JSON array of row objects.
/// If the dataset has fewer than 10 rows, all rows are returned.
/// If the dataset is empty, an empty JSON array `[]` is returned.
///
/// Provider name: `"first-10"`.
pub struct FirstTenProvider;

impl AnalysisProvider for FirstTenProvider {
    fn name(&self) -> &'static str {
        "first-10"
    }

    /// Execute the first-10 analysis.
    ///
    /// Accepts `DatasetInput::Eager(DataFrame)` or `DatasetInput::Lazy(LazyFrame)`.
    /// The lazy variant applies `.limit(10)` before `.collect()` to avoid materialising
    /// the entire dataset. The eager variant slices the already-materialised frame.
    ///
    /// Returns a `serde_json::Value::Array` of row objects keyed by column name.
    /// Edge cases:
    /// - Fewer than 10 rows → returns all available rows.
    /// - Empty dataset → returns `[]`.
    fn run(
        &self,
        dataset: DatasetInput,
        _params: Option<&serde_json::Value>,
    ) -> Result<serde_json::Value, AnalysisError> {
        let df: DataFrame = match dataset {
            DatasetInput::Eager(df) => df.slice(0, 10),
            DatasetInput::Lazy(lf) => lf.limit(10).collect()?,
        };
        dataframe_to_json(&df)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::*;

    fn make_df(n: usize) -> DataFrame {
        let ids: Vec<i32> = (0..n as i32).collect();
        let names: Vec<String> = (0..n).map(|i| format!("row_{i}")).collect();
        df! {
            "id" => &ids,
            "name" => &names,
        }
        .unwrap()
    }

    // §5.1.1 — Happy path, more than 10 rows (Eager)
    #[test]
    fn eager_more_than_10_rows() {
        let df = make_df(20);
        let result = FirstTenProvider.run(DatasetInput::Eager(df), None).unwrap();
        let arr = result.as_array().unwrap();
        assert_eq!(arr.len(), 10);
        assert_eq!(arr[0]["id"], 0);
        assert_eq!(arr[0]["name"], "row_0");
        assert_eq!(arr[9]["id"], 9);
        assert_eq!(arr[9]["name"], "row_9");
    }

    // §5.1.2 — Exactly 10 rows (Eager)
    #[test]
    fn eager_exactly_10_rows() {
        let df = make_df(10);
        let result = FirstTenProvider.run(DatasetInput::Eager(df), None).unwrap();
        assert_eq!(result.as_array().unwrap().len(), 10);
    }

    // §5.1.3 — Fewer than 10 rows (Eager)
    #[test]
    fn eager_fewer_than_10_rows() {
        let df = make_df(5);
        let result = FirstTenProvider.run(DatasetInput::Eager(df), None).unwrap();
        assert_eq!(result.as_array().unwrap().len(), 5);
    }

    // §5.1.4 — Empty DataFrame (Eager)
    #[test]
    fn eager_empty_dataframe() {
        let df = make_df(0);
        let result = FirstTenProvider.run(DatasetInput::Eager(df), None).unwrap();
        assert_eq!(result, serde_json::Value::Array(vec![]));
    }

    // §5.1.5 — Provider name
    #[test]
    fn provider_name_is_first_10() {
        assert_eq!(FirstTenProvider.name(), "first-10");
    }

    // §5.1.6 — run() ignores params
    #[test]
    fn run_ignores_params() {
        let df = make_df(3);
        let params = serde_json::json!({"unexpected": true});
        let result = FirstTenProvider
            .run(DatasetInput::Eager(df), Some(&params))
            .unwrap();
        assert_eq!(result.as_array().unwrap().len(), 3);
    }

    // §5.2.1 — Happy path, more than 10 rows (Lazy)
    #[test]
    fn lazy_more_than_10_rows() {
        let df = make_df(20);
        let result = FirstTenProvider
            .run(DatasetInput::Lazy(df.lazy()), None)
            .unwrap();
        assert_eq!(result.as_array().unwrap().len(), 10);
    }

    // §5.2.2 — Fewer than 10 rows (Lazy)
    #[test]
    fn lazy_fewer_than_10_rows() {
        let df = make_df(5);
        let result = FirstTenProvider
            .run(DatasetInput::Lazy(df.lazy()), None)
            .unwrap();
        assert_eq!(result.as_array().unwrap().len(), 5);
    }

    // §5.2.3 — Empty LazyFrame
    #[test]
    fn lazy_empty_dataframe() {
        let df = make_df(0);
        let result = FirstTenProvider
            .run(DatasetInput::Lazy(df.lazy()), None)
            .unwrap();
        assert_eq!(result, serde_json::Value::Array(vec![]));
    }

    // §5.2.4 — Lazy path limits before collect
    #[test]
    fn lazy_limits_before_collect() {
        let df = make_df(100);
        let result = FirstTenProvider
            .run(DatasetInput::Lazy(df.lazy()), None)
            .unwrap();
        assert_eq!(result.as_array().unwrap().len(), 10);
    }

    // §5.3.1 — Eager and Lazy produce identical output
    #[test]
    fn eager_and_lazy_produce_identical_output() {
        let df = make_df(20);
        let eager_result = FirstTenProvider
            .run(DatasetInput::Eager(df.clone()), None)
            .unwrap();
        let lazy_result = FirstTenProvider
            .run(DatasetInput::Lazy(df.lazy()), None)
            .unwrap();
        assert_eq!(eager_result, lazy_result);
    }
}
