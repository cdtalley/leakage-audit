# Leakage audit: target `churned`

Rows: 6,000 | positive rate: 25.0% | findings: 10

| Severity | Column | Check | Score | Detail |
|---|---|---|---|---|
| high | `exit_date` | single_feature_auc | 1.000 | this column alone reaches out-of-fold AUC 1.000 |
| high | `exit_date` | missingness_proxy | 1.000 | null in 0.0% of positives vs 100.0% of negatives; missingness itself encodes the label |
| high | `exit_date` | post_cutoff_dates | 1.000 | 100.0% of non-null values fall after the prediction time |
| high | `last_invoice_date` | single_feature_auc | 1.000 | this column alone reaches out-of-fold AUC 1.000 |
| high | `account_status` | single_feature_auc | 0.952 | this column alone reaches out-of-fold AUC 0.952 |
| high | `winback_offers_sent` | single_feature_auc | 0.923 | this column alone reaches out-of-fold AUC 0.923 |
| high | `last_invoice_date` | post_cutoff_dates | 0.750 | 75.0% of non-null values fall after the prediction time |
| low | `exit_date` | suspicious_name | 1.000 | name matches outcome-like pattern /exit/; confirm it is known at prediction time |
| low | `winback_offers_sent` | suspicious_name | 1.000 | name matches outcome-like pattern /winback/; confirm it is known at prediction time |
| info | `customer_id` | identifier | 1.000 | 100.0% unique values; looks like an ID and should not be a feature |
