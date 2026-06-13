# EDA Summary

## Dataset overview

- Total orders: 99,441
- Total unique customers: 96,096
- Delivered order rate: 97.02%
- Bad review rate among reviewed orders: 14.64%
- Repeat purchase rate: 3.12%
- Average order value: 160.99
- Average customer spend: 166.59

## Modeling implications

- Repeat purchase prediction is highly imbalanced, so accuracy should not be the primary metric.
- Bad review prediction should use only rows where review labels exist.
- Delivery delay and customer experience features are useful for review-risk modeling.
- Customer spend is skewed, so CLV regression needs robust error analysis.
- Customer segments should be interpreted using business metrics, not only cluster IDs.

## Generated EDA figures

- `bad_review_distribution.png`
- `customer_spend_distribution.png`
- `delivery_delay_distribution.png`
- `delivery_delay_vs_bad_review.png`
- `eda_customer_segment_distribution.png`
- `order_status_distribution.png`
- `orders_over_time.png`
- `payment_type_distribution.png`
- `recency_vs_total_spend.png`
- `repeat_purchase_distribution.png`
- `review_score_distribution.png`
- `top_product_categories.png`