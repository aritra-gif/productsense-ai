# Customer Segmentation Business Summary

The segmentation model grouped customers using order value, frequency, recency, delivery experience, review behavior, category diversity, and payment behavior.

## Segment overview

### Segment 0: Mid-value occasional buyers

- Customer count: 2,588 (2.693%)
- Average total spend: 370.9
- Average order value: 352.679
- Repeat purchase rate: 0.058
- Average recency days: 283.043
- Average review score: 3.394
- Bad review rate: 0.307
- Late delivery rate: 0.047
- Top category: furniture_decor
- Top payment type: credit_card

### Segment 1: Large satisfied one-time customer base

- Customer count: 75,374 (78.436%)
- Average total spend: 126.405
- Average order value: 125.31
- Repeat purchase rate: 0.01
- Average recency days: 287.16
- Average review score: 4.583
- Bad review rate: 0.0
- Late delivery rate: 0.028
- Top category: health_beauty
- Top payment type: credit_card

### Segment 2: Repeat buyers with category depth

- Customer count: 1,883 (1.959%)
- Average total spend: 305.344
- Average order value: 140.125
- Repeat purchase rate: 1.0
- Average recency days: 247.462
- Average review score: 4.177
- Bad review rate: 0.125
- Late delivery rate: 0.051
- Top category: bed_bath_table
- Top payment type: credit_card

### Segment 3: High-value one-time buyers

- Customer count: 2,849 (2.965%)
- Average total spend: 1058.837
- Average order value: 1045.235
- Repeat purchase rate: 0.014
- Average recency days: 290.333
- Average review score: 4.067
- Bad review rate: 0.147
- Late delivery rate: 0.073
- Top category: watches_gifts
- Top payment type: credit_card

### Segment 4: High-friction unhappy customers

- Customer count: 13,402 (13.946%)
- Average total spend: 143.991
- Average order value: 142.543
- Repeat purchase rate: 0.012
- Average recency days: 296.985
- Average review score: 1.192
- Bad review rate: 0.936
- Late delivery rate: 0.282
- Top category: bed_bath_table
- Top payment type: credit_card

## Interview explanation

I did not stop at cluster IDs. After training multiple clustering candidates and selecting the best model, I profiled every segment using business metrics. This helped translate unsupervised learning output into customer groups that a product, growth, or customer experience team could act on.
