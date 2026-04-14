# Regularization Explorer - Module 5 Stretch Assignment

## Interpretation
The regularization path plot vividly illustrates the distinct behaviors of L1 (Lasso) and L2 (Ridge) penalties on the telecom churn dataset. As regularization strength increases (moving towards smaller values of *C*), the L2 plot shows all coefficients smoothly decaying and shrinking towards zero, yet rarely reaching it exactly. This demonstrates L2's tendency to distribute the penalty across all features. 

Conversely, the L1 plot reveals a sparse solution: as *C* decreases, coefficients are rapidly and aggressively driven to exactly zero. Features that zero out first under L1 are less significant, whereas the features that survive longest are the most robust predictors of churn. Given this dataset, if the goal is model interpretability and eliminating noise, **L1 regularization** is the recommended choice because of its built-in feature selection capability.