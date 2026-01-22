## Tool Role
Unsupervised Fallback / Exploratory Analysis

## What This Tool Does
- Performs unsupervised pixel clustering using K-Means
- Groups pixels by spectral similarity
- Outputs cluster labels without semantic meaning

## When to Use
- No pre-trained model supports the requested task or classes
- Exploratory land cover analysis
- Preliminary pattern discovery

## When NOT to Use
- A suitable supervised model exists
- Semantic interpretation is required directly
- The user expects labeled classes 
- If the categories to be classified can be extracted using a pre-trained model, then there is no need for clustering.

## Limitations
- Cluster IDs are not semantic classes
- Requires post-hoc interpretation
- Sensitive to number of clusters

## Decision Guidance
- Use only as a fallback when supervised options fail

## References
- ./modelList.md
- ./rsModelInfer.md