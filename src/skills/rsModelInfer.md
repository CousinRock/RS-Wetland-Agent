## Tool Role
Supervised Semantic / Instance Inference

## What This Tool Does
- Performs semantic or instance segmentation using a selected pre-trained model
- Outputs class masks, instance masks, or both
- Uses deep learning models trained on labeled data

## When to Use
- A suitable pre-trained model exists (verified via ModelListTool)
- The requested semantic classes are explicitly supported by the model
- High semantic correctness and interpretability are required

## When NOT to Use
- No matching pre-trained model exists
- The task is exploratory or unlabeled
- The user explicitly requests unsupervised analysis

## Limitations
- Limited to the semantic scope of the trained model
- Cannot discover new or unknown classes

## Decision Guidance
- Prefer this tool whenever semantic labels matter
- Always specify an explicit model_name
- The selected model_name MUST be chosen from the models listed in ./modelList.md
