## Tool Role
Capability Discovery / Decision Support

## What This Tool Does
- Lists all available pre-trained remote sensing models
- For each model, provides:
  - Supported task type (classification / segmentation / change detection, etc.)
  - Supported semantic and instance classes
  - Model name and identifier

## When to Use
- ALWAYS use this tool before selecting a pre-trained model
- When deciding whether a user request can be satisfied by an existing model
- As the first step in any model-based workflow

## When NOT to Use
- Not used for actual inference or image processing
- Not used to generate outputs

## Key Output for Agents
- A list of candidate models
- Evidence for whether a supervised solution exists

## Decision Guidance
- If at least one model semantically matches the user request, prefer supervised inference
- If no model matches, consider unsupervised or classical tools
- Available models include mangroveInstance, tidalFlat, saltMarsh, marsh
