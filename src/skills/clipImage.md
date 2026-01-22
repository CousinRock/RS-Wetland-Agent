## Tool Role
Spatial Constraint / ROI Processing

## What This Tool Does
- Clips raster data using a GEE FeatureCollection ROI
- Aligns CRS and removes out-of-region pixels

## When to Use
- Limiting analysis to a study area
- Post-processing model outputs

## When NOT to Use
- When full-scene analysis is required

## Limitations
- Requires valid GEE asset
- Network dependency

## Decision Guidance
- Often used before or after inference
