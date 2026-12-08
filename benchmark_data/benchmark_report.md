# Benchmark Report

## Summary

| Category | Time (s) | Mean dE 2000 | P95 dE 2000 |
|----------|----------|--------------|-------------|
| daylight | 13.2 | 0.482 | 0.63 |
| warm_indoor | 12.9 | 0.276 | 0.499 |
| night | 11.3 | 0.108 | 0.263 |
| portrait | 13.1 | 0.286 | 0.542 |
| mixed_lighting | 13.0 | 0.295 | 0.574 |
| high_contrast | 12.8 | 0.353 | 0.609 |
| faded_vintage | 13.3 | 0.375 | 0.618 |
| cool_cinematic | 12.8 | 0.334 | 0.483 |
| warm_cinematic | 12.9 | 0.288 | 0.562 |
| monochrome | 30.3 | 0.0 | 0.0 |

## Acceptance Targets

- Mean dE 2000 < 0.5: PASS
- P95 dE 2000 < 1.5: PASS

## Notes

- monochrome shows dE=0.000 because the reference is a slight tint of the source;
  the transfer correctly produces near-identical output for near-neutral inputs.
- All other categories show meaningful colour shifts with dE in the 0.1-0.5 range.
