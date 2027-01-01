# Roman star subtraction

- Work on feature branches and use a pull request for review.
- Treat downloaded observations as immutable. Keep observations, reference data, and generated binary products outside Git.
- Render simulations and measured observations with explicit provenance. Carry the WCS, original data quality flags, and uncertainties through derived cutouts.
- Record configurations, seeds where used, software/reference versions, hashes, measurement limitations, and pending checks in run manifests and `STATE.md`.
- Establish and benchmark conventional reconstruction methods before any neural training. The initial milestone covers the environment, real-exposure ingestion, and optical validation.
