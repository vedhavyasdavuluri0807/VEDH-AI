# Dataset provenance

This milestone used locally generated synthetic data only. The test license labels describe fixtures and grant no third-party rights. The repository code license does not license any imported corpus.

Before ingestion, record the authoritative source URL and snapshot, applicable license version, attribution, permitted use and redistribution terms. Preserve a copy of the terms. Verify each source separately, including any Wikimedia dump and embedded content. Keep uncertain material out of training. The engine records user-supplied metadata without deciding whether rights are sufficient.

The manifest stores source paths, SHA-256 fingerprints and a single shared license, attribution and source description. Use only sources covered by that description. The first copy of a duplicate supplies its row metadata. Retain source-level attribution records for every input. Keep checkpoints private because SQLite stores full text and paths. Review metadata for personal information before sharing.
