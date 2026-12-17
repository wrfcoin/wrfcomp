# WRFComp public round catalog v1

Use catalog-v1.json as the synthetic example for Web and Desktop. This is a read-only snapshot. It never opens public submission, proves eligibility, provides an invitation or advertises payments. Keep synthetic examples visibly fictional and opt-in. No automatic requests.

All fields are required. Reject unknown schemas, extra fields, duplicate round IDs and inconsistent states. Times are canonical UTC YYYY-MM-DDTHH:MM:SSZ. Digests are lowercase SHA-256 (64 hex digits). Export uses UTF-8, sorted keys, two-space indentation, LF and a final newline.

* schema is "wrfcomp-catalog-v1". source is "synthetic" or "pilot". as_of_utc is the snapshot time. rounds is an array ordered by target_utc then round_id. An empty list means no listings.
* Each round has round_id (public label matching ^[a-z][a-z0-9_-]{0,31}$), round_sha256 (original pilot rules digest), target_utc (whole hour), deadline_utc (six hours earlier), airport_count (integer 1–500), access ("invitation-only"), status, publication and report.
* "accepting" means intake for already invited entrants only, strictly before deadline_utc at the snapshot. "closed" means at or after cutoff. "held" means intake or publication is on hold. Display time as of the snapshot. Never imply intake remains open after cutoff.
* publication is "withheld" and report is null unless a closed report has been explicitly released for this catalog and verified. A closed round may also be withheld. For publication "available", status must be "closed" and report must contain exactly sha256 (digest of the original round-report.json bytes), bytes (positive integer byte length), seal_sha256 and truth_sha256 (original sealed and observation text digests).
* Resolve a download only through a separately approved local asset mapping by report.sha256. The synthetic demo-1 uses the sample round-report.json. Check length and digest before use. Missing assets mean unavailable. No URLs, file paths, arbitrary links or submission buttons. Availability describes the supplied dataset and makes no claim of hosting. Independent witness pins and pilot replay are still required for verification.
