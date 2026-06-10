# FINDINGS.md — Honest Evaluation of ThreatLens IDS

## 3 Cases Where the Model Gets It Wrong (and Why)

### Case 1: R2L Attacks Misclassified as Normal
**What happens:** Remote-to-local attacks like `ftp_write`, `guess_passwd`, and `phf` are frequently classified as Normal traffic.

**Why:** R2L attacks deliberately mimic normal connection behaviour. They use standard protocols (HTTP, FTP, Telnet) with normal-looking byte flows and connection rates. The statistical features that the model relies on (packet sizes, error rates, connection counts) look identical to legitimate sessions. The actual malicious payload (e.g., password guessing) happens at the application layer, which NSL-KDD's features don't capture.

### Case 2: Low-Volume Probe Attacks Missed
**What happens:** Single-host port scans (`portsweep` with low `count` values) get classified as Normal or DoS.

**Why:** The model learns that Probe attacks have high `count` and `srv_count` values (scanning many ports/hosts). When an attacker does a slow, stealthy scan — hitting only a few ports over a long period — the statistical features don't trigger the learned Probe pattern. The model sees low connection counts and classifies it as Normal. This is a fundamental limitation of snapshot-based features: they miss temporally distributed attacks.

### Case 3: Novel DoS Variants Confused with Probe
**What happens:** Some DoS attacks (especially `apache2` and `processtable`) are misclassified as Probe.

**Why:** These DoS variants don't flood with traffic like classic `neptune` or `smurf`. Instead, they exploit server vulnerabilities with targeted requests. Their connection patterns (few connections, specific services) look more like reconnaissance than flooding. The model has learned DoS = high volume, which doesn't hold for these application-layer DoS attacks.

---

## Lowest Recall Attack Type: U2R (User-to-Root)

**Typical recall: 10-30%** — the model catches less than a third of U2R attacks.

### Why U2R Has the Lowest Recall:

1. **Extreme class imbalance:** The NSL-KDD training set has only ~52 U2R samples out of ~125,000 total records (~0.04%). Even with SMOTE, the synthetic samples don't capture the true diversity of privilege escalation attacks.

2. **Feature invisibility:** U2R attacks (`buffer_overflow`, `rootkit`, `perl`) happen *after* a legitimate login. The network-level features (bytes, packets, rates) look identical to a normal authenticated session. The actual exploit happens in the application payload, which isn't captured in NSL-KDD's 41 features.

3. **High variance:** Each U2R attack type uses a different technique. `buffer_overflow` has different characteristics from `rootkit` which differs from `perl`. With so few training samples per sub-type, the model can't generalise.

---

## What Would Improve This in Production

### 1. Deep Packet Inspection (DPI) Features
Add payload-level features: request content patterns, unusual system calls, command injection signatures. This would dramatically improve R2L and U2R detection, which are invisible at the network flow level.

### 2. Temporal/Sequential Modelling
Replace single-connection classification with sequence models (LSTM, Transformer). Real attacks unfold over multiple connections. A slow port scan looks normal per-connection but suspicious when viewed as a sequence. Windowed features (connections in last 5 min from same IP) would help.

### 3. Ensemble with Anomaly Detection
Use the Isolation Forest or Autoencoder as a first-pass anomaly filter, then classify flagged connections with the supervised model. This two-stage approach catches zero-day attacks that the supervised model has never seen.

### 4. Continuously Updated Training Data
NSL-KDD is from 1999 — modern attacks (ransomware C2, DNS tunnelling, encrypted exfiltration) aren't represented. A production system needs fresh labelled data from the actual network it's protecting, with periodic model retraining.

### 5. Reduce False Positives with Contextual Rules
Combine ML predictions with rule-based whitelisting: known good IPs, expected service patterns, business-hours filtering. An ML model alone will generate too many false alarms for a SOC team to handle.
