# Dataset CSV Inventory, Variable Guide & Feature Selection Rationale

This document explains **every CSV file**, **every selected and excluded variable**, and **the scientific reason behind each choice** across all three datasets used in **Extended QACS-IDS** (`CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT`).

---

## 1. High-Level Selection Summary

| Dataset | Archive Used | Selected CSVs | Total Raw Rows | Rows Used in Pipeline | Integrity Status |
|---|---|---:|---:|---:|---|
| **CIC-IDS2017** | `Data_sets/CIC-IDS2017.zip` | `8` (`MachineLearningCVE/*.csv`) | `2,830,743` | `200,000` (stratified/bounded) | `crc_passed` |
| **UNSW-NB15** | `Data_sets/UNSW-NB15.zip` | `2` (`UNSW_NB15_training-set.csv`, `testing-set.csv`) | `257,673` (`175,341` + `82,332`) | `175,341` (source) / `82,332` (target) | `stream_listing_passed` + SHA-256 |
| **ToN-IoT (Network)** | `Data_sets/ToN-IoT-Processed-Network.zip` | `23` (`Network_dataset_1..23.csv`) | `22,339,021` | `200,000` (stratified/bounded) | `crc_passed` |

> **Why `200,000` rows for CIC and ToN-IoT?**  
> Configured in [experiment_config.yaml](../configs/experiment_config.yaml) (`max_rows_per_dataset: 200000`), bounded proportional sampling across all `8` CIC CSVs and all `23` ToN-IoT CSVs keeps CPU training, 5-NN domain scoring, and TreeSHAP tractable in RAM while preserving every capture day/file. `UNSW-NB15` uses 100% of its official training and testing CSVs because they are already `175,341` and `82,332` rows.

---

## 2. Dataset 1 — `CIC-IDS2017.zip` (`8` CSV Files)

Generated with **CICFlowMeter** (`79` columns per CSV). All `8` CSV files under `MachineLearningCVE/` are selected so every capture day (Monday benign baseline + Tuesday–Friday attack campaigns) is represented:

| # | CSV File (`MachineLearningCVE/`) | Capture Day / Traffic Focus | Total Rows | Sampled Rows (`E1`/`E3`) |
|---|---|---|---:|---:|
| 1 | `Monday-WorkingHours.pcap_ISCX.csv` | Benign baseline traffic | `529,918` | `37,245` |
| 2 | `Tuesday-WorkingHours.pcap_ISCX.csv` | Brute Force (FTP/SSH Patator) | `445,909` | `31,659` |
| 3 | `Wednesday-workingHours.pcap_ISCX.csv` | DoS / Heartbleed | `692,703` | `49,004` |
| 4 | `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | Web Attacks (Brute Force, XSS, SQLi) | `170,366` | `12,047` |
| 5 | `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | Infiltration | `288,602` | `20,275` |
| 6 | `Friday-WorkingHours-Morning.pcap_ISCX.csv` | Botnet ARES | `191,033` | `13,566` |
| 7 | `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | PortScan | `286,467` | `20,384` |
| 8 | `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | DDoS LOIT | `225,745` | `15,820` |
| **Total** | **8 CSVs** | **Full 5-day capture week** | **`2,830,743`** | **`200,000`** |

### Variables Inside `CIC-IDS2017` (`79` columns)
- **Selected Variables:**
  - `Flow Duration` → converted from **microseconds to seconds** (`× 1e-6`) → `flow_duration_s`.
  - `Total Fwd Packets` → `fwd_packets`.
  - `Total Backward Packets` → `bwd_packets`.
  - `Label` → mapped to binary `y` (`"BENIGN"` → `0`, all attack labels → `1`).
- **Key Excluded Variables & Why:**
  - `Protocol`: **Physically missing** from `MachineLearningCVE/*.csv` (cannot be used across CIC pairs).
  - `Total Length of Fwd Packets`, `Total Length of Bwd Packets`: Excluded (`needs_verification`) because CICFlowMeter payload byte totals can differ in header/layer scope from Argus (`UNSW`) and Zeek (`ToN-IoT`).
  - `Destination Port`, `Flow IAT *`, `Bwd Packet Length *`, `Init_Win_bytes_*`, `Idle *`, etc. (remaining ~70 columns): Tool-specific CICFlowMeter statistics with no 1-to-1 semantic equivalent in both UNSW-NB15 and ToN-IoT.

---

## 3. Dataset 2 — `UNSW-NB15.zip` (`2` Official CSVs Out of `54`)

`UNSW-NB15.zip` contains `54` CSVs total: `45` Argus raw CSVs, `4` full capture CSVs (`UNSW-NB15_1..4.csv`, `2,540,047` rows), `NUSW-NB15_features.csv`, `NUSW-NB15_GT.csv`, `UNSW-NB15_LIST_EVENTS.csv`, and the **2 official benchmark split CSVs**:

| # | CSV File (`Training and Testing Sets/`) | Role in Project | Total Rows | Why Selected |
|---|---|---|---:|---|
| 1 | `UNSW_NB15_training-set.csv` | **Source** in `E3` (`unsw→cic`) and `E4` (`unsw→ton`) | `175,341` | Official author-defined training split (`68.06%` attack rate). |
| 2 | `UNSW_NB15_testing-set.csv` | **Target** in `E1` (`cic→unsw`) and `E6` (`ton→unsw`) | `82,332` | Official author-defined independent testing split (`55.06%` attack rate). |

> **Why not use `UNSW-NB15_1..4.csv`?**  
> `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` were extracted by the UNSW authors *from* `UNSW-NB15_1..4.csv`. Using the official split CSVs prevents overlap with `1..4.csv` and keeps our `E1`/`E3`/`E4`/`E6` results directly comparable to published NIDS benchmarks.

### Variables Inside `UNSW-NB15`
- **Selected Variables:**
  - `dur` → already in **seconds** (`× 1.0`) → `flow_duration_s`.
  - `spkts` (source-to-destination packets) → `fwd_packets`.
  - `dpkts` (destination-to-source packets) → `bwd_packets`.
  - `label` → binary ground truth (`0` benign, `1` attack); `attack_cat` used for category-level error analysis.
- **Key Excluded Variables & Why:**
  - `sbytes`, `dbytes`: Excluded until IP-vs-payload byte layer equivalence is verified across all 3 tools.
  - `proto`: Present in UNSW (`tcp`, `udp`, `icmp`), but excluded from the shared 6-feature model because `CIC-IDS2017.zip` lacks `Protocol`.
  - `service`, `state`, `sttl`, `dttl`, `sload`, `dload`, `ct_*` (Argus/Bro-specific connection tracking features): Not shared across CICFlowMeter and Zeek.

---

## 4. Dataset 3 — `ToN-IoT-Processed-Network.zip` (`23` CSVs)

Generated with **Zeek (Bro)** (`46` raw columns per CSV). All `23` CSV files under `TON_IoT datasets/Processed_datasets/Processed_Network_dataset/` are CRC-verified and sampled proportionally (`22,339,021` total rows → `200,000` sampled):

| CSV File | Total Rows | Sampled | CSV File | Total Rows | Sampled |
|---|---:|---:|---|---:|---:|
| `Network_dataset_1.csv` | `1,000,000` | `9,015` | `Network_dataset_13.csv` | `1,000,000` | `8,792` |
| `Network_dataset_2.csv` | `1,000,000` | `9,046` | `Network_dataset_14.csv` | `1,000,000` | `8,943` |
| `Network_dataset_3.csv` | `1,000,000` | `8,873` | `Network_dataset_15.csv` | `1,000,000` | `9,075` |
| `Network_dataset_4.csv` | `1,000,000` | `9,002` | `Network_dataset_16.csv` | `1,000,000` | `9,034` |
| `Network_dataset_5.csv` | `1,000,000` | `8,958` | `Network_dataset_17.csv` | `1,000,000` | `8,885` |
| `Network_dataset_6.csv` | `1,000,000` | `9,056` | `Network_dataset_18.csv` | `1,000,000` | `9,145` |
| `Network_dataset_7.csv` | `1,000,000` | `8,781` | `Network_dataset_19.csv` | `1,000,000` | `8,934` |
| `Network_dataset_8.csv` | `1,000,000` | `8,829` | `Network_dataset_20.csv` | `1,000,000` | `8,826` |
| `Network_dataset_9.csv` | `1,000,000` | `9,061` | `Network_dataset_21.csv` | `1,000,000` | `8,939` |
| `Network_dataset_10.csv` | `1,000,000` | `8,779` | `Network_dataset_22.csv` | `1,000,000` | `8,811` |
| `Network_dataset_11.csv` | `1,000,000` | `8,990` | `Network_dataset_23.csv` | `339,021` | `3,061` |
| `Network_dataset_12.csv` | `1,000,000` | `9,165` | **Total (23 CSVs)** | **`22,339,021`** | **`200,000`** |

> **Why exclude ToN-IoT's Windows/Linux/IoT sensor CSVs?**  
> Those contain OS/telemetry metrics (CPU, disk, memory, Modbus/MQTT sensor readings), not network-flow records, so they cannot be harmonised with CIC-IDS2017 or UNSW-NB15 network flows.

### Variables Inside `ToN-IoT` (`46` raw columns)
- **Selected Variables:**
  - `duration` → already in **seconds** (`× 1.0`) → `flow_duration_s` (`[0.0, 10896.27]`, 0 NaNs).
  - `src_pkts` → `fwd_packets` (`[0.0, 2101856.0]`, 0 NaNs).
  - `dst_pkts` → `bwd_packets` (0 NaNs).
  - `label` → binary ground truth (`192,793` attacks = `96.4%`, `7,207` benign = `3.6%`); `type` records attack family.
- **Excluded Variables & Why:**
  - `src_ip`, `dst_ip`, `src_port`, `dst_port`, `ts`: Identifiers/timestamps excluded to prevent **IP/session memorisation** across captures.
  - `src_bytes`, `dst_bytes`, `src_ip_bytes`, `dst_ip_bytes`: Excluded from cross-dataset training (`needs_verification` on byte layer alignment with CIC/UNSW).
  - `dns_*`, `ssl_*`, `http_*`, `weird_*`: Application-layer Zeek fields absent from CIC-IDS2017 and UNSW-NB15.

---

## 5. The `6` Selected Features & Why Each One Was Chosen

From [feature_mapping_v3.yaml](../results/v3/gap1/feature_mapping_v3.yaml), only features that are **verified `equivalent` or `transformable` across all 3 datasets** enter the shared space:

| # | Harmonised Feature | CIC Column (Scale) | UNSW Column (Scale) | ToN Column (Scale) | Formula / Unit | Why Specifically Selected |
|---:|---|---|---|---|---|---|
| 1 | **`flow_duration_s`** | `Flow Duration` (`× 1e-6`) | `dur` (`× 1.0`) | `duration` (`× 1.0`) | Seconds (`>= 0`) | Universal flow-lifetime measurement across all 3 capture tools; key physical constraint (`dur >= 0`) and attacker-controllable dimension. |
| 2 | **`fwd_packets`** | `Total Fwd Packets` (`1.0`) | `spkts` (`1.0`) | `src_pkts` (`1.0`) | Packets (`>= 0`) | Universal initiator-to-responder packet count; distinguishes floods/scans from normal flows; directly perturbable in black-box attacks. |
| 3 | **`bwd_packets`** | `Total Backward Packets` (`1.0`) | `dpkts` (`1.0`) | `dst_pkts` (`1.0`) | Packets (`>= 0`) | Universal responder-to-initiator packet count; captures one-way scans/DoS (`bwd_packets = 0`) vs. two-way handshakes. |
| 4 | **`total_packets`** *(derived)* | `fwd + bwd` | `fwd + bwd` | `fwd + bwd` | `fwd_packets + bwd_packets` | Scale-invariant total flow volume; enforces arithmetic consistency (`Gap 4` identity checks). |
| 5 | **`packet_rate`** *(derived)* | `tot / max(dur, 1e-6)` | `tot / max(dur, 1e-6)` | `tot / max(dur, 1e-6)` | Packets / second | Normalises volume by duration to expose high-rate bursts (DoS/DDoS/PortScan) regardless of flow length. |
| 6 | **`fwd_bwd_pkt_ratio`** *(derived)* | `fwd / (bwd + 1)` | `fwd / (bwd + 1)` | `fwd / (bwd + 1)` | Dimensionless ratio | Captures directional asymmetry (e.g., unanswered SYNs / amplification) without division-by-zero when `bwd_packets = 0`. |

---

## 6. Why We Strictly Excluded Other Variables (Scientific Justification)

1. **No IP Addresses, Ports, or Timestamps (`src_ip`, `dst_ip`, `ts`, `Flow ID`):** Including them lets a tree model memorize lab IP ranges (e.g., `192.168.10.*` in CIC vs. `149.171.126.*` in UNSW), causing **100% fake within-dataset accuracy** and **0% real generalisation**.
2. **No Unverified Byte Counts (`fwd_bytes`, `bwd_bytes`):** `CICFlowMeter` (`Total Length of Fwd Packets`), `Argus` (`sbytes`), and `Zeek` (`src_bytes` vs `src_ip_bytes`) measure payload vs. IP-header bytes differently. Mixing them silently corrupts cross-domain decision boundaries (**Gap 8**).
3. **No `Protocol` in `E1`–`E6` Shared Space:** `MachineLearningCSV.zip` omits `Protocol` completely; keeping the exact same `6`-feature space across `E1`–`E6` ensures fair, apples-to-apples comparison across all `6` cross-benchmark directions.
4. **Strict `60/10/10/20` Group-Disjoint Splitting:** Duplicate `6`-feature vectors are hashed and kept together in a single split (`train`, `cal`, `sel`, or `fval`) so identical flows never leak between training, calibration, threshold selection, and validation (**Gap 7**).
