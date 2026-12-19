# What the datasets share

F3 measures duration in seconds and packet counts by direction. F6 and F11 add deterministic transforms. All use source medians and signed logs. FStable ranks mean source tree importance minus its standard deviation over four chunks and rejects absolute Spearman correlation above 0.85. A separate ablation appends missingness indicators. The source-only objective weights balanced accuracy, macro F1, recall, specificity and one minus calibration error by 30%, 25%, 20%, 15% and 10%.

The audit reuses project mappings, row alignment and quality tables. Protocol identity and byte measurement layers remain unresolved. Timing summaries, states and flags lack a verified common contract. No new independent measurement qualified. No raw archive reconstruction was performed. The local UNSW and alternate TON-IOT archives fail standard ZIP recognition. Results use existing caches.

                             score     kept
    feature                                
    backward_packet_ratio  0.11221  0.66667
    bwd_packets            0.07355  0.00000
    flow_duration_s        0.06212  0.05556
    forward_packet_ratio   0.10175  0.33333
    fwd_bwd_pkt_ratio      0.05636  0.55556
    fwd_packets            0.06260  0.44444
    log_duration           0.07079  0.00000
    log_total_packets      0.09394  0.50000
    packet_asymmetry       0.05299  0.44444
    packet_rate            0.12259  0.94444
    total_packets          0.07205  0.05556

