"""Membuat data sintetis berskema sama (42 kolom) HANYA untuk smoke-test pipeline.
Hasil akurasi dari data ini TIDAK bermakna dan tidak boleh dilaporkan.
"""
import argparse
import numpy as np
import pandas as pd

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]
CLASSES = ["normal", "DoS", "Probe", "R2L", "U2R"]


def make(n, rng, test=False):
    y = rng.choice(CLASSES, size=n, p=[.5, .3, .1, .08, .02])
    k = np.array([CLASSES.index(c) for c in y])
    d = {}
    for c in COLS:
        d[c] = rng.normal(k * 0.4, 1.0, n)
    d["protocol_type"] = rng.choice(["tcp", "udp", "icmp"], n)
    d["service"] = rng.integers(0, 60, n)
    d["flag"] = rng.integers(0, 11, n)
    for c in ["land", "logged_in", "su_attempted", "is_host_login", "is_guest_login"]:
        d[c] = rng.integers(0, 2, n)
    d["num_outbound_cmds"] = 0
    d["serror_rate"] = d["srv_serror_rate"] + rng.normal(0, .05, n)
    df = pd.DataFrame(d)[COLS]
    df["xAttack"] = y
    if test:
        df.insert(0, "Unnamed: 0", range(n))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    a = ap.parse_args()
    import os
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    make(4000, rng).to_csv(f"{a.out}/Train_data.csv", index=False)
    make(1000, rng, test=True).to_csv(f"{a.out}/test_data.csv", index=False)
    print("synthetic data written to", a.out)
