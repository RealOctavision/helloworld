"""Consolidate published scores, showing each reused population and model separately."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(filename):
    return json.loads((HERE/filename).read_text())


def main():
    primary=read("results.json")["cohorts"]
    cohorts=[
        ("UC Davis","human RF",primary["ucd_pred"],"ucd"),
        ("QUIC22","team 53",primary["quic22_pred"],None),
        ("QUIC22","public 102",primary["quic22_public"],None),
        *[("TLS 24 dates",str(seed),primary[f"tls_{seed}"],"tls" if seed==811 else None) for seed in (811,812,813)],
        ("TLS other dates","811",read("confirm_tls.json")["rows"],None),
        ("QUICEXT other dates","811",read("confirm_quic.json")["rows"],None),
        ("QUICEXT other dates","team 53",read("confirm_quic_deployed.json")["rows"],"quic_deployed"),
        ("MIRAGE","past RF",read("confirm_mirage.json")["rows"],"mirage"),
    ]
    with (HERE/"all_months.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["cohort","model","utc_month","flows","days","true_classes","bytes","top500_bytes_pct",
                    "unaudited_pp","top500_pp","fixed_pp","fixed_gain_pp","fixed_single_draw_win",
                    "fixed_p10_pp","fixed_p90_pp","same_pilot_then_size_pp","top100_then_risk_pp","top250_then_risk_pp",
                    "switch85_pp","bounded_pp","simple_bound_pp","swaps","certified_max_distance_pp",
                    "actual_table_distance_pp","confidence_bytes_pp"])
        for group,model,rows,confidence in cohorts:
            probabilities=read(f"confidence_{confidence}.json") if confidence else {}
            for r in rows:
                a=r["methods"]
                bound=r["bounds"]["service_bound"]
                selected="anchor250" if r["top500_bytes_pct"]>=85 else "fixed"
                scores=[a[k]["error"] for k in ["pilot_size","anchor100","anchor250",selected,"service_bound","simple_bound"]]
                w.writerow([group,model,r["month"],r["n"],len(r["days"]),r["actual_classes"],r["bytes"],r["top500_bytes_pct"],
                            r["unreviewed"],a["top"]["error"],a["fixed"]["error"],a["fixed"]["gain"],a["fixed"]["single_run_win"],
                            *a["fixed"]["p10_p90"],*scores,bound["swaps"],bound["bound_pp"],bound["observed_report_distance_pp"],
                            probabilities.get(str(r["month"]),"")])


if __name__=="__main__":
    main()
