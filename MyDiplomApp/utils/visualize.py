import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Visualizer")

def generate_report(raw_df, normal_df, anomalies_df):
    if 'sourceip' not in anomalies_df.columns:
        raise ValueError("Столбец 'sourceip' отсутствует в данных аномалий.")
    if 'label' not in anomalies_df.columns:
        raise ValueError("Столбец 'label' отсутствует в данных аномалий.")
    
    report = {
        "total": len(raw_df),
        "normal": len(normal_df),
        "anomalies": len(anomalies_df),
        "top_ips": []
    }

    if not anomalies_df.empty:
        grouped = anomalies_df.groupby(["sourceip", "label"]).size().reset_index(name="count")
        ip_activity = {}
        for _, row in grouped.iterrows():
            activity = str(row["label"]).strip().upper()
            if activity == "BENIGN":
                continue
            
            ip = row["sourceip"]
            if ip not in ip_activity:
                ip_activity[ip] = {"count": 0, "activity_types": []}
            ip_activity[ip]["count"] += row["count"]
            if activity not in ip_activity[ip]["activity_types"]:
                ip_activity[ip]["activity_types"].append(activity)
        
        sorted_ips = sorted(ip_activity.items(), key=lambda x: x[1]["count"], reverse=True)
        report["top_ips"] = [
            {"ip": ip, "count": data["count"], "activity_types": data["activity_types"]}
            for ip, data in sorted_ips
        ]
    
    return report