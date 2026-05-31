from prometheus_client import Counter, Histogram, Gauge

# 10 METRIKS
# 1. Total Requests
REQUEST_COUNT = Counter('app_request_count', 'Total request count', ['method', 'endpoint'])
# 2. Latency
REQUEST_LATENCY = Histogram('app_request_latency_seconds', 'Request latency')
# 3. Request in Progress
IN_PROGRESS = Gauge('app_requests_in_progress', 'Requests currently in progress')
# 4. Total Predictions
PREDICTION_COUNT = Counter('model_prediction_count', 'Total predictions', ['prediction_class'])
# 5. Prediction Confidence
PREDICTION_VALUE = Histogram('model_prediction_value', 'Prediction probability value')
# 6. Error Count
ERROR_COUNT = Counter('app_error_count', 'Total errors encountered')
# 7. CPU Usage (Simulasi)
CPU_USAGE = Gauge('system_cpu_usage', 'CPU Usage percentage')
# 8. Memory Usage (Simulasi)
MEMORY_USAGE = Gauge('system_memory_usage', 'Memory Usage in MB')
# 9. Disk I/O (Simulasi)
DISK_IO = Gauge('system_disk_io', 'Disk I/O operations')
# 10. Active Users (Business Metric)
ACTIVE_USERS = Gauge('business_active_users', 'Number of active users')