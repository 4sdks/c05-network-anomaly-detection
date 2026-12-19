import argparse
import json
import math
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor


PAYLOAD = json.dumps({
    "institution": 0,
    "timestamp": "2023-10-09T00:00:00Z",
    "n_bytes": 22650855016,
    "n_packets": 24425836,
    "n_flows": 493287
}).encode("utf-8")


def send_request(url):
    request = urllib.request.Request(
        url,
        data=PAYLOAD,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start = time.perf_counter()

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
            status = response.status

    except urllib.error.HTTPError as error:
        status = error.code

    except Exception:
        status = 0

    latency_ms = (time.perf_counter() - start) * 1000

    return status, latency_ms


def percentile(values, p):
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * p / 100) - 1)
    return ordered[index]


def run_test(url, replicas, concurrency, duration):

    def worker(deadline):
        results = []

        while time.perf_counter() < deadline:
            results.append(send_request(url))

        return results

    start = time.perf_counter()
    deadline = start + duration

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(worker, deadline)
            for _ in range(concurrency)
        ]

        results = [
            result
            for future in futures
            for result in future.result()
        ]

    elapsed = time.perf_counter() - start

    total = len(results)
    successful = sum(status == 200 for status, _ in results)
    errors = total - successful

    latencies = [
        latency for status, latency in results
        if status == 200
    ]

    return {
        "replicas": replicas,
        "concurrency": concurrency,
        "duration_seconds": round(elapsed, 2),
        "total_requests": total,
        "successful_requests": successful,
        "errors": errors,
        "error_rate_pct": round(errors / total * 100, 2)
            if total else None,
        "throughput_rps": round(total / elapsed, 2),
        "successful_rps": round(successful / elapsed, 2),
        "latency_avg_ms": round(sum(latencies) / len(latencies), 2)
            if latencies else None,
        "latency_p50_ms": round(percentile(latencies, 50), 2)
            if latencies else None,
        "latency_p95_ms": round(percentile(latencies, 95), 2)
            if latencies else None,
        "latency_max_ms": round(max(latencies), 2)
            if latencies else None
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://c05-inference.c05.svc.cluster.local:8080/predict"
    )

    parser.add_argument("--replicas", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--duration", type=int, default=30)

    args = parser.parse_args()

    if min(args.replicas, args.concurrency, args.duration) < 1:
        parser.error("Los parametros numericos deben ser positivos")

    result = run_test(
        args.url,
        args.replicas,
        args.concurrency,
        args.duration
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
