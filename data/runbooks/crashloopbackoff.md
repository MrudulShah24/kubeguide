# Kubernetes — CrashLoopBackOff after deployment

## Capture the previous container's logs

A new payments API starts briefly, disappears and waits longer between restarts. The event says `Back-off restarting failed container`. CrashLoopBackOff describes the retry delay. Find what ended the last process before deleting or replacing the Pod. Substitute the affected namespace, Pod and container below.

```bash
NS=payments
POD=api-7c9df86d44-kt8jg
C=api
kubectl describe pod "$POD" -n "$NS"
kubectl logs "$POD" -n "$NS" -c "$C" --previous --timestamps --tail=100
kubectl logs "$POD" -n "$NS" -c "$C" --tail=50
```

Match Last State, Reason, Exit Code and Restart Count to the failing container. A healthy sidecar can obscure an application failure. If there is no previous instance, inspect current logs and Events. An image pull failure can prevent startup entirely.

## Exit code 1 or 0 during startup

Exit code 1 is a generic failure. If the last line reads `Missing required environment variable DATABASE_URL`, compare the Deployment's env references with the intended Secret name and key in the same namespace. Correct the workload configuration without copying credentials into logs. A required missing Secret can also block startup with CreateContainerConfigError before application code runs.

Repeated `Completed` exits with code 0 under restartPolicy Always suggest a short-lived command. Check whether the entrypoint runs only a migration. Restore the foreground server command for a service or use a Job for finite work.

## Probe failures versus exit code 137

Correlate `Liveness probe failed` with a subsequent Killing event and the container finish time. Verify the probe port, path and startup duration. For a slow boot, configure a startup probe with a retry budget covering measured initialization. Readiness failure alone removes readiness without restarting the process. Exit 137 alone cannot establish memory exhaustion. If Last State shows OOMKilled, investigate memory usage and limits.

## Verify recovery after the fix

```bash
kubectl rollout status deployment/api -n payments --timeout=180s
kubectl get pods -n payments -l app=api --watch
```

Use the actual workload selector. Confirm all containers stay Ready and restarts stop increasing beyond the previous failure interval. Check a normal application request before closing the incident.

## Official reference

[Operator guide](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)
