# Kubernetes — OOMKilled during a memory spike

## Exit Code 137

A report worker restarts during large exports. Exit 137 commonly reflects SIGKILL (128 + 9). Other forced terminations can produce the same code. Check for reason OOMKilled and identify the exact container. Replace these sample identifiers.

```bash
NS=reports
POD=export-6cbb8fc5f7-xr7j5
kubectl get pod "$POD" -n "$NS" -o jsonpath='{range .status.containerStatuses[*]}{.name}{" "}{.lastState.terminated.reason}{" "}{.lastState.terminated.exitCode}{" "}{.restartCount}{"\\n"}{end}'
kubectl describe pod "$POD" -n "$NS"
kubectl logs "$POD" -n "$NS" -c export --previous --tail=80
```

For a terminated container without a restart, inspect current State instead of Last State. CrashLoopBackOff can follow repeated OOM kills.

## Compare usage with the container limit

```bash
kubectl get pod "$POD" -n "$NS" -o jsonpath='{range .spec.containers[*]}{.name}{" request="}{.resources.requests.memory}{" limit="}{.resources.limits.memory}{"\\n"}{end}'
kubectl top pod "$POD" -n "$NS" --containers
kubectl get pod "$POD" -n "$NS" -o wide
```

The scheduler uses requests for placement. A memory limit constrains runtime consumption. A worker requesting 256Mi with a 512Mi limit can exceed its request without being killed. The top command requires the resource metrics API. Low usage after restart cannot exclude a brief earlier peak. Compare historical container metrics with the termination timestamp.

## Container limit versus node pressure

If several workloads fail together, inspect the assigned node with `kubectl describe node NODE_NAME` and correlate MemoryPressure, eviction events and node OOM records. A Pod marked Evicted with a low-memory message indicates eviction. OOMKilled alone does not identify which memory boundary was exhausted.

## Remediate and verify under load

For spikes tied to export size, reduce batch size or stream rows. For steady growth across repeated jobs, investigate retained objects. Include native buffers and runtime overhead when sizing heap and container limits. Check namespace quota and node capacity before raising requests or limits in the workload manifest. Replay a representative export in staging and verify completion, peak headroom and stable restart counts.

## Official reference

[Operator guide](https://kubernetes.io/docs/tasks/configure-pod-container/assign-memory-resource/)
