# Kubernetes — Pod stuck in Pending

## Separate scheduling delays from startup delays

A new replica stays Pending while existing replicas serve traffic. Replace the namespace and Pod name below.

```bash
NS=orders
POD=orders-7546bbdd98-mw9v8
kubectl get pod "$POD" -n "$NS" -o wide
kubectl describe pod "$POD" -n "$NS"
kubectl get events -n "$NS" --field-selector "involvedObject.name=$POD" --sort-by=.metadata.creationTimestamp
```

An empty node name with PodScheduled=False and FailedScheduling points to placement. If a node is already assigned, inspect FailedMount, init container status and ImagePullBackOff. Pending includes time spent waiting for images.

## FailedScheduling with Insufficient cpu or Insufficient memory

An illustrative event reads `0/3 nodes are available: 2 Insufficient cpu, 1 Insufficient memory`. Each eligible node must fit the Pod's effective requests. Free resources scattered across nodes cannot be combined for one Pod.

```bash
kubectl get nodes
kubectl describe node worker-1
```

Replace worker-1 with a candidate node. Compare Allocatable and Allocated resources requests with the new Pod, including init container requirements. Low live CPU utilization can coexist with fully reserved capacity. Right-size requests using workload measurements or add eligible capacity. Raising a memory limit alone will not resolve a placement shortage.

## Untolerated taint or node affinity mismatch

For `had untolerated taint` or `didn't match Pod's node affinity/selector`, compare required labels and tolerations with the intended node pool.

```bash
kubectl get nodes --show-labels
kubectl get pod "$POD" -n "$NS" -o jsonpath='{.spec.nodeSelector}{" "}{.spec.affinity}{" "}{.spec.tolerations}'
```

Correct stale selectors or restore the intended pool. Only tolerate a taint when the workload belongs there. A toleration permits placement without guaranteeing it.

## Unbound immediate PersistentVolumeClaims

For `pod has unbound immediate PersistentVolumeClaims`, inspect claim events and the requested storage class.

```bash
kubectl get pvc -n "$NS"
kubectl describe pvc orders-data -n "$NS"
kubectl get storageclass
```

Check provisioner errors, access modes and capacity. WaitForFirstConsumer can legitimately defer binding until scheduling. Preserve existing claims. After remediation confirm PodScheduled=True, a node assignment, successful volume mounts and Ready=True.

## Official reference

[Operator guide](https://kubernetes.io/docs/tasks/debug/debug-application/debug-running-pod/)
