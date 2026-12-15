# Kubernetes PersistentVolumeClaim stuck Pending

## Identify the blocking claim

An orders replica shows FailedScheduling with "pod has unbound immediate PersistentVolumeClaims". Inspect the claim in the Pod namespace before changing compute capacity. Substitute actual resource names.

```
kubectl describe pod orders-0 -n orders
kubectl get pvc -n orders
kubectl describe pvc data-orders-0 -n orders
kubectl get storageclass
kubectl get pv
```

Check the requested size, access modes, volume mode, storageClassName and recent Events. A Bound claim with FailedMount points to a later attachment or mount problem.

## WaitForFirstConsumer with no volume yet

```
kubectl get storageclass fast-zonal -o yaml
kubectl get pod orders-0 -n orders -o wide
```

With volumeBindingMode WaitForFirstConsumer, Pending can be normal until a consuming Pod can be scheduled. Check node affinity, zone constraints, taints and resource requests. A hard-coded spec.nodeName bypasses scheduling and can leave the claim waiting. Use a suitable node selector through the workload owner when placement is required.

## ProvisioningFailed or ExternalProvisioning

For repeated ExternalProvisioning events, compare the StorageClass provisioner with the installed CSI controller and inspect controller health. For ProvisioningFailed, follow the specific provider error, such as quota exhaustion or an unsupported access mode. An omitted class can use a default class. An explicit empty storageClassName requests classless storage and disables dynamic provisioning.

For static binding, find an available compatible PV with enough capacity. Preserve existing claims and check reclaim policy before any replacement. After correction, verify the PVC becomes Bound, the Pod becomes Ready and a normal application read succeeds.

[Official guide](https://kubernetes.io/docs/concepts/storage/storage-classes/)
