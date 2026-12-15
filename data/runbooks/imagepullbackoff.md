# Kubernetes — ErrImagePull and ImagePullBackOff

## Read the first failed pull event

A release leaves the worker at zero restarts with no application logs. ErrImagePull records a failed image fetch. ImagePullBackOff indicates delayed retries. Inspect the original Failed event for the registry response. Replace the sample values.

```bash
NS=jobs
POD=worker-6858b79f94-p9x7d
kubectl describe pod "$POD" -n "$NS"
kubectl get events -n "$NS" --field-selector "involvedObject.name=$POD" --sort-by=.metadata.creationTimestamp
kubectl get pod "$POD" -n "$NS" -o jsonpath='{range .spec.containers[*]}{.name}{" "}{.image}{"\\n"}{end}'
```

Check Init Containers too if the status starts with Init. An application restart loop requires a process that actually started.

## Manifest unknown or incompatible architecture

For `manifest unknown`, compare the registry hostname, repository path and exact tag or digest with the build publication record. A successful build may still have failed to push. Correct the owning workload to a published version. For `no matching manifest for linux/arm64`, compare the image platforms with the assigned node architecture and publish a compatible image.

```bash
kubectl get nodes -L kubernetes.io/arch
```

## FailedToRetrieveImagePullSecret or unauthorized

For a private registry, inspect the effective Pod references. Substitute the referenced Secret name for regcred.

```bash
kubectl get pod "$POD" -n "$NS" -o jsonpath='{.spec.imagePullSecrets[*].name}'
kubectl get secret regcred -n "$NS" -o jsonpath='{.type}'
```

FailedToRetrieveImagePullSecret points to a Secret lookup problem. Check spelling and namespace. A common type is `kubernetes.io/dockerconfigjson`. For `unauthorized: authentication required` with an existing Secret, verify registry host matching, credential validity and repository pull access. Rotate through the approved secret manager. Never print the credential payload.

## Registry timeout and recovery

For `dial tcp: lookup` or `i/o timeout`, check DNS and registry egress from the affected node network. A successful laptop pull does not test that path. After correction, follow the replacement Pod's events for Pulled, Created and Started. Verify Ready status and the intended image digest.

## Official reference

[Operator guide](https://kubernetes.io/docs/tasks/configure-pod-container/pull-image-private-registry/)
