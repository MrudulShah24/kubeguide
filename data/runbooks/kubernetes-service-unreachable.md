# Kubernetes ClusterIP Service unreachable

## DNS works but HTTP fails

A client resolves catalog.inventory yet cannot fetch products. For this example a normal ClusterIP Service exposes TCP 80 and forwards to HTTP 8080. Substitute your client Pod and service details. curl must be present in the client.

```
kubectl get svc catalog -n inventory -o yaml
kubectl exec -n shop checkout-0 -- curl -sv --max-time 5 http://catalog.inventory:80/health
```

curl exit 6 means name resolution failed, 7 means connection failed and 28 indicates timeout. An HTTP 503 means a responder was reached. Identify whether a proxy or application returned it.

## Empty EndpointSlices or no ready backends

```
kubectl get endpointslices -n inventory -l kubernetes.io/service-name=catalog -o yaml
kubectl get pods -n inventory --show-labels -o wide
kubectl describe svc catalog -n inventory
```

For a selector-based Service, compare every selector with Pod labels in inventory. Correct a mismatched selector or workload label. If endpoints exist with conditions.ready false, inspect readiness probe events and application health. Fix the failing dependency before sending traffic to those Pods.

## Wrong targetPort versus blocked traffic

From the same client, substitute a ready endpoint IP and actual application port.

```
kubectl exec -n shop checkout-0 -- curl -sv --max-time 5 http://10.42.1.17:8080/health
```

If direct access works, compare the EndpointSlice port with the listening port. Correct targetPort or its named container port. If both fail, check the listener binds to the Pod interface, then examine client egress and backend ingress policies. If ports match and only ClusterIP fails, investigate the cluster Service dataplane. Verify the expected HTTP status through the Service and repeat the original request.

[Official guide](https://kubernetes.io/docs/tasks/debug/debug-application/debug-service/)
