# Kubernetes DNS failure in a client Pod

## NXDOMAIN after moving namespaces

Checkout moved to shop and now reports "no such host" for catalog. Run these checks inside the affected Pod using its actual name and a container with nslookup. The examples assume cluster.local.

```
kubectl exec -n shop checkout-0 -- cat /etc/resolv.conf
kubectl exec -n shop checkout-0 -- nslookup kubernetes.default
kubectl exec -n shop checkout-0 -- nslookup catalog
kubectl exec -n shop checkout-0 -- nslookup catalog.inventory.svc.cluster.local
```

If only the short name fails, the search path likely selects shop. Confirm the Service exists in inventory and configure catalog.inventory or its full cluster name.

## DNS timeout versus missing record

If even kubernetes.default returns "connection timed out; no servers could be reached", inspect the Pod nameserver and dnsPolicy. Compare another client on the same node and one elsewhere. With NodeLocal DNSCache the resolver may be a local address. Check that effective network policy permits UDP and TCP port 53 to the intended resolver. A timeout alone does not prove the Service is absent.

## CoreDNS health and SERVFAIL

```
kubectl get pods -n kube-system -l k8s-app=kube-dns -o wide
kubectl get svc kube-dns -n kube-system
kubectl get endpointslices -n kube-system -l kubernetes.io/service-name=kube-dns
kubectl logs -n kube-system -l k8s-app=kube-dns --since=10m --tail=60
```

For SERVFAIL on cluster names, investigate API synchronization and permission errors in CoreDNS logs. If internal names work but external names fail, check upstream forwarding and resolver reachability. Restore the affected configuration and repeat both lookups from checkout. If resolution works but HTTP fails, inspect Service routing.

[Official guide](https://kubernetes.io/docs/tasks/administer-cluster/dns-debugging-resolution/)
